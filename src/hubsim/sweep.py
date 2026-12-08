"""Run a grid of (t1, t2) episodes, across one or more R0 (or fixed-beta)
conditions, and write tidy summary + time-series output for R to consume.

Design choice: within one replicate, a single baseline network (and its
hub set) is generated once and reused across the entire (t1, t2) grid for
that replicate. Only the restricted-network realization is redrawn per
grid point. This means differences across (t1, t2) at a fixed replicate
reflect intervention timing on the *same* underlying population, rather
than being confounded with network-sampling noise -- the same logic as
using a shared random population across a sweep of policy scenarios.

`network_cfg.baseline_distribution` and `network_cfg.restriction_mechanism`
select which network-generation functions are used (see networks.py);
output filenames and rows are tagged with both, so results from different
combinations can be run independently and later compared side by side in R.

Parallelization: each (condition, replicate) pair is fully independent
work, so it's dispatched as one task to a `ProcessPoolExecutor` when
`n_workers > 1`. Every task's random seed is drawn *sequentially* from a
single master RNG in the main process before any dispatching happens, so
the set of seeds -- and therefore the results -- is identical regardless
of `n_workers` or how the OS schedules the worker processes. The worker
function (`_run_replicate_task`) is a module-level function taking a
plain, picklable dataclass, rather than a closure, because
`ProcessPoolExecutor` (using the "spawn" start method on macOS) pickles
whatever it sends to worker processes, and closures aren't picklable.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from tqdm import tqdm

from . import io as hio
from .calibration import calibrate_beta, mean_excess_degree
from .config import EpidemicConfig, NetworkConfig, SimulationConfig
from .networks import (
    build_adjacency,
    generate_baseline_network_by_distribution,
    generate_restricted_network_by_mechanism,
    identify_hubs,
)
from .simulate import simulate_episode


def run_sweep_by_r0(
    scenario: str,
    t1_t2_grid: Sequence[tuple[float, float]],
    r0_values: Iterable[float],
    output_dir: Path,
    day_grid: np.ndarray,
    network_cfg: NetworkConfig = NetworkConfig(),
    epi_cfg: EpidemicConfig = EpidemicConfig(),
    sim_cfg: SimulationConfig = SimulationConfig(),
    n_workers: int = 1,
    save_timeseries: bool = True,
) -> None:
    """beta is calibrated per network realization to hit each target R0.
    Used for the manuscript's Figures 1 and 2 (main text).

    `save_timeseries=False` skips building and writing the per-day
    timeseries parquet entirely -- for a large (t1, t2) grid (e.g. the
    phase-diagram scan), that table can reach ~10^8 rows and isn't needed
    when the analysis only consumes summary.csv's per-episode statistics."""
    _run_sweep(
        scenario, t1_t2_grid, list(r0_values), "r0",
        output_dir, day_grid, network_cfg, epi_cfg, sim_cfg, n_workers,
        save_timeseries,
    )


def run_sweep_by_beta(
    scenario: str,
    t1_t2_grid: Sequence[tuple[float, float]],
    beta_values: Iterable[float],
    output_dir: Path,
    day_grid: np.ndarray,
    network_cfg: NetworkConfig = NetworkConfig(),
    epi_cfg: EpidemicConfig = EpidemicConfig(),
    sim_cfg: SimulationConfig = SimulationConfig(),
    n_workers: int = 1,
    save_timeseries: bool = True,
) -> None:
    """beta is used directly, bypassing R0 calibration. Mirrors the
    manuscript's Supplemental Figure 3, which is parameterized by beta in
    {0.03, 0.06, 0.09} rather than by target R0."""
    _run_sweep(
        scenario, t1_t2_grid, list(beta_values), "beta",
        output_dir, day_grid, network_cfg, epi_cfg, sim_cfg, n_workers,
        save_timeseries,
    )


def _output_stem(scenario: str, network_cfg: NetworkConfig) -> str:
    """`<scenario>_<distribution>_<mechanism>`, plus a suffix for every
    network parameter that differs from NetworkConfig's defaults (added
    2026-10-08 for the network-control and restriction-strength runs), so
    e.g. two runs that differ only in --mean-degree-restricted can't
    overwrite each other. Default-config runs keep their original names,
    so every existing data file and R script still matches."""
    defaults = NetworkConfig()
    stem = f"{scenario}_{network_cfg.baseline_distribution}_{network_cfg.restriction_mechanism}"
    if (network_cfg.baseline_distribution == "powerlaw"
            and network_cfg.powerlaw_exponent != defaults.powerlaw_exponent):
        stem += f"_a{network_cfg.powerlaw_exponent:g}"
    if network_cfg.mean_degree_baseline != defaults.mean_degree_baseline:
        stem += f"_kb{network_cfg.mean_degree_baseline:g}"
    if network_cfg.mean_degree_restricted != defaults.mean_degree_restricted:
        stem += f"_kr{network_cfg.mean_degree_restricted:g}"
    if network_cfg.hub_fraction != defaults.hub_fraction:
        stem += f"_hub{network_cfg.hub_fraction:g}"
    return stem


@dataclass
class _ReplicateTask:
    scenario: str
    t1_t2_grid: Sequence[tuple[float, float]]
    condition: float
    condition_kind: str  # "r0" or "beta"
    replicate: int
    seed: int
    network_cfg: NetworkConfig
    epi_cfg: EpidemicConfig
    sim_cfg: SimulationConfig
    day_grid: np.ndarray
    save_timeseries: bool = True


def _run_replicate_task(task: _ReplicateTask) -> tuple[list[dict], list[dict]]:
    """Everything for one (condition, replicate) pair: one baseline
    network + hub set, reused across the whole (t1, t2) grid, matching
    the design note at the top of this module."""
    rng = np.random.default_rng(task.seed)
    network_cfg, epi_cfg, sim_cfg = task.network_cfg, task.epi_cfg, task.sim_cfg

    network_before = generate_baseline_network_by_distribution(
        network_cfg.baseline_distribution,
        network_cfg.n_nodes,
        network_cfg.mean_degree_baseline,
        rng,
        powerlaw_exponent=network_cfg.powerlaw_exponent,
    )
    hubs = identify_hubs(network_before, network_cfg.hub_fraction)
    adjacency_before = build_adjacency(network_before)
    kappa_baseline = mean_excess_degree(network_before)

    if task.condition_kind == "r0":
        beta = calibrate_beta(
            network_before, target_r0=task.condition,
            infectious_period_days=epi_cfg.infectious_period_days,
        )
        r0_for_row = task.condition
    else:
        beta = task.condition
        r0_for_row = None

    summary_rows: list[dict] = []
    timeseries_rows: list[dict] = []

    for t1, t2 in task.t1_t2_grid:
        network_during = generate_restricted_network_by_mechanism(
            network_cfg.restriction_mechanism,
            network_before,
            network_cfg.n_nodes,
            network_cfg.mean_degree_restricted,
            rng,
        )
        adjacency_during = build_adjacency(network_during)
        kappa_restricted = mean_excess_degree(network_during)
        result = simulate_episode(
            adjacency_before=adjacency_before,
            adjacency_during=adjacency_during,
            hubs=hubs,
            t1=t1,
            t2=t2,
            beta=beta,
            infectious_period_days=epi_cfg.infectious_period_days,
            n_initial_infected=sim_cfg.n_initial_infected,
            max_simulation_days=sim_cfg.max_simulation_days,
            rng=rng,
        )
        summary_row = hio.episode_to_summary_row(
            result, network_cfg.n_nodes, task.replicate, task.scenario, task.day_grid,
            r0=r0_for_row,
            baseline_distribution=network_cfg.baseline_distribution,
            restriction_mechanism=network_cfg.restriction_mechanism,
        )
        # Added 2026-10-08: mean excess degree of both networks, so the
        # restricted network's effective reproduction number can be
        # computed per episode as
        #   R_eff = (1 - (1 - beta)^l) * kappa_restricted
        # (the configuration-model approximation, exact for "rewire",
        # approximate for "thin"). Needed to compare the no-hub control,
        # power-law, and restriction-strength runs on equal terms.
        summary_row["kappa_baseline"] = kappa_baseline
        summary_row["kappa_restricted"] = kappa_restricted
        if task.condition_kind == "beta":
            # beta was fixed by the caller; record it for traceability
            # (episode_to_summary_row already records result.beta, which
            # is the same value here, but this keeps the column meaning
            # explicit regardless of how simulate_episode is called).
            summary_row["beta"] = task.condition
        summary_rows.append(summary_row)

        if task.save_timeseries:
            timeseries_rows.extend(
                hio.episode_to_timeseries_rows(
                    result, task.replicate, task.scenario, task.day_grid,
                    r0=r0_for_row,
                    baseline_distribution=network_cfg.baseline_distribution,
                    restriction_mechanism=network_cfg.restriction_mechanism,
                )
            )

    return summary_rows, timeseries_rows


def _config_fingerprint(
    t1_t2_grid, conditions, condition_kind,
    day_grid, network_cfg, epi_cfg, sim_cfg, save_timeseries,
) -> str:
    """A short hash of everything that determines what a task computes.
    Used to namespace the checkpoint directory so that resuming a run
    only ever reuses checkpoints from an identical configuration -- e.g.
    a later run with a different --n-nodes or --replicates never
    silently picks up stale results from an earlier, interrupted one
    that happened to use the same --out/scenario/baseline/mechanism."""
    payload = {
        "t1_t2_grid": [list(pair) for pair in t1_t2_grid],
        "conditions": list(conditions),
        "condition_kind": condition_kind,
        "day_grid": [int(day_grid[0]), int(day_grid[-1]), len(day_grid)] if len(day_grid) else [],
        "network_cfg": asdict(network_cfg),
        "epi_cfg": asdict(epi_cfg),
        "sim_cfg": asdict(sim_cfg),
        "save_timeseries": save_timeseries,
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def _task_key(condition_kind: str, condition: float, replicate: int) -> str:
    return f"{condition_kind}={condition:g}_rep={replicate:05d}"


def _checkpoint_path(checkpoint_dir: Path, key: str) -> Path:
    return checkpoint_dir / f"{key}.pkl"


def _load_checkpoint(path: Path) -> tuple[list[dict], list[dict]] | None:
    if not path.exists():
        return None
    try:
        with path.open("rb") as f:
            return pickle.load(f)
    except (pickle.UnpicklingError, EOFError, OSError):
        # A checkpoint can be left truncated if power is lost mid-write
        # (unlikely given the atomic rename in _save_checkpoint, but cheap
        # to guard against) -- treat it as missing and just recompute.
        return None


def _save_checkpoint(path: Path, result: tuple[list[dict], list[dict]]) -> None:
    tmp_path = path.with_suffix(".pkl.tmp")
    with tmp_path.open("wb") as f:
        pickle.dump(result, f)
    os.replace(tmp_path, path)  # atomic on POSIX -- never leaves a half-written checkpoint


def _run_sweep(
    scenario, t1_t2_grid, conditions, condition_kind,
    output_dir, day_grid, network_cfg, epi_cfg, sim_cfg, n_workers,
    save_timeseries=True,
):
    rng_master = np.random.default_rng(sim_cfg.random_seed)

    # Seeds are drawn sequentially here, in a fixed order, regardless of
    # n_workers -- this is what keeps results identical whether the run
    # is sequential or parallel, and however many workers are used. This
    # loop must run in full (in this same order) even on a resumed run,
    # since skipping seed draws for already-checkpointed tasks would
    # change every seed drawn after them.
    tasks = [
        _ReplicateTask(
            scenario=scenario,
            t1_t2_grid=t1_t2_grid,
            condition=condition,
            condition_kind=condition_kind,
            replicate=replicate,
            seed=int(rng_master.integers(0, 2**63 - 1)),
            network_cfg=network_cfg,
            epi_cfg=epi_cfg,
            sim_cfg=sim_cfg,
            day_grid=day_grid,
            save_timeseries=save_timeseries,
        )
        for condition in conditions
        for replicate in range(sim_cfg.n_replicates)
    ]

    stem = _output_stem(scenario, network_cfg)
    fingerprint = _config_fingerprint(
        t1_t2_grid, conditions, condition_kind, day_grid,
        network_cfg, epi_cfg, sim_cfg, save_timeseries,
    )
    checkpoint_dir = output_dir / f".{stem}_checkpoints_{fingerprint}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict] = []
    timeseries_rows: list[dict] = []
    pending: list[tuple[str, _ReplicateTask]] = []
    for task in tasks:
        key = _task_key(condition_kind, task.condition, task.replicate)
        cached = _load_checkpoint(_checkpoint_path(checkpoint_dir, key))
        if cached is None:
            pending.append((key, task))
        else:
            summary_chunk, timeseries_chunk = cached
            summary_rows.extend(summary_chunk)
            timeseries_rows.extend(timeseries_chunk)

    n_done = len(tasks) - len(pending)
    progress_desc = f"{scenario} ({n_workers} worker{'s' if n_workers != 1 else ''})"
    if n_done:
        print(
            f"Resuming {scenario}: {n_done}/{len(tasks)} (condition, replicate) "
            f"tasks already completed in a previous run (checkpoints found in "
            f"{checkpoint_dir}); running the remaining {len(pending)}."
        )

    if n_workers <= 1:
        for key, task in tqdm(pending, desc=progress_desc, initial=n_done, total=len(tasks)):
            result = _run_replicate_task(task)
            _save_checkpoint(_checkpoint_path(checkpoint_dir, key), result)
            summary_chunk, timeseries_chunk = result
            summary_rows.extend(summary_chunk)
            timeseries_rows.extend(timeseries_chunk)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            future_to_key = {
                executor.submit(_run_replicate_task, task): key for key, task in pending
            }
            for future in tqdm(
                as_completed(future_to_key), desc=progress_desc,
                initial=n_done, total=len(tasks),
            ):
                key = future_to_key[future]
                result = future.result()
                _save_checkpoint(_checkpoint_path(checkpoint_dir, key), result)
                summary_chunk, timeseries_chunk = result
                summary_rows.extend(summary_chunk)
                timeseries_rows.extend(timeseries_chunk)

    hio.save_summary(summary_rows, output_dir / f"{stem}_summary.csv")
    if save_timeseries:
        hio.save_timeseries(timeseries_rows, output_dir / f"{stem}_timeseries.parquet")

    # Only reached once every task above succeeded -- an interrupted run
    # (crash, power loss, Ctrl-C) never gets here, so its checkpoints stay
    # on disk for the next invocation with the same config to resume from.
    shutil.rmtree(checkpoint_dir, ignore_errors=True)
