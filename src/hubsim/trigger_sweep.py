"""Sentinel-triggered restriction sweep (added 2026-10-09).

For each (R0, replicate) -- one simulated outbreak:

  1. Build the contact network, its restricted (e.g. thinned) version, the
     hub set (top 10% by degree, for reporting), and the sentinel groups for
     each strategy (nested across group sizes; see sentinels.py).
  2. Calibrate beta to the target R0 on this network.
  3. Run the outbreak with NO restriction to the end (the counterfactual),
     saving its state at the start of every day. A replicate is a "large
     outbreak" if at least `large_outbreak_threshold` of the population is
     infected in this counterfactual -- the definition agreed on
     2026-10-09, which avoids discarding outbreaks precisely because a
     restriction contained them.
  4. Compute every trigger's restriction start day t1 from the
     counterfactual infection days:
       - sentinel triggers: strategy x group size x threshold x delay,
         where the threshold is a SHARE of the sentinel group (changed
         2026-10-12 from a case count, which made results depend on N);
         t1 = (day that share of the group had been infected) + 1 + delay
       - population triggers (perfect whole-population surveillance):
         the same shares of the WHOLE population x delay, same rule, so a
         sentinel and a population trigger at the same share are directly
         comparable
       - calendar triggers (no surveillance): fixed t1 values
     A trigger that never fires gives no restriction.
  5. For LARGE outbreaks only, simulate every distinct (t1, t2) needed,
     resuming from the counterfactual's day-t1 snapshot (fastsim.py), so
     each restricted run shares the counterfactual's exact history up to
     day t1 - 1. Restrictions starting after the counterfactual has ended
     are not simulated -- they cannot change anything, and the analysis
     uses the counterfactual outcome for them.

Small outbreaks are not re-simulated: for them the analysis only needs to
know whether a trigger fired (an unnecessary restriction) and for how
long, both available from the trigger table.

Random streams: the network, its restricted version, and the sentinel
groups depend only on the replicate number, so the same population and
sentinels are used at every R0 (common random numbers across R0); the
epidemic's own random stream depends on (replicate, R0).

Outputs (in `output_dir`, `<stem>` from `output_stem`):
  <stem>_replicates.parquet  one row per (R0, replicate): beta, kappas,
                             counterfactual outcome, large flag
  <stem>_triggers.parquet    one row per (R0, replicate, trigger setting):
                             trigger day, t1, and the share of the
                             population / of hubs infected at each
  <stem>_outcomes.parquet    one row per simulated (R0, replicate, t1, t2)
                             of a large outbreak

Long runs checkpoint each finished (R0, replicate) to a hidden folder in
`output_dir` and resume automatically if rerun with the same settings.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from tqdm import tqdm

from .calibration import calibrate_beta, mean_excess_degree
from .fastsim import Trajectory, run_counterfactual, run_restricted, to_csr
from .networks import (
    generate_baseline_network_by_distribution,
    generate_restricted_network_by_mechanism,
    identify_hubs,
)
from .sentinels import STRATEGIES, fraction_infected_by, kth_infection_day, select_sentinels


@dataclass(frozen=True)
class TriggerConfig:
    # Population and networks
    n_nodes: int = 10_000
    baseline_distribution: str = "exponential"
    mean_degree_baseline: float = 10.0
    mean_degree_restricted: float = 4.0
    powerlaw_exponent: float = 2.1
    restriction_mechanism: str = "thin"
    hub_fraction: float = 0.10
    # Epidemic
    r0_values: tuple = (2.0, 2.5, 3.0)
    infectious_period_days: int = 7
    max_days: int = 500
    # Replicates
    n_replicates: int = 500
    master_seed: int = 2026
    # Surveillance and policy grid
    strategies: tuple = STRATEGIES
    group_fractions: tuple = (0.005, 0.01, 0.02, 0.05, 0.10)
    # Shares of the monitored group (or of the whole population, for the
    # population trigger) that must be infected to trigger a restriction.
    # The case count is ceil(share x group size), at least 1.
    threshold_fractions: tuple = (0.01, 0.02, 0.05, 0.10, 0.20)
    delays: tuple = (0, 3, 7, 15)
    t2_values: tuple = tuple(range(5, 101, 5))
    calendar_t1_values: tuple = tuple(range(0, 101, 5))
    # Outcome definitions
    large_outbreak_threshold: float = 0.05
    # Peak detection: prominence as a fraction of N (0.002 * 5,000 = 10,
    # the value used for the N = 5,000 runs), and minimum peak spacing.
    peak_prominence_fraction: float = 0.002
    peak_min_distance_days: int = 5


def threshold_cases(share: float, group_size: int) -> int:
    """Number of infected group members that triggers a restriction:
    ceil(share x group size), and at least 1."""
    return max(1, int(np.ceil(share * group_size - 1e-9)))


def output_stem(cfg: TriggerConfig) -> str:
    """trigger_<distribution>_<mechanism>_n<N>, plus _kb/_kr suffixes for
    non-default mean degrees (same convention as sweep._output_stem)."""
    defaults = TriggerConfig()
    stem = f"trigger_{cfg.baseline_distribution}_{cfg.restriction_mechanism}_n{cfg.n_nodes}"
    if cfg.mean_degree_baseline != defaults.mean_degree_baseline:
        stem += f"_kb{cfg.mean_degree_baseline:g}"
    if cfg.mean_degree_restricted != defaults.mean_degree_restricted:
        stem += f"_kr{cfg.mean_degree_restricted:g}"
    return stem


def outcome_stats(traj: Trajectory, cfg: TriggerConfig) -> dict:
    """Attack rate, waves, peak, and duration of one trajectory."""
    prevalence = traj.prevalence.astype(float)
    peaks, _ = find_peaks(prevalence, prominence=cfg.peak_prominence_fraction * cfg.n_nodes,
                          distance=cfg.peak_min_distance_days)
    peak_day = int(np.argmax(prevalence))
    first_two = np.sort(peaks)[:2]
    return {
        "attack_rate": traj.n_infected / cfg.n_nodes,
        "n_peaks": int(peaks.size),
        "second_wave": bool(peaks.size >= 2),
        "second_peak_larger": bool(peaks.size >= 2 and prevalence[first_two[1]] > prevalence[first_two[0]]),
        "peak_separation_days": float(first_two[1] - first_two[0]) if peaks.size >= 2 else np.nan,
        "peak_prevalence": float(prevalence[peak_day]) / cfg.n_nodes,
        "peak_day": peak_day,
        "duration": int(traj.end_day),
    }


def _seeds(cfg: TriggerConfig, replicate: int, r0_index: int) -> dict:
    population = np.random.SeedSequence([cfg.master_seed, replicate]).spawn(3)
    epidemic = np.random.SeedSequence([cfg.master_seed, replicate, 1000 + r0_index])
    return {
        "network": np.random.default_rng(population[0]),
        "restricted": np.random.default_rng(population[1]),
        "sentinels": np.random.default_rng(population[2]),
        "epidemic_seed": int(epidemic.generate_state(1)[0]),
    }


def run_one_outbreak(cfg: TriggerConfig, r0_index: int, replicate: int) -> tuple[dict, list[dict], list[dict]]:
    """Everything for one (R0, replicate); see the module docstring."""
    r0 = cfg.r0_values[r0_index]
    seeds = _seeds(cfg, replicate, r0_index)
    n = cfg.n_nodes

    graph = generate_baseline_network_by_distribution(
        cfg.baseline_distribution, n, cfg.mean_degree_baseline, seeds["network"],
        powerlaw_exponent=cfg.powerlaw_exponent,
    )
    restricted_graph = generate_restricted_network_by_mechanism(
        cfg.restriction_mechanism, graph, n, cfg.mean_degree_restricted, seeds["restricted"],
    )
    csr_before, csr_during = to_csr(graph), to_csr(restricted_graph)
    hubs = np.array(sorted(identify_hubs(graph, cfg.hub_fraction)), dtype=np.int64)
    beta = calibrate_beta(graph, target_r0=r0, infectious_period_days=cfg.infectious_period_days)
    kappa_baseline, kappa_restricted = mean_excess_degree(graph), mean_excess_degree(restricted_graph)

    max_group = int(round(max(cfg.group_fractions) * n))
    sentinel_lists = {s: select_sentinels(s, csr_before, max_group, seeds["sentinels"]) for s in cfg.strategies}

    counterfactual = run_counterfactual(csr_before, beta, cfg.infectious_period_days, cfg.max_days,
                                        seed=seeds["epidemic_seed"])
    infection_day = counterfactual.infection_day
    cf = outcome_stats(counterfactual, cfg)
    large = cf["attack_rate"] >= cfg.large_outbreak_threshold

    replicate_row = {
        "r0": r0, "replicate": replicate, "beta": beta,
        "kappa_baseline": kappa_baseline, "kappa_restricted": kappa_restricted,
        "restricted_reff": (1 - (1 - beta) ** cfg.infectious_period_days) * kappa_restricted,
        "large_outbreak": large, "cf_end_day": counterfactual.end_day,
        **{f"cf_{k}": v for k, v in cf.items()},
    }

    def state_columns(trigger_day, t1) -> dict:
        return {
            "pop_frac_at_trigger": np.nan if trigger_day is None else fraction_infected_by(infection_day, None, trigger_day),
            "hub_frac_at_trigger": np.nan if trigger_day is None else fraction_infected_by(infection_day, hubs, trigger_day),
            "pop_frac_at_t1": np.nan if t1 is None else fraction_infected_by(infection_day, None, t1 - 1),
            "hub_frac_at_t1": np.nan if t1 is None else fraction_infected_by(infection_day, hubs, t1 - 1),
        }

    trigger_rows: list[dict] = []
    base = {"r0": r0, "replicate": replicate}
    for strategy in cfg.strategies:
        for fraction in cfg.group_fractions:
            size = int(round(fraction * n))
            members = sentinel_lists[strategy][:size]
            for share in cfg.threshold_fractions:
                k = threshold_cases(share, size)
                trigger_day = kth_infection_day(infection_day, members, k)
                for delay in cfg.delays:
                    t1 = None if trigger_day is None else trigger_day + 1 + delay
                    trigger_rows.append({
                        **base, "trigger_type": "sentinel", "strategy": strategy,
                        "group_fraction": fraction, "group_size": size, "threshold": share,
                        "threshold_cases": k, "delay": delay,
                        "trigger_day": trigger_day, "t1": t1, **state_columns(trigger_day, t1),
                    })
    for share in cfg.threshold_fractions:
        c = threshold_cases(share, n)
        trigger_day = kth_infection_day(infection_day, np.arange(n), c)
        for delay in cfg.delays:
            t1 = None if trigger_day is None else trigger_day + 1 + delay
            trigger_rows.append({
                **base, "trigger_type": "population", "strategy": "population",
                "group_fraction": 1.0, "group_size": n, "threshold": share,
                "threshold_cases": c, "delay": delay,
                "trigger_day": trigger_day, "t1": t1, **state_columns(trigger_day, t1),
            })
    for t1 in cfg.calendar_t1_values:
        trigger_rows.append({
            **base, "trigger_type": "calendar", "strategy": "calendar",
            "group_fraction": np.nan, "group_size": np.nan, "threshold": np.nan,
            "threshold_cases": np.nan, "delay": np.nan,
            "trigger_day": None, "t1": t1, **state_columns(None, t1 if t1 > 0 else None),
        })

    outcome_rows: list[dict] = []
    if large:
        needed_t1 = sorted({row["t1"] for row in trigger_rows
                            if row["t1"] is not None and row["t1"] < counterfactual.end_day})
        for t1 in needed_t1:
            for t2 in cfg.t2_values:
                restricted = run_restricted(counterfactual, csr_before, csr_during, t1, t2, beta,
                                            cfg.infectious_period_days, cfg.max_days)
                outcome_rows.append({**base, "t1": t1, "t2": t2, **outcome_stats(restricted, cfg)})

    return replicate_row, trigger_rows, outcome_rows


def _run_task(args):
    cfg, r0_index, replicate = args
    return r0_index, replicate, run_one_outbreak(cfg, r0_index, replicate)


def _fingerprint(cfg: TriggerConfig) -> str:
    blob = json.dumps(asdict(cfg), sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def run_trigger_sweep(cfg: TriggerConfig, output_dir: Path, n_workers: int = 1) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_stem(cfg)
    checkpoint_dir = output_dir / f".{stem}_checkpoints_{_fingerprint(cfg)}"
    checkpoint_dir.mkdir(exist_ok=True)

    tasks = [(cfg, i, rep) for i in range(len(cfg.r0_values)) for rep in range(cfg.n_replicates)]
    def ckpt(i, rep): return checkpoint_dir / f"r0idx{i}_rep{rep:05d}.pkl"
    pending = [t for t in tasks if not ckpt(t[1], t[2]).exists()]
    if len(pending) < len(tasks):
        print(f"Resuming {stem}: {len(tasks) - len(pending)}/{len(tasks)} outbreaks already done.")

    def save(i, rep, result):
        tmp = ckpt(i, rep).with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(result, fh)
        tmp.replace(ckpt(i, rep))

    label = f"{stem} ({n_workers} worker{'s' if n_workers > 1 else ''})"
    if n_workers <= 1:
        for task in tqdm(pending, desc=label):
            i, rep, result = _run_task(task)
            save(i, rep, result)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(_run_task, task) for task in pending]
            for future in tqdm(as_completed(futures), total=len(futures), desc=label):
                i, rep, result = future.result()
                save(i, rep, result)

    replicate_rows, trigger_rows, outcome_rows = [], [], []
    for _, i, rep in tasks:
        with open(ckpt(i, rep), "rb") as fh:
            rep_row, trig, out = pickle.load(fh)
        replicate_rows.append(rep_row)
        trigger_rows.extend(trig)
        outcome_rows.extend(out)
    pd.DataFrame(replicate_rows).to_parquet(output_dir / f"{stem}_replicates.parquet", index=False)
    pd.DataFrame(trigger_rows).to_parquet(output_dir / f"{stem}_triggers.parquet", index=False)
    pd.DataFrame(outcome_rows).to_parquet(output_dir / f"{stem}_outcomes.parquet", index=False)
    shutil.rmtree(checkpoint_dir)


def estimate_runtime(cfg: TriggerConfig, n_workers: int, n_sample: int = 2) -> None:
    """Time a few outbreaks per R0 sequentially and project the full run."""
    per_task = []
    large_share = []
    for i in range(len(cfg.r0_values)):
        for rep in range(n_sample):
            start = time.perf_counter()
            rep_row, _, outcomes = run_one_outbreak(cfg, i, rep)
            elapsed = time.perf_counter() - start
            per_task.append(elapsed)
            large_share.append(rep_row["large_outbreak"])
            print(f"  R0={cfg.r0_values[i]:g} replicate {rep}: {elapsed:6.1f} s "
                  f"({'large' if rep_row['large_outbreak'] else 'small'}, {len(outcomes)} restricted runs)")
    mean_large = np.mean([t for t, l in zip(per_task, large_share) if l]) if any(large_share) else np.nan
    mean_small = np.mean([t for t, l in zip(per_task, large_share) if not l]) if not all(large_share) else 0.0
    # Assume ~55% of outbreaks are large (main network, averaged over R0);
    # small ones cost only the counterfactual.
    n_tasks = len(cfg.r0_values) * cfg.n_replicates
    projected_hours = n_tasks * (0.55 * mean_large + 0.45 * mean_small) / n_workers / 3600
    print(f"\nMean time per large outbreak: {mean_large:.1f} s; per small: {mean_small:.1f} s")
    print(f"Projected full run ({n_tasks} outbreaks, {n_workers} workers): about {projected_hours:.1f} hours")
