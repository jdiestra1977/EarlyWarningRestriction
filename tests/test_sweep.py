import numpy as np
import pandas as pd
import pytest

import hubsim.sweep as sweep_module
from hubsim.config import NetworkConfig, SimulationConfig
from hubsim.sweep import run_sweep_by_r0

# Deliberately tiny, to keep this fast: correctness of the parallel path
# doesn't depend on scale.
GRID = [(0.0, 0.0), (2.0, 5.0)]
NETWORK_CFG = NetworkConfig(n_nodes=80)
SIM_CFG = SimulationConfig(n_replicates=3)
DAY_GRID = np.arange(0, 21)


def _run(tmp_path, n_workers, subdir):
    out_dir = tmp_path / subdir
    run_sweep_by_r0(
        scenario="test_scenario",
        t1_t2_grid=GRID,
        r0_values=[1.5],
        output_dir=out_dir,
        day_grid=DAY_GRID,
        network_cfg=NETWORK_CFG,
        sim_cfg=SIM_CFG,
        n_workers=n_workers,
    )
    stem = "test_scenario_exponential_rewire"
    return (
        pd.read_csv(out_dir / f"{stem}_summary.csv"),
        pd.read_parquet(out_dir / f"{stem}_timeseries.parquet"),
    )


def test_parallel_matches_sequential(tmp_path):
    sequential_summary, sequential_timeseries = _run(tmp_path, n_workers=1, subdir="sequential")
    parallel_summary, parallel_timeseries = _run(tmp_path, n_workers=2, subdir="parallel")

    sort_cols = ["replicate", "t1", "t2"]
    seq_sorted = sequential_summary.sort_values(sort_cols).reset_index(drop=True)
    par_sorted = parallel_summary.sort_values(sort_cols).reset_index(drop=True)
    pd.testing.assert_frame_equal(seq_sorted, par_sorted)

    ts_sort_cols = ["replicate", "t1", "t2", "day"]
    seq_ts_sorted = sequential_timeseries.sort_values(ts_sort_cols).reset_index(drop=True)
    par_ts_sorted = parallel_timeseries.sort_values(ts_sort_cols).reset_index(drop=True)
    pd.testing.assert_frame_equal(seq_ts_sorted, par_ts_sorted)


def test_sequential_produces_one_row_per_episode(tmp_path):
    summary, _ = _run(tmp_path, n_workers=1, subdir="sequential_only")
    assert len(summary) == SIM_CFG.n_replicates * len(GRID)


def test_interrupted_run_resumes_to_same_result(tmp_path, monkeypatch):
    """Simulates a crash (e.g. power loss) partway through a sweep: the
    first invocation dies mid-run, leaving per-task checkpoints on disk;
    a second invocation with the same config must pick up only the
    unfinished tasks and produce output identical to an uninterrupted run."""
    stem = "test_scenario_exponential_rewire"
    baseline_summary, baseline_timeseries = _run(tmp_path, n_workers=1, subdir="baseline")

    out_dir = tmp_path / "resumed"
    real_run_task = sweep_module._run_replicate_task
    calls: list[int] = []

    def flaky(task):
        calls.append(task.replicate)
        if task.replicate == 2:
            raise RuntimeError("simulated power loss")
        return real_run_task(task)

    monkeypatch.setattr(sweep_module, "_run_replicate_task", flaky)
    with pytest.raises(RuntimeError, match="simulated power loss"):
        run_sweep_by_r0(
            scenario="test_scenario", t1_t2_grid=GRID, r0_values=[1.5],
            output_dir=out_dir, day_grid=DAY_GRID, network_cfg=NETWORK_CFG, sim_cfg=SIM_CFG,
        )
    assert calls == [0, 1, 2]  # died on replicate 2, after 0 and 1 checkpointed

    checkpoint_dirs = list(out_dir.glob(f".{stem}_checkpoints_*"))
    assert len(checkpoint_dirs) == 1
    assert len(list(checkpoint_dirs[0].iterdir())) == 2  # replicates 0 and 1 survived

    # Fixed 2026-10-08: this used to restore `real_run_task` itself, which
    # never appends to `calls`, so the `calls == [2]` check below could
    # not pass. Record the resumed run's calls with a non-failing wrapper.
    def recording(task):
        calls.append(task.replicate)
        return real_run_task(task)

    monkeypatch.setattr(sweep_module, "_run_replicate_task", recording)
    calls.clear()
    run_sweep_by_r0(
        scenario="test_scenario", t1_t2_grid=GRID, r0_values=[1.5],
        output_dir=out_dir, day_grid=DAY_GRID, network_cfg=NETWORK_CFG, sim_cfg=SIM_CFG,
    )
    assert calls == [2]  # only the previously-unfinished task was recomputed
    assert not checkpoint_dirs[0].exists()  # cleaned up after the clean finish

    resumed_summary = pd.read_csv(out_dir / f"{stem}_summary.csv")
    resumed_timeseries = pd.read_parquet(out_dir / f"{stem}_timeseries.parquet")

    sort_cols = ["replicate", "t1", "t2"]
    pd.testing.assert_frame_equal(
        baseline_summary.sort_values(sort_cols).reset_index(drop=True),
        resumed_summary.sort_values(sort_cols).reset_index(drop=True),
    )
    ts_sort_cols = ["replicate", "t1", "t2", "day"]
    pd.testing.assert_frame_equal(
        baseline_timeseries.sort_values(ts_sort_cols).reset_index(drop=True),
        resumed_timeseries.sort_values(ts_sort_cols).reset_index(drop=True),
    )


def test_output_stem_unchanged_for_default_config():
    # Existing data files and R scripts depend on these exact names.
    assert sweep_module._output_stem("phase_diagram", NetworkConfig()) == "phase_diagram_exponential_rewire"
    assert (
        sweep_module._output_stem("phase_diagram", NetworkConfig(restriction_mechanism="thin"))
        == "phase_diagram_exponential_thin"
    )


def test_output_stem_encodes_non_default_network_parameters():
    cfg = NetworkConfig(
        baseline_distribution="poisson", restriction_mechanism="thin",
        mean_degree_baseline=11.5, mean_degree_restricted=2.4,
    )
    assert sweep_module._output_stem("phase_diagram", cfg) == "phase_diagram_poisson_thin_kb11.5_kr2.4"


def test_summary_rows_record_kappa_columns(tmp_path):
    network_cfg = NetworkConfig(n_nodes=200)
    sim_cfg = SimulationConfig(n_replicates=2, max_simulation_days=60)
    run_sweep_by_r0(
        scenario="kappa_check", t1_t2_grid=[(0.0, 0.0), (5.0, 10.0)], r0_values=(2.0,),
        output_dir=tmp_path, day_grid=np.arange(0, 61), network_cfg=network_cfg,
        sim_cfg=sim_cfg, n_workers=1, save_timeseries=False,
    )
    summary = pd.read_csv(tmp_path / "kappa_check_exponential_rewire_summary.csv")
    assert {"kappa_baseline", "kappa_restricted"} <= set(summary.columns)
    # Restricted network (mean degree 4) must be much sparser than baseline.
    assert (summary["kappa_restricted"] < summary["kappa_baseline"]).all()
