import numpy as np
import pandas as pd
import pytest

from hubsim.trigger_sweep import (
    TriggerConfig,
    output_stem,
    run_one_outbreak,
    run_trigger_sweep,
    threshold_cases,
)

SMALL = TriggerConfig(
    n_nodes=400, r0_values=(2.5,), n_replicates=4, max_days=200,
    group_fractions=(0.05, 0.10), threshold_fractions=(0.05, 0.10), delays=(0, 3),
    t2_values=(10, 20), calendar_t1_values=(0, 10),
)


def _read(out_dir, cfg):
    stem = output_stem(cfg)
    return tuple(pd.read_parquet(out_dir / f"{stem}_{part}.parquet") for part in ("replicates", "triggers", "outcomes"))


@pytest.fixture(scope="module")
def sweep(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("trigger")
    run_trigger_sweep(SMALL, out_dir, n_workers=1)
    return out_dir, _read(out_dir, SMALL)


def test_output_stem():
    assert output_stem(TriggerConfig()) == "trigger_exponential_thin_n10000"
    poisson = TriggerConfig(baseline_distribution="poisson", mean_degree_baseline=11.5, mean_degree_restricted=2.9)
    assert output_stem(poisson) == "trigger_poisson_thin_n10000_kb11.5_kr2.9"


def test_table_sizes(sweep):
    _, (replicates, triggers, _) = sweep
    assert len(replicates) == 4
    per_outbreak = 3 * 2 * 2 * 2 + 2 * 2 + 2  # sentinel + population + calendar settings
    assert len(triggers) == 4 * per_outbreak


def test_restriction_start_is_trigger_day_plus_one_plus_delay(sweep):
    _, (_, triggers, _) = sweep
    fired = triggers[(triggers.trigger_type != "calendar") & triggers.trigger_day.notna()]
    assert (fired.t1 == fired.trigger_day + 1 + fired.delay).all()
    never = triggers[(triggers.trigger_type != "calendar") & triggers.trigger_day.isna()]
    assert never.t1.isna().all()


def test_outcomes_only_for_large_outbreaks_and_cover_every_needed_restriction(sweep):
    _, (replicates, triggers, outcomes) = sweep
    large = set(replicates.loc[replicates.large_outbreak, "replicate"])
    assert set(outcomes.replicate) <= large
    for rep in large:
        end_day = replicates.loc[replicates.replicate == rep, "cf_end_day"].item()
        needed = set(triggers.loc[(triggers.replicate == rep) & triggers.t1.notna() & (triggers.t1 < end_day), "t1"])
        simulated = outcomes[outcomes.replicate == rep]
        assert set(simulated.t1) == needed
        assert len(simulated) == len(needed) * len(SMALL.t2_values)


def test_checkpoints_removed_after_clean_finish(sweep):
    out_dir, _ = sweep
    assert not list(out_dir.glob(".*_checkpoints_*"))


def test_parallel_matches_sequential(sweep, tmp_path):
    _, (replicates, triggers, outcomes) = sweep
    run_trigger_sweep(SMALL, tmp_path, n_workers=2)
    par_replicates, par_triggers, par_outcomes = _read(tmp_path, SMALL)
    pd.testing.assert_frame_equal(replicates, par_replicates)
    pd.testing.assert_frame_equal(triggers, par_triggers)
    pd.testing.assert_frame_equal(outcomes, par_outcomes)


def test_same_population_and_sentinels_at_every_r0():
    # Network and sentinels depend only on the replicate, so the kappas
    # are identical across R0 (common random numbers), while beta differs.
    cfg = TriggerConfig(n_nodes=300, r0_values=(2.0, 3.0), n_replicates=1, max_days=150,
                        group_fractions=(0.05,), threshold_fractions=(0.05,), delays=(0,), t2_values=(10,),
                        calendar_t1_values=(0,))
    low, _, _ = run_one_outbreak(cfg, 0, 0)
    high, _, _ = run_one_outbreak(cfg, 1, 0)
    assert low["kappa_baseline"] == high["kappa_baseline"]
    assert low["kappa_restricted"] == high["kappa_restricted"]
    assert high["beta"] > low["beta"]


def test_threshold_cases_is_ceiling_of_share_and_at_least_one():
    assert threshold_cases(0.01, 50) == 1     # 0.5 -> 1
    assert threshold_cases(0.05, 100) == 5
    assert threshold_cases(0.05, 10000) == 500
    assert threshold_cases(0.02, 25) == 1
    assert threshold_cases(0.10, 25) == 3     # 2.5 -> 3


def test_sentinel_and_population_thresholds_are_shares(sweep):
    _, (_, triggers, _) = sweep
    surveillance = triggers[triggers.trigger_type != "calendar"]
    assert set(surveillance.threshold) == set(SMALL.threshold_fractions)
    expected = [threshold_cases(t, g) for t, g in zip(surveillance.threshold, surveillance.group_size)]
    assert (surveillance.threshold_cases == expected).all()
