import numpy as np
import pytest

from hubsim.io import episode_to_summary_row, episode_to_timeseries_rows
from hubsim.simulate import EpisodeResult

N_NODES = 100


def _make_result() -> EpisodeResult:
    t = np.array([0.0, 5.0, 10.0, 50.0])
    S = np.array([99.0, 90.0, 60.0, 20.0])
    I = np.array([1.0, 9.0, 30.0, 0.0])
    R = np.array([0.0, 1.0, 10.0, 80.0])
    hub_infection_times = {1: 2.0, 2: np.inf, 3: 8.0}
    return EpisodeResult(
        t=t, S=S, I=I, R=R,
        hub_infection_times=hub_infection_times,
        t1=5.0, t2=20.0, beta=0.05, infectious_period_days=7.0,
    )


def test_summary_row_has_expected_keys_and_values():
    result = _make_result()
    day_grid = np.arange(0, 60)

    row = episode_to_summary_row(
        result, N_NODES, replicate=0, scenario="test_scenario", day_grid=day_grid, r0=1.2,
    )

    expected_keys = {
        "scenario", "replicate", "r0", "beta", "infectious_period_days",
        "baseline_distribution", "restriction_mechanism", "t1", "t2",
        "epidemic_size", "peak_size", "time_of_peak", "duration",
        "frac_hubs_infected_before_t1", "frac_hubs_infected_by_t1_plus_t2",
        "frac_hubs_infected_ever", "n_peaks", "first_peak_day",
        "first_peak_height", "second_peak_day", "second_peak_height",
        "second_peak_larger_than_first", "peak_separation_days",
        "frac_infected_before_t1", "prevalence_at_t1",
    }
    assert expected_keys == set(row.keys())
    assert row["epidemic_size"] == N_NODES - result.S[-1]
    assert row["peak_size"] == 30
    assert row["r0"] == 1.2
    assert row["baseline_distribution"] == "exponential"
    assert row["restriction_mechanism"] == "rewire"
    # t1 = 5 -> S(5) = 90 of N = 100, so 10% ever infected and I(5) = 9.
    assert row["frac_infected_before_t1"] == pytest.approx(0.10)
    assert row["prevalence_at_t1"] == pytest.approx(0.09)


def test_timeseries_rows_has_one_row_per_day():
    result = _make_result()
    day_grid = np.arange(0, 60)

    rows = episode_to_timeseries_rows(result, replicate=0, scenario="test_scenario", day_grid=day_grid)

    assert len(rows) == len(day_grid)
    assert set(rows[0].keys()) == {
        "scenario", "replicate", "r0", "baseline_distribution",
        "restriction_mechanism", "t1", "t2", "day", "infected",
        "hubs_infected_fraction", "population_infected_fraction",
    }
    # day 0 -> I(0) == 1; day 10 -> I(10) == 30 (exact event time)
    assert rows[0]["infected"] == 1
    assert rows[10]["infected"] == 30
    # Cumulative population fraction = 1 - S/N: day 0 -> 1%, day 10 -> 40%.
    assert rows[0]["population_infected_fraction"] == pytest.approx(0.01)
    assert rows[10]["population_infected_fraction"] == pytest.approx(0.40)
