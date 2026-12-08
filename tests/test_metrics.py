import numpy as np
import pytest

from hubsim.metrics import epidemic_duration, hub_infection_curve, peak_statistics
from hubsim.simulate import EpisodeResult


def _make_result(t, I, hub_infection_times=None) -> EpisodeResult:
    t = np.asarray(t, dtype=float)
    I = np.asarray(I, dtype=float)
    zeros = np.zeros_like(I)
    return EpisodeResult(
        t=t, S=zeros, I=I, R=zeros,
        hub_infection_times=hub_infection_times or {},
        t1=0.0, t2=0.0, beta=0.1, infectious_period_days=7.0,
    )


def _single_bump(day_grid, center, height, width=8.0):
    return height * np.exp(-((day_grid - center) / width) ** 2)


def test_peak_statistics_single_wave():
    day_grid = np.arange(0, 101)
    infected = _single_bump(day_grid, center=30, height=200)
    result = _make_result(day_grid, infected)

    peaks = peak_statistics(result, day_grid, min_prominence=10.0)

    assert peaks.n_peaks == 1
    assert peaks.first_peak_day == 30
    assert peaks.first_peak_height == pytest.approx(200, abs=1.0)
    assert np.isnan(peaks.second_peak_day)
    assert np.isnan(peaks.peak_separation_days)


def test_peak_statistics_two_waves_second_larger():
    day_grid = np.arange(0, 121)
    infected = _single_bump(day_grid, center=20, height=100) + _single_bump(day_grid, center=80, height=250)
    result = _make_result(day_grid, infected)

    peaks = peak_statistics(result, day_grid, min_prominence=10.0)

    assert peaks.n_peaks == 2
    assert peaks.first_peak_day == 20
    assert peaks.second_peak_day == 80
    assert peaks.second_peak_larger_than_first is True
    assert peaks.peak_separation_days == 60


def test_peak_statistics_two_waves_second_smaller():
    day_grid = np.arange(0, 121)
    infected = _single_bump(day_grid, center=20, height=250) + _single_bump(day_grid, center=80, height=100)
    result = _make_result(day_grid, infected)

    peaks = peak_statistics(result, day_grid, min_prominence=10.0)

    assert peaks.n_peaks == 2
    assert peaks.second_peak_larger_than_first is False


def test_peak_statistics_no_peak_when_curve_never_takes_off():
    day_grid = np.arange(0, 51)
    infected = np.full_like(day_grid, fill_value=1.0, dtype=float)
    result = _make_result(day_grid, infected)

    peaks = peak_statistics(result, day_grid, min_prominence=10.0)

    assert peaks.n_peaks == 0
    assert np.isnan(peaks.first_peak_day)


def test_hub_infection_curve_matches_hand_computed_fractions():
    day_grid = np.array([0, 5, 10, 15, 20, 25])
    hub_infection_times = {1: 5.0, 2: 10.0, 3: np.inf, 4: 20.0}
    result = _make_result(t=[0, 100], I=[1, 0], hub_infection_times=hub_infection_times)

    fractions = hub_infection_curve(result, day_grid)

    assert list(fractions) == [0.0, 0.25, 0.5, 0.5, 0.75, 0.75]


def test_epidemic_duration_uses_time_I_actually_reaches_zero():
    """Regression test: this is the exact pattern produced by a t1=0
    episode -- the phase-1 flat-fallback duplicates t=0 rows, so the last
    I>0 row's OWN timestamp (0) undercounts duration; the real end of the
    epidemic is the timestamp of the following row, where I drops to 0."""
    result = _make_result(t=[0.0, 0.0, 0.0, 0.588, 30.0, 100.0], I=[1, 1, 1, 0, 0, 0])
    assert epidemic_duration(result) == 0.588


def test_epidemic_duration_still_infected_at_simulation_end():
    result = _make_result(t=[0.0, 5.0, 10.0], I=[1, 3, 2])
    assert epidemic_duration(result) == 10.0


def test_epidemic_duration_zero_when_seed_never_spreads():
    result = _make_result(t=[0.0, 0.5], I=[1, 0])
    assert epidemic_duration(result) == 0.5


def test_epidemic_duration_zero_when_never_infected():
    result = _make_result(t=[0.0], I=[0])
    assert epidemic_duration(result) == 0.0
