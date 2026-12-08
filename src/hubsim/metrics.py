"""Epidemiological summary statistics computed from an EpisodeResult.

Covers the four measures named in the manuscript's "Epidemiological
objectives" subsection (duration, size, time of peak, size of peak), plus
statistics the manuscript's Results section calls for but never defines
a computation for:

  - number of distinct epidemic waves and whether a second wave exceeds
    the first ("CALCULATE THE PROB. OF OBSERVING TWO PEAKS AND WHEN
    SECOND PEAK IS LARGER THAN FIRST", "the separation between their
    peaks depends on t2")
  - the full hub-infection curve over time, not just checkpoint fractions
    ("FIGURE FOR SM ABOUT DYNAMICS OF INFECTION OF HUBS AFTER T2")

Percent-change against a (t1=0, t2=0) baseline -- also defined in the
manuscript -- is left to downstream analysis (R), since it requires
comparing across rows rather than summarizing a single episode.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from .simulate import EpisodeResult
from .timeseries import (
    hub_infected_fraction_to_grid,
    population_infected_fraction_to_grid,
    resample_infected_to_grid,
)


def epidemic_size(result: EpisodeResult, n_nodes: int) -> int:
    """Total number of nodes ever infected (N minus final susceptibles)."""
    return int(n_nodes - result.S[-1])


def peak_size(result: EpisodeResult) -> int:
    return int(result.I.max())


def time_of_peak(result: EpisodeResult) -> float:
    return float(result.t[np.argmax(result.I)])


def epidemic_duration(result: EpisodeResult) -> float:
    """Last time at which any node is infectious; 0 if the seed
    infection never took off.

    `result.t`/`result.I` are a step function: row i's I-value holds from
    `t[i]` until the *next* row. So the moment the epidemic actually ends
    is the timestamp of the row *after* the last I>0 row (when I drops to
    0), not that last row's own timestamp -- using the latter
    systematically under-reports duration (e.g. as exactly 0 whenever the
    last I>0 row happens to coincide with an earlier flat-fallback row at
    the same time, which is common at t1=0).
    """
    infected_mask = result.I > 0
    if not infected_mask.any():
        return 0.0
    last_infected_idx = np.flatnonzero(infected_mask)[-1]
    if last_infected_idx + 1 < len(result.t):
        return float(result.t[last_infected_idx + 1])
    return float(result.t[last_infected_idx])


def fraction_hubs_infected_by(result: EpisodeResult, time: float) -> float:
    """Fraction of tracked hubs infected at or before `time`."""
    times = np.array(list(result.hub_infection_times.values()))
    if len(times) == 0:
        return float("nan")
    return float(np.mean(times <= time))


def fraction_population_infected_by(result: EpisodeResult, time: float) -> float:
    """Fraction of the whole population infected at or before `time` --
    the population counterpart of `fraction_hubs_infected_by` (added
    2026-10-09)."""
    return float(population_infected_fraction_to_grid(result, np.array([time]))[0])


def prevalence_at(result: EpisodeResult, time: float) -> float:
    """Fraction of the population currently infectious at `time` (added
    2026-10-09) -- what a prevalence-based surveillance system would see."""
    n_nodes = result.S[0] + result.I[0] + result.R[0]
    return float(resample_infected_to_grid(result, np.array([time]))[0] / n_nodes)


def fraction_hubs_infected_ever(result: EpisodeResult) -> float:
    times = np.array(list(result.hub_infection_times.values()))
    if len(times) == 0:
        return float("nan")
    return float(np.mean(np.isfinite(times)))


@dataclass
class PeakStats:
    n_peaks: int
    first_peak_day: float
    first_peak_height: float
    second_peak_day: float  # nan if fewer than 2 peaks
    second_peak_height: float  # nan if fewer than 2 peaks
    second_peak_larger_than_first: bool | float  # nan if fewer than 2 peaks
    peak_separation_days: float  # nan if fewer than 2 peaks


def peak_statistics(
    result: EpisodeResult,
    day_grid: np.ndarray,
    min_prominence: float = 10.0,
    min_distance_days: int = 5,
) -> PeakStats:
    """Detect distinct epidemic waves in the daily-resampled I(t) curve.

    `min_prominence` (in units of number of infected individuals) and
    `min_distance_days` guard against treating small stochastic wiggles
    in the tail of the epidemic as separate "peaks" -- both are
    assumptions, not values given in the manuscript, and should be
    sanity-checked against a few plotted curves before trusting the
    resulting counts.
    """
    infected = resample_infected_to_grid(result, day_grid)
    peak_idx, _ = find_peaks(infected, prominence=min_prominence, distance=min_distance_days)

    if len(peak_idx) == 0:
        return PeakStats(0, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))

    peak_idx = peak_idx[np.argsort(day_grid[peak_idx])]
    first_day, first_height = float(day_grid[peak_idx[0]]), float(infected[peak_idx[0]])

    if len(peak_idx) == 1:
        return PeakStats(1, first_day, first_height, float("nan"), float("nan"), float("nan"), float("nan"))

    second_day, second_height = float(day_grid[peak_idx[1]]), float(infected[peak_idx[1]])
    return PeakStats(
        n_peaks=len(peak_idx),
        first_peak_day=first_day,
        first_peak_height=first_height,
        second_peak_day=second_day,
        second_peak_height=second_height,
        second_peak_larger_than_first=second_height > first_height,
        peak_separation_days=second_day - first_day,
    )


def hub_infection_curve(result: EpisodeResult, day_grid: np.ndarray) -> np.ndarray:
    """Cumulative fraction of hubs infected on each day in day_grid --
    the data behind a "dynamics of hub infection" style figure."""
    return hub_infected_fraction_to_grid(result, day_grid)
