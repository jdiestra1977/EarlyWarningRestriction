"""Shared helper for resampling an episode's irregular Gillespie event
times onto a regular daily grid. Used by both `io.py` (to serialize time
series for R) and `metrics.py` (peak detection needs a regular grid to be
numerically stable -- finding "peaks" in a raw event-time series is noisy
in a way that isn't about the epidemiology).
"""
from __future__ import annotations

import numpy as np

from .simulate import EpisodeResult


def resample_infected_to_grid(result: EpisodeResult, day_grid: np.ndarray) -> np.ndarray:
    """Step-function value of I(t) at each day in day_grid (right-continuous:
    the value at day d is I(t) as of the most recent event at or before d)."""
    idx = np.searchsorted(result.t, day_grid, side="right") - 1
    idx = np.clip(idx, 0, len(result.I) - 1)
    return result.I[idx]


def population_infected_fraction_to_grid(result: EpisodeResult, day_grid: np.ndarray) -> np.ndarray:
    """Cumulative fraction of the WHOLE population ever infected by each
    day in day_grid, i.e. 1 - S(t)/N with the same right-continuous step
    convention as `resample_infected_to_grid`. Added 2026-10-09 as the
    population counterpart of `hub_infected_fraction_to_grid`, so the two
    can be compared as surveillance signals."""
    n_nodes = result.S[0] + result.I[0] + result.R[0]
    idx = np.searchsorted(result.t, day_grid, side="right") - 1
    idx = np.clip(idx, 0, len(result.S) - 1)
    return 1.0 - result.S[idx] / n_nodes


def hub_infected_fraction_to_grid(result: EpisodeResult, day_grid: np.ndarray) -> np.ndarray:
    """Cumulative fraction of tracked hubs infected by each day in day_grid."""
    hub_times = np.sort(np.array(list(result.hub_infection_times.values())))
    n_hubs = len(hub_times)
    if n_hubs == 0:
        return np.full(len(day_grid), np.nan)
    counts = np.searchsorted(hub_times, day_grid, side="right")
    return counts / n_hubs
