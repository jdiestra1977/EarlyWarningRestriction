"""Serialize simulation results to tidy tables for downstream analysis
and figure-building in R.

Two outputs per experiment run:
  - `<name>_summary.csv`: one row per simulated episode, with per-episode
    scalar statistics -- epidemic size, peak size/time, duration, fraction
    of hubs infected at key checkpoints, and multi-wave statistics
    (number of peaks, first/second peak size and separation). This is
    what R uses to compute percent-change-vs-baseline and build the
    bar-chart panels (manuscript Figures 1B, 2B) and the "probability of
    a second, larger wave" statistics the Results section calls for.
  - `<name>_timeseries.parquet`: one row per (episode, day), with the
    number of infected nodes and the cumulative fraction of hubs infected
    on that day. This is what R uses to build the epidemic-curve panels
    (manuscript Figures 1C, 2C) and the hub-infection-dynamics panel the
    manuscript's Results section calls for but never rendered.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics
from .simulate import EpisodeResult
from .timeseries import (
    hub_infected_fraction_to_grid,
    population_infected_fraction_to_grid,
    resample_infected_to_grid,
)


def episode_to_summary_row(
    result: EpisodeResult,
    n_nodes: int,
    replicate: int,
    scenario: str,
    day_grid: np.ndarray,
    r0: float | None = None,
    baseline_distribution: str = "exponential",
    restriction_mechanism: str = "rewire",
) -> dict:
    """`r0` is the *target* R0 used to calibrate beta for this episode's
    network (None for scenarios parameterized directly by beta, e.g. the
    manuscript's Supplemental Figure 3). `day_grid` is used for
    wave/peak detection, which needs a regular time grid -- see
    metrics.peak_statistics."""
    # Peak prominence 0.2% of the population, as in trigger_sweep.py and
    # the manuscript (2026-10-12). Equals the earlier fixed 10 people at
    # N = 5,000, so the N = 5,000 results are unchanged.
    peaks = metrics.peak_statistics(result, day_grid, min_prominence=0.002 * n_nodes)
    return {
        "scenario": scenario,
        "replicate": replicate,
        "r0": r0,
        "beta": result.beta,
        "infectious_period_days": result.infectious_period_days,
        "baseline_distribution": baseline_distribution,
        "restriction_mechanism": restriction_mechanism,
        "t1": result.t1,
        "t2": result.t2,
        "epidemic_size": metrics.epidemic_size(result, n_nodes),
        "peak_size": metrics.peak_size(result),
        "time_of_peak": metrics.time_of_peak(result),
        "duration": metrics.epidemic_duration(result),
        "frac_hubs_infected_before_t1": metrics.fraction_hubs_infected_by(result, result.t1),
        "frac_hubs_infected_by_t1_plus_t2": metrics.fraction_hubs_infected_by(
            result, result.t1 + result.t2
        ),
        "frac_hubs_infected_ever": metrics.fraction_hubs_infected_ever(result),
        # Added 2026-10-09: the population-level state when the
        # restriction starts, so hub infection can be compared with it as
        # a predictor of the outcome.
        "frac_infected_before_t1": metrics.fraction_population_infected_by(result, result.t1),
        "prevalence_at_t1": metrics.prevalence_at(result, result.t1),
        "n_peaks": peaks.n_peaks,
        "first_peak_day": peaks.first_peak_day,
        "first_peak_height": peaks.first_peak_height,
        "second_peak_day": peaks.second_peak_day,
        "second_peak_height": peaks.second_peak_height,
        "second_peak_larger_than_first": peaks.second_peak_larger_than_first,
        "peak_separation_days": peaks.peak_separation_days,
    }


def episode_to_timeseries_rows(
    result: EpisodeResult,
    replicate: int,
    scenario: str,
    day_grid: np.ndarray,
    r0: float | None = None,
    baseline_distribution: str = "exponential",
    restriction_mechanism: str = "rewire",
) -> list[dict]:
    """One row per day: infected count, cumulative hub-infected fraction,
    and (added 2026-10-09) cumulative population-infected fraction."""
    infected_on_day = resample_infected_to_grid(result, day_grid)
    hub_fraction_on_day = hub_infected_fraction_to_grid(result, day_grid)
    population_fraction_on_day = population_infected_fraction_to_grid(result, day_grid)
    return [
        {
            "scenario": scenario,
            "replicate": replicate,
            "r0": r0,
            "baseline_distribution": baseline_distribution,
            "restriction_mechanism": restriction_mechanism,
            "t1": result.t1,
            "t2": result.t2,
            "day": day,
            "infected": int(infected_count),
            "hubs_infected_fraction": float(hub_fraction),
            "population_infected_fraction": float(population_fraction),
        }
        for day, infected_count, hub_fraction, population_fraction in zip(
            day_grid, infected_on_day, hub_fraction_on_day, population_fraction_on_day
        )
    ]


def save_summary(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def save_timeseries(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)
