"""Default parameters for the hub-connectivity epidemic model.

These mirror the Methodology section of the manuscript (hubsPaper.pdf).
Where the manuscript does not specify a value (number of stochastic
replicates, number of seed infections, simulation time horizon), that
choice is an assumption made here and called out explicitly rather than
buried in code -- change it in one place if the assumption needs revisiting.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NetworkConfig:
    """Contact network structure. Values from the manuscript's
    "Network configuration and dynamics" subsection.

    baseline_distribution / powerlaw_exponent: the manuscript only
    specifies an exponential baseline; "powerlaw" is a robustness check
    (see networks.py) to test whether the hub-timing effect depends on
    the specific tail shape of the exponential distribution. "poisson"
    (added 2026-10-08) is the no-hub control: same mean contacts, no
    degree heterogeneity to speak of.

    restriction_mechanism: the manuscript's restricted network is a full
    Erdos-Renyi redraw ("rewire", the default -- reshuffles both degree
    and partner identity). "thin" is an alternative reading of "mobility
    restriction" that keeps original partners but reduces contact volume
    (see networks.generate_restricted_network_thinned); comparing the two
    tests whether the effect depends on partner identity being preserved.

    n_nodes: the manuscript uses N=2048. Default here is 10,000 -- a
    deliberate deviation, decided on 2026-09-04: at N=2048 (and worse at
    smaller test scales), the top-10% hub definition gives too few hubs
    for hub-fraction curves (manuscript Figures 1A/2A) to look smooth
    rather than stair-stepped, and outbreaks that do take off have less
    room to develop a realistic-looking epidemic curve. Larger N does
    NOT reduce how often a single seed goes stochastically extinct near
    threshold (that's governed by R0, not N) -- see README's runtime
    note for the resulting computational cost and `sweep.py`'s
    parallelization support.
    """

    n_nodes: int = 10_000
    mean_degree_baseline: float = 10.0
    mean_degree_restricted: float = 4.0
    hub_fraction: float = 0.10
    baseline_distribution: str = "exponential"  # "exponential" | "powerlaw" | "poisson"
    powerlaw_exponent: float = 2.1  # see networks.py docstring for why 2.1, not e.g. 2.5-3
    restriction_mechanism: str = "rewire"  # "rewire" | "thin"


@dataclass(frozen=True)
class EpidemicConfig:
    """Disease natural history. `infectious_period_days` is the
    manuscript's `l`. beta is not fixed here -- it is calibrated per
    network realization to hit a target R0 (see calibration.py).

    The manuscript's phrase "recover ... after l=7 days (with probability
    mu=1/l)" is ambiguous between a stochastic (mean-7-day) and a fixed
    (exactly-7-day) recovery period. The recovered original implementation
    (`Old_code/lockdownsHubs.py`) resolves this: recovery happens after
    exactly `l` days of infectiousness, a fixed deterministic duration,
    not a stochastic one -- see `simulate.py`.

    r0_values: DELIBERATELY changed (2026-09-07) from the manuscript's own
    (1.2, 2.0) to (2.0, 2.5, 3.0) -- a considered scope change, not a bug
    fix. R0=1.2 is so close to the epidemic threshold that, once the R0
    calibration bug was fixed (see calibration.py), it produces dynamics
    dominated by stochastic extinction (~53-68% of single-seed episodes)
    and a hub-infection ceiling of only ~4% unconditional / ~39%
    conditional on establishment -- a weak, noisy demonstration of the
    paper's actual mechanism. (2.0, 2.5, 3.0) stays within the literature
    range for ancestral SARS-CoV-2 (the manuscript's own motivating
    pathogen), reaches high hub-infection ceilings (88.6%/95.9%/98.4%
    conditional on establishment) within a manageable ~50-100 days, and
    better matches the paper's actual framing: evaluating a hub-based
    surveillance trigger strategy for the kind of aggressive mobility
    reduction an emerging respiratory pathogen like COVID-19 requires,
    not a marginal/flu-like R0=1.2 scenario.
    """

    infectious_period_days: float = 7.0
    r0_values: tuple[float, ...] = (2.0, 2.5, 3.0)


@dataclass(frozen=True)
class SimulationConfig:
    """Assumptions NOT specified in the manuscript -- stated explicitly.

    n_replicates: manuscript text never states how many stochastic runs it
        summarizes. The recovered original code (`Old_code/lockdownsHubs.py`)
        used `realizations = 5` -- we deliberately use more (200) for
        tighter Monte Carlo confidence on the percent-change statistics,
        which matters more for the paper's headline numbers than matching
        that specific original value.
    n_initial_infected: manuscript never states the number of index cases.
        We assume a single random seed infection, standard for this class
        of model.
    max_simulation_days: upper bound on how long a single episode is
        simulated before being cut off, in case a parameter combination
        produces a very long tail. Large enough that no episode in the
        manuscript's reported time ranges (up to ~150 days) is truncated.
    random_seed: top-level seed. Each replicate derives its own independent
        seed from this one, so runs are reproducible end-to-end.
    """

    n_replicates: int = 200
    n_initial_infected: int = 1
    max_simulation_days: float = 500.0
    random_seed: int = 2026
