"""Discrete-time daily SIR simulation.

This matches the mechanics of the recovered original implementation
(`Old_code/lockdownsHubs.py`), not the continuous-time Gillespie approach
this package used before that file was recovered (see the "History" note
at the bottom of this docstring for why that changed):

  - Each day, every infected node independently attempts transmission to
    each of its currently-susceptible neighbors, with probability `beta`.
  - A node newly infected today does not get a chance to transmit until
    the following day (the original code snapshots `infected[:]` at the
    start of each day's loop, and appended nodes don't appear in that
    snapshot) -- reproduced here by collecting `new_infections` in a
    separate set and only applying them to `status` after processing
    every node infected at the *start* of the day.
  - Each node recovers after a FIXED `infectious_period_days` days of
    infectiousness (a deterministic duration, not a stochastic one).

The contact network switches structure twice, per the manuscript:
  - for day  < t1              : `adjacency_before`
  - for t1 <= day < t1 + t2      : `adjacency_during`
  - for day >= t1 + t2           : `adjacency_before` again

`adjacency_before`/`adjacency_during` are precomputed {node: [neighbors]}
dicts (see `networks.build_adjacency`), not raw networkx graphs -- this
avoids paying networkx's neighbor-iteration overhead on every day of
every episode, which matters at the scale this is run.

History -- why this replaced a continuous-time (EoN/Gillespie) version:
that version used a theoretically-correct R0 calibration (see
calibration.py's docstring) and reproduced the qualitative shape of the
manuscript's results, but only after this rewrite: run at ANY population
size, the continuous-time version produced ~65-68% stochastic extinction
and near-zero average hub infection by day 30, contradicting the
manuscript's own "~25 days to full hub infection" benchmark. Recovering
`Old_code/lockdownsHubs.py` (2026-09-06) revealed why: the original model
is discrete-time with a deterministic recovery period, not continuous
with exponential recovery, and its own R0 calibration had a bug (see
calibration.py) that this rewrite fixes rather than reproduces. Switching
to matching the original's actual discrete-time mechanics (with the
corrected calibration) was necessary to get results consistent with the
manuscript's stated dynamics. The Gillespie approach also depended on the
third-party EoN library, which is no longer a dependency of this package.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EpisodeResult:
    t: np.ndarray
    S: np.ndarray
    I: np.ndarray
    R: np.ndarray
    hub_infection_times: dict  # node -> day infected (np.inf if never infected)
    t1: float
    t2: float
    beta: float
    infectious_period_days: float


def simulate_episode(
    adjacency_before: dict,
    adjacency_during: dict,
    hubs: frozenset,
    t1: float,
    t2: float,
    beta: float,
    infectious_period_days: float,
    n_initial_infected: int,
    max_simulation_days: float,
    rng: np.random.Generator,
) -> EpisodeResult:
    """Simulate one stochastic realization of the switching-network SIR model.

    `adjacency_before` and `adjacency_during` must share the same node
    set, keyed 0..n_nodes-1 (as produced by
    hubsim.networks.build_adjacency on graphs from generate_baseline_network
    / generate_restricted_network*).
    """
    nodes = list(adjacency_before.keys())
    max_node_id = max(nodes)

    t1_day = int(round(t1))
    t2_day = int(round(t1 + t2))
    max_days = int(round(max_simulation_days))
    infectious_period = int(round(infectious_period_days))

    status = np.zeros(max_node_id + 1, dtype=np.int8)  # 0=S, 1=I, 2=R
    days_since_infection = np.zeros(max_node_id + 1, dtype=np.int32)

    seed_nodes = rng.choice(nodes, size=n_initial_infected, replace=False)
    status[seed_nodes] = 1

    hub_infection_times = {h: np.inf for h in hubs}
    for s in seed_nodes:
        if int(s) in hub_infection_times:
            hub_infection_times[int(s)] = 0.0

    days_arr: list[int] = []
    S_arr: list[int] = []
    I_arr: list[int] = []
    R_arr: list[int] = []

    for day in range(0, max_days + 1):
        if int(np.sum(status == 1)) == 0:
            # Epidemic already extinct: record the (unchanging) final
            # state once more and stop. Equivalent in effect to the
            # original code's explicit padding of the time series up to
            # tmax with this flat post-extinction state -- our downstream
            # day-grid resampling (timeseries.py) holds the last recorded
            # value forward for any later query day, achieving the same
            # result without storing every padded row.
            days_arr.append(day)
            S_arr.append(int(np.sum(status == 0)))
            I_arr.append(0)
            R_arr.append(int(np.sum(status == 2)))
            break

        adjacency = adjacency_during if (t1_day <= day < t2_day) else adjacency_before

        infected_today = np.nonzero(status == 1)[0]
        new_infections: set[int] = set()
        for node in infected_today:
            for neighbor in adjacency[int(node)]:
                if (
                    status[neighbor] == 0
                    and neighbor not in new_infections
                    and rng.random() < beta
                ):
                    new_infections.add(neighbor)

        for node in new_infections:
            status[node] = 1
            if node in hub_infection_times and not np.isfinite(hub_infection_times[node]):
                hub_infection_times[node] = float(day)

        days_since_infection[infected_today] += 1
        recovered_now = infected_today[days_since_infection[infected_today] >= infectious_period]
        status[recovered_now] = 2

        days_arr.append(day)
        S_arr.append(int(np.sum(status == 0)))
        I_arr.append(int(np.sum(status == 1)))
        R_arr.append(int(np.sum(status == 2)))

    return EpisodeResult(
        t=np.array(days_arr, dtype=float),
        S=np.array(S_arr, dtype=float),
        I=np.array(I_arr, dtype=float),
        R=np.array(R_arr, dtype=float),
        hub_infection_times=hub_infection_times,
        t1=t1,
        t2=t2,
        beta=beta,
        infectious_period_days=infectious_period_days,
    )
