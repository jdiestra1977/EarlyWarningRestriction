"""Vectorized discrete-time SIR with daily snapshots, for the
sentinel-triggered restriction study (added 2026-10-09).

Same epidemic mechanics as `simulate.simulate_episode` -- daily steps, each
infected node independently infects each susceptible neighbour with
probability `beta`, newly infected nodes start transmitting the next day,
and every node recovers after exactly `infectious_period` days -- but:

  1. The day's transmission attempts are drawn in one vectorized call per
     day instead of one Python-level call per (infected, neighbour) pair.
     A susceptible node with m infected neighbours is infected with
     probability 1 - (1 - beta)^m in both implementations, so the two are
     equivalent in distribution (checked in tests/test_fastsim.py); they do
     NOT consume random numbers in the same order, so individual
     realizations differ between the two.

  2. `run_counterfactual` (no restriction) saves the complete state at the
     START of every day: who is S/I/R, how long each infected node has been
     infected, and the random generator's state. `run_restricted` then
     resumes from the snapshot at the restriction's first day. Because the
     network only changes from that day on, and the random draws up to that
     day are identical, the restricted run's history is identical to the
     counterfactual's up to the day before the restriction -- exactly the
     "same outbreak, with and without the restriction" comparison the study
     needs, without re-simulating the shared history every time.

Networks are passed in compressed sparse row form (`to_csr`): for node u,
its neighbours are indices[indptr[u]:indptr[u+1]].
"""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

SUSCEPTIBLE, INFECTED, RECOVERED = 0, 1, 2


@dataclass(frozen=True)
class CSR:
    indptr: np.ndarray
    indices: np.ndarray
    n_nodes: int


def to_csr(graph: nx.Graph) -> CSR:
    """Compressed sparse row adjacency for a graph with nodes 0..n-1."""
    n_nodes = graph.number_of_nodes()
    neighbours = [sorted(graph.neighbors(u)) for u in range(n_nodes)]
    counts = np.fromiter((len(nbrs) for nbrs in neighbours), dtype=np.int64, count=n_nodes)
    indptr = np.zeros(n_nodes + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    indices = np.fromiter((v for nbrs in neighbours for v in nbrs), dtype=np.int64, count=int(indptr[-1]))
    return CSR(indptr=indptr, indices=indices, n_nodes=n_nodes)


@dataclass
class DayState:
    """Everything needed to resume a run at the START of a given day."""
    status: np.ndarray
    days_infected: np.ndarray
    rng_state: dict


@dataclass
class Trajectory:
    """Result of one run.

    infection_day[u]: day node u was infected (the seed is infected on day
        0); -1 if never infected.
    prevalence[d]: number of infectious nodes at the END of day d.
    end_day: the first day on which no node was infectious (the run stops
        there); prevalence is padded with zeros up to max_days.
    snapshots[d]: state at the START of day d (counterfactual runs only).
    """
    infection_day: np.ndarray
    prevalence: np.ndarray
    end_day: int
    snapshots: dict = field(default_factory=dict)

    @property
    def n_infected(self) -> int:
        return int(np.count_nonzero(self.infection_day >= 0))


def _neighbours_of(csr: CSR, nodes: np.ndarray) -> np.ndarray:
    """All neighbours of `nodes`, concatenated (with repeats)."""
    starts = csr.indptr[nodes]
    counts = csr.indptr[nodes + 1] - starts
    total = int(counts.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64)
    # Position of each output element within the flat `indices` array.
    offsets = np.repeat(starts - np.cumsum(counts) + counts, counts) + np.arange(total)
    return csr.indices[offsets]


def _step(csr: CSR, status: np.ndarray, days_infected: np.ndarray, infection_day: np.ndarray,
          day: int, beta: float, infectious_period: int, rng: np.random.Generator) -> None:
    """Advance one day in place."""
    infected = np.flatnonzero(status == INFECTED)
    neighbours = _neighbours_of(csr, infected)
    candidates = neighbours[status[neighbours] == SUSCEPTIBLE]
    hits = candidates[rng.random(candidates.size) < beta]
    if hits.size:
        newly_infected = np.unique(hits)
        status[newly_infected] = INFECTED
        infection_day[newly_infected] = day
    days_infected[infected] += 1
    status[infected[days_infected[infected] >= infectious_period]] = RECOVERED


def _run(csr_for_day, n_nodes: int, beta: float, infectious_period: int, max_days: int,
         rng: np.random.Generator, status: np.ndarray, days_infected: np.ndarray,
         infection_day: np.ndarray, prevalence: np.ndarray, start_day: int,
         save_snapshots: bool) -> Trajectory:
    snapshots: dict = {}
    end_day = max_days + 1
    for day in range(start_day, max_days + 1):
        if not np.any(status == INFECTED):
            end_day = day
            break
        if save_snapshots:
            snapshots[day] = DayState(status.copy(), days_infected.copy(), rng.bit_generator.state)
        _step(csr_for_day(day), status, days_infected, infection_day, day, beta, infectious_period, rng)
        prevalence[day] = np.count_nonzero(status == INFECTED)
    return Trajectory(infection_day=infection_day, prevalence=prevalence, end_day=end_day, snapshots=snapshots)


def run_counterfactual(csr: CSR, beta: float, infectious_period: int, max_days: int,
                       seed: int, save_snapshots: bool = True) -> Trajectory:
    """Unrestricted epidemic from one random seed node, saving the state at
    the start of every day so restricted runs can resume from any day."""
    rng = np.random.default_rng(seed)
    n = csr.n_nodes
    status = np.zeros(n, dtype=np.int8)
    days_infected = np.zeros(n, dtype=np.int16)
    infection_day = np.full(n, -1, dtype=np.int32)
    seed_node = int(rng.integers(n))
    status[seed_node] = INFECTED
    infection_day[seed_node] = 0
    prevalence = np.zeros(max_days + 1, dtype=np.int32)
    return _run(lambda day: csr, n, beta, infectious_period, max_days, rng,
                status, days_infected, infection_day, prevalence, 0, save_snapshots)


def run_restricted(counterfactual: Trajectory, csr_before: CSR, csr_during: CSR, t1: int, t2: int,
                   beta: float, infectious_period: int, max_days: int) -> Trajectory:
    """The same outbreak as `counterfactual`, with the network switched to
    `csr_during` for days t1 <= day < t1 + t2. Resumes from the
    counterfactual's snapshot at the start of day t1, so days before t1 are
    identical by construction. If the counterfactual had already ended by
    day t1, the restriction cannot change anything and the counterfactual
    is returned unchanged."""
    if t1 >= counterfactual.end_day or t2 <= 0:
        return counterfactual
    snap = counterfactual.snapshots[t1]
    rng = np.random.default_rng()
    rng.bit_generator.state = snap.rng_state
    status = snap.status.copy()
    days_infected = snap.days_infected.copy()
    infection_day = counterfactual.infection_day.copy()
    # Re-simulate the infection of everyone still susceptible at the start
    # of day t1. (Not "infection_day >= t1": the seed is labelled day 0
    # but was infected before day 0's step, so for t1 = 0 that rule wrongly
    # erased the seed -- caught by test_fastsim on 2026-10-09.)
    infection_day[snap.status == SUSCEPTIBLE] = -1
    prevalence = counterfactual.prevalence.copy()
    prevalence[t1:] = 0
    restriction_end = t1 + t2
    return _run(lambda day: csr_during if day < restriction_end else csr_before, csr_before.n_nodes,
                beta, infectious_period, max_days, rng, status, days_infected, infection_day,
                prevalence, t1, save_snapshots=False)


def run_from_scratch(csr_before: CSR, csr_during: CSR, t1: int, t2: int, beta: float,
                     infectious_period: int, max_days: int, seed: int) -> Trajectory:
    """Restricted run simulated from day 0 without snapshots -- used only to
    test that `run_restricted` reproduces it exactly."""
    rng = np.random.default_rng(seed)
    n = csr_before.n_nodes
    status = np.zeros(n, dtype=np.int8)
    days_infected = np.zeros(n, dtype=np.int16)
    infection_day = np.full(n, -1, dtype=np.int32)
    seed_node = int(rng.integers(n))
    status[seed_node] = INFECTED
    infection_day[seed_node] = 0
    prevalence = np.zeros(max_days + 1, dtype=np.int32)
    return _run(lambda day: csr_during if t1 <= day < t1 + t2 else csr_before, n, beta,
                infectious_period, max_days, rng, status, days_infected, infection_day,
                prevalence, 0, save_snapshots=False)
