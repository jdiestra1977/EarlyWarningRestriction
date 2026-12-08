"""Sentinel groups and trigger rules for the sentinel-triggered restriction
study (added 2026-10-09).

Sentinel strategies follow Herrera et al. 2016 (PLoS Comput Biol 12(7):
e1004928):
  - "most_connected": the highest-degree nodes (ties broken by node id).
  - "random": nodes drawn uniformly at random.
  - "random_acquaintance": repeatedly pick a node uniformly at random and
    add one of its neighbours, chosen uniformly at random, until the group
    is full (no duplicates; isolated nodes are skipped). Needs no knowledge
    of the network beyond each picked person's own contacts.

Each strategy returns an ORDERED list of `max_size` nodes; the group of
size m is its first m entries, so groups of different sizes are nested
within a replicate (the 100-person group contains the 50-person group).
That keeps comparisons across group sizes from being blurred by
re-sampling noise.

Trigger rule: the trigger day is the day on which the cumulative number
of infected group members first reaches the threshold k (a recovered
member still counts). The restriction starts on trigger_day + 1 + delay:
the earliest the restriction can act is the day after the infections that
crossed the threshold, so delay = 0 means "the next day".
"""
from __future__ import annotations

import numpy as np

from .fastsim import CSR

STRATEGIES = ("most_connected", "random_acquaintance", "random")


def degrees_of(csr: CSR) -> np.ndarray:
    return np.diff(csr.indptr)


def select_sentinels(strategy: str, csr: CSR, max_size: int, rng: np.random.Generator) -> np.ndarray:
    """Ordered sentinel list of length `max_size` (see module docstring)."""
    n = csr.n_nodes
    if max_size > n:
        raise ValueError("max_size cannot exceed the number of nodes")
    if strategy == "most_connected":
        degrees = degrees_of(csr)
        # Sort by degree descending, then node id ascending.
        order = np.lexsort((np.arange(n), -degrees))
        return order[:max_size]
    if strategy == "random":
        return rng.permutation(n)[:max_size]
    if strategy == "random_acquaintance":
        degrees = degrees_of(csr)
        chosen: list[int] = []
        seen = np.zeros(n, dtype=bool)
        while len(chosen) < max_size:
            u = int(rng.integers(n))
            if degrees[u] == 0:
                continue
            v = int(csr.indices[csr.indptr[u] + rng.integers(degrees[u])])
            if not seen[v]:
                seen[v] = True
                chosen.append(v)
        return np.array(chosen, dtype=np.int64)
    raise ValueError(f"Unknown sentinel strategy: {strategy!r}")


def kth_infection_day(infection_day: np.ndarray, members: np.ndarray, k: int) -> int | None:
    """Day on which the k-th member of `members` was infected, or None if
    fewer than k members were ever infected."""
    days = infection_day[members]
    days = np.sort(days[days >= 0])
    if days.size < k:
        return None
    return int(days[k - 1])


def fraction_infected_by(infection_day: np.ndarray, members: np.ndarray | None, day: int) -> float:
    """Fraction of `members` (all nodes if None) infected on or before `day`."""
    days = infection_day if members is None else infection_day[members]
    return float(np.mean((days >= 0) & (days <= day)))
