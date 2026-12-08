"""Calibrate the per-day, per-edge transmission probability to a target R0.

The model (matching the recovered original implementation,
`Old_code/lockdownsHubs.py`) is a discrete-time SIR: each day, every
infected node independently attempts transmission to each currently-
susceptible neighbor with probability `beta`, and recovers after a FIXED
`l` days of infectiousness (not a stochastic/exponential duration) --
see `simulate.py` for the full mechanics.

For a configuration-model network, the standard result for R0 is

    R0 = T * kappa

where kappa = <k(k-1)>/<k> is the network's mean excess degree, and T is
the probability that a given edge transmits at all over the network's
ENTIRE infectious period (not per day).

For this discrete-time model, an edge that fails to transmit on every one
of `l` independent daily Bernoulli trials (each with probability `beta`)
has probability (1-beta)^l of never transmitting, so

    T = 1 - (1 - beta)^l

Solving T = R0 / kappa for beta gives the calibration used here:

    beta = 1 - (1 - R0/kappa)^(1/l)

WHY THIS DIFFERS FROM THE RECOVERED ORIGINAL CODE (a bug we do NOT
replicate): `Old_code/lockdownsHubs.py`'s `betaFromR0()` computes
T = R0*<k>/(<k^2>-<k>) = R0/kappa correctly, then uses that T value
*directly* as the daily per-edge probability, applied once per day for
all l=7 days of the infectious period. That means the network actually
transmitted across an edge with probability 1-(1-T)^l over the infectious
period, not T -- for R0=1.2 on a network with kappa~19, T~0.064, giving
a REALIZED transmission probability of 1-(1-0.064)^7 ~ 0.375, i.e. a
REALIZED R0 of ~0.375*19 ~ 7, not the nominal 1.2. This explains why the
original model's epidemics spread much faster than a "correctly"
calibrated R0=1.2 network would (confirmed empirically: our first,
continuous-time reimplementation with a theoretically-correct calibration
produced ~65-68% stochastic extinction and near-zero average hub
infection by day 30, at ANY population size, contradicting the
manuscript's own stated "~25 days to full hub infection" benchmark).
This module fixes that: beta is calibrated so the REALIZED R0 actually
equals the target, using the discrete-time formula above.
"""
from __future__ import annotations

import networkx as nx


def mean_excess_degree(graph: nx.Graph) -> float:
    degrees = [d for _, d in graph.degree()]
    n = len(degrees)
    mean_k = sum(degrees) / n
    mean_k_sq = sum(d * d for d in degrees) / n
    return (mean_k_sq - mean_k) / mean_k


def calibrate_beta(graph: nx.Graph, target_r0: float, infectious_period_days: float) -> float:
    """Daily per-edge transmission probability that gives `target_r0` on
    `graph`, for a fixed `infectious_period_days`-day infectious period."""
    kappa = mean_excess_degree(graph)
    if kappa <= target_r0:
        raise ValueError(
            f"Network's mean excess degree ({kappa:.3f}) cannot sustain "
            f"R0={target_r0} for any beta. Increase mean_degree_baseline or "
            "lower the target R0."
        )
    total_transmission_probability = target_r0 / kappa
    return 1.0 - (1.0 - total_transmission_probability) ** (1.0 / infectious_period_days)
