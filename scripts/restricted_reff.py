#!/usr/bin/env python3
"""Effective reproduction number of the RESTRICTED network, for each
baseline network family and restriction strength we plan to run --
plus the restricted mean degree that makes the Poisson no-hub control
"equally restricted" as the main exponential model (added 2026-10-08).

Why this is needed: R0 is calibrated on the BASELINE network, so
T = R0 / kappa_baseline is the per-edge transmission probability over an
infectious period. During restriction the same T acts on the restricted
network, giving

    R_eff = T * kappa_restricted = R0 * kappa_restricted / kappa_baseline

A hub-heavy baseline has a large kappa_baseline (hubs inflate the mean
excess degree), so the same restriction drives it further below
threshold than a homogeneous baseline. Comparing networks at the SAME
restricted mean degree therefore mixes two things: hub depletion over the
course of the epidemic, and how subcritical the restriction is. This
script reports R_eff for each planned run, and finds the restricted mean
degree for the Poisson control that matches the exponential model's
R_eff ratio, so the two can also be compared at equal R_eff.

Takes seconds, not hours: it only builds networks and measures their
degree statistics; no epidemics are simulated.

Usage:
    python scripts/restricted_reff.py [--n-nodes 5000] [--n-networks 5]
"""
from __future__ import annotations

import argparse

import numpy as np

from hubsim.calibration import mean_excess_degree
from hubsim.config import EpidemicConfig, NetworkConfig
from hubsim.networks import (
    generate_baseline_network_by_distribution,
    generate_restricted_network_by_mechanism,
)

R0_VALUES = EpidemicConfig().r0_values


def kappa_ratio(distribution, mean_degree_baseline, mean_degree_restricted,
                mechanism, n_nodes, n_networks, seed, powerlaw_exponent):
    """Mean of kappa_restricted / kappa_baseline over `n_networks` network
    pairs, plus the mean baseline degree and kappa (for reporting). The
    same `seed` gives the same baseline networks across calls (common
    random numbers), which keeps the bisection below smooth."""
    rng = np.random.default_rng(seed)
    ratios, mean_degrees, kappas_b, kappas_r = [], [], [], []
    for _ in range(n_networks):
        baseline = generate_baseline_network_by_distribution(
            distribution, n_nodes, mean_degree_baseline, rng,
            powerlaw_exponent=powerlaw_exponent,
        )
        restricted = generate_restricted_network_by_mechanism(
            mechanism, baseline, n_nodes, mean_degree_restricted, rng,
        )
        kappa_b = mean_excess_degree(baseline)
        kappa_r = mean_excess_degree(restricted)
        ratios.append(kappa_r / kappa_b)
        mean_degrees.append(2 * baseline.number_of_edges() / n_nodes)
        kappas_b.append(kappa_b)
        kappas_r.append(kappa_r)
    return float(np.mean(ratios)), float(np.mean(mean_degrees)), float(np.mean(kappas_b)), float(np.mean(kappas_r))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-nodes", type=int, default=5000)
    parser.add_argument("--n-networks", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    exponent = NetworkConfig().powerlaw_exponent

    # Realized mean degree of the main exponential baseline -- what the
    # Poisson control should be given as --mean-degree-baseline.
    _, exp_mean_degree, _, _ = kappa_ratio(
        "exponential", 10.0, 4.0, "thin", args.n_nodes, args.n_networks, args.seed, exponent,
    )
    poisson_mean = round(exp_mean_degree, 1)
    print(f"Exponential baseline (nominal mean 10): realized mean degree = {exp_mean_degree:.2f}")
    print(f"  -> use --mean-degree-baseline {poisson_mean:g} for the Poisson control\n")

    planned = [
        # (label, distribution, baseline mean, restricted mean, mechanism)
        ("main model (rewire)", "exponential", 10.0, 4.0, "rewire"),
        ("main model (thin)", "exponential", 10.0, 4.0, "thin"),
        ("Poisson control, same policy", "poisson", poisson_mean, 4.0, "thin"),
        ("power-law baseline", "powerlaw", 10.0, 4.0, "thin"),
        ("weaker restriction, k=6", "exponential", 10.0, 6.0, "thin"),
        ("weaker restriction, k=8", "exponential", 10.0, 8.0, "thin"),
    ]

    header = f"{'run':32s} {'<k>':>6s} {'kappa_b':>8s} {'kappa_r':>8s}  " + "  ".join(f"Reff(R0={r:g})" for r in R0_VALUES)
    print(header)
    print("-" * len(header))
    target_ratio = None
    for label, dist, kb, kr, mech in planned:
        ratio, mean_k, kappa_b, kappa_r = kappa_ratio(dist, kb, kr, mech, args.n_nodes, args.n_networks, args.seed, exponent)
        if label == "main model (thin)":
            target_ratio = ratio
        reffs = "  ".join(f"{r * ratio:12.2f}" for r in R0_VALUES)
        print(f"{label:32s} {mean_k:6.2f} {kappa_b:8.2f} {kappa_r:8.2f}  {reffs}")

    # Bisection: restricted mean degree for the Poisson control (thin)
    # whose kappa_r / kappa_b matches the main model's (thin). R_eff is
    # R0 * that ratio, so one degree matches all three R0 at once.
    lo, hi = 0.5, 4.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        ratio, *_ = kappa_ratio("poisson", poisson_mean, mid, "thin", args.n_nodes, args.n_networks, args.seed, exponent)
        if ratio < target_ratio:
            lo = mid
        else:
            hi = mid
    matched_k = round(0.5 * (lo + hi), 1)
    ratio, mean_k, kappa_b, kappa_r = kappa_ratio("poisson", poisson_mean, matched_k, "thin", args.n_nodes, args.n_networks, args.seed, exponent)
    reffs = "  ".join(f"{r * ratio:12.2f}" for r in R0_VALUES)
    print(f"{'Poisson control, matched R_eff':32s} {mean_k:6.2f} {kappa_b:8.2f} {kappa_r:8.2f}  {reffs}")
    print(f"\n  -> use --mean-degree-restricted {matched_k:g} for the matched-R_eff Poisson run")


if __name__ == "__main__":
    main()
