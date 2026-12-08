"""Shared argparse setup for the run_*.py experiment scripts, so the
network/replicate/output flags stay identical across all of them."""
from __future__ import annotations

import argparse
from pathlib import Path

from hubsim.config import NetworkConfig, SimulationConfig


def add_common_args(parser: argparse.ArgumentParser) -> None:
    defaults = NetworkConfig()
    parser.add_argument("--replicates", type=int, default=SimulationConfig().n_replicates)
    parser.add_argument(
        "--n-nodes", type=int, default=defaults.n_nodes,
        help=f"Population size (default {defaults.n_nodes}; the manuscript "
             "itself uses 2048). Lower this for a fast timing pass before "
             "committing to the full sweep.",
    )
    parser.add_argument(
        "--baseline-distribution", choices=["exponential", "powerlaw", "poisson"],
        default=defaults.baseline_distribution,
        help="Degree distribution of the pre-restriction network. "
             "'powerlaw' is a robustness check on whether the hub-timing "
             "effect depends on the manuscript's exponential baseline; "
             "'poisson' is the no-hub control (use with "
             "--mean-degree-baseline 11.5 to match the exponential "
             "baseline's realized mean degree).",
    )
    parser.add_argument(
        "--mean-degree-baseline", type=float, default=defaults.mean_degree_baseline,
        help=f"Target mean degree of the pre-restriction network (default "
             f"{defaults.mean_degree_baseline:g}). Non-default values are "
             "added to the output filename (e.g. '_kb11.5').",
    )
    parser.add_argument(
        "--mean-degree-restricted", type=float, default=defaults.mean_degree_restricted,
        help=f"Target mean degree during restriction (default "
             f"{defaults.mean_degree_restricted:g}). Lower = stronger "
             "restriction. Non-default values are added to the output "
             "filename (e.g. '_kr6').",
    )
    parser.add_argument(
        "--powerlaw-exponent", type=float, default=defaults.powerlaw_exponent,
        help="Pareto shape parameter, only used when "
             "--baseline-distribution=powerlaw. Lower = heavier tail.",
    )
    parser.add_argument(
        "--restriction-mechanism", choices=["rewire", "thin"],
        default=defaults.restriction_mechanism,
        help="How the restricted network is built: 'rewire' (manuscript's "
             "Erdos-Renyi redraw, reshuffles partners) or 'thin' (keeps "
             "original partners, thins edges toward a homogeneous degree).",
    )
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Number of worker processes for parallel execution across "
             "(condition, replicate) pairs. Default 1 = sequential. Every "
             "task's random seed is fixed before dispatching, so results "
             "are identical regardless of --workers.",
    )


def network_config_from_args(args: argparse.Namespace) -> NetworkConfig:
    return NetworkConfig(
        n_nodes=args.n_nodes,
        mean_degree_baseline=args.mean_degree_baseline,
        mean_degree_restricted=args.mean_degree_restricted,
        baseline_distribution=args.baseline_distribution,
        powerlaw_exponent=args.powerlaw_exponent,
        restriction_mechanism=args.restriction_mechanism,
    )
