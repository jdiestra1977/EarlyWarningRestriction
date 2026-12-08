#!/usr/bin/env python3
"""Sentinel-triggered restriction study (added 2026-10-09).

Each simulated outbreak is run once with no restriction (the
counterfactual), then -- for outbreaks that would infect at least 5% of
the population if left alone -- re-run under every restriction a
surveillance policy would have imposed. Policies compared:

  sentinel    most-connected / random acquaintance / random sentinels
              x group size (0.5-10% of N) x threshold (1-20% of the
              sentinels infected) x delay (0, 3, 7, 15 days)
  population  perfect whole-population surveillance, threshold 1-20% of
              the population infected x the same delays
  calendar    no surveillance: restriction on fixed days 0-100

each crossed with restriction length 5-100 days. See
src/hubsim/trigger_sweep.py for the full design.

Defaults are the main analysis: N = 10,000, exponential network, thin
restriction to mean degree 4, R0 in {2, 2.5, 3}. The default is 500
replicates, and the article uses 1,000 (--replicates 1000).

Usage:
    # Quick timing test (runs 2 outbreaks per R0, writes nothing):
    python scripts/run_trigger.py --estimate --workers 5

    # Main run, as in the article:
    python scripts/run_trigger.py --replicates 1000 --workers 5

    # Matched no-hub control:
    python scripts/run_trigger.py --replicates 1000 --workers 5 --baseline-distribution poisson \\
        --mean-degree-baseline 11.5 --mean-degree-restricted 2.9

Output: data/processed/trigger_v2/<stem>_{replicates,triggers,outcomes}.parquet
(v2, 2026-10-12: thresholds as shares of the group; the earlier case-count
results stay in data/processed/trigger/ for the record.)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from hubsim.trigger_sweep import TriggerConfig, estimate_runtime, run_trigger_sweep


def main() -> None:
    defaults = TriggerConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-nodes", type=int, default=defaults.n_nodes)
    parser.add_argument("--replicates", type=int, default=defaults.n_replicates)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--baseline-distribution", choices=["exponential", "poisson", "powerlaw"],
                        default=defaults.baseline_distribution)
    parser.add_argument("--mean-degree-baseline", type=float, default=defaults.mean_degree_baseline)
    parser.add_argument("--mean-degree-restricted", type=float, default=defaults.mean_degree_restricted)
    parser.add_argument("--restriction-mechanism", choices=["thin", "rewire"],
                        default=defaults.restriction_mechanism)
    parser.add_argument("--out", type=Path, default=Path("data/processed/trigger_v2"))
    parser.add_argument("--estimate", action="store_true",
                        help="Time 2 outbreaks per R0 and project the full run's duration; writes nothing.")
    args = parser.parse_args()

    cfg = TriggerConfig(
        n_nodes=args.n_nodes,
        n_replicates=args.replicates,
        baseline_distribution=args.baseline_distribution,
        mean_degree_baseline=args.mean_degree_baseline,
        mean_degree_restricted=args.mean_degree_restricted,
        restriction_mechanism=args.restriction_mechanism,
    )
    if args.estimate:
        estimate_runtime(cfg, n_workers=args.workers)
    else:
        run_trigger_sweep(cfg, args.out, n_workers=args.workers)


if __name__ == "__main__":
    main()
