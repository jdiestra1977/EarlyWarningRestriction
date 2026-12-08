import networkx as nx
import pytest

from hubsim.calibration import calibrate_beta, mean_excess_degree


def test_mean_excess_degree_of_regular_graph():
    # A 4-regular graph: every node has degree 4, so
    # kappa = <k(k-1)>/<k> = (16 - 4) / 4 = 3.
    graph = nx.random_regular_graph(d=4, n=200, seed=0)
    assert mean_excess_degree(graph) == pytest.approx(3.0, rel=0.05)


def test_calibrate_beta_matches_closed_form_on_regular_graph():
    graph = nx.random_regular_graph(d=4, n=200, seed=0)
    kappa = mean_excess_degree(graph)
    l = 7.0
    r0 = 1.2

    beta = calibrate_beta(graph, target_r0=r0, infectious_period_days=l)

    # Recover R0 from beta via the discrete-time formula, should round-trip:
    # an edge transmits over the whole infectious period with probability
    # 1-(1-beta)^l (NOT beta itself -- that was the recovered original
    # code's bug, see calibration.py's docstring).
    transmissibility = 1.0 - (1.0 - beta) ** l
    recovered_r0 = transmissibility * kappa
    assert recovered_r0 == pytest.approx(r0, rel=1e-9)


def test_calibrate_beta_does_not_reproduce_original_codes_bug():
    # Old_code/lockdownsHubs.py used T = R0/kappa directly as the daily
    # probability, applied for l=7 days -- inflating the realized R0 to
    # roughly 1-(1-R0/kappa)^7 * kappa, far above the nominal target. Our
    # calibrate_beta must NOT do this: its beta, applied the same way
    # (daily, for l days), should recover the nominal target R0, not the
    # original's inflated one.
    graph = nx.random_regular_graph(d=4, n=200, seed=0)
    kappa = mean_excess_degree(graph)
    l = 7.0
    r0 = 1.2

    beta = calibrate_beta(graph, target_r0=r0, infectious_period_days=l)
    buggy_beta = r0 / kappa  # what the original code would have used directly

    assert beta != pytest.approx(buggy_beta, rel=0.05)

    realized_r0_ours = (1.0 - (1.0 - beta) ** l) * kappa
    realized_r0_buggy = (1.0 - (1.0 - buggy_beta) ** l) * kappa
    assert realized_r0_ours == pytest.approx(r0, rel=1e-9)
    assert realized_r0_buggy > r0 * 2  # the bug inflates R0 substantially


def test_calibrate_beta_raises_when_r0_unreachable():
    # A sparse graph (mean excess degree ~1) cannot sustain R0=5.
    graph = nx.random_regular_graph(d=2, n=200, seed=0)
    with pytest.raises(ValueError):
        calibrate_beta(graph, target_r0=5.0, infectious_period_days=7.0)
