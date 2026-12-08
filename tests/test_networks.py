import networkx as nx
import numpy as np
import pytest

from hubsim.calibration import mean_excess_degree
from hubsim.networks import (
    generate_baseline_network,
    generate_baseline_network_by_distribution,
    generate_poisson_baseline_network,
    generate_powerlaw_baseline_network,
    generate_restricted_network,
    generate_restricted_network_by_mechanism,
    generate_restricted_network_thinned,
    identify_hubs,
)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_baseline_network_has_correct_node_count(rng):
    graph = generate_baseline_network(n_nodes=500, mean_degree=10.0, rng=rng)
    assert graph.number_of_nodes() == 500
    assert set(graph.nodes) == set(range(500))


def test_baseline_network_mean_degree_is_close_to_target(rng):
    graph = generate_baseline_network(n_nodes=2000, mean_degree=10.0, rng=rng)
    mean_degree = sum(d for _, d in graph.degree()) / graph.number_of_nodes()
    # The degree PMF (matching Old_code/lockdownsHubs.py's red_exponential
    # exactly) has a hard floor at k=2, which shifts its realized mean
    # measurably above the `mean_degree` parameter -- empirically ~11.4-11.5
    # for mean_degree=10, not ~10. This is expected, not a bug: the
    # parameter is a scale in the exponential decay, not the literal mean
    # of a k>=2-truncated distribution.
    assert 10.0 < mean_degree < 13.0


def test_baseline_network_has_no_self_loops(rng):
    graph = generate_baseline_network(n_nodes=500, mean_degree=10.0, rng=rng)
    assert nx.number_of_selfloops(graph) == 0


def test_restricted_network_mean_degree_is_close_to_target(rng):
    graph = generate_restricted_network(n_nodes=2000, mean_degree=4.0, rng=rng)
    mean_degree = sum(d for _, d in graph.degree()) / graph.number_of_nodes()
    assert 3.5 < mean_degree < 4.5


def test_identify_hubs_returns_top_fraction_by_degree(rng):
    graph = generate_baseline_network(n_nodes=1000, mean_degree=10.0, rng=rng)
    hubs = identify_hubs(graph, fraction=0.10)
    assert len(hubs) == 100

    min_hub_degree = min(graph.degree[h] for h in hubs)
    non_hub_degrees = [graph.degree[n] for n in graph.nodes if n not in hubs]
    assert all(d <= min_hub_degree for d in non_hub_degrees)


def test_identify_hubs_at_least_one_node_for_tiny_graphs(rng):
    graph = generate_baseline_network(n_nodes=5, mean_degree=2.0, rng=rng)
    hubs = identify_hubs(graph, fraction=0.10)
    assert len(hubs) == 1


def test_powerlaw_baseline_mean_degree_is_close_to_target(rng):
    graph = generate_powerlaw_baseline_network(n_nodes=2000, mean_degree=10.0, rng=rng)
    mean_degree = sum(d for _, d in graph.degree()) / graph.number_of_nodes()
    assert 6.0 < mean_degree < 14.0  # heavier tail -> more sampling variance than exponential


def test_powerlaw_baseline_has_heavier_tail_than_exponential(rng):
    exponential_graph = generate_baseline_network(n_nodes=3000, mean_degree=10.0, rng=rng)
    powerlaw_graph = generate_powerlaw_baseline_network(n_nodes=3000, mean_degree=10.0, rng=rng)
    # At matched mean degree, the power-law network should concentrate
    # connectivity into hubs much more than the exponential one.
    assert mean_excess_degree(powerlaw_graph) > mean_excess_degree(exponential_graph)
    assert max(d for _, d in powerlaw_graph.degree()) > max(d for _, d in exponential_graph.degree())


def test_baseline_network_by_distribution_dispatches_correctly(rng):
    exp_graph = generate_baseline_network_by_distribution("exponential", 500, 10.0, rng)
    pl_graph = generate_baseline_network_by_distribution("powerlaw", 500, 10.0, rng, powerlaw_exponent=2.5)
    assert exp_graph.number_of_nodes() == 500
    assert pl_graph.number_of_nodes() == 500
    with pytest.raises(ValueError):
        generate_baseline_network_by_distribution("nonsense", 500, 10.0, rng)


def test_thinned_restriction_only_uses_baseline_edges(rng):
    baseline_graph = generate_baseline_network(n_nodes=500, mean_degree=10.0, rng=rng)
    thinned = generate_restricted_network_thinned(baseline_graph, target_mean_degree=4.0, rng=rng)
    assert set(thinned.nodes) == set(baseline_graph.nodes)
    assert all(baseline_graph.has_edge(u, v) for u, v in thinned.edges)


def test_thinned_restriction_mean_degree_is_close_to_target(rng):
    baseline_graph = generate_baseline_network(n_nodes=2000, mean_degree=10.0, rng=rng)
    thinned = generate_restricted_network_thinned(baseline_graph, target_mean_degree=4.0, rng=rng)
    mean_degree = sum(d for _, d in thinned.degree()) / thinned.number_of_nodes()
    assert 2.5 < mean_degree < 5.5


def test_thinned_restriction_homogenizes_former_hubs(rng):
    baseline_graph = generate_baseline_network(n_nodes=2000, mean_degree=10.0, rng=rng)
    hubs = identify_hubs(baseline_graph, fraction=0.10)
    thinned = generate_restricted_network_thinned(baseline_graph, target_mean_degree=4.0, rng=rng)
    hub_degrees_after = [thinned.degree[h] for h in hubs]
    non_hub_degrees_after = [thinned.degree[n] for n in thinned.nodes if n not in hubs]
    # hubs still had more baseline edges to draw from, but thinning should
    # narrow -- not preserve -- the gap relative to the baseline network.
    baseline_hub_mean = np.mean([baseline_graph.degree[h] for h in hubs])
    baseline_non_hub_mean = np.mean(
        [baseline_graph.degree[n] for n in baseline_graph.nodes if n not in hubs]
    )
    baseline_gap = baseline_hub_mean - baseline_non_hub_mean
    thinned_gap = np.mean(hub_degrees_after) - np.mean(non_hub_degrees_after)
    assert thinned_gap < baseline_gap


def test_restricted_network_by_mechanism_dispatches_correctly(rng):
    baseline_graph = generate_baseline_network(n_nodes=300, mean_degree=10.0, rng=rng)
    rewired = generate_restricted_network_by_mechanism("rewire", baseline_graph, 300, 4.0, rng)
    thinned = generate_restricted_network_by_mechanism("thin", baseline_graph, 300, 4.0, rng)
    assert rewired.number_of_nodes() == 300
    assert thinned.number_of_nodes() == 300
    with pytest.raises(ValueError):
        generate_restricted_network_by_mechanism("nonsense", baseline_graph, 300, 4.0, rng)


def test_poisson_baseline_mean_degree_is_close_to_target(rng):
    graph = generate_poisson_baseline_network(n_nodes=2000, mean_degree=11.5, rng=rng)
    mean_degree = sum(d for _, d in graph.degree()) / graph.number_of_nodes()
    # Collapsing multi-edges/self-loops loses a few edges, so allow a small undershoot.
    assert 10.5 < mean_degree < 12.0


def test_poisson_baseline_has_lighter_tail_than_exponential(rng):
    # The point of the control: at a matched mean degree, a Poisson
    # network's mean excess degree should be close to its mean degree,
    # well below the exponential baseline's.
    exponential_graph = generate_baseline_network(n_nodes=3000, mean_degree=10.0, rng=rng)
    exp_mean = sum(d for _, d in exponential_graph.degree()) / exponential_graph.number_of_nodes()
    poisson_graph = generate_poisson_baseline_network(n_nodes=3000, mean_degree=exp_mean, rng=rng)
    assert mean_excess_degree(poisson_graph) < 0.75 * mean_excess_degree(exponential_graph)


def test_baseline_network_by_distribution_dispatches_poisson(rng):
    graph = generate_baseline_network_by_distribution("poisson", 500, 11.5, rng)
    assert graph.number_of_nodes() == 500
