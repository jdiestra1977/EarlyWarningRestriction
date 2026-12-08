import networkx as nx
import numpy as np
import pytest

from hubsim.calibration import calibrate_beta
from hubsim.metrics import epidemic_size
from hubsim.networks import (
    build_adjacency,
    generate_baseline_network,
    generate_restricted_network,
    identify_hubs,
)
from hubsim.simulate import simulate_episode

N_NODES = 300
L = 7.0  # infectious_period_days


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def baseline_network(rng):
    return generate_baseline_network(N_NODES, mean_degree=10.0, rng=rng)


@pytest.fixture
def hubs(baseline_network):
    return identify_hubs(baseline_network, fraction=0.10)


@pytest.mark.parametrize("t1,t2", [(5.0, 20.0), (0.0, 0.0), (50.0, 10.0)])
def test_episode_conserves_node_count(baseline_network, hubs, rng, t1, t2):
    restricted_network = generate_restricted_network(N_NODES, mean_degree=4.0, rng=rng)
    beta = calibrate_beta(baseline_network, target_r0=1.2, infectious_period_days=L)

    result = simulate_episode(
        adjacency_before=build_adjacency(baseline_network),
        adjacency_during=build_adjacency(restricted_network),
        hubs=hubs,
        t1=t1,
        t2=t2,
        beta=beta,
        infectious_period_days=L,
        n_initial_infected=1,
        max_simulation_days=200.0,
        rng=rng,
    )

    totals = result.S + result.I + result.R
    assert np.allclose(totals, N_NODES)
    assert (result.I >= 0).all()
    assert (result.S >= 0).all()
    assert (result.R >= 0).all()


def test_recovered_count_is_non_decreasing(baseline_network, hubs, rng):
    restricted_network = generate_restricted_network(N_NODES, mean_degree=4.0, rng=rng)
    beta = calibrate_beta(baseline_network, target_r0=2.0, infectious_period_days=L)

    result = simulate_episode(
        adjacency_before=build_adjacency(baseline_network),
        adjacency_during=build_adjacency(restricted_network),
        hubs=hubs,
        t1=10.0,
        t2=30.0,
        beta=beta,
        infectious_period_days=L,
        n_initial_infected=1,
        max_simulation_days=200.0,
        rng=rng,
    )
    assert np.all(np.diff(result.R) >= 0)


def test_hub_infection_times_are_finite_or_infinite_only(baseline_network, hubs, rng):
    restricted_network = generate_restricted_network(N_NODES, mean_degree=4.0, rng=rng)
    beta = calibrate_beta(baseline_network, target_r0=2.0, infectious_period_days=L)

    result = simulate_episode(
        adjacency_before=build_adjacency(baseline_network),
        adjacency_during=build_adjacency(restricted_network),
        hubs=hubs,
        t1=10.0,
        t2=30.0,
        beta=beta,
        infectious_period_days=L,
        n_initial_infected=1,
        max_simulation_days=200.0,
        rng=rng,
    )
    assert set(result.hub_infection_times.keys()) == set(hubs)
    for time in result.hub_infection_times.values():
        assert time == np.inf or time >= 0.0


@pytest.mark.parametrize("seed", range(10))
def test_zero_delay_restriction_still_infects_seed(baseline_network, hubs, seed):
    """The seed itself always counts as at least one infection, whatever
    else happens (this was a real bug in the previous continuous-time
    implementation specifically at t1=0; kept as a regression check)."""
    rng = np.random.default_rng(seed)
    restricted_network = generate_restricted_network(N_NODES, mean_degree=4.0, rng=rng)
    beta = calibrate_beta(baseline_network, target_r0=2.0, infectious_period_days=L)

    result = simulate_episode(
        adjacency_before=build_adjacency(baseline_network),
        adjacency_during=build_adjacency(restricted_network),
        hubs=hubs,
        t1=0.0,
        t2=10.0,
        beta=beta,
        infectious_period_days=L,
        n_initial_infected=1,
        max_simulation_days=100.0,
        rng=rng,
    )

    assert epidemic_size(result, N_NODES) >= 1


# --- Exact discrete-time mechanics, on small deterministic networks --------


def test_isolated_seed_recovers_after_exactly_l_days():
    """No neighbors to infect, so this is purely a test of the recovery
    countdown: an infected node should show as recovered starting at
    exactly day index L-1 (0-indexed), not before and not after."""
    graph = nx.empty_graph(5)  # 5 isolated nodes, no edges at all
    adjacency = build_adjacency(graph)
    hubs = frozenset()
    rng = np.random.default_rng(0)
    l = 3.0

    result = simulate_episode(
        adjacency_before=adjacency,
        adjacency_during=adjacency,
        hubs=hubs,
        t1=100.0,  # never switches network; irrelevant with no edges anyway
        t2=0.0,
        beta=1.0,
        infectious_period_days=l,
        n_initial_infected=1,
        max_simulation_days=10.0,
        rng=rng,
    )

    first_recovered_day = np.flatnonzero(result.R == 1)[0]
    assert first_recovered_day == int(l) - 1
    assert np.all(result.I[: int(l) - 1] == 1)
    assert np.all(result.I[int(l) - 1 :] == 0)


def test_new_infections_do_not_transmit_on_the_same_day():
    """On a path graph 0-1-2-3-4 (max degree 2) with beta=1 (guaranteed
    transmission), a node infected today must not get a chance to
    transmit until tomorrow. If same-day multi-hop transmission were
    happening, a single day could cascade through the whole 5-node graph;
    instead, at most (1 + seed's degree) <= 3 nodes can be infected after
    day 0, and at most 2 new nodes (the max degree) can be infected on
    any single day thereafter. This is robust to which node the random
    seed selection picks (endpoint, degree 1, or interior, degree 2)."""
    graph = nx.path_graph(5)
    adjacency = build_adjacency(graph)
    rng = np.random.default_rng(0)

    result = simulate_episode(
        adjacency_before=adjacency,
        adjacency_during=adjacency,
        hubs=frozenset(),
        t1=100.0,
        t2=0.0,
        beta=1.0,
        infectious_period_days=100.0,  # long enough that no one recovers mid-test
        n_initial_infected=1,
        max_simulation_days=10.0,
        rng=rng,
    )

    cumulative_infected = 5 - result.S  # S+I+R=5, so 5-S = I+R = ever infected

    assert cumulative_infected[0] <= 3  # not the whole graph in one day
    assert np.all(np.diff(cumulative_infected) <= 2)  # gradual, one hop/day
    assert cumulative_infected[-1] == 5  # but spread does reach everyone


def test_beta_zero_never_spreads_beyond_seed():
    graph = generate_baseline_network(200, mean_degree=10.0, rng=np.random.default_rng(1))
    adjacency = build_adjacency(graph)
    rng = np.random.default_rng(2)

    result = simulate_episode(
        adjacency_before=adjacency,
        adjacency_during=adjacency,
        hubs=frozenset(),
        t1=100.0,
        t2=0.0,
        beta=0.0,
        infectious_period_days=L,
        n_initial_infected=1,
        max_simulation_days=50.0,
        rng=rng,
    )
    assert epidemic_size(result, 200) == 1
