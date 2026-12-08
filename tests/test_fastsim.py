import networkx as nx
import numpy as np
import pytest

from hubsim.calibration import calibrate_beta
from hubsim.fastsim import run_counterfactual, run_from_scratch, run_restricted, to_csr
from hubsim.networks import (
    build_adjacency,
    generate_baseline_network,
    generate_restricted_network_thinned,
)
from hubsim.simulate import simulate_episode

INFECTIOUS_PERIOD = 7
MAX_DAYS = 300


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(0)
    graph = generate_baseline_network(n_nodes=400, mean_degree=10.0, rng=rng)
    restricted = generate_restricted_network_thinned(graph, target_mean_degree=4.0, rng=rng)
    beta = calibrate_beta(graph, target_r0=2.5, infectious_period_days=INFECTIOUS_PERIOD)
    return graph, restricted, to_csr(graph), to_csr(restricted), beta


def _large_outbreak_seed(csr, beta, min_infected=40):
    for seed in range(200):
        traj = run_counterfactual(csr, beta, INFECTIOUS_PERIOD, MAX_DAYS, seed=seed)
        if traj.n_infected >= min_infected:
            return seed, traj
    raise RuntimeError("no large outbreak found in 200 seeds")


def test_to_csr_matches_graph(setup):
    graph, _, csr, _, _ = setup
    for u in [0, 17, 399]:
        assert sorted(csr.indices[csr.indptr[u]:csr.indptr[u + 1]]) == sorted(graph.neighbors(u))


def test_mechanics_match_original_simulator_deterministically():
    # beta = 1 on a cycle: infection moves exactly one hop per day in both
    # directions, so the prevalence curve is fully deterministic and
    # identical for every seed node -- an exact check of the shared
    # mechanics (new infections transmit from the next day; recovery after
    # exactly the infectious period).
    graph = nx.cycle_graph(30)
    adjacency = build_adjacency(graph)
    original = simulate_episode(adjacency, adjacency, frozenset(), t1=0, t2=0, beta=1.0,
                                infectious_period_days=3, n_initial_infected=1,
                                max_simulation_days=40, rng=np.random.default_rng(1))
    fast = run_counterfactual(to_csr(graph), beta=1.0, infectious_period=3, max_days=40, seed=5)
    original_prevalence = original.I.astype(int)
    assert np.array_equal(fast.prevalence[: len(original_prevalence) - 1], original_prevalence[:-1])
    assert fast.n_infected == 30


def test_restricted_run_resumed_from_snapshot_equals_run_from_scratch(setup):
    _, _, csr_before, csr_during, beta = setup
    seed, counterfactual = _large_outbreak_seed(csr_before, beta)
    for t1, t2 in [(3, 10), (8, 25), (0, 15)]:
        assert t1 < counterfactual.end_day
        resumed = run_restricted(counterfactual, csr_before, csr_during, t1, t2, beta, INFECTIOUS_PERIOD, MAX_DAYS)
        scratch = run_from_scratch(csr_before, csr_during, t1, t2, beta, INFECTIOUS_PERIOD, MAX_DAYS, seed=seed)
        assert np.array_equal(resumed.infection_day, scratch.infection_day)
        assert np.array_equal(resumed.prevalence, scratch.prevalence)
        assert resumed.end_day == scratch.end_day


def test_history_before_restriction_is_identical_to_counterfactual(setup):
    _, _, csr_before, csr_during, beta = setup
    _, counterfactual = _large_outbreak_seed(csr_before, beta)
    t1 = 6
    restricted = run_restricted(counterfactual, csr_before, csr_during, t1, 30, beta, INFECTIOUS_PERIOD, MAX_DAYS)
    before = (counterfactual.infection_day >= 0) & (counterfactual.infection_day < t1)
    assert np.array_equal(restricted.infection_day[before], counterfactual.infection_day[before])
    assert np.array_equal(restricted.prevalence[:t1], counterfactual.prevalence[:t1])
    # The counterfactual itself is not modified by the restricted run.
    assert counterfactual.n_infected >= 40


def test_restriction_after_outbreak_ends_changes_nothing(setup):
    _, _, csr_before, csr_during, beta = setup
    _, counterfactual = _large_outbreak_seed(csr_before, beta)
    late = run_restricted(counterfactual, csr_before, csr_during, counterfactual.end_day, 20,
                          beta, INFECTIOUS_PERIOD, MAX_DAYS)
    assert late is counterfactual


def test_final_size_distribution_matches_original_simulator(setup):
    # The vectorized simulator draws random numbers in a different order,
    # so individual runs differ, but the final-size distribution must agree.
    graph, _, csr, _, beta = setup
    adjacency = build_adjacency(graph)
    n_runs = 300
    rng = np.random.default_rng(123)
    original = np.array([
        (400 - simulate_episode(adjacency, adjacency, frozenset(), 0, 0, beta, INFECTIOUS_PERIOD, 1,
                                MAX_DAYS, rng).S[-1]) / 400
        for _ in range(n_runs)
    ])
    fast = np.array([run_counterfactual(csr, beta, INFECTIOUS_PERIOD, MAX_DAYS, seed=s,
                                        save_snapshots=False).n_infected / 400
                     for s in range(n_runs)])
    assert abs(original.mean() - fast.mean()) < 0.10
    assert abs(np.mean(original >= 0.05) - np.mean(fast >= 0.05)) < 0.12
    # Among outbreaks that take off, final sizes should be close.
    assert abs(original[original >= 0.05].mean() - fast[fast >= 0.05].mean()) < 0.05
