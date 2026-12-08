import numpy as np
import pytest

from hubsim.fastsim import to_csr
from hubsim.networks import generate_baseline_network
from hubsim.sentinels import degrees_of, fraction_infected_by, kth_infection_day, select_sentinels


@pytest.fixture(scope="module")
def csr():
    graph = generate_baseline_network(n_nodes=2000, mean_degree=10.0, rng=np.random.default_rng(0))
    return to_csr(graph)


def test_most_connected_are_the_highest_degree_nodes(csr):
    group = select_sentinels("most_connected", csr, 100, np.random.default_rng(1))
    degrees = degrees_of(csr)
    assert len(set(group)) == 100
    assert degrees[group].min() >= np.sort(degrees)[-100]


def test_groups_are_nested_across_sizes(csr):
    # The first m entries form the size-m group, so a smaller group is
    # always contained in a larger one from the same call.
    group = select_sentinels("random_acquaintance", csr, 200, np.random.default_rng(2))
    assert set(group[:50]) <= set(group[:200])


@pytest.mark.parametrize("strategy", ["random", "random_acquaintance"])
def test_random_strategies_return_unique_nodes(csr, strategy):
    group = select_sentinels(strategy, csr, 300, np.random.default_rng(3))
    assert len(group) == 300
    assert len(set(group.tolist())) == 300


def test_random_acquaintances_are_better_connected_than_random(csr):
    # The friendship paradox: neighbours of random people have more
    # contacts on average than random people.
    degrees = degrees_of(csr)
    acquaintances = select_sentinels("random_acquaintance", csr, 300, np.random.default_rng(4))
    random_group = select_sentinels("random", csr, 300, np.random.default_rng(4))
    assert degrees[acquaintances].mean() > degrees[random_group].mean()


def test_unknown_strategy_raises(csr):
    with pytest.raises(ValueError):
        select_sentinels("nonsense", csr, 10, np.random.default_rng(0))


def test_kth_infection_day():
    infection_day = np.array([0, 5, -1, 3, 9, 2])
    members = np.array([1, 2, 3, 4])  # days 5, never, 3, 9
    assert kth_infection_day(infection_day, members, 1) == 3
    assert kth_infection_day(infection_day, members, 3) == 9
    assert kth_infection_day(infection_day, members, 4) is None


def test_fraction_infected_by():
    infection_day = np.array([0, 5, -1, 3])
    assert fraction_infected_by(infection_day, None, 3) == pytest.approx(0.5)
    assert fraction_infected_by(infection_day, np.array([1, 2]), 10) == pytest.approx(0.5)
