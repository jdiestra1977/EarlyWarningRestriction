"""Network generation for the hub-connectivity model.

Baseline (pre-restriction) networks
------------------------------------
The manuscript specifies "a random exponential degree distribution with
mean degree lambda" (`generate_baseline_network`); its degree sequence
(`_exponential_degree_sequence`) matches the recovered original
implementation's exact discrete PMF (`Old_code/lockdownsHubs.py`'s
`red_exponential`), not just an approximation of it. We additionally
provide a power-law/Pareto baseline (`generate_powerlaw_baseline_network`)
and a Poisson, no-hub control (`generate_poisson_baseline_network`, added
2026-10-08 -- see its docstring); the power-law one is
a robustness check: it concentrates connectivity far more sharply into
a small number of hub nodes for the same mean degree, letting us ask
whether the hub-timing effect strengthens with degree heterogeneity or is
specific to the exponential distribution. In all cases, hubs are defined
once (top `hub_fraction` nodes by degree) and that identity is fixed for
the rest of a given episode.

Restricted (mobility-restriction) networks
-------------------------------------------
Two alternative mechanisms for how "restrictions homogenize connectivity"
are provided:

  - `generate_restricted_network`: a fresh Erdos-Renyi G(n, p) network,
    independent of the baseline graph. Both degree AND partner identity
    are reshuffled -- a hub's contacts during restriction are an entirely
    new random set. Node identities (hub labels) are preserved because
    the node *set* doesn't change, only the edge set.
  - `generate_restricted_network_thinned`: keeps the baseline graph's
    actual edges, thinning them per-node so that everyone's degree is
    pulled toward the same target -- but a node's remaining contacts
    during restriction are a subset of its real contacts, not a fresh
    random draw.

Comparing the two isolates whether the hub-timing effect depends on
contact reshuffling, or only on degree homogenization.

Assumption: "return to its original contact structure" (manuscript,
Network configuration and dynamics) is implemented as reverting to the
literal same baseline graph object, not resampling a fresh one from the
same distribution -- this is what "keeping track of" the original
connectivity implies.
"""
from __future__ import annotations

import networkx as nx
import numpy as np


def generate_baseline_network(
    n_nodes: int, mean_degree: float, rng: np.random.Generator
) -> nx.Graph:
    """Configuration-model network with an exponential degree sequence."""
    degrees = _exponential_degree_sequence(n_nodes, mean_degree, rng)
    multigraph = nx.configuration_model(degrees, seed=_child_seed(rng))
    graph = nx.Graph(multigraph)  # collapses parallel edges to simple edges
    graph.remove_edges_from(nx.selfloop_edges(graph))
    return graph


def generate_powerlaw_baseline_network(
    n_nodes: int,
    mean_degree: float,
    rng: np.random.Generator,
    exponent: float = 2.1,
) -> nx.Graph:
    """Configuration-model network with a power-law (Pareto) degree sequence.

    A continuous Pareto distribution with shape `exponent` (alpha > 1) and
    scale x_min has mean = alpha * x_min / (alpha - 1) and, for alpha > 2,
    variance = alpha * x_min^2 / ((alpha-1)^2 * (alpha-2)). We solve for
    x_min so the target mean degree matches `mean_degree`, sample via
    inverse-CDF, round to integers, and build a configuration-model
    network exactly as in `generate_baseline_network`.

    Why the default is 2.1, not something more "textbook" like 2.5-3:
    at a fixed mean, this distribution's variance relative to that mean
    (Var/mean^2 = 1/(alpha*(alpha-2))) only exceeds the exponential
    distribution's (Var/mean^2 = 1, since exponential variance = mean^2)
    when alpha < 1 + sqrt(2) ~= 2.414. Above that threshold, a "power
    law" is actually *lighter*-tailed than the manuscript's exponential
    baseline at matched mean degree, which would defeat the point of
    using it as a heavier-tailed robustness check. 2.1 keeps it well
    inside the heavier-tailed regime while staying comfortably above 2
    (needed for finite variance).
    """
    if exponent <= 1:
        raise ValueError("Pareto exponent must be > 1 for the mean to be finite.")
    x_min = mean_degree * (exponent - 1) / exponent
    uniform = rng.random(n_nodes)  # in [0, 1)
    degrees = x_min * (1.0 - uniform) ** (-1.0 / exponent)
    degrees = np.round(degrees).astype(int)
    degrees = np.clip(degrees, 1, n_nodes - 1)
    if degrees.sum() % 2 == 1:
        degrees[int(np.argmax(degrees))] += 1

    multigraph = nx.configuration_model(degrees.tolist(), seed=_child_seed(rng))
    graph = nx.Graph(multigraph)
    graph.remove_edges_from(nx.selfloop_edges(graph))
    return graph


def generate_poisson_baseline_network(
    n_nodes: int, mean_degree: float, rng: np.random.Generator
) -> nx.Graph:
    """Configuration-model network with a Poisson degree sequence -- the
    homogeneous, no-hub control (added 2026-10-08).

    A Poisson degree sequence has variance equal to its mean, so its
    mean excess degree is kappa ~= <k> (vs. ~1.7x <k> for the
    exponential baseline). The "top 10%" of nodes still exist by
    definition, but they are barely above the mean degree, so this
    network has no meaningful hubs. Comparing it with the exponential
    baseline at the same target R0 isolates what the hub structure
    itself contributes to the phase diagram. Pass the exponential
    baseline's REALIZED mean degree (~11.5, not the nominal 10 -- see
    `_exponential_degree_sequence`'s degree>=2 floor) as `mean_degree`
    so the two networks have the same average number of contacts.
    """
    degrees = rng.poisson(mean_degree, size=n_nodes)
    degrees = np.clip(degrees, 0, n_nodes - 1)
    if degrees.sum() % 2 == 1:
        degrees[int(np.argmax(degrees))] += 1

    multigraph = nx.configuration_model(degrees.tolist(), seed=_child_seed(rng))
    graph = nx.Graph(multigraph)
    graph.remove_edges_from(nx.selfloop_edges(graph))
    return graph


def generate_baseline_network_by_distribution(
    distribution: str,
    n_nodes: int,
    mean_degree: float,
    rng: np.random.Generator,
    powerlaw_exponent: float = 2.5,
) -> nx.Graph:
    """Dispatch to the requested baseline degree-distribution family."""
    if distribution == "exponential":
        return generate_baseline_network(n_nodes, mean_degree, rng)
    if distribution == "powerlaw":
        return generate_powerlaw_baseline_network(
            n_nodes, mean_degree, rng, exponent=powerlaw_exponent
        )
    if distribution == "poisson":
        return generate_poisson_baseline_network(n_nodes, mean_degree, rng)
    raise ValueError(f"Unknown baseline_distribution: {distribution!r}")


def generate_restricted_network(
    n_nodes: int, mean_degree: float, rng: np.random.Generator
) -> nx.Graph:
    """Erdos-Renyi G(n, p) network used during the mobility-restriction
    window. Both degree and partner identity are reshuffled relative to
    the baseline network -- see module docstring."""
    p = mean_degree / (n_nodes - 1)
    return nx.gnp_random_graph(n_nodes, p, seed=_child_seed(rng))


def generate_restricted_network_thinned(
    baseline_graph: nx.Graph,
    target_mean_degree: float,
    rng: np.random.Generator,
    n_calibration_iterations: int = 5,
) -> nx.Graph:
    """Homogenize connectivity by thinning the baseline graph's actual
    edges, rather than replacing them with an independent random graph.

    Each node v gets a retention cap r_v = min(1, scale * target_mean_degree
    / degree_baseline(v)), so high-degree hubs have most of their edges cut
    while low-degree nodes keep all of theirs -- pulling the degree
    distribution toward `target_mean_degree` for everyone. An edge (u, v)
    survives only if both endpoints "keep" it: independently, with
    probability min(r_u, r_v).

    Requiring *both* endpoints to agree is a stricter condition than
    either alone, so naively setting scale=1 systematically undershoots
    the target mean degree (by roughly half, empirically). `scale` is
    calibrated by a short fixed-point iteration: compute the exact
    expected resulting mean degree for the current retention caps
    (a single pass over the edge list, no sampling needed, since
    E[degree] = sum over edges of min(r_u, r_v) * 2 / n), then rescale by
    target / expected and repeat. This converges in a handful of cheap
    O(edges) passes and requires no assumption about the baseline degree
    distribution's shape.

    Unlike `generate_restricted_network`, this preserves partner
    identity among the retained edges -- a hub's remaining contacts
    during restriction are a subset of its real contacts, not a fresh
    random set with the same target degree.
    """
    degrees = dict(baseline_graph.degree())
    edges = list(baseline_graph.edges())
    n_nodes = baseline_graph.number_of_nodes()

    def retention_for(scale: float) -> dict:
        return {
            node: (min(1.0, scale * target_mean_degree / degree) if degree > 0 else 1.0)
            for node, degree in degrees.items()
        }

    scale = 1.0
    for _ in range(n_calibration_iterations):
        retention = retention_for(scale)
        expected_total_degree = 2.0 * sum(min(retention[u], retention[v]) for u, v in edges)
        expected_mean_degree = expected_total_degree / n_nodes
        if expected_mean_degree <= 0:
            break
        scale *= target_mean_degree / expected_mean_degree

    retention = retention_for(scale)
    graph = nx.Graph()
    graph.add_nodes_from(baseline_graph.nodes)
    keep_draws = rng.random(len(edges))
    for (u, v), draw in zip(edges, keep_draws):
        if draw < min(retention[u], retention[v]):
            graph.add_edge(u, v)
    return graph


def generate_restricted_network_by_mechanism(
    mechanism: str,
    baseline_graph: nx.Graph,
    n_nodes: int,
    target_mean_degree: float,
    rng: np.random.Generator,
) -> nx.Graph:
    """Dispatch to the requested restriction mechanism."""
    if mechanism == "rewire":
        return generate_restricted_network(n_nodes, target_mean_degree, rng)
    if mechanism == "thin":
        return generate_restricted_network_thinned(baseline_graph, target_mean_degree, rng)
    raise ValueError(f"Unknown restriction_mechanism: {mechanism!r}")


def identify_hubs(graph: nx.Graph, fraction: float) -> frozenset:
    """Top `fraction` of nodes by degree in `graph`.

    Ties at the cutoff are broken by node id, so the hub set is a
    deterministic function of the graph (given a fixed fraction).
    """
    n_hubs = max(1, round(fraction * graph.number_of_nodes()))
    ranked = sorted(graph.nodes, key=lambda node: (-graph.degree[node], node))
    return frozenset(ranked[:n_hubs])


def _exponential_degree_sequence(
    n_nodes: int, mean_degree: float, rng: np.random.Generator
) -> list[int]:
    """Matches Old_code/lockdownsHubs.py's `red_exponential` PMF exactly:
    a discrete distribution on k=2..300 with
        P(k) proportional to (1 - exp(-1/mean_degree)) * exp(-(k-1)/mean_degree)
    i.e. no degree-0 or degree-1 nodes are possible at all (unlike a
    plain rounded continuous exponential, which allows both)."""
    k_min, k_max = 2, 300
    ks = np.arange(k_min, k_max + 1)
    pmf = (1.0 - np.exp(-1.0 / mean_degree)) * np.exp(-(ks - 1) / mean_degree)
    pmf = pmf / pmf.sum()
    degrees = rng.choice(ks, size=n_nodes, p=pmf)
    if degrees.sum() % 2 == 1:
        # configuration_model requires an even sum; nudge the largest node.
        degrees[int(np.argmax(degrees))] += 1
    return degrees.tolist()


def _child_seed(rng: np.random.Generator) -> int:
    """Derive an int seed for networkx's own RNG from our numpy Generator,
    so that overall reproducibility is controlled by one seed upstream."""
    return int(rng.integers(0, 2**32 - 1))


def build_adjacency(graph: nx.Graph) -> dict:
    """Precomputed {node: [neighbors]} lookup table.

    The day-by-day simulation loop in simulate.py calls this many times
    per episode; precomputing it once per network (rather than repeatedly
    calling networkx's own neighbor iteration inside that hot loop) avoids
    paying networkx's per-call overhead on every single day of every
    episode.
    """
    return {node: list(graph.neighbors(node)) for node in graph.nodes}
