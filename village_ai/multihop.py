"""Compositional Multi-Hop Pointer-Chasing Benchmark for Looped Transformers.

Unlike linearly-separable trait classification (where 1 pass already works great),
pointer chasing asks: given a random 4-node directed graph f: {0,1,2,3} -> {0,1,2,3},
a starting node s, and a hop count k in {1, 2, 3, 4}, compute f^k(s).

The test split uses STRICTLY UNSEEN graphs so models cannot memorize training tables.
Hop count `k` serves only as evaluation `tier` (never leaked to training loss/routers).
"""

from __future__ import annotations

import itertools
import random

from .model import Example

N_NODES = 4
# Input layout (24 dims):
#   [0:4]   start node s (one-hot)
#   [4:20]  graph adjacency f(u) = v flattened (4 rows x 4 one-hot targets)
#   [20:24] hop count k in {1, 2, 3, 4} (one-hot)
MULTIHOP_DIM_IN = N_NODES + (N_NODES * N_NODES) + 4


def encode_pointer_query(
    start: int,
    graph: tuple[int, int, int, int],
    hops: int,
) -> list[float]:
    vec = [0.0] * MULTIHOP_DIM_IN
    vec[start] = 1.0
    for u, v in enumerate(graph):
        vec[N_NODES + u * N_NODES + v] = 1.0
    vec[N_NODES + N_NODES * N_NODES + (hops - 1)] = 1.0
    return vec


def follow_hops(start: int, graph: tuple[int, int, int, int], hops: int) -> int:
    node = start
    for _ in range(hops):
        node = graph[node]
    return node


def build_multihop_dataset(
    n_train_graphs: int = 80,
    n_test_graphs: int = 30,
    hops_choices: tuple[int, ...] = (1, 2, 3),
    seed: int = 2026,
) -> tuple[list[Example], list[Example]]:
    """Generate train/test pointer-chasing splits with disjoint unseen graphs.

    Uses non-trivial graphs (plus random permutations) so multi-hop queries genuinely
    require composing transitions rather than copying `start`.
    """
    rng = random.Random(seed)
    all_graphs: list[tuple[int, int, int, int]] = []
    # Include all 24 permutations + sample arbitrary 4-node functions without fixed points.
    for perm in itertools.permutations(range(N_NODES)):
        all_graphs.append(perm)
    seen = set(all_graphs)
    while len(all_graphs) < n_train_graphs + n_test_graphs + 20:
        g = tuple(rng.randrange(N_NODES) for _ in range(N_NODES))
        if g not in seen and sum(1 for u, v in enumerate(g) if u == v) <= 1:
            seen.add(g)
            all_graphs.append(g)

    rng.shuffle(all_graphs)
    train_graphs = all_graphs[:n_train_graphs]
    test_graphs = all_graphs[n_train_graphs : n_train_graphs + n_test_graphs]

    def expand(graphs: list[tuple[int, int, int, int]], cap_per_graph: int | None) -> list[Example]:
        rows: list[Example] = []
        for g in graphs:
            combos = [(s, k) for s in range(N_NODES) for k in hops_choices]
            if cap_per_graph is not None and len(combos) > cap_per_graph:
                combos = rng.sample(combos, cap_per_graph)
            for s, k in combos:
                target = follow_hops(s, g, k)
                rows.append(
                    Example(
                        name=f"s{s}_k{k}_g{g}",
                        x=encode_pointer_query(s, g, k),
                        label=target,
                        tier=k,
                    )
                )
        rng.shuffle(rows)
        return rows

    train = expand(train_graphs, cap_per_graph=6)
    test = expand(test_graphs, cap_per_graph=None)
    return train, test
