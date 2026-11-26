"""Cumulative true-rumor graphs and the released root-1 spanning-tree ranking."""
import heapq

import numpy as np


def edge_costs(tx, n):
    source, target, _, _, kind = tx.T
    pairs, inverse = np.unique(np.column_stack((target, source)), axis=0, return_inverse=True)
    groups = inverse.ravel()
    share = np.zeros(len(pairs))
    for value in (1, 2):
        selected = kind == value
        per_pair = np.bincount(groups[selected], minlength=len(pairs))
        per_target = np.bincount(target[selected] - 1, minlength=n)
        share += per_pair / np.maximum(1, per_target[pairs[:, 0] - 1])
    return pairs, 1.0 / (0.5 * share + 1e-9)


def root_tree(pairs, costs, n):
    # Retain parallel reciprocal edges. Self-loops counted in the denominators
    # above can never enter a tree. Array indices are zero-based internally.
    adjacency = [[] for _ in range(n)]
    for (target, source), cost in zip(pairs - 1, costs):
        if target != source:
            a, b = sorted((int(target), int(source)))
            edge = (float(cost), a, b)
            adjacency[a].append(edge)
            adjacency[b].append(edge)

    seen = np.zeros(n, dtype=bool)
    seen[0] = True
    parent = np.full(n, -1)
    order = [0]
    queue = adjacency[0].copy()
    heapq.heapify(queue)
    while queue:
        _, a, b = heapq.heappop(queue)
        if seen[a] and seen[b]:
            continue
        old, new = (a, b) if seen[a] else (b, a)
        seen[new] = True
        parent[new] = old
        order.append(new)
        for edge in adjacency[new]:
            if not (seen[edge[1]] and seen[edge[2]]):
                heapq.heappush(queue, edge)
    return parent, order


def tree_betweenness(parent, order):
    # Removing a vertex separates its branches. Each pair in different branches
    # contributes exactly one positive-cost shortest path through that vertex.
    size = np.ones(len(parent), dtype=np.int64)
    score = np.zeros_like(size)
    for node in reversed(order):
        descendants = size[node] - 1
        score[node] += descendants * (len(order) - size[node])
        p = parent[node]
        if p >= 0:
            score[p] += (size[p] - 1) * size[node]
            size[p] += size[node]
    return score


def rank_period(tx, labels, n, limit, rng):
    selected = tx[(tx[:, 3] <= limit) & (labels[tx[:, 2] - 1] == 1)]
    if not len(selected):
        return rng.permutation(n) + 1, np.full(n, np.nan), dict(
            rumor_transactions=0, ordered_pairs=0, root_tree_users=0, mst_edges=0,
            zero_scores=0, distinct_costs=0, random_fallback=True)
    pairs, costs = edge_costs(selected, n)
    parent, order = root_tree(pairs, costs, n)
    score = tree_betweenness(parent, order)
    ranking = np.argsort(-score, kind="stable") + 1
    stats = dict(rumor_transactions=len(selected), ordered_pairs=len(pairs),
                 root_tree_users=len(order), mst_edges=len(order) - 1,
                 zero_scores=int((score == 0).sum()), distinct_costs=np.unique(costs).size,
                 random_fallback=False)
    return ranking, score, stats


def evaluate(ranking, sir):
    gt = sir[:300]
    for k in range(50, 301, 50):
        hits = np.intersect1d(ranking[:k], gt).size
        precision, recall = hits / k, hits / len(gt)
        released_recall = hits / 50
        yield dict(k=k, hits=hits, precision=precision, recall=recall, f1=2 * hits / (k + len(gt)),
                   released_recall=released_recall,
                   released_f1=2 * hits / (k + 50) if hits else float("nan"))
