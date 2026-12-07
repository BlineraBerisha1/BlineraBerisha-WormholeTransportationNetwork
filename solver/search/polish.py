"""Time-constrained, disjoint short-segment repairs for the competitive solver."""
import time
import numpy as np
from numba import njit
from solver.model.chromosome import to_paths, to_chromosome


@njit(cache=True)
def _repair(offsets, targets, means, variances, edge_order, a, b, blocked,
            lo, hi, max_hops, old_cost, direction, price, max_expansions):
    """Bounded depth-first repair, exploring low-variance edges first.

    The replacement may have a different number of jumps. Prune any
    partial path that cannot beat the old segment's variance.
    """
    best = np.zeros(max_hops, np.int32)
    nodes = np.zeros(max_hops, np.int32)
    cursors = np.zeros(max_hops, np.int64)
    costs = np.zeros(max_hops, np.float64)
    durations = np.zeros(max_hops, np.float64)
    best_rank = 1e20
    n_best = 0
    nodes[0] = a
    cursors[0] = offsets[a]
    depth = 0
    expansions = 0
    while depth >= 0 and expansions < max_expansions:
        node = nodes[depth]
        if cursors[depth] >= offsets[node+1]:
            depth -= 1
            continue
        j = edge_order[cursors[depth]]
        cursors[depth] += 1
        cost = costs[depth] + variances[j]
        # Outgoing edges are sorted by variance.
        if cost >= old_cost:
            depth -= 1
            continue
        nxt = targets[j]
        duration = durations[depth] + means[j]
        if nxt == b:
            rank = cost - price*direction*duration
            if lo <= duration <= hi and rank < best_rank:
                best_rank = rank
                n_best = depth+1
                best[:n_best] = nodes[:n_best]
            continue
        if depth+1 >= max_hops or blocked[nxt]:
            continue
        # No repeats in the replacement.
        repeated = False
        for i in range(depth+1):
            if nodes[i] == nxt:
                repeated = True
                break
        if repeated:
            continue
        # Every edge has absolute mean <= .002 in the official dataset.
        remaining = max_hops-depth-1
        if duration + .00201*remaining < lo or duration - .00201*remaining > hi:
            continue
        expansions += 1
        depth += 1
        nodes[depth] = nxt
        costs[depth] = cost
        durations[depth] = duration
        cursors[depth] = offsets[nxt]
    return best[:n_best]


def polish(solver, deadline):
    """Sweep expensive routes and accept only officially verified improvements."""
    g, net = solver.graph, solver.sparse
    edge_order = np.lexsort((g.variances, np.repeat(
        np.arange(g.n+1), np.diff(g.offsets)))).astype(np.int32)
    sweep = 0
    while time.monotonic() < deadline:
        sweep += 1
        paths = to_paths(solver.best_x, net)
        score = solver.proxy.score(paths)
        # Prioritize contenders for the maximum; the current worst can change.
        ships = np.argsort(-score.costs)[:2]
        changed = False
        for ship in ships:
            p = paths[ship]
            if len(p) < 3:
                continue
            starts = [(a, n) for n in (2, 3, 4, 5, 6) for a in range(len(p)-n+1)]
            solver.rng.shuffle(starts)
            for a, n in starts:
                if time.monotonic() >= deadline:
                    return
                paths = to_paths(solver.best_x, net)
                p = paths[ship]
                b = a+n
                if b > len(p):
                    continue
                end = int(p[b]) if b < len(p) else g.destination
                src = p[a:b]
                dst = np.r_[p[a+1:b], end].astype(np.int32)
                means, var = net.values(src, dst)
                old_m = float(np.sum(means, dtype=np.float64))
                old_v = float(np.sum(var, dtype=np.float64))
                # Recompute the real feasible arrival interval after every move.
                score = solver.proxy.score(paths)
                others = np.delete(score.arrival, ship)
                lo = old_m + float(others.max()) - g.window - float(score.arrival[ship]) + .00006
                hi = old_m + float(others.min()) + g.window - float(score.arrival[ship]) - .00006
                if lo > hi:
                    continue
                occ = solver.occupancy(solver.best_x)
                # Retain every external node and all fixed parts of this path.
                for node in src[1:]:
                    occ[node] -= 1
                blocked = occ > 0
                blocked[g.destination] = True
                max_hops = min(6, n+1, g.jump_limit-len(p)+n)
                direction = 1. if g.delays[ship] < np.mean(score.arrival) else -1.
                price = float(solver.rng.choice([.04, .075, .12, .18]))
                bridge = _repair(g.offsets, g.targets, g.means, g.variances, edge_order,
                                 int(p[a]), end, blocked, lo, hi,
                                 max_hops, old_v-1e-9, direction, price, 10000)
                if not len(bridge):
                    continue
                revised = np.r_[p[:a], bridge, p[b:]]
                proposal = list(paths)
                proposal[ship] = revised
                if solver.evaluate(to_chromosome(proposal, net), 'ALNS: short directed bridge repair'):
                    changed = True
            if time.monotonic() >= deadline:
                return
        if solver.log:
            print(f'Bridge sweep {sweep}: best={solver.best:.9f}, changed={changed}', flush=True)
        if not changed:
            break
