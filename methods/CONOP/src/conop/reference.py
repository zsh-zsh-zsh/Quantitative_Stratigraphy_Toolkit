"""Independent pure-Python reference implementation of the CONOP scoring model.

This module is intentionally simple (not performance oriented) and is used only
for validation of the compiled C++ core.
"""
from __future__ import annotations

from math import inf

import numpy as np


def constraint_edges(inst) -> list[tuple[int, int]]:
    """Bipartite precedence edges FAD(k) -> LAD(i) implied by local ranges."""
    T = inst.T
    edges = set()
    for k in range(T):
        edges.add((2 * k, 2 * k + 1))
    for s in range(inst.S):
        for k in range(T):
            if inst.lb[k, s] < 0:
                continue
            for i in range(T):
                if inst.lb[i, s] < 0:
                    continue
                if inst.lt[i, s] > inst.lb[k, s]:
                    edges.add((2 * k, 2 * i + 1))
    return sorted(edges)


def is_feasible(inst, seq, edges=None) -> bool:
    edges = constraint_edges(inst) if edges is None else edges
    pos = np.empty(inst.M, dtype=np.int32)
    for p, e in enumerate(seq):
        pos[e] = p
    return all(pos[a] < pos[b] for a, b in edges)


def pava_section(events, base_h, top_h, xvals):
    """Solve the per-section minimum total extension problem exactly.

    Parameters
    ----------
    events : list[int] event ids (2i=FAD, 2i+1=LAD) present in the section, in
        global sequence order.
    base_h, top_h : dict mapping taxon index -> observed horizon index.
    xvals : sequence giving the coordinate x of each horizon in the section.

    Returns (cost, adjusted_horizon_per_local_event, feasible).
    """
    # block = [nF, nL, sumB, sumT, L, U, mx, hL, hU, size]
    stack = []
    for e in events:
        taxon = e // 2
        if e % 2 == 0:
            b_h = base_h[taxon]
            b = float(xvals[b_h])
            stack.append([1, 0, b, 0.0, -inf, b, b, -1, int(b_h), 1])
        else:
            t_h = top_h[taxon]
            t = float(xvals[t_h])
            stack.append([0, 1, 0.0, t, t, inf, t, int(t_h), -1, 1])
        while len(stack) >= 2 and stack[-2][6] > stack[-1][6]:
            b2 = stack.pop()
            b1 = stack.pop()
            nF = b1[0] + b2[0]
            nL = b1[1] + b2[1]
            sumB = b1[2] + b2[2]
            sumT = b1[3] + b2[3]
            if b1[4] >= b2[4]:
                L, hL = b1[4], b1[7]
            else:
                L, hL = b2[4], b2[7]
            if b1[5] <= b2[5]:
                U, hU = b1[5], b1[8]
            else:
                U, hU = b2[5], b2[8]
            if L > U:
                return inf, None, False
            mx = L if nL > nF else U
            stack.append([nF, nL, sumB, sumT, L, U, mx, hL, hU, b1[9] + b2[9]])
    cost = 0.0
    adj = []
    for blk in stack:
        nF, nL, sumB, sumT, L, U, mx, hL, hU, size = blk
        cost += sumB - sumT + (nL - nF) * mx
        hs = hL if nL > nF else hU
        adj.extend([hs] * size)
    if abs(cost) < 1e-9:
        cost = 0.0
    return cost, adj, True


def reference_evaluate(inst, seq):
    """Pure-Python exact evaluation; returns dict like core.evaluate."""
    seq = [int(e) for e in seq]
    if len(seq) != inst.M or sorted(seq) != list(range(inst.M)):
        raise ValueError("not a permutation")
    edges = constraint_edges(inst)
    if not is_feasible(inst, seq, edges):
        return {
            "feasible": False,
            "total": inf,
            "section_cost": np.full(inst.S, inf),
            "adj_lb": np.full((inst.T, inst.S), -1, dtype=np.int32),
            "adj_lt": np.full((inst.T, inst.S), -1, dtype=np.int32),
        }
    adj_lb = np.full((inst.T, inst.S), -1, dtype=np.int32)
    adj_lt = np.full((inst.T, inst.S), -1, dtype=np.int32)
    sec_cost = np.zeros(inst.S, dtype=np.float64)
    total = 0.0
    for s in range(inst.S):
        taxa_s = [t for t in range(inst.T) if inst.lb[t, s] >= 0]
        present = set(taxa_s)
        base_h = {t: int(inst.lb[t, s]) for t in taxa_s}
        top_h = {t: int(inst.lt[t, s]) for t in taxa_s}
        xvals = inst.x[inst.xoff[s]:inst.xoff[s + 1]]
        events = [e for e in seq if (e // 2) in present]
        c, adj, ok = pava_section(events, base_h, top_h, xvals)
        if not ok:
            return {
                "feasible": False,
                "total": inf,
                "section_cost": np.full(inst.S, inf),
                "adj_lb": np.full((inst.T, inst.S), -1, dtype=np.int32),
                "adj_lt": np.full((inst.T, inst.S), -1, dtype=np.int32),
            }
        sec_cost[s] = c
        total += c
        for e, hs in zip(events, adj):
            t = e // 2
            if e % 2 == 0:
                adj_lb[t, s] = hs
            else:
                adj_lt[t, s] = hs
    return {
        "feasible": True,
        "total": float(total),
        "section_cost": sec_cost,
        "adj_lb": adj_lb,
        "adj_lt": adj_lt,
    }


def extension_cost_from_adjusted(inst, adj_lb, adj_lt):
    """Recompute total extension cost from adjusted local horizons."""
    sec_cost = np.zeros(inst.S, dtype=np.float64)
    for s in range(inst.S):
        xvals = inst.x[inst.xoff[s]:inst.xoff[s + 1]]
        for t in range(inst.T):
            if inst.lb[t, s] < 0:
                continue
            b = int(inst.lb[t, s])
            tp = int(inst.lt[t, s])
            ab = int(adj_lb[t, s])
            at = int(adj_lt[t, s])
            if ab < 0 or at < 0:
                raise ValueError("missing adjusted horizon")
            sec_cost[s] += float(xvals[b] - xvals[ab]) + float(xvals[at] - xvals[tp])
    return sec_cost
