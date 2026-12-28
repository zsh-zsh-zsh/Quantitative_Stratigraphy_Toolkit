"""RASC core: superposition frequencies, ranked optimum sequence, probit scaling, PPL residuals."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from rasc_data import MethodData


@dataclass
class RASCConfig:
    mns: int = 2
    end_alpha: float = 0.5
    end_correction: str = "jeffreys"
    weight_mode: str = "probit_inv_var"
    max_moves: int = 20000
    ppl_degree: int = 1
    scaling_method: str = "eq2"
    eq2_neighbor_margin: int = 5
    eq2_tie_tol: float = 1e-12


def build_event_levels(md: MethodData, mns: int = 2,
                       unique_taxa: list[str] | None = None
                       ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Build FO/LO events and their local horizon levels per section.

    Returns (events_df, levels[S, E], taxon_selected_mask[T]). FAD = lowest local
    horizon (base), LAD = highest local horizon (top). Event ids keep the shared
    2*t (FAD) / 2*t+1 (LAD) convention of the other methods. ``unique_taxa``
    optionally adds up to 20 rare taxa occurring in fewer than ``mns`` sections
    (RASC "unique events", Agterberg et al. 2013, Section 4).
    """
    S, T = md.S, md.T
    present_counts = (md.base >= 0).sum(axis=1)
    selected_mask = present_counts >= int(mns)
    if unique_taxa:
        uniq = [str(x) for x in unique_taxa]
        if len(uniq) > 20:
            raise ValueError("RASC supports at most 20 unique events")
        lookup = {name: i for i, name in enumerate(md.taxa)}
        missing = [name for name in uniq if name not in lookup]
        if missing:
            raise ValueError(f"Unknown unique_taxa: {missing}")
        for name in uniq:
            selected_mask[lookup[name]] = True
    selected = np.nonzero(selected_mask)[0]
    rows = []
    levels_cols = []
    for t in selected:
        for typ, eid, arr in (("FAD", 2 * int(t), md.base), ("LAD", 2 * int(t) + 1, md.top)):
            rows.append({
                "event_index": len(rows), "event_id": int(eid), "taxon_index": int(t),
                "taxon": md.taxa[int(t)], "event_type": typ,
                "n_sections_present": int(present_counts[int(t)]),
            })
            levels_cols.append(arr[int(t), :].copy())
    events_df = pd.DataFrame(rows)
    if len(levels_cols) == 0:
        levels = np.zeros((S, 0), dtype=np.int32)
    else:
        levels = np.stack(levels_cols, axis=1).astype(np.int32)  # [S, E]
    return events_df, levels, selected_mask


def superposition_matrix(levels: np.ndarray) -> np.ndarray:
    """Doubled superpositional frequency matrix F2[i, j] = 2 * f_ij.

    f_ij counts sections where event i is observed above event j (higher local
    horizon = younger). Coincident events at the same local horizon score 0.5
    each, hence +1 in F2 for both directions. Pairs are unweighted by sampling
    density; n_ij = (F2[i,j] + F2[j,i]) // 2 is the number of shared sections.
    """
    S, E = levels.shape
    F2 = np.zeros((E, E), dtype=np.int64)
    for s in range(S):
        lvl = levels[s]
        obs = np.nonzero(lvl >= 0)[0]
        if len(obs) < 2:
            continue
        lv = lvl[obs]
        above = lv[:, None] > lv[None, :]
        tie = lv[:, None] == lv[None, :]
        np.fill_diagonal(tie, False)
        block = 2 * above.astype(np.int64) + tie.astype(np.int64)
        F2[np.ix_(obs, obs)] += block
    np.fill_diagonal(F2, 0)
    return F2


def pair_sample_sizes(F2: np.ndarray) -> np.ndarray:
    return (F2 + F2.T) // 2


def order_stats(F2: np.ndarray, order: list[int] | np.ndarray) -> dict[str, Any]:
    """Agreement statistics for an oldest -> youngest event order."""
    order = np.asarray(order, dtype=np.int64)
    M = F2[np.ix_(order, order)]
    lower = np.tril(M, -1)  # rows younger (b) vs columns older (a): satisfied counts
    upper = np.triu(M, 1)   # rows older vs columns younger: opposite counts
    lower_aligned = lower.T  # same [a,b] positions as upper, value M[b,a]
    sat = int(lower.sum())
    tot = int(lower.sum() + upper.sum())
    gap = upper - lower_aligned
    violated = int(np.sum(lower_aligned < upper))
    return {
        "n_events": int(len(order)),
        "satisfied_f2": sat,
        "total_f2": tot,
        "agreement_fraction": (sat / tot) if tot else None,
        "violated_pairs": violated,
        "weighted_violation_gap_f2": int(np.sum(np.maximum(gap, 0))),
        "violated_pair_fraction": (violated / (len(order) * (len(order) - 1) / 2)) if len(order) > 1 else None,
    }


def _best_insertion_for_event(G: np.ndarray, order: list[int], p: int) -> tuple[float, int]:
    """Return (best_delta2, best_position) for moving order[p] elsewhere."""
    n = len(order)
    x = order[p]
    vals = G[x, np.asarray(order, dtype=np.int64)]
    best_delta = 0.0
    best_q = p
    if p + 1 < n:
        right = np.cumsum(vals[p + 1:])
        j = int(np.argmax(right))
        if float(right[j]) > best_delta + 1e-9:
            best_delta = float(right[j])
            best_q = p + 1 + j
    if p > 0:
        left = -np.cumsum(vals[p - 1::-1])
        j = int(np.argmax(left))
        if float(left[j]) > best_delta + 1e-9:
            best_delta = float(left[j])
            best_q = p - 1 - j
    return best_delta, best_q


def improve_ranking(F2: np.ndarray, initial_order: list[int] | np.ndarray,
                    max_moves: int = 20000) -> tuple[list[int], list[dict[str, Any]]]:
    """Deterministic insertion local search maximizing pairwise agreement.

    Event indices follow FAD=2t, LAD=2t+1. When a taxon's FAD and LAD have
    symmetric (tied) superposition counts, a tiny secondary preference keeps
    FAD older than LAD without changing the primary doubled-count objective.
    """
    G = (F2 - F2.T).astype(float)
    eps = 1e-3
    for t in range(F2.shape[0] // 2):
        fad, lad = 2 * t, 2 * t + 1
        if G[lad, fad] == 0.0 and G[fad, lad] == 0.0:
            G[lad, fad] = eps
    G_int = F2 - F2.T
    order = [int(x) for x in initial_order]
    n = len(order)
    trace: list[dict[str, Any]] = []
    moves = 0
    while True:
        moved = False
        p = 0
        while p < n and moves < max_moves:
            delta, q = _best_insertion_for_event(G, order, p)
            if delta > 1e-9:
                x = order.pop(p)
                order.insert(q, x)
                moves += 1
                moved = True
                if q > p:
                    primary = int(np.sum(G_int[x, np.asarray(order[p:q], dtype=np.int64)]))
                else:
                    primary = -int(np.sum(G_int[x, np.asarray(order[q + 1:p + 1], dtype=np.int64)]))
                trace.append({"move": moves, "event_index": int(x), "from_pos": int(p),
                              "to_pos": int(q), "delta_f2": int(primary)})
                # continue scanning from the earlier of old/new position
                p = max(0, min(p, q) - 1)
            else:
                p += 1
        if not moved or moves >= max_moves:
            break
    return order, trace


def ranked_optimum_sequence(F2: np.ndarray, cfg: RASCConfig | None = None
                            ) -> dict[str, Any]:
    if cfg is None:
        cfg = RASCConfig()
    E = F2.shape[0]
    net = F2.sum(axis=1) - F2.sum(axis=0)
    init_order = np.lexsort((np.arange(E), net)).tolist()  # ascending net: older first
    init_stats = order_stats(F2, init_order)
    order, trace = improve_ranking(F2, init_order, max_moves=cfg.max_moves)
    final_stats = order_stats(F2, order)
    pos = np.empty(E, dtype=np.int64)
    pos[np.asarray(order)] = np.arange(E, dtype=np.int64)
    return {
        "order": order, "ranked_position": pos, "initial_order": init_order,
        "initial_stats": init_stats, "final_stats": final_stats,
        "trace": trace, "n_moves": len(trace),
    }


def _connected_components(E: int, ii: np.ndarray, jj: np.ndarray) -> list[np.ndarray]:
    parent = list(range(E))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b in zip(ii.tolist(), jj.tolist()):
        union(int(a), int(b))
    groups: dict[int, list[int]] = {}
    for i in range(E):
        groups.setdefault(find(i), []).append(i)
    return [np.asarray(g, dtype=np.int64) for g in groups.values()]


def _event_weight_factors(event_weights: np.ndarray | None, I: np.ndarray,
                          J: np.ndarray, E: int) -> np.ndarray | None:
    if event_weights is None:
        return None
    ew = np.asarray(event_weights, dtype=float)
    if ew.shape != (E,):
        raise ValueError(f"event_weights must have length {E}")
    if not np.all(np.isfinite(ew)) or np.any(ew <= 0.0):
        raise ValueError("event_weights must be finite and > 0")
    if len(I) == 0:
        return np.zeros(0, dtype=float)
    return np.maximum(ew[I], ew[J])


def _solve_position_wls(E: int, I: np.ndarray, J: np.ndarray,
                        d: np.ndarray, w: np.ndarray
                        ) -> tuple[np.ndarray, list[np.ndarray]]:
    L = np.zeros((E, E), dtype=float)
    b = np.zeros(E, dtype=float)
    np.add.at(L, (I, I), w)
    np.add.at(L, (J, J), w)
    np.add.at(L, (I, J), -w)
    np.add.at(L, (J, I), -w)
    np.add.at(b, I, w * d)
    np.add.at(b, J, -w * d)
    comps = _connected_components(E, I, J)
    x = np.zeros(E, dtype=float)
    for comp in comps:
        if len(comp) == 1:
            x[comp] = 0.0
            continue
        Lc = L[np.ix_(comp, comp)]
        bc = b[comp]
        k = len(comp)
        A = Lc + np.ones((k, k), dtype=float) / k
        try:
            xc = np.linalg.solve(A, bc)
        except np.linalg.LinAlgError:
            xc = np.linalg.lstsq(Lc, bc, rcond=None)[0]
        xc = xc - xc.mean()
        x[comp] = xc
    return x, comps


def _empty_scaling_result(E: int, a_eff: float, mode: str, weight_mode: str,
                          scaling_method: str, event_weights_applied: bool) -> dict[str, Any]:
    return {
        "position": np.zeros(E), "n_pairs": 0, "components": 1,
        "alpha": float(a_eff), "end_correction": mode, "weight_mode": weight_mode,
        "p_min": None, "p_max": None, "d_min": None, "d_max": None,
        "total_weight": 0.0, "scaling_method": scaling_method,
        "event_weights_applied": bool(event_weights_applied),
        "pair_weight_factor_min": None, "pair_weight_factor_max": None,
    }


def probit_scale(F2: np.ndarray, alpha: float = 0.5,
                 weight_mode: str = "probit_inv_var",
                 end_correction: str = "jeffreys",
                 event_weights: np.ndarray | None = None) -> dict[str, Any]:
    """Estimate relative event positions from probit-transformed relative frequencies.

    For each pair with n_ij > 0, p_ij depends on ``end_correction``:
      - "jeffreys" (default): p_ij = (f_ij + alpha) / (n_ij + 2 alpha)
      - "laplace": p_ij = (f_ij + 1) / (n_ij + 2)
      - "none": p_ij = f_ij / n_ij; pairs with f_ij in {0, n_ij} give
        D_ij = +/-inf (paper Eq. 1) and are skipped.
    Then d_ij = Phi^{-1}(p_ij) and event positions X solve the weighted
    least-squares system X_i - X_j ~ d_ij over all remaining pairs
    simultaneously (the least-squares analogue of Agterberg et al.'s Eq. 2,
    which uses all other events k to estimate D_ij; see probit_scale_eq2 for
    the optional Eq. 2 implementation). Position increases toward
    younger / stratigraphically higher events (oldest -> youngest).
    Optional ``event_weights`` (one positive value per event, default 1)
    multiply each pair's WLS weight by max(w_i, w_j), so marker events exert
    stronger control during scaling; ranking is unaffected.
    """
    E = F2.shape[0]
    I, J = np.triu_indices(E, 1)
    n_shared = pair_sample_sizes(F2)[I, J].astype(float)
    mask = n_shared > 0
    I, J = I[mask], J[mask]
    n_shared = n_shared[mask]
    f_ij = F2[I, J].astype(float) / 2.0
    mode = str(end_correction).lower()
    if mode in ("jeffreys", "half", "alpha"):
        a_eff = float(alpha)
        p = (f_ij + a_eff) / (n_shared + 2.0 * a_eff)
    elif mode == "laplace":
        a_eff = 1.0
        p = (f_ij + 1.0) / (n_shared + 2.0)
    elif mode == "none":
        a_eff = 0.0
        p = f_ij / n_shared
        finite = (p > 0.0) & (p < 1.0)
        I, J, n_shared, f_ij, p = I[finite], J[finite], n_shared[finite], f_ij[finite], p[finite]
    else:
        raise ValueError(f"Unknown end_correction: {end_correction}")
    factor = _event_weight_factors(event_weights, I, J, E)
    if len(I) == 0:
        return _empty_scaling_result(E, a_eff, mode, weight_mode, "wls", event_weights is not None)
    z = norm.ppf(p)
    if weight_mode == "n":
        w = n_shared.copy()
    elif weight_mode == "equal":
        w = np.ones_like(n_shared)
    else:
        pdf = norm.pdf(z)
        w = n_shared * (pdf ** 2) / np.maximum(p * (1.0 - p), 1e-12)
        bad = ~np.isfinite(w) | (w <= 0)
        w[bad] = n_shared[bad]
    if factor is not None:
        w = w * factor
    x, comps = _solve_position_wls(E, I, J, z, w)
    return {
        "position": x, "n_pairs": int(len(I)), "components": len(comps),
        "alpha": float(a_eff), "end_correction": mode, "weight_mode": weight_mode,
        "p_min": float(p.min()), "p_max": float(p.max()),
        "d_min": float(z.min()), "d_max": float(z.max()),
        "total_weight": float(w.sum()),
        "n_shared_min": int(n_shared.min()), "n_shared_max": int(n_shared.max()),
        "scaling_method": "wls",
        "event_weights_applied": factor is not None,
        "pair_weight_factor_min": float(factor.min()) if factor is not None and len(factor) else None,
        "pair_weight_factor_max": float(factor.max()) if factor is not None and len(factor) else None,
    }


def probit_scale_eq2(F2: np.ndarray, ranked_position: np.ndarray | list[int],
                     alpha: float = 0.5, weight_mode: str = "probit_inv_var",
                     end_correction: str = "jeffreys",
                     neighbor_margin: int = 5, tie_tol: float = 1e-12,
                     event_weights: np.ndarray | None = None) -> dict[str, Any]:
    """Operationalize Agterberg et al. (2013) Eq. (2) for scaling (default).

    The paper states P(D_ij > 0) = P(D_ij:k > 0) * Phi(Delta_ij), with
    D_ij:k = D_ik - D_jk and k an event near the pair, but gives no explicit
    neighbourhood or closed-form procedure. Self-chosen deterministic rules:
      * p_ij is the directed end-corrected relative frequency (Eq. 1 probit
        z_ij = Phi^{-1}(p_ij)) for every observable ordered pair.
      * Candidate helpers k are events whose ranked optimum sequence positions
        lie between the pair's positions expanded by ``neighbor_margin``
        (inclusive), excluding i and j, and for which both z_ik and z_jk are
        finite; only the ranked sequence defines "vicinity".
      * q_ij = P_hat(D_ij:k > 0) is the plain mean over candidate k of
        1[z_ik - z_jk > tie_tol], 0.5 for |z_ik - z_jk| <= tie_tol, else 0.
      * Eq. (2) gives Phi(Delta_ij) = p_ij / q_ij; Delta_ij = Phi^{-1}(p_ij / q_ij)
        when q_ij > 0, 0 < p_ij / q_ij < 1, and the adjusted distance keeps the
        sign of the direct Eq. (1) distance (ratio above/below 0.5 when z_ij
        above/below 0; p_ij = 0.5 is not adjusted). Otherwise the pair falls
        back to z_ij and the reason is counted. This guard prevents Eq. (2)
        from reversing an observed pairwise majority merely because q_ij < 1.
      * Positions solve the weighted least-squares system X_i - X_j ~ Delta_ij
        using the same pair weights as probit_scale (base weight from the
        direct p_ij, times max(w_i, w_j) when event_weights are supplied).
      * Taxon range guard: FAD/LAD are event indices 2t/2t+1 and satisfy local
        FAD <= LAD in every section. If an Eq. (2) solution places a taxon's
        LAD below its FAD they are collapsed to their midpoint (scaled_order
        then puts FAD first by event index); the count is reported.
    """
    E = F2.shape[0]
    ranked = np.asarray(ranked_position, dtype=np.int64)
    if ranked.shape != (E,) or sorted(ranked.tolist()) != list(range(E)):
        raise ValueError("ranked_position must be a permutation of 0..E-1")
    margin = int(neighbor_margin)
    if margin < 0:
        raise ValueError("eq2_neighbor_margin must be >= 0")
    tie_tol = float(tie_tol)
    if tie_tol < 0:
        raise ValueError("eq2_tie_tol must be >= 0")
    mode = str(end_correction).lower()
    if mode in ("jeffreys", "half", "alpha"):
        a_eff = float(alpha)
        add_f, add_n = a_eff, 2.0 * a_eff
    elif mode == "laplace":
        a_eff = 1.0
        add_f, add_n = 1.0, 2.0
    elif mode == "none":
        a_eff = 0.0
        add_f, add_n = 0.0, 0.0
    else:
        raise ValueError(f"Unknown end_correction: {end_correction}")
    N_int = pair_sample_sizes(F2).astype(float)
    Iu, Ju = np.triu_indices(E, 1)
    n_shared_u = N_int[Iu, Ju]
    has_pair = n_shared_u > 0
    Iu, Ju, n_shared_u = Iu[has_pair], Ju[has_pair], n_shared_u[has_pair]
    f_ij = F2[Iu, Ju].astype(float) / 2.0
    f_ji = F2[Ju, Iu].astype(float) / 2.0
    if mode == "none":
        p_ij = f_ij / n_shared_u
        p_ji = f_ji / n_shared_u
        direct_ok = (p_ij > 0.0) & (p_ij < 1.0) & (p_ji > 0.0) & (p_ji < 1.0)
    else:
        p_ij = (f_ij + add_f) / (n_shared_u + add_n)
        p_ji = (f_ji + add_f) / (n_shared_u + add_n)
        direct_ok = np.ones(len(Iu), dtype=bool)
    pmat = np.full((E, E), np.nan, dtype=float)
    pmat[Iu, Ju] = np.where(direct_ok, p_ij, np.nan)
    pmat[Ju, Iu] = np.where(direct_ok, p_ji, np.nan)
    zmat = np.full((E, E), np.nan, dtype=float)
    finite_mat = np.isfinite(pmat) & (pmat > 0.0) & (pmat < 1.0)
    zmat[finite_mat] = norm.ppf(pmat[finite_mat])
    I, J = Iu[direct_ok], Ju[direct_ok]
    n_shared = n_shared_u[direct_ok]
    p_direct = p_ij[direct_ok]
    factor = _event_weight_factors(event_weights, I, J, E)
    if len(I) == 0:
        res = _empty_scaling_result(E, a_eff, mode, weight_mode, "eq2", event_weights is not None)
        res.update({
            "direct_d_min": None, "direct_d_max": None,
            "eq2_n_used": 0, "eq2_n_fallback": 0, "eq2_fallback_reasons": {},
            "eq2_taxon_ties_collapsed": 0,
            "eq2_neighbor_margin": margin, "eq2_tie_tol": tie_tol,
            "eq2_neighbors_min": None, "eq2_neighbors_median": None, "eq2_neighbors_max": None,
            "eq2_q_min": None, "eq2_q_max": None,
            "eq2_ratio_min": None, "eq2_ratio_max": None,
            "delta_min": None, "delta_max": None,
        })
        return res
    z_direct = norm.ppf(p_direct)
    events_by_rank = np.argsort(ranked, kind="stable")
    delta = np.empty(len(I), dtype=float)
    fallback_reasons: Counter[str] = Counter()
    neighbor_counts: list[int] = []
    q_values: list[float] = []
    ratio_values: list[float] = []
    n_used = 0
    for t in range(len(I)):
        i, j = int(I[t]), int(J[t])
        ri, rj = int(ranked[i]), int(ranked[j])
        lo = max(0, min(ri, rj) - margin)
        hi = min(E - 1, max(ri, rj) + margin)
        ks = events_by_rank[lo:hi + 1]
        ks = ks[(ks != i) & (ks != j)]
        if len(ks):
            zi = zmat[i, ks]
            zj = zmat[j, ks]
            ok = np.isfinite(zi) & np.isfinite(zj)
            ks, zi, zj = ks[ok], zi[ok], zj[ok]
        neighbor_counts.append(int(len(ks)))
        if len(ks) == 0:
            delta[t] = z_direct[t]
            fallback_reasons["no_neighbor_k"] += 1
            continue
        diff = zi - zj
        q = float(np.mean(diff > tie_tol) + 0.5 * np.mean(np.abs(diff) <= tie_tol))
        q_values.append(q)
        if q <= 0.0:
            delta[t] = z_direct[t]
            fallback_reasons["q_zero"] += 1
            continue
        ratio = float(p_direct[t] / q)
        ratio_values.append(ratio)
        if not (0.0 < ratio < 1.0):
            delta[t] = z_direct[t]
            fallback_reasons["ratio_out_of_range"] += 1
            continue
        z_dir = float(z_direct[t])
        if (z_dir == 0.0 or (z_dir > 0.0 and ratio <= 0.5)
                or (z_dir < 0.0 and ratio >= 0.5)):
            delta[t] = z_direct[t]
            fallback_reasons["sign_reversal"] += 1
            continue
        delta[t] = float(norm.ppf(ratio))
        n_used += 1
    if weight_mode == "n":
        w = n_shared.copy()
    elif weight_mode == "equal":
        w = np.ones_like(n_shared)
    else:
        pdf = norm.pdf(z_direct)
        w = n_shared * (pdf ** 2) / np.maximum(p_direct * (1.0 - p_direct), 1e-12)
        bad = ~np.isfinite(w) | (w <= 0)
        w[bad] = n_shared[bad]
    if factor is not None:
        w = w * factor
    x, comps = _solve_position_wls(E, I, J, delta, w)
    n_taxon_ties = 0
    for t in range(E // 2):
        fi, li = 2 * t, 2 * t + 1
        if x[fi] > x[li]:
            mid = 0.5 * (x[fi] + x[li])
            x[fi] = mid
            x[li] = mid
            n_taxon_ties += 1
    return {
        "position": x, "n_pairs": int(len(I)), "components": len(comps),
        "alpha": float(a_eff), "end_correction": mode, "weight_mode": weight_mode,
        "p_min": float(p_direct.min()), "p_max": float(p_direct.max()),
        "d_min": float(z_direct.min()), "d_max": float(z_direct.max()),
        "direct_d_min": float(z_direct.min()), "direct_d_max": float(z_direct.max()),
        "delta_min": float(delta.min()), "delta_max": float(delta.max()),
        "total_weight": float(w.sum()),
        "n_shared_min": int(n_shared.min()), "n_shared_max": int(n_shared.max()),
        "scaling_method": "eq2",
        "eq2_n_used": int(n_used), "eq2_n_fallback": int(len(I) - n_used),
        "eq2_fallback_reasons": dict(sorted(fallback_reasons.items())),
        "eq2_taxon_ties_collapsed": int(n_taxon_ties),
        "eq2_neighbor_margin": margin, "eq2_tie_tol": tie_tol,
        "eq2_neighbors_min": int(min(neighbor_counts)),
        "eq2_neighbors_median": float(np.median(neighbor_counts)),
        "eq2_neighbors_max": int(max(neighbor_counts)),
        "eq2_q_min": float(min(q_values)) if q_values else None,
        "eq2_q_max": float(max(q_values)) if q_values else None,
        "eq2_ratio_min": float(min(ratio_values)) if ratio_values else None,
        "eq2_ratio_max": float(max(ratio_values)) if ratio_values else None,
        "event_weights_applied": factor is not None,
        "pair_weight_factor_min": float(factor.min()) if factor is not None and len(factor) else None,
        "pair_weight_factor_max": float(factor.max()) if factor is not None and len(factor) else None,
    }


def load_event_weights(path: str | Path, events_df: pd.DataFrame,
                       project_root: str | Path | None = None) -> np.ndarray:
    """Load optional per-event scaling weights for marker events.

    CSV columns (UTF-8, header required):
      taxon       required, must match a taxon among the selected RASC events
      event_type  optional: FAD, LAD, or blank/ALL for both events of the taxon
      event_id    optional: 2*t (FAD) or 2*t+1 (LAD); must agree with taxon/type
      weight      required, finite and > 0 (default for unlisted events is 1)
    Specificity order is taxon (both events) < taxon+event_type < event_id;
    duplicate entries at the same specificity are rejected. Relative paths are
    resolved against ``project_root`` (the project root in run_example.py).
    """
    p = Path(str(path)).expanduser()
    if not p.is_absolute() and project_root is not None:
        p = Path(project_root) / p
    if not p.exists():
        raise ValueError(f"event_weights_path not found: {p}")
    df = pd.read_csv(p, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    df.columns = [str(c).strip() for c in df.columns]
    if "taxon" not in df.columns:
        raise ValueError("event weights CSV must contain a 'taxon' column")
    if "weight" not in df.columns:
        raise ValueError("event weights CSV must contain a 'weight' column")
    E = len(events_df)
    weights = np.ones(E, dtype=float)
    taxon_lookup: dict[str, list[int]] = {}
    type_lookup: dict[tuple[str, str], int] = {}
    id_lookup: dict[int, int] = {}
    for _, row in events_df.iterrows():
        idx = int(row["event_index"])
        if idx < 0 or idx >= E:
            raise ValueError("events_df event_index must run 0..E-1 in row order")
        taxon = str(row["taxon"]).strip()
        taxon_lookup.setdefault(taxon, []).append(idx)
        type_lookup[(taxon, str(row["event_type"]))] = idx
        id_lookup[int(row["event_id"])] = idx
    generic: dict[str, float] = {}
    typed: dict[tuple[str, str], float] = {}
    by_id: dict[int, float] = {}
    for rno, row in df.iterrows():
        line = int(rno) + 2
        taxon = str(row.get("taxon", "")).strip()
        etype = str(row.get("event_type", "")).strip().upper()
        eid_text = str(row.get("event_id", "")).strip()
        wtxt = str(row.get("weight", "")).strip()
        if not taxon:
            raise ValueError(f"event weights CSV line {line}: missing taxon")
        if taxon not in taxon_lookup:
            raise ValueError(f"event weights CSV line {line}: taxon not among RASC events: {taxon}")
        try:
            w = float(wtxt)
        except ValueError as exc:
            raise ValueError(f"event weights CSV line {line}: invalid weight {wtxt!r}") from exc
        if not np.isfinite(w) or w <= 0.0:
            raise ValueError(f"event weights CSV line {line}: weight must be finite and > 0")
        if etype in ("", "ALL", "BOTH"):
            etype = "ALL"
        elif etype not in ("FAD", "LAD"):
            raise ValueError(f"event weights CSV line {line}: event_type must be FAD, LAD or blank")
        eid: int | None = None
        if eid_text:
            try:
                eid = int(eid_text)
            except ValueError as exc:
                raise ValueError(f"event weights CSV line {line}: invalid event_id {eid_text!r}") from exc
            if eid not in id_lookup:
                raise ValueError(f"event weights CSV line {line}: event_id {eid} not among RASC events")
            erow = events_df.iloc[id_lookup[eid]]
            if str(erow["taxon"]).strip() != taxon:
                raise ValueError(
                    f"event weights CSV line {line}: event_id {eid} belongs to {erow['taxon']}, not {taxon}")
            if etype != "ALL" and str(erow["event_type"]) != etype:
                raise ValueError(
                    f"event weights CSV line {line}: event_id {eid} is {erow['event_type']}, not {etype}")
        if eid is not None:
            if eid in by_id:
                raise ValueError(f"event weights CSV line {line}: duplicate event_id {eid}")
            by_id[eid] = w
        elif etype == "ALL":
            if taxon in generic:
                raise ValueError(f"event weights CSV line {line}: duplicate taxon-wide weight for {taxon}")
            generic[taxon] = w
        else:
            key = (taxon, etype)
            if key not in type_lookup:
                raise ValueError(f"event weights CSV line {line}: taxon {taxon} has no selected {etype} event")
            if key in typed:
                raise ValueError(f"event weights CSV line {line}: duplicate weight for {taxon} {etype}")
            typed[key] = w
    for taxon, w in generic.items():
        for idx in taxon_lookup[taxon]:
            weights[idx] = w
    for key, w in typed.items():
        weights[type_lookup[key]] = w
    for eid, w in by_id.items():
        weights[id_lookup[eid]] = w
    return weights


def scaled_order_from_positions(x: np.ndarray) -> tuple[list[int], np.ndarray]:
    """Order events by scaled position; near-equal positions tie-break by event index
    (hence FAD=2t precedes LAD=2t+1 when their scaled positions coincide numerically)."""
    E = len(x)
    order = np.lexsort((np.arange(E), np.round(x, 9))).tolist()
    pos = np.empty(E, dtype=np.int64)
    pos[np.asarray(order)] = np.arange(E, dtype=np.int64)
    return order, pos


def _kendall_distance(rank_pos: np.ndarray, scaled_order: list[int]) -> int:
    seq = rank_pos[np.asarray(scaled_order, dtype=np.int64)]
    inv = 0
    for b in range(len(seq)):
        inv += int(np.sum(seq[:b] > seq[b]))
    return inv


def ppl_analysis(levels: np.ndarray, ranked_position: np.ndarray, events_df: pd.DataFrame,
                 section_ids: list[str], scaled_position: np.ndarray,
                 horizons_per_section: list[int] | None = None,
                 degree: int = 1
                 ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Section PPL regressions, event residuals and taxon-level RASC ranges.

    Observed levels are expressed as relative section levels in [0, 1]:
    local_h / max(1, H_s - 1) where H_s is the number of horizons in the
    section, so sections with different local horizon counts are comparable.
    The PPL is the polynomial (degree 1 linear, the paper's artificial-example
    model; degree 2 quadratic, the paper's real-data example model) least-squares
    fit of relative level on ranked optimum sequence position (0 oldest), fitted
    separately per section. Residuals are observed minus predicted relative level
    (dimensionless). Taxon Min/Max/Range follow Table 4: residual at the lowest
    observed FO and at the highest observed LO, and their difference. Existing
    min_FAD_rel_level / max_LAD_rel_level / observed_range keep the observed
    relative levels; scaled_range is scaled_LAD - scaled_FAD.
    """
    S, E = levels.shape
    degree = int(degree)
    if degree not in (1, 2):
        raise ValueError("RASC ppl_degree must be 1 or 2")
    if horizons_per_section is None:
        h_per = []
        for s in range(S):
            obs = levels[s][levels[s] >= 0]
            h_per.append(int(obs.max()) + 1 if len(obs) else 1)
    else:
        h_per = [int(x) for x in horizons_per_section]
    rel = np.full((S, E), np.nan, dtype=float)
    for s in range(S):
        denom = max(1, h_per[s] - 1)
        obs = np.nonzero(levels[s] >= 0)[0]
        rel[s, obs] = levels[s, obs].astype(float) / denom
    resid = np.full((S, E), np.nan, dtype=float)
    sec_rows = []
    event_rows = []
    for s in range(S):
        obs = np.nonzero(levels[s] >= 0)[0]
        y_obs = rel[s, obs]
        x_obs = ranked_position[obs].astype(float)
        slope = intercept = r2 = np.nan
        coef = None
        if len(obs) > degree and np.ptp(x_obs) > 0:
            coef = np.polyfit(x_obs, y_obs, degree)
            pred = np.polyval(coef, x_obs)
            r = y_obs - pred
            resid[s, obs] = r
            ss_res = float(np.sum(r ** 2))
            ss_tot = float(np.sum((y_obs - y_obs.mean()) ** 2))
            r2 = (1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan
            if degree == 1:
                slope, intercept = float(coef[0]), float(coef[1])
            else:
                lin = np.polyfit(x_obs, y_obs, 1)
                slope, intercept = float(lin[0]), float(lin[1])
        else:
            pred = np.full(len(obs), np.nan)
        rs = resid[s, obs]
        rs = rs[np.isfinite(rs)]
        sec_rows.append({
            "section_index": int(s), "section_id": section_ids[s],
            "n_horizons": int(h_per[s]),
            "n_events_observed": int(len(obs)),
            "ppl_degree": int(degree),
            "ppl_slope": float(slope) if np.isfinite(slope) else np.nan,
            "ppl_intercept": float(intercept) if np.isfinite(intercept) else np.nan,
            "ppl_coef": ";".join(f"{float(c):.12g}" for c in coef) if coef is not None else "",
            "ppl_r2": float(r2) if np.isfinite(r2) else np.nan,
            "residual_sd": float(np.std(rs, ddof=1)) if len(rs) >= 2 else np.nan,
        })
        for k, e_idx in enumerate(obs):
            meta = events_df.iloc[int(e_idx)]
            event_rows.append({
                "section_index": int(s), "section_id": section_ids[s],
                "event_index": int(e_idx), "event_id": int(meta["event_id"]),
                "taxon_index": int(meta["taxon_index"]), "taxon": meta["taxon"],
                "event_type": meta["event_type"],
                "local_level": int(levels[s, e_idx]),
                "relative_level": float(y_obs[k]),
                "ranked_position": int(ranked_position[e_idx]),
                "predicted_relative_level": float(pred[k]) if np.isfinite(pred[k]) else np.nan,
                "residual": float(resid[s, e_idx]) if np.isfinite(resid[s, e_idx]) else np.nan,
            })
    section_df = pd.DataFrame(sec_rows)
    event_ppl_df = pd.DataFrame(event_rows).sort_values(
        ["section_index", "ranked_position"]).reset_index(drop=True)

    tax_rows = []
    for taxon_index, sub in events_df.groupby("taxon_index", sort=True):
        fad = sub[sub["event_type"] == "FAD"].iloc[0]
        lad = sub[sub["event_type"] == "LAD"].iloc[0]
        fi, li = int(fad["event_index"]), int(lad["event_index"])

        def _sd(col: np.ndarray) -> float:
            v = col[np.isfinite(col)]
            return float(np.std(v, ddof=1)) if len(v) >= 2 else np.nan

        rf = resid[:, fi]
        rl = resid[:, li]
        f_levels = rel[:, fi]
        f_levels = f_levels[np.isfinite(f_levels)]
        l_levels = rel[:, li]
        l_levels = l_levels[np.isfinite(l_levels)]
        min_fad = float(f_levels.min()) if len(f_levels) else np.nan
        max_lad = float(l_levels.max()) if len(l_levels) else np.nan
        observed_range = (max_lad - min_fad) if np.isfinite(min_fad) and np.isfinite(max_lad) else np.nan
        scaled_range = float(scaled_position[li] - scaled_position[fi])
        if -1e-9 < scaled_range < 0.0:
            scaled_range = 0.0

        def _resid_at_extreme(event_idx: int, take_min_level: bool) -> float:
            secs = np.nonzero(np.isfinite(rel[:, event_idx]) & np.isfinite(resid[:, event_idx]))[0]
            if len(secs) == 0:
                return np.nan
            vals = rel[secs, event_idx]
            order = np.lexsort((secs, vals if take_min_level else -vals))
            return float(resid[int(secs[order[0]]), event_idx])

        min_fo_resid = _resid_at_extreme(fi, True)
        max_lo_resid = _resid_at_extreme(li, False)
        resid_range = (max_lo_resid - min_fo_resid
                       if np.isfinite(min_fo_resid) and np.isfinite(max_lo_resid) else np.nan)
        tax_rows.append({
            "taxon_index": int(taxon_index), "taxon": fad["taxon"],
            "n_sections_present": int(fad["n_sections_present"]),
            "s_FAD": _sd(rf), "s_LAD": _sd(rl),
            "min_FO_residual": min_fo_resid, "max_LO_residual": max_lo_resid,
            "residual_range": resid_range,
            "min_FAD_rel_level": min_fad, "max_LAD_rel_level": max_lad,
            "observed_range": observed_range,
            "scaled_FAD_position": float(scaled_position[fi]),
            "scaled_LAD_position": float(scaled_position[li]),
            "scaled_range": scaled_range,
        })
    taxon_df = pd.DataFrame(tax_rows)
    return section_df, event_ppl_df, taxon_df
