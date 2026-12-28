"""AEO (appearance event ordination, Alroy 1994) core implementation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from aeo_data import MethodData


def build_fl_matrix(md: MethodData) -> np.ndarray:
    """Known F/L matrix K[i, j] = 1 iff FAE_i < LAE_j can be inferred.

    Inferred when base_horizon(i, s) <= top_horizon(j, s) in any shared section,
    which covers co-occurrence and superposition in the same section. Self
    relations K[i, i] = 1 hold by definition for retained taxa.
    """
    T, S = md.T, md.S
    K = np.zeros((T, T), dtype=bool)
    present = md.base >= 0
    for s in range(S):
        pres = np.nonzero(present[:, s])[0]
        if len(pres) == 0:
            continue
        b = md.base[pres, s]
        t = md.top[pres, s]
        cond = b[:, None] <= t[None, :]
        K[np.ix_(pres, pres)] |= cond
    np.fill_diagonal(K, True)
    return K


def _mean_normalized_top(md: MethodData) -> np.ndarray:
    hmax = md.horizons.groupby("section_index")["local_h"].max().to_dict()
    out = np.zeros(md.T, dtype=float)
    for i in range(md.T):
        vals = []
        for s in range(md.S):
            if md.base[i, s] >= 0:
                vals.append(md.top[i, s] / max(1, int(hmax.get(s, 1))))
        out[i] = float(np.mean(vals)) if vals else 0.0
    return out


def _ca_first_axis(X: np.ndarray, mean_top: np.ndarray) -> np.ndarray:
    """First CA axis of a nonnegative taxon table, oriented by mean local top."""
    T = X.shape[0]
    total = X.sum()
    if total <= 0 or T < 2:
        return np.full(T, 0.5)
    P = X / total
    r = P.sum(axis=1)
    c = P.sum(axis=0)
    keep_r = r > 0
    keep_c = c > 0
    if keep_r.sum() < 2 or keep_c.sum() < 2:
        return np.full(T, 0.5)
    Pk = P[np.ix_(keep_r, keep_c)]
    rk = r[keep_r]
    ck = c[keep_c]
    S = (Pk - np.outer(rk, ck)) / np.sqrt(np.outer(rk, ck))
    U, sv, Vt = np.linalg.svd(S, full_matrices=False)
    row_scores = np.zeros(T, dtype=float)
    if len(sv) > 0:
        sc = U[:, 0] / np.sqrt(rk)
        row_scores[keep_r] = sc
    if np.std(row_scores) > 0 and np.std(mean_top) > 0 and np.corrcoef(row_scores, mean_top)[0, 1] < 0:
        row_scores = -row_scores
    lo, hi = row_scores.min(), row_scores.max()
    if hi > lo:
        row_scores = (row_scores - lo) / (hi - lo)
    else:
        row_scores[:] = 0.5
    return row_scores


def _conjunction_matrix(md: MethodData) -> np.ndarray:
    """Taxon x taxon conjunction counts (shared horizons, diagonal = occurrences)."""
    X = md.presence.astype(float)  # [H, T]
    return X.T @ X


def _ca_initial_scores(md: MethodData) -> np.ndarray:
    """Default CA initial scores: first axis of the taxon x horizon incidence matrix."""
    return _ca_first_axis(md.presence.T.astype(float), _mean_normalized_top(md))


def _ca_conjunction_scores(md: MethodData) -> np.ndarray:
    """CA first axis of the raw conjunction matrix (taxon x taxon shared horizons)."""
    return _ca_first_axis(_conjunction_matrix(md), _mean_normalized_top(md))


def _rescale01(v: np.ndarray) -> np.ndarray:
    lo, hi = float(v.min()), float(v.max())
    if hi > lo:
        return (v - lo) / (hi - lo)
    return np.full_like(v, 0.5)


@dataclass
class AEOConfig:
    init: str = "ca"          # "ca", "ca_conjunction", "uniform", or "position"
    tol: float = 1e-4
    max_iter: int = 1500
    cycle_tol: float = 1e-8
    cycle_lookback: int = 300
    stop_on_cycle: bool = True


def _initial_scores(md: MethodData, init: str) -> np.ndarray:
    if init == "position":
        return _rescale01(_mean_normalized_top(md))
    if init == "uniform":
        return np.linspace(0.0, 1.0, md.T)
    if init == "ca_conjunction":
        return _ca_conjunction_scores(md)
    return _ca_initial_scores(md)


def _score_step(Kf: np.ndarray, lae: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Step C-D: FAE scores from LAE scores and known/implied F/L statements.
    inc_c = np.maximum(Kf, (lae[:, None] < lae[None, :]).astype(float))
    fae = _rescale01((inc_c * lae[None, :]).sum(axis=1) / np.maximum(inc_c.sum(axis=1), 1.0))
    # Step F-G: LAE scores from the new FAE scores.
    inc_f = np.maximum(Kf.T, (fae[None, :] < fae[:, None]).astype(float))
    lae_new = _rescale01((inc_f * fae[None, :]).sum(axis=1) / np.maximum(inc_f.sum(axis=1), 1.0))
    return fae, lae_new


def simultaneous_runs(sequence: list[tuple[str, int]]) -> list[dict[str, Any]]:
    """Group runs of consecutive FAEs or LAEs as simultaneous (Alroy 1994, Fig. 6 text).

    Within a run the FAE run takes the highest event number (run end) and the
    LAE run takes the lowest event number (run start), using 0-based sequence
    positions.
    """
    runs: list[dict[str, Any]] = []
    i = 0
    n = len(sequence)
    while i < n:
        typ = sequence[i][0]
        j = i
        while j + 1 < n and sequence[j + 1][0] == typ:
            j += 1
        runs.append({
            "run_id": len(runs), "event_type": typ,
            "start_position": i, "end_position": j, "run_length": j - i + 1,
            "simultaneous_position": j if typ == "FAD" else i,
        })
        i = j + 1
    return runs


def run_aeo(md: MethodData, K: np.ndarray, cfg: AEOConfig | None = None) -> dict[str, Any]:
    if cfg is None:
        cfg = AEOConfig()
    T = md.T
    Kf = K.astype(float)
    init_scores = _initial_scores(md, cfg.init)
    lae = init_scores.copy()
    fae = init_scores.copy()
    trace: list[dict[str, Any]] = []
    history: list[tuple[np.ndarray, np.ndarray, float]] = []
    converged = False
    stop_reason = "max_iter"
    cycle_start: int | None = None
    cycle_period: int | None = None
    n_iter = 0
    last_delta = 0.0
    for it in range(1, cfg.max_iter + 1):
        n_iter = it
        lae_prev = lae.copy()
        fae_prev = fae.copy()
        fae, lae = _score_step(Kf, lae)
        delta = max(float(np.max(np.abs(lae - lae_prev))), float(np.max(np.abs(fae - fae_prev))))
        last_delta = delta
        order_prev = np.lexsort((np.arange(T), lae_prev))
        order_now = np.lexsort((np.arange(T), lae))
        trace.append({
            "iteration": it, "max_delta": delta,
            "mean_fae": float(fae.mean()), "mean_lae": float(lae.mean()),
            "order_changes_lae": int(np.sum(order_prev != order_now)),
        })
        history.append((fae.copy(), lae.copy(), delta))
        if delta < cfg.tol:
            converged = True
            stop_reason = "tolerance"
            break
        state = np.concatenate([fae, lae])
        if cfg.stop_on_cycle:
            lo = max(0, it - 1 - cfg.cycle_lookback)
            match_k = None
            for k in range(lo, it - 1):
                old = np.concatenate([history[k][0], history[k][1]])
                if float(np.max(np.abs(old - state))) < cfg.cycle_tol:
                    match_k = k
                    break
            if match_k is not None:
                # history[k] is iteration k+1; the repeated state at iteration it closes the cycle
                cycle_start = match_k + 1
                cycle_period = it - (match_k + 1)
                stop_reason = "cycle"
                break

    if stop_reason == "cycle" and cycle_start is not None and cycle_period:
        cyc = history[cycle_start - 1: cycle_start - 1 + cycle_period]
        fae = np.mean([x[0] for x in cyc], axis=0)
        lae = np.mean([x[1] for x in cyc], axis=0)
        cycle_max_delta = max(x[2] for x in cyc)
    elif stop_reason == "max_iter":
        window = min(50, max(1, n_iter // 2))
        cyc = history[-window:]
        fae = np.mean([x[0] for x in cyc], axis=0)
        lae = np.mean([x[1] for x in cyc], axis=0)
        cycle_max_delta = max(x[2] for x in cyc)
    else:
        cycle_max_delta = last_delta

    # Step I: scan known F/L matrix in ascending LAE score order.
    lae_order = np.lexsort((np.arange(T), lae))
    added_f = np.zeros(T, dtype=bool)
    sequence: list[tuple[str, int]] = []
    for j in lae_order:
        to_add = np.nonzero(K[:, j] & ~added_f)[0]
        to_add = to_add[np.lexsort((to_add, fae[to_add]))]
        for i in to_add:
            added_f[i] = True
            sequence.append(("FAD", int(i)))
        sequence.append(("LAD", int(j)))
    if len(sequence) != 2 * T or not added_f.all():
        raise RuntimeError("AEO scanning did not emit all appearance events")

    event_pos = np.empty(2 * T, dtype=np.int32)
    for pos, (typ, i) in enumerate(sequence):
        eid = 2 * i + (0 if typ == "FAD" else 1)
        event_pos[eid] = pos
    fad_pos = event_pos[0::2]
    lad_pos = event_pos[1::2]

    implied_total = int(np.sum(fad_pos[:, None] < lad_pos[None, :]))
    known_total = int(K.sum())
    known_nonself = int(K.sum() - T)
    unknown_implied = int(implied_total - known_total)
    implied_nonself = int(implied_total - T)
    unknown_implied_nonself = int(implied_nonself - known_nonself)
    violations = int(np.sum(K & ~(fad_pos[:, None] < lad_pos[None, :])))
    if violations != 0:
        raise RuntimeError(f"AEO final sequence violates {violations} known F/L statements")
    runs = simultaneous_runs(sequence)
    run_pos_by_position = np.empty(2 * T, dtype=np.int32)
    for run in runs:
        for p in range(run["start_position"], run["end_position"] + 1):
            run_pos_by_position[p] = run["simultaneous_position"]

    fae_rank = np.empty(T, dtype=int)
    lae_rank = np.empty(T, dtype=int)
    fae_rank[np.argsort(fae, kind="stable")] = np.arange(T)
    lae_rank[np.argsort(lae, kind="stable")] = np.arange(T)
    return {
        "initial_scores": init_scores,
        "initial_LAE_scores": init_scores,
        "FAE_scores": fae, "LAE_scores": lae,
        "fae_rank": fae_rank, "lae_rank": lae_rank,
        "trace": trace, "converged": converged, "n_iter": n_iter,
        "stop_reason": stop_reason, "cycle_start": cycle_start, "cycle_period": cycle_period,
        "last_max_delta": last_delta, "cycle_max_delta": cycle_max_delta,
        "sequence": sequence, "event_pos": event_pos, "fad_pos": fad_pos, "lad_pos": lad_pos,
        "simultaneous_runs": runs,
        "simultaneous_pos_by_position": run_pos_by_position,
        "K": K, "known_total": known_total, "known_nonself": known_nonself,
        "implied_total": implied_total, "implied_nonself": implied_nonself,
        "unknown_implied": unknown_implied, "unknown_implied_nonself": unknown_implied_nonself,
        "violations": violations,
        "known_fraction": (known_total / implied_total) if implied_total else None,
        "known_fraction_nonself": (known_nonself / implied_nonself) if implied_nonself else None,
    }
