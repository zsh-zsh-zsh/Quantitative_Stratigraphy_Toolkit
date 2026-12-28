"""Post-solution diagnostics for CONOP: range extensions, profiles, consensus,
section ratings, coexistences and local-order contradictions.
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

from . import core, reference


def _event_meta(inst) -> pd.DataFrame:
    rows = []
    for t, name in enumerate(inst.taxa):
        rows.append({"event_id": 2 * t, "event_label": f"FAD|{name}", "event_type": "FAD",
                     "taxon": name, "taxon_index": t})
        rows.append({"event_id": 2 * t + 1, "event_label": f"LAD|{name}", "event_type": "LAD",
                     "taxon": name, "taxon_index": t})
    return pd.DataFrame(rows).sort_values("event_id").reset_index(drop=True)


def inverse_sequence(inst, seq) -> np.ndarray:
    seq = np.asarray(seq, dtype=np.int32)
    pos = np.empty(inst.M, dtype=np.int32)
    pos[seq] = np.arange(inst.M, dtype=np.int32)
    return pos


def event_positions_table(inst, seq) -> pd.DataFrame:
    pos = inverse_sequence(inst, seq)
    df = _event_meta(inst)
    df["position"] = pos[df["event_id"].to_numpy()]
    df["n_sections_observed"] = [
        int((inst.lb[t] >= 0).sum()) for t in df["taxon_index"].to_numpy()
    ]
    # Additional taxonomic columns placed at the front for readability
    return df[["event_id", "event_type", "taxon", "taxon_index", "position",
               "event_label", "n_sections_observed"]].sort_values("position").reset_index(drop=True)


def adjusted_ranges_table(inst, seq, eval_result=None) -> pd.DataFrame:
    if eval_result is None:
        eval_result = core.evaluate(inst, seq)
    if not eval_result["feasible"]:
        raise ValueError("Cannot tabulate adjusted ranges for an infeasible sequence")
    adj_lb, adj_lt = eval_result["adj_lb"], eval_result["adj_lt"]
    lr = inst.local_ranges.copy()
    ti = lr["taxon_index"].to_numpy(dtype=int)
    si = lr["section_index"].to_numpy(dtype=int)
    lr["obs_base_horizon"] = lr["base_horizon"].astype(int)
    lr["obs_top_horizon"] = lr["top_horizon"].astype(int)
    lr["obs_base_depth_from"] = lr["base_depth_from"]
    lr["obs_base_depth_to"] = lr["base_depth_to"]
    lr["obs_top_depth_from"] = lr["top_depth_from"]
    lr["obs_top_depth_to"] = lr["top_depth_to"]
    lr["obs_base_depth_mid"] = (lr["base_depth_from"] + lr["base_depth_to"]) / 2.0
    lr["obs_top_depth_mid"] = (lr["top_depth_from"] + lr["top_depth_to"]) / 2.0
    lr["adj_base_horizon"] = adj_lb[ti, si].astype(int)
    lr["adj_top_horizon"] = adj_lt[ti, si].astype(int)
    if (lr["adj_base_horizon"] < 0).any() or (lr["adj_top_horizon"] < 0).any():
        raise ValueError("Missing adjusted horizon")

    hz = inst.horizons[["section_id", "h", "depth_from", "depth_to", "depth_mid"]]
    for hcol, prefix in [("adj_base_horizon", "adj_base"),
                         ("adj_top_horizon", "adj_top")]:
        tmp = (lr[["section_id", hcol]].rename(columns={hcol: "h"})
               .merge(hz, on=["section_id", "h"], how="left", validate="many_to_one"))
        if tmp[["depth_from", "depth_to", "depth_mid"]].isna().any().any():
            raise ValueError(f"Horizon lookup failed for {hcol}")
        for col in ["depth_from", "depth_to", "depth_mid"]:
            lr[f"{prefix}_{col}"] = tmp[col].to_numpy()

    xoff, xv = inst.xoff, inst.x
    b_obs_x = xv[xoff[si] + lr["obs_base_horizon"].to_numpy()]
    b_adj_x = xv[xoff[si] + lr["adj_base_horizon"].to_numpy()]
    t_obs_x = xv[xoff[si] + lr["obs_top_horizon"].to_numpy()]
    t_adj_x = xv[xoff[si] + lr["adj_top_horizon"].to_numpy()]
    lr["base_extension_steps"] = lr["obs_base_horizon"] - lr["adj_base_horizon"]
    lr["top_extension_steps"] = lr["adj_top_horizon"] - lr["obs_top_horizon"]
    lr["total_extension_steps"] = lr["base_extension_steps"] + lr["top_extension_steps"]
    lr["base_extension_cost"] = b_obs_x - b_adj_x
    lr["top_extension_cost"] = t_adj_x - t_obs_x
    lr["total_extension_cost"] = lr["base_extension_cost"] + lr["top_extension_cost"]
    if (lr["base_extension_cost"] < -1e-9).any() or (lr["top_extension_cost"] < -1e-9).any():
        raise ValueError("Negative extension encountered")
    lr["base_adjusted"] = lr["adj_base_horizon"] != lr["obs_base_horizon"]
    lr["top_adjusted"] = lr["adj_top_horizon"] != lr["obs_top_horizon"]
    lr["n_endpoints_adjusted"] = lr["base_adjusted"].astype(int) + lr["top_adjusted"].astype(int)
    pos = inverse_sequence(inst, seq)
    lr["global_fad_position"] = pos[2 * ti]
    lr["global_lad_position"] = pos[2 * ti + 1]
    lr["global_range_width"] = lr["global_lad_position"] - lr["global_fad_position"] + 1

    # consistency checks
    tot = float(lr["total_extension_cost"].sum())
    if abs(tot - float(eval_result["total"])) > 1e-6 * max(1.0, abs(tot)):
        raise ValueError("Adjusted-range cost does not match total misfit")
    by_sec = lr.groupby("section_index")["total_extension_cost"].sum().sort_index().to_numpy()
    if not np.allclose(by_sec, eval_result["section_cost"], atol=1e-6):
        raise ValueError("Adjusted-range cost does not match per-section cost")

    cols = [
        "section_id", "section_index", "taxon", "taxon_index", "n_occurrences",
        "n_horizons_spanned", "single_horizon_range", "section_max_horizon",
        "obs_base_horizon", "obs_top_horizon",
        "obs_base_depth_from", "obs_base_depth_to", "obs_base_depth_mid",
        "obs_top_depth_from", "obs_top_depth_to", "obs_top_depth_mid",
        "adj_base_horizon", "adj_top_horizon",
        "adj_base_depth_from", "adj_base_depth_to", "adj_base_depth_mid",
        "adj_top_depth_from", "adj_top_depth_to", "adj_top_depth_mid",
        "base_extension_steps", "top_extension_steps", "total_extension_steps",
        "base_extension_cost", "top_extension_cost", "total_extension_cost",
        "base_adjusted", "top_adjusted", "n_endpoints_adjusted",
        "global_fad_position", "global_lad_position", "global_range_width",
    ]
    return lr[cols].sort_values(["section_index", "taxon"]).reset_index(drop=True)


def section_ratings_table(inst, seq, eval_result, adjusted_ranges: pd.DataFrame,
                          section_summary: pd.DataFrame | None = None) -> pd.DataFrame:
    lr = adjusted_ranges
    rows = []
    for s_idx, sid in enumerate(inst.section_ids):
        sub = lr[lr["section_index"] == s_idx]
        n_taxa = int(len(sub))
        n_end = 2 * n_taxa
        n_adj = int(sub["n_endpoints_adjusted"].sum())
        total = float(sub["total_extension_cost"].sum())
        total_steps = int(sub["total_extension_steps"].sum())
        per_taxon = sub["total_extension_cost"]
        row = {
            "section_index": s_idx,
            "section_id": sid,
            "n_local_taxa": n_taxa,
            "n_local_ranges": n_taxa,
            "n_local_endpoints": n_end,
            "n_event_bearing_horizons": int((inst.horizons["section_id"] == sid).sum()),
            "n_singleton_horizon_ranges": int(sub["single_horizon_range"].sum()),
            "n_adjusted_base": int(sub["base_adjusted"].sum()),
            "n_adjusted_top": int(sub["top_adjusted"].sum()),
            "n_adjusted_endpoints": n_adj,
            "pct_adjusted_endpoints": 100.0 * n_adj / n_end if n_end else np.nan,
            "n_taxa_with_any_extension": int((sub["n_endpoints_adjusted"] > 0).sum()),
            "pct_taxa_with_any_extension": 100.0 * float((sub["n_endpoints_adjusted"] > 0).mean()),
            "total_extension_cost": total,
            "total_extension_steps": total_steps,
            "mean_extension_per_taxon": float(per_taxon.mean()),
            "median_extension_per_taxon": float(per_taxon.median()),
            "mean_extension_per_endpoint": total / n_end if n_end else np.nan,
            "mean_extension_per_adjusted_endpoint": total / n_adj if n_adj else np.nan,
            "mean_steps_per_taxon": total_steps / n_taxa if n_taxa else np.nan,
            "max_extension_per_taxon": float(per_taxon.max()),
            "section_total_cost_from_core": float(eval_result["section_cost"][s_idx]),
        }
        rows.append(row)
    out = pd.DataFrame(rows)
    out["rank_mean_extension_per_taxon"] = (
        out["mean_extension_per_taxon"].rank(method="min", ascending=True).astype(int))
    if section_summary is not None:
        ss = section_summary.copy()
        keep = ["section_index", "section_name", "country", "formations", "lat", "lng",
                "depth_min", "depth_max", "n_clean_rows", "n_horizons_all"]
        keep = [c for c in keep if c in ss.columns]
        out = out.merge(ss[keep], on="section_index", how="left")
    front = ["section_index", "section_id", "section_name", "country", "formations",
             "lat", "lng", "depth_min", "depth_max", "n_clean_rows",
             "n_event_bearing_horizons", "n_local_taxa", "n_local_endpoints",
             "n_singleton_horizon_ranges", "n_adjusted_endpoints",
             "pct_adjusted_endpoints", "total_extension_cost",
             "mean_extension_per_taxon", "rank_mean_extension_per_taxon"]
    front = [c for c in front if c in out.columns]
    rest = [c for c in out.columns if c not in front]
    return out[front + rest]


def section_rating_scheme2(inst, *, n_samples: int = 100, seed: int = 20261218
                           ) -> dict[str, pd.DataFrame]:
    """Sec. 4.3 second section-rating scheme: single-section sequences + misfit distribution.

    For each section, sequences are sampled as random linear extensions of the
    observed-order constraint DAG. Events of taxa present in the section are
    emitted in their local horizon order whenever possible (random tie-break at
    a shared horizon); missing-taxon events are taken in random available
    order, constrained by coexistences observed elsewhere. Each sampled
    sequence is scored by the total range-extension misfit of the full data.
    """
    n_samples = int(n_samples)
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    edges = reference.constraint_edges(inst)
    succ: list[list[int]] = [[] for _ in range(inst.M)]
    indeg0 = np.zeros(inst.M, dtype=np.int32)
    for a, b in edges:
        succ[a].append(b)
        indeg0[b] += 1
    rng = np.random.default_rng(seed)
    sample_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for s_idx, sid in enumerate(inst.section_ids):
        present = np.nonzero(inst.lb[:, s_idx] >= 0)[0]
        local_h = np.full(inst.M, np.nan, dtype=float)
        for t in present:
            local_h[2 * int(t)] = float(inst.lb[int(t), s_idx])
            local_h[2 * int(t) + 1] = float(inst.lt[int(t), s_idx])
        is_present = np.isfinite(local_h)
        scores = []
        for k in range(n_samples):
            indeg = indeg0.copy()
            ready = [e for e in range(inst.M) if indeg[e] == 0]
            seq = np.empty(inst.M, dtype=np.int32)
            for step in range(inst.M):
                ready_arr = np.asarray(ready, dtype=np.int32)
                pres_ready = ready_arr[is_present[ready_arr]]
                if pres_ready.size:
                    hmin = np.nanmin(local_h[pres_ready])
                    pool = pres_ready[local_h[pres_ready] == hmin]
                else:
                    pool = ready_arr
                pick = int(pool[int(rng.integers(0, pool.size))])
                seq[step] = pick
                ready.remove(pick)
                for nb in succ[pick]:
                    indeg[nb] -= 1
                    if indeg[nb] == 0:
                        ready.append(int(nb))
            ev = core.evaluate(inst, seq)
            if not ev["feasible"]:
                raise RuntimeError("Sampled section-rating sequence is infeasible")
            val = float(ev["total"])
            scores.append(val)
            sample_rows.append({
                "section_index": int(s_idx), "section_id": sid,
                "sample": int(k), "total_misfit": val,
                "self_section_cost": float(ev["section_cost"][s_idx]),
            })
        arr = np.asarray(scores, dtype=float)
        summary_rows.append({
            "section_index": int(s_idx), "section_id": sid,
            "n_local_taxa": int(len(present)),
            "n_samples": n_samples,
            "misfit_mean": float(arr.mean()),
            "misfit_std": float(arr.std(ddof=0)),
            "misfit_min": float(arr.min()),
            "misfit_q05": float(np.quantile(arr, 0.05)),
            "misfit_median": float(np.median(arr)),
            "misfit_q95": float(np.quantile(arr, 0.95)),
            "misfit_max": float(arr.max()),
        })
    summary = pd.DataFrame(summary_rows)
    summary["rank_median_misfit"] = (
        summary["misfit_median"].rank(method="min", ascending=True).astype(int))
    samples = pd.DataFrame(sample_rows, columns=[
        "section_index", "section_id", "sample", "total_misfit", "self_section_cost"])
    return {"summary": summary, "samples": samples}


def greedy_consensus(intervals: dict[int, tuple[int, int]]) -> list[tuple[int, int, int]]:
    """Maximum-cardinality set of non-overlapping closed intervals.

    intervals: event_id -> (lo, hi).  Classic earliest-finish greedy.
    Returns list of (event_id, lo, hi) in increasing finish/order.
    """
    items = sorted(
        ((int(lo), int(hi), int(e)) for e, (lo, hi) in intervals.items() if hi >= lo),
        key=lambda z: (z[1], z[0], z[2]),
    )
    chosen: list[tuple[int, int, int]] = []
    last_hi = -10**9
    for lo, hi, e in items:
        if lo > last_hi:
            chosen.append((e, lo, hi))
            last_hi = hi
    return chosen


def _consensus_frame(inst, chosen, extra: dict | None = None) -> pd.DataFrame:
    meta = _event_meta(inst).set_index("event_id")
    rows = []
    for rank, (e, lo, hi) in enumerate(chosen, start=1):
        m = meta.loc[e]
        row = {
            "consensus_rank": rank,
            "event_id": int(e),
            "event_label": m["event_label"],
            "event_type": m["event_type"],
            "taxon": m["taxon"],
            "interval_lo": int(lo),
            "interval_hi": int(hi),
            "interval_width": int(hi - lo + 1),
        }
        if extra:
            row.update(extra)
        rows.append(row)
    return pd.DataFrame(rows)


def profile_analysis(inst, seq, base_eval, thresholds: Iterable[float]) -> dict[str, Any]:
    """Single-event relocation profiles around a best-fit sequence.

    The returned best-fit interval for an event is the exact set of positions
    that keep the misfit unchanged while all OTHER events retain their relative
    order in `seq`.  This is the operational one-event profile of the paper;
    it is a deterministic inner bound on the full best-fit interval.
    """
    thresholds = [float(t) for t in thresholds]
    base_cost = float(base_eval["total"])
    if not base_eval["feasible"]:
        raise ValueError("Base sequence is infeasible")
    pr = core.profiles(inst, seq)
    prof, bounds = pr["profile"], pr["bounds"]
    pos = inverse_sequence(inst, seq)
    tol = 1e-9 * max(1.0, abs(base_cost))
    meta = _event_meta(inst)

    # profile must reproduce the base cost at the base sequence
    diag = prof[np.arange(inst.M), pos]
    if not np.allclose(diag, base_cost, atol=1e-6 * max(1.0, abs(base_cost))):
        raise ValueError("Single-event profile does not reproduce the base misfit")
    finite = np.isfinite(prof)
    expected = np.zeros((inst.M, inst.M), dtype=bool)
    for e in range(inst.M):
        lo, hi = int(bounds[e, 0]), int(bounds[e, 1])
        expected[e, lo:hi + 1] = True
    if not np.array_equal(finite, expected):
        raise ValueError("Profile feasibility mask does not match constraint bounds")

    row_minima = np.array([prof[e, bounds[e, 0]:bounds[e, 1] + 1].min() for e in range(inst.M)])
    max_improvement = float(base_cost - row_minima.min())
    profile_optimal = bool(max_improvement <= tol)
    if not profile_optimal:
        # caller may use this to polish, but tables still describe the base
        pass

    summary_rows = []
    interval_by_thr: dict[float, dict[int, tuple[int, int]]] = {thr: {} for thr in thresholds}
    relaxed_rows = []
    full_rows = []
    for e in range(inst.M):
        lo, hi = int(bounds[e, 0]), int(bounds[e, 1])
        vals = prof[e, lo:hi + 1].copy()
        qs = np.arange(lo, hi + 1)
        cost_lim0 = base_cost
        mask0 = vals <= cost_lim0 + tol
        eq_q = qs[mask0]
        eq_lo, eq_hi = int(eq_q[0]), int(eq_q[-1])
        contiguous = bool(len(eq_q) == eq_hi - eq_lo + 1)
        argmin = float(vals.min())
        m = meta.iloc[e]
        summary_rows.append({
            "event_id": e,
            "event_label": m["event_label"],
            "event_type": m["event_type"],
            "taxon": m["taxon"],
            "taxon_index": int(m["taxon_index"]),
            "best_position": int(pos[e]),
            "bounds_lo": lo,
            "bounds_hi": hi,
            "bounds_width": hi - lo + 1,
            "base_cost": float(prof[e, pos[e]]),
            "profile_min_cost": argmin,
            "n_argmin_positions": int(np.sum(vals <= argmin + tol)),
            "profile_best_fit_lo": eq_lo,
            "profile_best_fit_hi": eq_hi,
            "profile_best_fit_width": int(eq_hi - eq_lo + 1),
            "profile_best_fit_n_equal_positions": int(len(eq_q)),
            "profile_best_fit_contiguous": contiguous,
            "profile_best_fit_left_neutral": int(eq_lo < pos[e]),
            "profile_best_fit_right_neutral": int(eq_hi > pos[e]),
        })
        full_rows.append(pd.DataFrame({
            "event_id": e,
            "position": qs,
            "cost": vals,
            "cost_increase_pct": 100.0 * (vals - base_cost) / max(base_cost, 1e-12),
        }))
        for thr in thresholds:
            lim = base_cost * (1.0 + thr) + tol
            mask = vals <= lim
            qsel = qs[mask]
            ilo, ihi = int(qsel[0]), int(qsel[-1])
            interval_by_thr[thr][e] = (ilo, ihi)
            relaxed_rows.append({
                "threshold": thr,
                "event_id": e,
                "event_label": m["event_label"],
                "event_type": m["event_type"],
                "taxon": m["taxon"],
                "best_position": int(pos[e]),
                "bounds_lo": lo,
                "bounds_hi": hi,
                "cost_limit": lim,
                "n_positions_within": int(len(qsel)),
                "n_positions_evaluated": int(len(vals)),
                "interval_lo": ilo,
                "interval_hi": ihi,
                "interval_width": int(ihi - ilo + 1),
                "interval_contiguous": bool(len(qsel) == ihi - ilo + 1),
            })

    summary = pd.DataFrame(summary_rows)
    relaxed = pd.DataFrame(relaxed_rows)
    full = pd.concat(full_rows, ignore_index=True)

    # consensus curves from profile intervals
    curve_rows, members_rows, bestfit_consensus = [], [], None
    for thr in thresholds:
        inter = interval_by_thr[thr]
        widths = np.array([hi - lo + 1 for lo, hi in inter.values()], dtype=float)
        chosen = greedy_consensus(inter)
        if thr == 0.0:
            bestfit_consensus = _consensus_frame(inst, chosen)
        curve_rows.append({
            "basis": "profile_fixed_other_order",
            "threshold": thr,
            "threshold_pct": 100.0 * thr,
            "cost_limit_fraction": thr,
            "n_events": int(inst.M),
            "mean_interval_width": float(widths.mean()),
            "median_interval_width": float(np.median(widths)),
            "max_interval_width": int(widths.max()),
            "n_interval_width_1": int((widths == 1).sum()),
            "n_consensus_events": int(len(chosen)),
            "consensus_fraction": float(len(chosen) / inst.M),
            "n_intervals_disconnected": int((~relaxed.loc[relaxed["threshold"] == thr, "interval_contiguous"]).sum()),
        })
        for rank, (e, lo, hi) in enumerate(chosen, start=1):
            m = meta.iloc[e]
            members_rows.append({
                "basis": "profile_fixed_other_order",
                "threshold": thr,
                "consensus_rank": rank,
                "event_id": int(e),
                "event_label": m["event_label"],
                "interval_lo": int(lo),
                "interval_hi": int(hi),
                "interval_width": int(hi - lo + 1),
            })
    curve = pd.DataFrame(curve_rows)
    members = pd.DataFrame(members_rows)
    return {
        "base_cost": base_cost,
        "profile_optimal": profile_optimal,
        "max_single_event_improvement": max_improvement,
        "summary": summary,
        "relaxed_intervals": relaxed,
        "full_profiles": full,
        "consensus_bestfit": bestfit_consensus,
        "relaxed_consensus_curve": curve,
        "relaxed_consensus_members": members,
        "profile_matrix": prof,
        "bounds": bounds,
    }


def combine_explore_results(inst, results: list[dict], thresholds) -> dict[str, Any]:
    thresholds = np.asarray(thresholds, dtype=float)
    K = len(thresholds)
    min_pos = np.full((K, inst.M), np.iinfo(np.int32).max, dtype=np.int64)
    max_pos = np.full((K, inst.M), np.iinfo(np.int32).min, dtype=np.int64)
    counts = np.zeros(K, dtype=np.int64)
    for r in results:
        rmin = np.asarray(r["min_pos"], dtype=np.int64)
        rmax = np.asarray(r["max_pos"], dtype=np.int64)
        rc = np.asarray(r["counts"], dtype=np.int64)
        # unreached events stay at sentinel; only combine reached cells
        reached = rc[:, None] > 0
        min_pos = np.where(reached, np.minimum(min_pos, rmin), min_pos)
        max_pos = np.where(reached, np.maximum(max_pos, rmax), max_pos)
        counts += rc
    return {
        "thresholds": thresholds,
        "min_pos": min_pos,
        "max_pos": max_pos,
        "counts": counts,
        "n_runs": len(results),
        "accept_total": int(sum(r["accept"] for r in results)),
        "recorded_total": int(sum(r["recorded"] for r in results)),
    }


def explore_interval_tables(inst, combined: dict, thresholds=None):
    thresholds = combined["thresholds"] if thresholds is None else np.asarray(thresholds, float)
    meta = _event_meta(inst)
    min_pos, max_pos, counts = combined["min_pos"], combined["max_pos"], combined["counts"]
    interval_rows = []
    intervals_by_thr: dict[float, dict[int, tuple[int, int]]] = {}
    for k, thr in enumerate(thresholds):
        intervals_by_thr[float(thr)] = {}
        if counts[k] == 0:
            continue
        for e in range(inst.M):
            lo, hi = int(min_pos[k, e]), int(max_pos[k, e])
            if lo > hi:
                continue
            intervals_by_thr[float(thr)][e] = (lo, hi)
            m = meta.iloc[e]
            interval_rows.append({
                "threshold": float(thr),
                "event_id": e,
                "event_label": m["event_label"],
                "event_type": m["event_type"],
                "taxon": m["taxon"],
                "min_pos": lo,
                "max_pos": hi,
                "interval_width": hi - lo + 1,
                "n_archived_states_at_threshold": int(counts[k]),
            })
    intervals_df = pd.DataFrame(interval_rows)
    curve_rows, members_rows, bestfit_consensus = [], [], None
    for k, thr in enumerate(thresholds):
        inter = intervals_by_thr[float(thr)]
        if not inter:
            continue
        widths = np.array([hi - lo + 1 for lo, hi in inter.values()], dtype=float)
        chosen = greedy_consensus(inter)
        if float(thr) == 0.0:
            bestfit_consensus = _consensus_frame(inst, chosen)
        curve_rows.append({
            "basis": "explored_ensemble",
            "threshold": float(thr),
            "threshold_pct": 100.0 * float(thr),
            "cost_limit_fraction": float(thr),
            "n_events": int(inst.M),
            "n_events_with_interval": int(len(inter)),
            "n_states_archived": int(counts[k]),
            "mean_interval_width": float(widths.mean()),
            "median_interval_width": float(np.median(widths)),
            "max_interval_width": int(widths.max()),
            "n_interval_width_1": int((widths == 1).sum()),
            "n_consensus_events": int(len(chosen)),
            "consensus_fraction": float(len(chosen) / inst.M),
        })
        for rank, (e, lo, hi) in enumerate(chosen, start=1):
            m = meta.iloc[e]
            members_rows.append({
                "basis": "explored_ensemble",
                "threshold": float(thr),
                "consensus_rank": rank,
                "event_id": int(e),
                "event_label": m["event_label"],
                "interval_lo": int(lo),
                "interval_hi": int(hi),
                "interval_width": int(hi - lo + 1),
            })
    return {
        "intervals": intervals_df,
        "relaxed_consensus_curve": pd.DataFrame(curve_rows),
        "relaxed_consensus_members": pd.DataFrame(members_rows),
        "consensus_bestfit": bestfit_consensus,
        "intervals_by_threshold": intervals_by_thr,
    }


def coexistence_pair_matrix(inst, lo_mat: np.ndarray, hi_mat: np.ndarray) -> np.ndarray:
    """Boolean [T, T] matrix of taxon pairs whose closed local ranges overlap."""
    T, S = inst.T, inst.S
    out = np.zeros((T, T), dtype=bool)
    for s in range(S):
        present = np.nonzero(inst.lb[:, s] >= 0)[0]
        if present.size == 0:
            continue
        b = lo_mat[present, s].astype(np.float64)
        t = hi_mat[present, s].astype(np.float64)
        ov = (b[:, None] <= t[None, :]) & (b[None, :] <= t[:, None])
        idx = np.ix_(present, present)
        out[idx] |= ov
    np.fill_diagonal(out, False)
    return out


def coexist_objective(inst, seq=None, *, weight: float = 0.0, eval_result=None,
                      observed_matrix: np.ndarray | None = None) -> dict[str, Any]:
    """Range-extension misfit plus optional excess-coexistence penalty.

    excess_pairs = implied adjusted-range coexisting pairs - observed pairs,
    with the same pair definitions as coexistence_and_contradiction. The
    compound objective is ``misfit + weight * excess_pairs``.
    """
    weight = float(weight)
    if eval_result is None:
        if seq is None:
            raise ValueError("seq or eval_result is required")
        eval_result = core.evaluate(inst, seq)
    if not eval_result["feasible"]:
        raise ValueError("Cannot score an infeasible sequence")
    if observed_matrix is None:
        observed_matrix = coexistence_pair_matrix(inst, inst.lb, inst.lt)
    implied_matrix = coexistence_pair_matrix(inst, eval_result["adj_lb"], eval_result["adj_lt"])
    observed = int(np.triu(observed_matrix, 1).sum())
    implied = int(np.triu(implied_matrix, 1).sum())
    if np.any(observed_matrix & ~implied_matrix):
        raise ValueError("Observed overlapping ranges are not contained in adjusted-range coexistences")
    excess = implied - observed
    misfit = float(eval_result["total"])
    return {
        "misfit": misfit,
        "observed_pairs": observed,
        "implied_pairs": implied,
        "excess_pairs": int(excess),
        "weight": weight,
        "combined_objective": float(misfit + weight * excess),
    }


def coexistence_and_contradiction(inst, seq, eval_result=None) -> tuple[dict[str, Any], pd.DataFrame]:
    """Coexistence excess and local-order contradiction diagnostics."""
    T, S = inst.T, inst.S
    pos = inverse_sequence(inst, seq)
    if eval_result is None:
        eval_result = core.evaluate(inst, seq)
    if not eval_result["feasible"]:
        raise ValueError("Sequence is infeasible")
    adj_lb, adj_lt = eval_result["adj_lb"], eval_result["adj_lt"]

    def _overlap_pairs(lo_mat, hi_mat):
        pairs: set[tuple[int, int]] = set()
        for s in range(S):
            present = np.nonzero(inst.lb[:, s] >= 0)[0]
            b = lo_mat[present, s]
            t = hi_mat[present, s]
            for a in range(len(present)):
                ov = (b[a] <= t[a + 1:]) & (b[a + 1:] <= t[a])
                for k in np.nonzero(ov)[0]:
                    i, j = int(present[a]), int(present[a + 1 + k])
                    if i > j:
                        i, j = j, i
                    pairs.add((i, j))
        return pairs

    observed_pairs = _overlap_pairs(inst.lb, inst.lt)
    # Paper Sec. 2.1: "As a taxon range is progressively extended, it is likely
    # to overlap with an increasing number of other taxon ranges. Thus, the
    # extended ranges tend to imply a greater number of pairs of coexisting
    # taxa than have actually been observed."  Hence implied coexistences are
    # counted on the adjusted (extended) local ranges.
    implied_pairs = _overlap_pairs(adj_lb, adj_lt)
    missing_observed = observed_pairs - implied_pairs
    if missing_observed:
        raise ValueError("Observed overlapping ranges are not contained in adjusted-range coexistences")

    # Local strict event order evidence
    pair_dirs: dict[tuple[int, int], set[int]] = {}
    section_rows = []
    total_strict = 0
    total_inversions = 0
    for s in range(S):
        present = np.nonzero(inst.lb[:, s] >= 0)[0]
        events, horizons = [], []
        for t in present:
            t = int(t)
            events.append(2 * t); horizons.append(int(inst.lb[t, s]))
            events.append(2 * t + 1); horizons.append(int(inst.lt[t, s]))
        ev = np.asarray(events, dtype=int)
        hz = np.asarray(horizons, dtype=int)
        n = len(ev)
        sec_strict = 0
        sec_inv = 0
        for a in range(n):
            ea, ha = int(ev[a]), int(hz[a])
            ta = ea // 2
            for b in range(a + 1, n):
                eb, hb = int(ev[b]), int(hz[b])
                if eb // 2 == ta or hb == ha:
                    continue
                sec_strict += 1
                if ha < hb:
                    first, second = ea, eb
                else:
                    first, second = eb, ea
                # inversion relative to best-fit sequence
                if pos[first] > pos[second]:
                    sec_inv += 1
                # pairwise event contradiction (only observed overlapping taxa)
                ti, tj = sorted((ea // 2, eb // 2))
                if (ti, tj) in observed_pairs:
                    key = (ea, eb) if ea < eb else (eb, ea)
                    d = 1 if (ea < eb and ha < hb) or (ea > eb and ha > hb) else -1
                    pair_dirs.setdefault(key, set()).add(d)
        total_strict += sec_strict
        total_inversions += sec_inv
        section_rows.append({
            "section_index": s,
            "section_id": inst.section_ids[s],
            "n_local_taxa": int(len(present)),
            "n_local_events": int(n),
            "n_strict_local_event_pairs": int(sec_strict),
            "n_ordinal_inversions": int(sec_inv),
            "ordinal_inversion_rate": float(sec_inv / sec_strict) if sec_strict else np.nan,
        })

    contradictable = len(pair_dirs)
    both_orders = sum(1 for v in pair_dirs.values() if len(v) == 2)
    diag = {
        "n_observed_coexisting_pairs": int(len(observed_pairs)),
        "n_implied_coexisting_pairs": int(len(implied_pairs)),
        "excess_coexisting_pairs": int(len(implied_pairs) - len(observed_pairs)),
        "excess_coexisting_per_observed": (
            float(len(implied_pairs) - len(observed_pairs)) / len(observed_pairs)
            if observed_pairs else np.nan),
        "conjunction_index_observed_over_implied": (
            float(len(observed_pairs) / len(implied_pairs)) if implied_pairs else np.nan),
        "n_strict_local_event_pairs": int(total_strict),
        "n_ordinal_inversions_vs_best_sequence": int(total_inversions),
        "ordinal_inversion_rate_vs_best_sequence": (
            float(total_inversions / total_strict) if total_strict else np.nan),
        "n_evidently_contradictable_event_pairs": int(contradictable),
        "n_event_pairs_observed_in_both_orders": int(both_orders),
        "pairwise_event_contradiction_rate": (
            float(both_orders / contradictable) if contradictable else np.nan),
        "definitions": {
            "observed_coexisting_pair": (
                "pair of taxa whose observed local ranges overlap in at least one section "
                "(b_i <= t_j and b_j <= t_i; shared or spanned horizons)"),
            "implied_coexisting_pair": (
                "pair of taxa whose adjusted (extended) local ranges overlap in at least one section "
                "(b_adj <= t_adj thresholds as closed horizon intervals); observed overlapping pairs are a subset"),
            "excess_coexisting_pairs": "implied coexisting pairs minus observed coexisting pairs",
            "ordinal_inversion_rate_vs_best_sequence": (
                "among all strictly ordered local event pairs from distinct taxa in all sections, "
                "fraction ordered oppositely in the best-fit sequence (ties excluded)"),
            "pairwise_event_contradiction_rate": (
                "among event pairs from observed-overlapping taxa that have at least one strict "
                "local order in some section, fraction observed in both orders across sections"),
        },
    }
    return diag, pd.DataFrame(section_rows)
