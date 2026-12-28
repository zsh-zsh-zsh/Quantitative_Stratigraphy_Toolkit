"""Optional CONOP composite time scale and radiometric age calibration.

Sadler & Cooper (2003) describe a CONOP9 scaling option that builds a time
scale by averaging stratigraphic separations of events across sections after
ranges are adjusted to the best sequence and section thicknesses are rescaled
to reflect each section's event range; the scale can then be calibrated
against dated control points.  The paper names several scaling variants but
does not give closed-form equations, so the implementation here is an explicit
approximation (``composite_average_local_separation_v1``) and is opt-in.

Activation
----------
A run enables this block when the JSON config contains either
``"time_scale_enabled": true`` or a non-empty ``"age_calibration_path"``.
Without either key the standard outputs are unchanged.

Composite scale (approximation)
-------------------------------
For every section, local adjusted endpoints (taxon FAD/LAD after PAVA; fixed
marker beds if configured) define ``span_x`` (range of section coordinates)
and ``span_pos`` (range of full event-sequence positions).  Section
coordinates are rescaled by ``span_pos / span_x``.  The separation between
two consecutive events in the global sequence is the mean rescaled separation
over the sections containing both events; if no section contains both, the
median positive separation over all such mean steps is used and flagged.
Composite coordinates accumulate these separations from 0.

Age calibration controls (``age_calibration_path``, CSV)
--------------------------------------------------------
Required columns
    ``age_Ma``       numeric age in Ma (larger = older)
    ``event_label``  e.g. ``FAD|Taxon name``, ``LAD|Taxon name`` or, when
                     non-biotic markers are configured, ``MARKER|<marker_id>``
    or ``event_id``  0-based event index (0..2T-1 biostratigraphic events;
                     2T..2T+K-1 markers)
Optional columns
    ``control_id``   identifier (default ``C000``...)
    ``weight``       positive weight for the linear/piecewise fit (default 1)
    ``include``      true/false (default true); false rows are tabulated but
                     not fitted (e.g. outliers such as Alroy's two early
                     Pliocene points excluded from a regression)
    ``note``         free text

Config keys
-----------
``time_scale_enabled``          bool, default false
``age_calibration_path``        CSV path (relative to project root or absolute)
``time_scale_coordinate``       ``composite`` (default), ``composite_normalized``
                                or ``position``
``time_scale_model``            ``linear`` (default, weighted least squares)
                                or ``piecewise_linear`` (weighted, non-increasing
                                age enforced by isotonic pooling, linear
                                interpolation between controls, linear
                                extrapolation beyond end controls)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


def is_enabled(cfg: dict[str, Any]) -> bool:
    raw = cfg.get("age_calibration_path", "")
    path_set = not (raw is None or (isinstance(raw, float) and np.isnan(raw)) or str(raw).strip() == "")
    return bool(cfg.get("time_scale_enabled", False)) or path_set


def _read_csv_flex(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="gb18030")


def _resolve_path(path: str | Path, project_root: str | Path | None) -> Path:
    p = Path(str(path))
    if p.is_absolute() or project_root is None:
        return p
    return Path(project_root) / p


def _text(v: Any) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
        return ""
    return str(v).strip()


def _num(v: Any) -> float | None:
    if v is None or pd.isna(v):
        return None
    return float(v)


def _parse_bool(v: Any, default: bool = True) -> bool:
    if v is None or pd.isna(v):
        return default
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return bool(int(v))
    s = str(v).strip().lower()
    if s == "":
        return default
    if s in {"true", "1", "yes", "y", "t"}:
        return True
    if s in {"false", "0", "no", "n", "f"}:
        return False
    raise ValueError(f"Cannot parse boolean value '{v}'")


def _event_rows(inst, sys, seq) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    M = inst.M
    for p, e in enumerate(int(x) for x in seq):
        if e < M:
            typ = "FAD" if e % 2 == 0 else "LAD"
            name = inst.taxa[e // 2]
            rows.append({
                "position": p, "event_index": e, "event_kind": "biostrat",
                "event_id": e, "event_type": typ, "taxon": name,
                "marker_id": "", "marker_name": "", "event_label": f"{typ}|{name}",
            })
        else:
            m = e - M
            mid = sys.marker_ids[m]
            rows.append({
                "position": p, "event_index": e, "event_kind": "nonbiotic",
                "event_id": np.nan, "event_type": "MARKER", "taxon": "",
                "marker_id": mid, "marker_name": sys.marker_names.get(mid, mid),
                "event_label": f"MARKER|{mid}",
            })
    return rows


def compute_composite_time_scale(inst, seq, eval_result, system=None) -> dict[str, Any]:
    """Composite event scale from rescaled local event separations."""
    seq = [int(e) for e in seq]
    M = inst.M
    K = 0 if system is None else system.K
    n_events = M + K
    if len(seq) != n_events or sorted(seq) != list(range(n_events)):
        raise ValueError("seq must be a permutation of the full event space")
    pos = {e: p for p, e in enumerate(seq)}
    S = inst.S
    u_by_sec: list[dict[int, float]] = []
    scaling_rows: list[dict[str, Any]] = []
    for s in range(S):
        xoff = int(inst.xoff[s])
        xvals = inst.x[inst.xoff[s]:inst.xoff[s + 1]]
        local: list[tuple[int, float]] = []
        for e in seq:
            if e < M:
                t = e // 2
                if inst.lb[t, s] < 0:
                    continue
                h = int(eval_result["adj_lb"][t, s] if e % 2 == 0 else eval_result["adj_lt"][t, s])
                if h < 0:
                    continue
                local.append((e, float(inst.x[xoff + h])))
            elif system is not None:
                m = e - M
                h = int(system.marker_h[m, s])
                if h < 0:
                    continue
                local.append((e, float(inst.x[xoff + h])))
        if len(local) >= 2:
            coords = np.array([c for _, c in local], dtype=float)
            span_x = float(coords.max() - coords.min())
            positions = np.array([pos[e] for e, _ in local], dtype=float)
            span_p = float(positions.max() - positions.min())
        else:
            span_x, span_p = 0.0, 0.0
        factor = (span_p / span_x) if (span_x > 1e-12 and span_p > 0) else 1.0
        u_by_sec.append({e: c * factor for e, c in local})
        scaling_rows.append({
            "section_index": s, "section_id": inst.section_ids[s],
            "n_events_present": int(len(local)),
            "local_coordinate_span": span_x,
            "sequence_position_span": span_p,
            "scale_factor": float(factor),
        })

    raw_deltas: list[float | None] = []
    shared_counts: list[int] = []
    sources: list[str] = []
    for i in range(n_events - 1):
        a, b = seq[i], seq[i + 1]
        vals = []
        for s in range(S):
            ua = u_by_sec[s].get(a)
            ub = u_by_sec[s].get(b)
            if ua is not None and ub is not None:
                vals.append(max(0.0, ub - ua))
        if vals:
            raw_deltas.append(float(np.mean(vals)))
            shared_counts.append(len(vals))
            sources.append("shared_section_mean")
        else:
            raw_deltas.append(None)
            shared_counts.append(0)
            sources.append("fallback_median_separation")
    known = [d for d in raw_deltas if d is not None]
    positive = [d for d in known if d > 1e-12]
    fallback = float(np.median(positive)) if positive else 1.0
    deltas = [fallback if d is None else float(d) for d in raw_deltas]

    comp = np.zeros(n_events, dtype=float)
    for i, d in enumerate(deltas):
        comp[i + 1] = comp[i] + d
    lo, hi = float(comp.min()), float(comp.max())
    if hi > lo:
        norm = (comp - lo) / (hi - lo)
    else:
        norm = np.full(n_events, 0.5, dtype=float)

    events_df = pd.DataFrame(_event_rows(inst, system, seq))
    events_df["composite_coordinate"] = comp
    events_df["composite_normalized"] = norm
    events_df["separation_from_previous"] = [np.nan] + deltas
    events_df["n_shared_sections"] = [np.nan] + shared_counts
    events_df["separation_source"] = ["origin"] + sources
    section_df = pd.DataFrame(scaling_rows)
    info = {
        "method": "composite_average_local_separation_v1",
        "n_events": int(n_events),
        "n_sections": int(S),
        "n_fallback_separation_steps": int(sum(1 for d in raw_deltas if d is None)),
        "fallback_separation": float(fallback),
        "n_zero_separation_steps": int(sum(1 for d in deltas if d <= 1e-12)),
        "composite_min": lo, "composite_max": hi,
        "note": ("Approximation of the CONOP9 composite-section scaling option: section coordinates are "
                 "rescaled by the ratio of event-sequence span to local event-coordinate span, and "
                 "consecutive event separations are averaged over sections containing both events."),
    }
    return {"events": events_df, "section_scaling": section_df, "summary": info}


def _fit_linear(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float, Callable]:
    sw = float(w.sum())
    xbar = float(np.sum(w * x) / sw)
    ybar = float(np.sum(w * y) / sw)
    sxx = float(np.sum(w * (x - xbar) ** 2))
    if sxx <= 1e-30:
        raise ValueError("Age calibration controls have no variance in the chosen coordinate")
    sxy = float(np.sum(w * (x - xbar) * (y - ybar)))
    slope = sxy / sxx
    intercept = ybar - slope * xbar
    return float(slope), float(intercept), (lambda xq: intercept + slope * np.asarray(xq, dtype=float))


def _fit_piecewise(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[dict[str, Any], Callable]:
    keys = np.round(x, 12)
    ux = np.unique(keys)
    gx, gy, gw = [], [], []
    for k in ux:
        m = keys == k
        sw = float(np.sum(w[m]))
        gx.append(float(np.mean(x[m])))
        gy.append(float(np.sum(w[m] * y[m]) / sw))
        gw.append(sw)
    gx_a, gy_a, gw_a = np.array(gx), np.array(gy), np.array(gw)
    if len(gx_a) < 2:
        raise ValueError("Age calibration controls need at least two distinct coordinates")
    # weighted isotonic regression with non-increasing age along the sequence coordinate
    stack: list[list[float]] = []  # [sum_wy, sum_w, start_index]
    for i in range(len(gy_a)):
        stack.append([float(gw_a[i] * gy_a[i]), float(gw_a[i]), i])
        while len(stack) >= 2:
            v2 = stack[-1][0] / stack[-1][1]
            v1 = stack[-2][0] / stack[-2][1]
            if v2 <= v1 + 1e-15:
                break
            b2 = stack.pop()
            b1 = stack.pop()
            stack.append([b1[0] + b2[0], b1[1] + b2[1], b1[2]])
    fitted = np.empty(len(gy_a), dtype=float)
    for j, (swy, sw, start) in enumerate(stack):
        end = stack[j + 1][2] if j + 1 < len(stack) else len(gy_a)
        fitted[start:end] = swy / sw
    pooled = int(np.sum(np.abs(fitted - gy_a) > 1e-12))

    def predict(xq):
        xq = np.asarray(xq, dtype=float)
        out = np.interp(xq, gx_a, fitted)
        if len(gx_a) >= 2:
            left = xq < gx_a[0]
            if left.any():
                sl = (fitted[1] - fitted[0]) / (gx_a[1] - gx_a[0])
                out[left] = fitted[0] + (xq[left] - gx_a[0]) * sl
            right = xq > gx_a[-1]
            if right.any():
                sr = (fitted[-1] - fitted[-2]) / (gx_a[-1] - gx_a[-2])
                out[right] = fitted[-1] + (xq[right] - gx_a[-1]) * sr
        return out

    meta = {
        "anchors": [[float(a), float(b)] for a, b in zip(gx_a, fitted)],
        "n_isotonic_blocks": int(len(stack)),
        "n_controls_pooled_by_isotonic": pooled,
    }
    return meta, predict


def _fit_metrics(y: np.ndarray, pred: np.ndarray, w: np.ndarray) -> dict[str, float]:
    resid = y - pred
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-30 else (1.0 if ss_res <= 1e-30 else float("nan"))
    sw = float(w.sum())
    ybar_w = float(np.sum(w * y) / sw)
    wss_res = float(np.sum(w * resid ** 2))
    wss_tot = float(np.sum(w * (y - ybar_w) ** 2))
    wr2 = 1.0 - wss_res / wss_tot if wss_tot > 1e-30 else (1.0 if wss_res <= 1e-30 else float("nan"))
    return {
        "r2": float(r2), "weighted_r2": float(wr2),
        "rmse_Ma": float(np.sqrt(np.mean(resid ** 2))),
        "mae_Ma": float(np.mean(np.abs(resid))),
        "weighted_rmse_Ma": float(np.sqrt(wss_res / sw)),
    }


def run_time_scale(inst, seq, eval_result, cfg: dict[str, Any], *, system=None,
                   project_root: str | Path | None = None,
                   log_fn: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Compute the optional composite time scale and (if configured) age calibration."""
    coord_name = str(cfg.get("time_scale_coordinate", "composite")).strip().lower()
    if coord_name not in {"composite", "composite_normalized", "position"}:
        raise ValueError("time_scale_coordinate must be 'composite', 'composite_normalized' or 'position'")
    ts = compute_composite_time_scale(inst, seq, eval_result, system=system)
    events = ts["events"].copy()
    if coord_name == "composite":
        x_all = events["composite_coordinate"].to_numpy(dtype=float)
    elif coord_name == "composite_normalized":
        x_all = events["composite_normalized"].to_numpy(dtype=float)
    else:
        x_all = events["position"].to_numpy(dtype=float)
    events["x_coordinate"] = x_all

    events = events.copy()
    n_events = len(events)
    seq_list = [int(e) for e in seq]
    pos_of = {e: p for p, e in enumerate(seq_list)}
    label_by_event = {int(r.event_index): str(r.event_label)
                      for r in events.itertuples(index=False)}

    cfg_path = _text(cfg.get("age_calibration_path", ""))
    controls_out = None
    summary: dict[str, Any] = {"time_scale": dict(ts["summary"], coordinate=coord_name)}
    events["is_age_control"] = False

    if cfg_path:
        path = _resolve_path(cfg_path, project_root)
        if not path.exists():
            raise FileNotFoundError(f"Age calibration file not found: {path}")
        raw = _read_csv_flex(path)
        cols = set(raw.columns)
        if "age_Ma" not in cols:
            raise ValueError("Age calibration file needs column 'age_Ma'")
        has_label = "event_label" in cols
        has_id = "event_id" in cols
        if not has_label and not has_id:
            raise ValueError("Age calibration file needs 'event_label' and/or 'event_id'")
        labels_to_event: dict[str, int] = {}
        for t, name in enumerate(inst.taxa):
            labels_to_event[f"FAD|{name}"] = 2 * t
            labels_to_event[f"LAD|{name}"] = 2 * t + 1
        if system is not None:
            for m, mid in enumerate(system.marker_ids):
                labels_to_event[f"MARKER|{mid}"] = inst.M + m
        meta_by_index = {int(r.event_index): r for r in events.itertuples(index=False)}

        rows: list[dict[str, Any]] = []
        for row_i, r in raw.iterrows():
            raw_label = _text(r["event_label"]) if has_label else ""
            raw_id = _num(r["event_id"]) if has_id else None
            e1 = e2 = None
            if raw_label:
                if raw_label not in labels_to_event:
                    if raw_label.startswith("MARKER|") and system is None:
                        raise ValueError(
                            f"Age calibration row {row_i}: marker label '{raw_label}' needs "
                            "nonbiotic_events_path to be configured")
                    raise ValueError(f"Age calibration row {row_i}: unknown event_label '{raw_label}'")
                e1 = labels_to_event[raw_label]
            if raw_id is not None:
                if abs(raw_id - round(raw_id)) > 1e-6:
                    raise ValueError(f"Age calibration row {row_i}: event_id must be an integer")
                e2 = int(round(raw_id))
                if not 0 <= e2 < n_events:
                    raise ValueError(f"Age calibration row {row_i}: event_id {e2} outside 0..{n_events - 1}")
            if e1 is None and e2 is None:
                raise ValueError(f"Age calibration row {row_i}: no event_label/event_id given")
            if e1 is not None and e2 is not None and e1 != e2:
                raise ValueError(f"Age calibration row {row_i}: event_label and event_id disagree")
            e = e1 if e1 is not None else e2
            if e not in pos_of:
                raise ValueError(f"Age calibration row {row_i}: event {e} is not in the sequence")
            age = _num(r["age_Ma"])
            weight = _num(r["weight"]) if "weight" in cols else None
            weight = 1.0 if weight is None else float(weight)
            if not np.isfinite(weight) or weight <= 0:
                raise ValueError(f"Age calibration row {row_i}: weight must be a positive finite number")
            included = _parse_bool(r["include"], default=True) if "include" in cols else True
            if included and (age is None or not np.isfinite(age)):
                raise ValueError(f"Age calibration row {row_i}: age_Ma must be a finite number")
            cid = _text(r["control_id"]) if "control_id" in cols else ""
            if not cid:
                cid = f"C{int(row_i):03d}"
            meta = meta_by_index[e]
            rows.append({
                "control_id": cid, "input_row": int(row_i),
                "event_index": int(e),
                "event_id": (np.nan if meta.event_kind == "nonbiotic" else int(e)),
                "position": int(pos_of[e]),
                "event_label": label_by_event[e],
                "event_type": str(meta.event_type),
                "taxon": str(meta.taxon) if str(meta.taxon) != "nan" else "",
                "marker_id": str(meta.marker_id) if str(meta.marker_id) != "nan" else "",
                "x_coordinate": float(x_all[int(pos_of[e])]),
                "age_Ma": (np.nan if age is None else float(age)),
                "weight": float(weight), "included": bool(included),
                "note": _text(r["note"]) if "note" in cols else "",
            })
        if not rows:
            raise ValueError("Age calibration file contains no control rows")
        controls_df = pd.DataFrame(rows)
        inc = controls_df[controls_df["included"]].copy()
        if len(inc) < 2:
            raise ValueError("Age calibration needs at least two included controls")
        x = inc["x_coordinate"].to_numpy(dtype=float)
        y = inc["age_Ma"].to_numpy(dtype=float)
        w = inc["weight"].to_numpy(dtype=float)
        model = str(cfg.get("time_scale_model", "linear")).strip().lower()
        if model not in {"linear", "piecewise_linear"}:
            raise ValueError("time_scale_model must be 'linear' or 'piecewise_linear'")
        if model == "linear":
            slope, intercept, predict = _fit_linear(x, y, w)
            extra: dict[str, Any] = {
                "slope_Ma_per_unit": float(slope), "intercept_Ma": float(intercept),
                "formula": f"age_Ma = {intercept:.6g} + ({slope:.6g}) * x",
            }
        else:
            pmeta, predict = _fit_piecewise(x, y, w)
            slope = intercept = None
            extra = {
                "slope_Ma_per_unit": None, "intercept_Ma": None,
                "formula": (f"piecewise linear through {len(pmeta['anchors'])} isotonic age "
                            f"anchor(s) (non-increasing age along x)"),
                **pmeta,
            }
        pred_in = predict(x)
        metrics = _fit_metrics(y, pred_in, w)
        all_fit = predict(x_all)
        events["calibrated_age_Ma"] = all_fit
        included_events = set(inc["event_index"].astype(int))
        events["is_age_control"] = events["event_index"].astype(int).isin(included_events)
        fitted_map = {int(e): float(v) for e, v in zip(inc["event_index"], pred_in)}
        controls_df["fitted_age_Ma"] = [fitted_map.get(int(e), np.nan) if inc_flag else np.nan
                                        for e, inc_flag in zip(controls_df["event_index"], controls_df["included"])]
        controls_df["residual_Ma"] = controls_df["age_Ma"] - controls_df["fitted_age_Ma"]
        controls_out = controls_df[[
            "control_id", "input_row", "event_index", "event_id", "position",
            "event_label", "event_type", "taxon", "marker_id", "x_coordinate",
            "age_Ma", "weight", "included", "fitted_age_Ma", "residual_Ma", "note",
        ]]
        calib_summary = {
            "model": model, "coordinate": coord_name,
            "n_controls_total": int(len(controls_df)),
            "n_controls_included": int(len(inc)),
            "n_controls_excluded": int((~controls_df["included"]).sum()),
            "included_control_ids": inc["control_id"].astype(str).tolist(),
            "excluded_control_ids": controls_df.loc[~controls_df["included"], "control_id"].astype(str).tolist(),
            **extra,
            **metrics,
            "note": ("Ages are fitted only to user-supplied control points; extrapolation beyond the "
                     "control range and units of the composite coordinate depend on this model."),
        }
        summary["age_calibration"] = calib_summary
        if log_fn:
            slope_txt = (f"slope={slope:.6g} Ma/unit, intercept={intercept:.6g} Ma"
                         if model == "linear" else
                         f"{len(extra.get('anchors', []))} piecewise anchors")
            log_fn(f"age calibration ({model}, {len(inc)} controls): {slope_txt}; "
                   f"r2={metrics['r2']:.4f}, RMSE={metrics['rmse_Ma']:.4g} Ma")

    if log_fn:
        info = ts["summary"]
        log_fn(f"composite time scale: {info['n_events']} events, "
               f"{info['n_fallback_separation_steps']} fallback step(s), "
               f"span=[{info['composite_min']:.4g}, {info['composite_max']:.4g}]")
    return {
        "events": events,
        "section_scaling": ts["section_scaling"],
        "controls": controls_out,
        "summary": summary,
        "base_events": ts["events"],
    }
