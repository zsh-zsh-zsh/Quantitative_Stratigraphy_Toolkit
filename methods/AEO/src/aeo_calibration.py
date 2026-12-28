"""Optional age calibration for AEO event sequences (Alroy 1994, Fig. 6).

Alroy (1994) calibrated event sequences against dated faunal lists: each
calibration point is a faunal list (or two successive lists in one section),
its position is the median of the concurrent range-zone in event-number units,
and a separate reduced-major-axis (RMA) regression is fitted for each
stratigraphic/geographic group (Shungura; Koobi Fora + Nachukui), excluding
outliers explicitly.  This module provides the opt-in interface; default AEO
runs are unchanged.

Activation and config keys
--------------------------
``"age_calibration_path"``   CSV of control points (relative to the project
                             root unless absolute); when absent/blank no
                             calibration is performed
``"age_calibration_model"``  ``"rma"`` (default, reduced major axis, Alroy's
                             method) or ``"ols"`` (weighted least squares)

Control CSV schema
------------------
Required for every row:
    ``age_Ma``
    and either
    ``event_position``  0-based AEO event-sequence position, i.e. the
                        ``position`` column of ``tables/event_sequence.csv``
                        (for a list/two successive lists use the median of the
                        concurrent range-zone in event-number units)
    or both
    ``taxon``           exact taxon name as in ``event_sequence.csv``
    ``event_type``      ``FAD`` or ``LAD``
Optional columns:
    ``group``           group label; one regression is fitted per group
                        (default ``all``)
    ``control_id``      identifier (default ``C000``...)
    ``weight``          positive weight for ``ols`` only (default 1); for
                        ``rma`` weights must stay 1/blank
    ``include``         true/false (default true); false rows (e.g. early
                        Pliocene outliers in Alroy) are tabulated but excluded
                        from the fit
    ``note``            free text

RMA fit per group: ``slope = sign(r) * sd(age) / sd(event_position)``,
``intercept = mean(age) - slope * mean(event_position)``, ``r2 = r^2``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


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
    if v is None or pd.isna(v):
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


def _metrics(y: np.ndarray, pred: np.ndarray, w: np.ndarray) -> dict[str, float]:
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


def _safe(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        return None if not np.isfinite(fv) else fv
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return str(v)


def run_age_calibration(events_df: pd.DataFrame, cfg: dict[str, Any], *,
                        project_root: str | Path | None = None,
                        log_fn: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Fit optional per-group age calibration models to AEO events."""
    for col in ("position", "event_id", "event_type", "taxon"):
        if col not in events_df.columns:
            raise ValueError(f"events_df needs column '{col}'")
    raw_path = _text(cfg.get("age_calibration_path", ""))
    if not raw_path:
        raise ValueError("age_calibration_path is empty")
    model = str(cfg.get("age_calibration_model", "rma")).strip().lower()
    if model not in {"rma", "ols"}:
        raise ValueError("age_calibration_model must be 'rma' or 'ols'")

    ev = events_df[["position", "event_id", "event_type", "taxon"]].copy()
    ev["position"] = ev["position"].astype(int)
    ev["event_type"] = ev["event_type"].astype(str).str.strip().str.upper()
    ev["taxon"] = ev["taxon"].astype(str).str.strip()
    n_events = len(ev)
    if sorted(ev["position"].tolist()) != list(range(n_events)):
        raise ValueError("events_df positions must be 0..2T-1")
    pos_lookup = {int(r.position): r for r in ev.itertuples(index=False)}
    taxon_lookup: dict[tuple[str, str], Any] = {}
    for r in ev.itertuples(index=False):
        key = (str(r.taxon), str(r.event_type))
        if key in taxon_lookup:
            raise ValueError(f"Duplicate taxon/event_type in events_df: {key}")
        taxon_lookup[key] = r

    path = _resolve_path(raw_path, project_root)
    if not path.exists():
        raise FileNotFoundError(f"Age calibration file not found: {path}")
    raw = _read_csv_flex(path)
    cols = set(raw.columns)
    if "age_Ma" not in cols:
        raise ValueError("Age calibration file needs column 'age_Ma'")
    has_pos = "event_position" in cols
    has_taxon = "taxon" in cols and "event_type" in cols
    if not has_pos and not has_taxon:
        raise ValueError("Age calibration file needs 'event_position' or both 'taxon' and 'event_type'")

    rows: list[dict[str, Any]] = []
    for row_i, r in raw.iterrows():
        ep = _num(r["event_position"]) if has_pos else None
        t_name = _text(r["taxon"]) if "taxon" in cols else ""
        t_type = _text(r["event_type"]).upper() if "event_type" in cols else ""
        source = ""
        meta = None
        if ep is not None:
            if abs(ep - round(ep)) > 1e-6:
                raise ValueError(f"Age calibration row {row_i}: event_position must be an integer")
            p = int(round(ep))
            if p not in pos_lookup:
                raise ValueError(f"Age calibration row {row_i}: event_position {p} outside 0..{n_events - 1}")
            meta = pos_lookup[p]
            source = "event_position"
            if t_name or t_type:
                if t_type not in {"FAD", "LAD"} or (t_name, t_type) not in taxon_lookup:
                    raise ValueError(
                        f"Age calibration row {row_i}: taxon/event_type ({t_name!r}, {t_type!r}) not found")
                other = taxon_lookup[(t_name, t_type)]
                if int(other.position) != p:
                    raise ValueError(
                        f"Age calibration row {row_i}: event_position {p} disagrees with "
                        f"{t_type}|{t_name} (position {int(other.position)})")
        elif t_name or t_type:
            if not t_name or t_type not in {"FAD", "LAD"}:
                raise ValueError(
                    f"Age calibration row {row_i}: both taxon and event_type (FAD/LAD) are required")
            if (t_name, t_type) not in taxon_lookup:
                raise ValueError(f"Age calibration row {row_i}: unknown taxon/event_type {t_type}|{t_name}")
            meta = taxon_lookup[(t_name, t_type)]
            source = "taxon+event_type"
        if meta is None:
            raise ValueError(f"Age calibration row {row_i}: no event_position or taxon+event_type given")
        p = int(meta.position)
        group = _text(r["group"]) if "group" in cols else ""
        if not group:
            group = "all"
        cid = _text(r["control_id"]) if "control_id" in cols else ""
        if not cid:
            cid = f"C{int(row_i):03d}"
        age = _num(r["age_Ma"])
        weight = _num(r["weight"]) if "weight" in cols else None
        weight = 1.0 if weight is None else float(weight)
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError(f"Age calibration row {row_i}: weight must be a positive finite number")
        included = _parse_bool(r["include"], default=True) if "include" in cols else True
        if included and (age is None or not np.isfinite(age)):
            raise ValueError(f"Age calibration row {row_i}: age_Ma must be a finite number")
        rows.append({
            "control_id": cid, "group": group, "input_row": int(row_i),
            "event_position": p, "event_id": int(meta.event_id),
            "event_type": str(meta.event_type), "taxon": str(meta.taxon),
            "age_Ma": (np.nan if age is None else float(age)),
            "weight": weight, "included": bool(included),
            "source": source, "fitted_age_Ma": np.nan, "residual_Ma": np.nan,
            "note": _text(r["note"]) if "note" in cols else "",
        })
    if not rows:
        raise ValueError("Age calibration file contains no control rows")
    controls = pd.DataFrame(rows)
    inc = controls[controls["included"]].copy()
    if len(inc) < 2:
        raise ValueError("Age calibration needs at least two included control points")
    if model == "rma" and np.any(np.abs(inc["weight"].to_numpy(dtype=float) - 1.0) > 1e-12):
        raise ValueError("RMA age calibration does not support weights; leave weight blank/1 or use model='ols'")

    fits_rows: list[dict[str, Any]] = []
    age_frames: list[pd.DataFrame] = []
    ev_sorted = ev.sort_values("position", kind="mergesort").reset_index(drop=True)
    for group in sorted(inc["group"].unique().tolist()):
        sub = inc[inc["group"] == group]
        idx = sub.index
        x = sub["event_position"].to_numpy(dtype=float)
        y = sub["age_Ma"].to_numpy(dtype=float)
        w = sub["weight"].to_numpy(dtype=float)
        if len(sub) < 2:
            raise ValueError(f"Group '{group}' needs at least two included control points")
        if float(np.var(x)) <= 1e-30:
            raise ValueError(f"Group '{group}' controls have identical event_position")
        if float(np.var(y)) <= 1e-30:
            raise ValueError(f"Group '{group}' controls have identical age_Ma")
        if model == "rma":
            sx = float(np.std(x, ddof=1))
            sy = float(np.std(y, ddof=1))
            r = float(np.corrcoef(x, y)[0, 1])
            sign = 1.0 if r >= 0 else -1.0
            slope = sign * sy / sx
            intercept = float(y.mean() - slope * x.mean())
        else:
            sw = float(w.sum())
            xbar = float(np.sum(w * x) / sw)
            ybar = float(np.sum(w * y) / sw)
            sxx = float(np.sum(w * (x - xbar) ** 2))
            if sxx <= 1e-30:
                raise ValueError(f"Group '{group}' controls have no weighted variance in event_position")
            sxy = float(np.sum(w * (x - xbar) * (y - ybar)))
            slope = sxy / sxx
            intercept = float(ybar - slope * xbar)
        pred = intercept + slope * x
        metrics = _metrics(y, pred, w)
        formula = f"age_Ma = {intercept:.6g} + ({slope:.6g}) * event_position"
        fits_rows.append({
            "group": group, "model": model, "n_controls": int(len(sub)),
            "x_min": float(x.min()), "x_max": float(x.max()),
            "age_min_Ma": float(y.min()), "age_max_Ma": float(y.max()),
            "slope_Ma_per_position": float(slope), "intercept_Ma": float(intercept),
            **metrics, "formula": formula,
        })
        controls.loc[idx, "fitted_age_Ma"] = pred
        controls.loc[idx, "residual_Ma"] = y - pred
        ev_pred = intercept + slope * ev_sorted["position"].to_numpy(dtype=float)
        age_frames.append(pd.DataFrame({
            "group": group, "model": model,
            "event_position": ev_sorted["position"].to_numpy(dtype=int),
            "event_id": ev_sorted["event_id"].to_numpy(dtype=int),
            "event_type": ev_sorted["event_type"].astype(str).to_numpy(),
            "taxon": ev_sorted["taxon"].astype(str).to_numpy(),
            "predicted_age_Ma": ev_pred,
        }))
        if log_fn:
            log_fn(f"AEO age calibration [{group}] ({model}, {len(sub)} controls): "
                   f"slope={slope:.6g} Ma/event, intercept={intercept:.6g} Ma, "
                   f"r2={metrics['r2']:.4f}, RMSE={metrics['rmse_Ma']:.4g} Ma")

    fit_cols = [
        "group", "model", "n_controls", "x_min", "x_max", "age_min_Ma", "age_max_Ma",
        "slope_Ma_per_position", "intercept_Ma", "r2", "weighted_r2", "rmse_Ma",
        "mae_Ma", "weighted_rmse_Ma", "formula",
    ]
    fits_df = pd.DataFrame(fits_rows)[fit_cols]
    controls_df = controls[[
        "control_id", "group", "input_row", "event_position", "event_id", "event_type",
        "taxon", "age_Ma", "weight", "included", "source", "fitted_age_Ma",
        "residual_Ma", "note",
    ]]
    event_ages_df = pd.concat(age_frames, ignore_index=True)
    summary = {
        "model": model,
        "n_groups": int(len(fits_rows)),
        "n_controls_total": int(len(controls_df)),
        "n_controls_included": int(len(inc)),
        "n_controls_excluded": int((~controls_df["included"]).sum()),
        "included_control_ids": controls_df.loc[controls_df["included"], "control_id"].astype(str).tolist(),
        "excluded_control_ids": controls_df.loc[~controls_df["included"], "control_id"].astype(str).tolist(),
        "groups": [{k: _safe(v) for k, v in row.items()} for row in fits_rows],
        "files": {
            "fits": "tables/age_calibration_fits.csv",
            "controls": "tables/age_calibration_controls.csv",
            "event_ages": "tables/age_calibration_event_ages.csv",
        },
        "note": ("Alroy (1994) Fig. 6 style calibration fitted separately per group; event_position "
                 "is the 0-based AEO event-sequence position (use the median of the concurrent "
                 "range-zone for a species list or two successive lists). Default model is RMA "
                 "('rma'); OLS ('ols') is available as an option."),
    }
    if log_fn:
        log_fn(f"AEO age calibration done: {len(fits_rows)} group model(s), "
               f"{len(inc)}/{len(controls_df)} controls included")
    return {"fits": fits_df, "controls": controls_df, "event_ages": event_ages_df, "summary": summary}
