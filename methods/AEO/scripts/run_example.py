"""Run the AEO appearance-event ordination pipeline on a configured section subset."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

METHOD_DIR = Path(__file__).resolve().parents[1]
ROOT = METHOD_DIR.parents[1]
sys.path.insert(0, str(METHOD_DIR / "src"))

import numpy as np
import pandas as pd

from aeo_data import load_dataset_from_config
from aeo_calibration import run_age_calibration
from aeo_core import AEOConfig, build_fl_matrix, run_aeo
from aeo_plotting import (
    plot_convergence, plot_fl_coverage, plot_score_profiles, plot_section_fence,
    plot_section_fence_computed, plot_taxon_ranges, plot_taxon_ranges_standard,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    t_start = time.time()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    md, raw_audit = load_dataset_from_config(cfg, project_root=ROOT)
    K = build_fl_matrix(md)
    acfg = cfg.get("aeo", {})
    aeo_cfg = AEOConfig(
        init=str(acfg.get("init", "ca")),
        tol=float(acfg.get("tol", 1e-4)),
        max_iter=int(acfg.get("max_iter", 1500)),
        cycle_tol=float(acfg.get("cycle_tol", 1e-8)),
        cycle_lookback=int(acfg.get("cycle_lookback", 300)),
        stop_on_cycle=bool(acfg.get("stop_on_cycle", True)),
    )
    res = run_aeo(md, K, aeo_cfg)
    runs_df = pd.DataFrame(res["simultaneous_runs"])

    run_name = cfg.get("run_name", "aeo_run")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "example" / "results" / run_name
    tables_dir, fig_dir = out_dir / "tables", out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    T = md.T
    sequence = res["sequence"]
    event_rows = []
    for pos, (typ, i) in enumerate(sequence):
        eid = 2 * i + (0 if typ == "FAD" else 1)
        event_rows.append({
            "position": pos, "event_id": eid, "event_type": typ,
            "taxon_index": i, "taxon": md.taxa[i],
        })
    events_df = pd.DataFrame(event_rows)
    events_df.to_csv(tables_dir / "event_sequence.csv", index=False)
    runs_df.to_csv(tables_dir / "simultaneous_event_runs.csv", index=False)

    fad_pos = res["fad_pos"]
    lad_pos = res["lad_pos"]
    scores_df = pd.DataFrame({
        "taxon_index": np.arange(T, dtype=int),
        "taxon": md.taxa,
        "initial_score": res["initial_scores"],
        "FAE_score": res["FAE_scores"],
        "LAE_score": res["LAE_scores"],
        "FAE_rank": res["fae_rank"],
        "LAE_rank": res["lae_rank"],
        "FAD_position": fad_pos,
        "LAD_position": lad_pos,
        "FAD_event_id": 2 * np.arange(T, dtype=int),
        "LAD_event_id": 2 * np.arange(T, dtype=int) + 1,
        "n_sections_present": (md.base >= 0).sum(axis=1),
        "n_observed_horizons": md.presence.sum(axis=0).astype(int),
    })
    scores_df.to_csv(tables_dir / "taxon_scores.csv", index=False)

    trace_df = pd.DataFrame(res["trace"])
    trace_df.to_csv(tables_dir / "convergence.csv", index=False)

    age_cal_summary = None
    if str(cfg.get("age_calibration_path", "") or "").strip():
        cal = run_age_calibration(events_df, cfg, project_root=ROOT)
        cal["fits"].to_csv(tables_dir / "age_calibration_fits.csv", index=False)
        cal["controls"].to_csv(tables_dir / "age_calibration_controls.csv", index=False)
        cal["event_ages"].to_csv(tables_dir / "age_calibration_event_ages.csv", index=False)
        age_cal_summary = cal["summary"]

    # ---- unified deliverables: taxon range table and local horizon sequence ----
    pos_unit = "AEO event-sequence position (0 = oldest)"
    taxon_ranges = pd.DataFrame({
        "taxon_index": np.arange(T, dtype=int),
        "taxon": md.taxa,
        "n_sections_present": scores_df["n_sections_present"].to_numpy(dtype=int),
        "n_observed_horizons": scores_df["n_observed_horizons"].to_numpy(dtype=int),
        "FAD_position": fad_pos,
        "LAD_position": lad_pos,
        "range_span": lad_pos - fad_pos,
        "position_unit": pos_unit,
        "FAD_event_id": scores_df["FAD_event_id"].to_numpy(dtype=int),
        "LAD_event_id": scores_df["LAD_event_id"].to_numpy(dtype=int),
        "FAE_score": scores_df["FAE_score"].to_numpy(),
        "LAE_score": scores_df["LAE_score"].to_numpy(),
        "FAE_rank": scores_df["FAE_rank"].to_numpy(),
        "LAE_rank": scores_df["LAE_rank"].to_numpy(),
    })
    taxon_ranges.to_csv(tables_dir / "taxon_ranges.csv", index=False)

    hz = md.horizons.sort_values("horizon_id").reset_index(drop=True)
    if not (hz["horizon_id"].to_numpy() == np.arange(md.H)).all():
        raise RuntimeError("MethodData horizon_id must match the horizon row order")
    si = hz["section_index"].to_numpy(dtype=int)
    lh = hz["local_h"].to_numpy(dtype=int)
    ev_at = {(int(s), int(h)): [] for s, h in zip(si, lh)}
    for t in range(T):
        for s in range(md.S):
            b = int(md.base[t, s])
            if b < 0:
                continue
            ev_at[(s, b)].append("FAD|" + md.taxa[t])
            ev_at[(s, int(md.top[t, s]))].append("LAD|" + md.taxa[t])
    gpos = np.full(md.H, np.nan)
    basis = np.array(["local_h_interpolation"] * md.H, dtype=object)
    for s in range(md.S):
        mask = si == s
        hs = lh[mask].astype(float)
        acc = {int(h): [] for h in hs}
        for t in range(T):
            b = int(md.base[t, s])
            if b < 0:
                continue
            acc[b].append(float(fad_pos[t]))
            acc[int(md.top[t, s])].append(float(lad_pos[t]))
        anchors = np.array([h for h in hs if acc[int(h)]], dtype=float)
        means = np.array([np.mean(acc[int(h)]) for h in anchors], dtype=float)
        gpos[mask] = np.interp(hs, anchors, means)
        for idx in np.nonzero(mask)[0]:
            if acc[int(lh[idx])]:
                basis[idx] = "local_events_mean"
    lseq = pd.DataFrame({
        "section_index": si,
        "section_id": hz["section_id"].astype(str).to_numpy(),
        "horizon_id": hz["horizon_id"].to_numpy(dtype=int),
        "local_h": lh,
        "depth_from": hz["depth_from"].to_numpy(dtype=float),
        "depth_to": hz["depth_to"].to_numpy(dtype=float),
        "depth_mid": hz["depth_mid"].to_numpy(dtype=float),
        "n_occ": hz["n_occ"].to_numpy(dtype=int),
        "n_taxa": hz["n_taxa"].to_numpy(dtype=int),
        "n_local_events": [len(ev_at[(int(s), int(h))]) for s, h in zip(si, lh)],
        "local_events": [";".join(ev_at[(int(s), int(h))]) for s, h in zip(si, lh)],
        "taxa_at_horizon": [";".join(md.taxa[j] for j in np.nonzero(md.presence[i])[0]) for i in range(md.H)],
        "global_position": gpos,
        "position_unit": pos_unit,
        "position_basis": basis,
    })
    lseq = lseq.sort_values(["global_position", "section_index", "local_h"], kind="mergesort").reset_index(drop=True)
    lseq.insert(0, "sequence_rank", np.arange(len(lseq), dtype=int))
    lseq = lseq[["sequence_rank", "global_position", "position_unit", "position_basis",
                 "section_index", "section_id", "horizon_id", "local_h",
                 "depth_from", "depth_to", "depth_mid", "n_occ", "n_taxa",
                 "n_local_events", "local_events", "taxa_at_horizon"]]
    lseq.to_csv(tables_dir / "local_sequence.csv", index=False)
    drops = []
    for s in range(md.S):
        v = lseq.loc[lseq["section_index"] == s].sort_values("local_h")["global_position"].to_numpy(dtype=float)
        d = np.diff(v)
        d = d[np.isfinite(d)]
        drops.append(float(-d.min()) if len(d) and d.min() < 0 else 0.0)
    seq_diag = {
        "n_sections_with_position_drop": int(sum(1 for x in drops if x > 1e-9)),
        "max_within_section_drop": float(max(drops)) if drops else 0.0,
    }

    known_total = int(res["known_total"])
    known_self = T
    known_nonself = int(res["known_nonself"])
    implied_total = int(res["implied_total"])
    implied_nonself = int(res["implied_nonself"])
    unknown_implied = int(res["unknown_implied"])
    unknown_implied_nonself = int(res["unknown_implied_nonself"])
    fl_stats = {
        "known_total": known_total, "known_self": known_self,
        "known_nonself": known_nonself, "implied_total": implied_total,
        "unknown_implied": unknown_implied,
    }

    title_suffix = f"{run_name}  (T={T} taxa, S={md.S} sections, H={md.H} horizons)"
    plot_convergence(trace_df, fig_dir / "aeo_convergence.png",
                     f"AEO score iteration — {title_suffix}", {
                         "n_iter": res["n_iter"], "converged": res["converged"],
                         "cycle_start": res["cycle_start"], "cycle_period": res["cycle_period"],
                         "stop_reason": res["stop_reason"],
                     })
    plot_score_profiles(scores_df, fig_dir / "aeo_score_profiles.png",
                        f"AEO FAE/LAE score profiles — {title_suffix}")
    plot_taxon_ranges(scores_df, fig_dir / "aeo_taxon_ranges.png",
                      f"Taxon FAD-LAD intervals in AEO event sequence — {title_suffix}")
    plot_fl_coverage(fl_stats, fig_dir / "aeo_fl_coverage.png",
                     f"Known vs implied F/L statements — {title_suffix}")
    plot_taxon_ranges_standard(taxon_ranges, fig_dir / "taxon_ranges.png",
                               f"Taxon ranges in the AEO event sequence — {title_suffix}",
                               "Position in AEO event sequence (0 = oldest)")
    plot_section_fence(
        lseq, md.base, md.top, md.sections, fig_dir / "section_fence.png",
        f"AEO section fence of local horizons — {title_suffix}",
        "AEO event-sequence position (0 = oldest)",
        "Posts: sections; horizontal bars: fossiliferous local horizons at their sequence position; "
        "wire lines: lowest (FAD) and highest (LAD) finds of taxa shared by adjacent sections.\n"
        "Horizon position = mean AEO event-sequence position of the local FAD/LAD events at that horizon "
        "(linear in local_h between such horizons).")
    plot_section_fence_computed(
        lseq, taxon_ranges, md.sections, fig_dir / "section_fence_computed.png",
        f"AEO section fence with computed FAD/LAD ties — {title_suffix}",
        "AEO event-sequence position (0 = oldest)",
        "Posts: sections; horizontal bars: fossiliferous local horizons at their sequence position; "
        "horizontal ties: computed FAD (blue) and LAD (orange) positions of taxa shared by adjacent "
        "sections; level ties cannot cross.\n"
        "Horizon position = mean AEO event-sequence position of the local FAD/LAD events at that horizon "
        "(linear in local_h between such horizons).")
    figs = sorted(p.name for p in fig_dir.glob("*.png"))

    summary = {
        "method": "AEO",
        "run_name": run_name,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime_sec": round(time.time() - t_start, 3),
        "config": cfg,
        "raw_audit": raw_audit,
        "instance": md.audit,
        "fl_matrix": {
            "T_taxa": int(T),
            "known_total": known_total,
            "known_self": known_self,
            "known_nonself": known_nonself,
            "known_density": round(known_nonself / (T * (T - 1)), 6) if T > 1 else None,
            "implied_total": implied_total,
            "implied_nonself": implied_nonself,
            "unknown_implied": unknown_implied,
            "unknown_implied_nonself": unknown_implied_nonself,
            "known_fraction_of_implied": round(float(res["known_fraction"]), 6) if res["known_fraction"] else None,
            "known_fraction_of_implied_nonself": round(float(res["known_fraction_nonself"]), 6) if res["known_fraction_nonself"] else None,
            "violations_of_known": int(res["violations"]),
        },
        "algorithm": {
            "init": aeo_cfg.init, "tol": aeo_cfg.tol, "max_iter": aeo_cfg.max_iter,
            "cycle_tol": aeo_cfg.cycle_tol, "cycle_lookback": aeo_cfg.cycle_lookback,
            "stop_on_cycle": bool(aeo_cfg.stop_on_cycle),
            "converged_by_tolerance": bool(res["converged"]),
            "stop_reason": res["stop_reason"],
            "n_iter": int(res["n_iter"]),
            "cycle_start": res["cycle_start"], "cycle_period": res["cycle_period"],
            "last_max_delta": float(res["last_max_delta"]),
            "cycle_max_delta": float(res["cycle_max_delta"]),
            "score_stabilization": (
                "average of scores over one detected cycle" if res["stop_reason"] == "cycle" else
                "last scores at tolerance" if res["stop_reason"] == "tolerance" else
                "average of scores over final window"
            ),
            "scan_rule": "columns in ascending LAE score order; before LAD_j emit unseen FAE_i with K[i,j]=1 ordered by FAE score then taxon index",
            "postprocessing": "runs of consecutive FAE or LAE are grouped as simultaneous: FAE runs use the highest event position, LAE runs the lowest",
        },
        "result": {
            "n_events": int(2 * T),
            "initial_score_unique_values": int(len(np.unique(np.round(res["initial_scores"], 10)))),
            "FAE_score_unique_values": int(len(np.unique(np.round(res["FAE_scores"], 10)))),
            "LAE_score_unique_values": int(len(np.unique(np.round(res["LAE_scores"], 10)))),
            "FAE_score_range": [float(res["FAE_scores"].min()), float(res["FAE_scores"].max())],
            "LAE_score_range": [float(res["LAE_scores"].min()), float(res["LAE_scores"].max())],
        },
        "deliverables": {
            "taxon_ranges": {
                "table": "tables/taxon_ranges.csv", "figure": "figures/taxon_ranges.png",
                "position_unit": pos_unit, "n_taxa": int(len(taxon_ranges)),
                "n_taxa_with_position": int(np.isfinite(taxon_ranges["FAD_position"].to_numpy(dtype=float)).sum()),
            },
            "local_sequence": {
                "table": "tables/local_sequence.csv", "figure": "figures/section_fence.png",
                "position_unit": pos_unit,
                "position_rule": "mean position of the FAD/LAD events recorded at the horizon; linear interpolation in local_h where no event falls on the horizon",
                "n_horizons": int(len(lseq)),
                "position_basis_counts": {str(k): int(v) for k, v in pd.Series(basis).value_counts().items()},
                **seq_diag,
            },
            "section_fence_computed": {
                "figure": "figures/section_fence_computed.png",
                "taxon_ranges": "tables/taxon_ranges.csv",
                "local_sequence": "tables/local_sequence.csv",
                "tie_rule": "level tie lines at each taxon's computed FAD_position and LAD_position "
                            "between adjacent sections that both contain the taxon; level ties cannot cross",
            },
        },
        **({"age_calibration": age_cal_summary} if age_cal_summary is not None else {}),
        "files": {"tables": sorted(p.name for p in tables_dir.glob("*")), "figures": figs},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log = [
        f"AEO run {run_name} finished at {summary['generated_utc']} in {summary['runtime_sec']} s",
        f"instance: S={md.S} T={md.T} H={md.H}",
        f"iteration: stop={res['stop_reason']} n_iter={res['n_iter']} cycle_start={res['cycle_start']} period={res['cycle_period']} last_delta={res['last_max_delta']:.6g}",
        f"F/L matrix: known={known_total} nonself={known_nonself} implied={implied_total} unknown={unknown_implied} known_fraction={res['known_fraction']:.4f} violations={res['violations']}",
        f"F/L matrix (nonself only): known={known_nonself} implied={implied_nonself} unknown={unknown_implied_nonself} known_fraction={res['known_fraction_nonself']:.4f}",
        *([f"age calibration: model={age_cal_summary['model']} groups={age_cal_summary['n_groups']} "
           f"controls_included={age_cal_summary['n_controls_included']}/{age_cal_summary['n_controls_total']}"]
          if age_cal_summary is not None else []),
        f"figures: {figs}",
    ]
    (out_dir / "run.log").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
