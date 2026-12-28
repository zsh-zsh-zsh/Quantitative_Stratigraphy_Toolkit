"""Run the RASC ranking, scaling and PPL pipeline on a configured section subset."""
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

from rasc_data import load_dataset_from_config
from rasc_core import (
    RASCConfig, _kendall_distance, build_event_levels, load_event_weights, order_stats,
    pair_sample_sizes, ppl_analysis, probit_scale, probit_scale_eq2,
    ranked_optimum_sequence, scaled_order_from_positions, superposition_matrix,
)
from rasc_plotting import (
    plot_ppl_grid, plot_ranking_convergence, plot_ranked_vs_scaled, plot_section_fence,
    plot_section_fence_computed, plot_superposition_matrix, plot_taxon_ranges_rasc,
    plot_taxon_ranges_standard,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    t_start = time.time()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    md, raw_audit = load_dataset_from_config(cfg, project_root=ROOT)
    rcfg = RASCConfig(
        mns=int(cfg.get("mns", 2)),
        end_alpha=float(cfg.get("end_alpha", 0.5)),
        end_correction=str(cfg.get("end_correction", "jeffreys")),
        weight_mode=str(cfg.get("weight_mode", "probit_inv_var")),
        max_moves=int(cfg.get("max_moves", 20000)),
        ppl_degree=int(cfg.get("ppl_degree", 1)),
        scaling_method=str(cfg.get("scaling_method", "eq2")),
        eq2_neighbor_margin=int(cfg.get("eq2_neighbor_margin", 5)),
        eq2_tie_tol=float(cfg.get("eq2_tie_tol", 1e-12)),
    )
    if rcfg.ppl_degree not in (1, 2):
        raise ValueError("RASC ppl_degree must be 1 or 2")
    if rcfg.scaling_method not in ("wls", "eq2"):
        raise ValueError("RASC scaling_method must be 'eq2' (default) or 'wls'")
    if rcfg.eq2_tie_tol < 0:
        raise ValueError("RASC eq2_tie_tol must be >= 0")
    unique_taxa = cfg.get("unique_taxa")
    events_df, levels, selected_mask = build_event_levels(md, mns=rcfg.mns, unique_taxa=unique_taxa)
    F2 = superposition_matrix(levels)
    E = len(events_df)
    if E == 0:
        raise RuntimeError("RASC: no events selected (check mns)")

    weights_path_text = str(cfg.get("event_weights_path", "") or "").strip()
    event_weights = None
    if weights_path_text:
        event_weights = load_event_weights(weights_path_text, events_df, project_root=ROOT)
    rank_res = ranked_optimum_sequence(F2, rcfg)
    if rcfg.scaling_method == "eq2":
        scale_res = probit_scale_eq2(
            F2, rank_res["ranked_position"], alpha=rcfg.end_alpha,
            weight_mode=rcfg.weight_mode, end_correction=rcfg.end_correction,
            neighbor_margin=rcfg.eq2_neighbor_margin, tie_tol=rcfg.eq2_tie_tol,
            event_weights=event_weights)
    else:
        scale_res = probit_scale(F2, alpha=rcfg.end_alpha, weight_mode=rcfg.weight_mode,
                                 end_correction=rcfg.end_correction,
                                 event_weights=event_weights)
    scaled_order, scaled_rank_pos = scaled_order_from_positions(scale_res["position"])
    scaled_stats = order_stats(F2, scaled_order)
    ranked_pos = rank_res["ranked_position"]
    kendall = _kendall_distance(ranked_pos, scaled_order)
    shifts = scaled_rank_pos - ranked_pos
    max_shift = int(np.max(np.abs(shifts))) if E else 0

    horizons_per_section = [
        int((md.horizons["section_index"] == s).sum()) for s in range(md.S)
    ]
    section_df, event_ppl_df, taxon_df = ppl_analysis(
        levels, ranked_pos, events_df, md.sections, scale_res["position"],
        horizons_per_section=horizons_per_section, degree=rcfg.ppl_degree,
    )

    run_name = cfg.get("run_name", "rasc_run")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "example" / "results" / run_name
    tables_dir, fig_dir = out_dir / "tables", out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    events_out = events_df.copy()
    events_out["ranked_position"] = ranked_pos
    events_out["scaled_position"] = scale_res["position"]
    events_out["scaled_rank_position"] = scaled_rank_pos
    events_out["rank_shift"] = shifts
    events_out = events_out.sort_values("ranked_position").reset_index(drop=True)
    events_out.drop(columns=["event_index"]).to_csv(tables_dir / "ranked_sequence.csv", index=False)
    events_out.sort_values("scaled_rank_position").drop(columns=["event_index"]).to_csv(
        tables_dir / "scaled_sequence.csv", index=False)
    events_out.drop(columns=["event_index"]).to_csv(tables_dir / "event_scores.csv", index=False)

    trace_df = pd.DataFrame(rank_res["trace"])
    if len(trace_df):
        trace_df = trace_df[["move", "event_index", "from_pos", "to_pos", "delta_f2"]]
    else:
        trace_df = pd.DataFrame(columns=["move", "event_index", "from_pos", "to_pos", "delta_f2"])
    total_f2 = max(1, int(rank_res["final_stats"]["total_f2"]))
    sat_initial = int(rank_res["initial_stats"]["satisfied_f2"])
    if len(trace_df):
        trace_df["satisfied_f2_cum"] = sat_initial + np.cumsum(trace_df["delta_f2"].to_numpy())
        trace_df["agreement_fraction"] = trace_df["satisfied_f2_cum"] / total_f2
    else:
        trace_df["satisfied_f2_cum"] = []
        trace_df["agreement_fraction"] = []
    trace_df.to_csv(tables_dir / "ranking_search_trace.csv", index=False)

    section_df.to_csv(tables_dir / "section_ppl.csv", index=False)
    event_ppl_df.to_csv(tables_dir / "section_event_ppl.csv", index=False)

    # ---- unified deliverables: taxon range table (ranked positions + RASC-specific columns) ----
    pos_unit = "RASC ranked sequence position (0 = oldest)"
    ev_ti = events_df["taxon_index"].to_numpy(dtype=int)
    if not np.isin(ev_ti, np.arange(md.T)).all():
        raise RuntimeError("RASC event table references taxa outside the retained dataset")
    is_fad = events_df["event_type"].to_numpy() == "FAD"
    fad_t = np.full(md.T, np.nan)
    lad_t = np.full(md.T, np.nan)
    sr_fad_t = np.full(md.T, np.nan)
    sr_lad_t = np.full(md.T, np.nan)
    fad_t[ev_ti[is_fad]] = ranked_pos[is_fad]
    lad_t[ev_ti[~is_fad]] = ranked_pos[~is_fad]
    sr_fad_t[ev_ti[is_fad]] = scaled_rank_pos[is_fad]
    sr_lad_t[ev_ti[~is_fad]] = scaled_rank_pos[~is_fad]
    tx = taxon_df.sort_values("taxon_index").set_index("taxon_index").reindex(np.arange(md.T))
    ti = np.arange(md.T)
    taxon_ranges = pd.DataFrame({
        "taxon_index": ti,
        "taxon": np.asarray(md.taxa, dtype=object),
        "n_sections_present": (md.base >= 0).sum(axis=1).astype(int),
        "n_observed_horizons": md.presence.sum(axis=0).astype(int),
        "FAD_position": fad_t,
        "LAD_position": lad_t,
        "range_span": lad_t - fad_t,
        "position_unit": pos_unit,
    })
    for col in ["s_FAD", "s_LAD", "min_FO_residual", "max_LO_residual", "residual_range",
                "min_FAD_rel_level", "max_LAD_rel_level", "observed_range",
                "scaled_FAD_position", "scaled_LAD_position", "scaled_range"]:
        taxon_ranges[col] = tx[col].to_numpy(dtype=float)
    taxon_ranges["scaled_rank_FAD_position"] = sr_fad_t
    taxon_ranges["scaled_rank_LAD_position"] = sr_lad_t
    taxon_ranges.to_csv(tables_dir / "taxon_ranges.csv", index=False)
    taxon_df = taxon_ranges

    hz = md.horizons.sort_values("horizon_id").reset_index(drop=True)
    if not (hz["horizon_id"].to_numpy() == np.arange(md.H)).all():
        raise RuntimeError("MethodData horizon_id must match the horizon row order")
    si = hz["section_index"].to_numpy(dtype=int)
    lh = hz["local_h"].to_numpy(dtype=int)
    ev_at = {(int(s), int(h)): [] for s, h in zip(si, lh)}
    for t in range(md.T):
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
        for t in range(md.T):
            b = int(md.base[t, s])
            if b < 0:
                continue
            acc[b].append(float(fad_t[t]))
            acc[int(md.top[t, s])].append(float(lad_t[t]))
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

    N = pair_sample_sizes(F2)
    comparable = np.triu(N > 0, 1)
    n_pairs = int(comparable.sum())
    total_section_pair_obs = int(N.sum() // 2)
    sup_summary = pd.DataFrame([{
        "n_events": int(E),
        "comparable_event_pairs": n_pairs,
        "event_pairs_with_observations": int(((F2 + F2.T) > 0).sum() // 2),
        "total_section_pair_observations": total_section_pair_obs,
        "max_shared_sections_pair": int(N.max()) if E else 0,
        "mean_shared_sections_per_comparable_pair": round(float(N[comparable].mean()), 3) if n_pairs else 0.0,
    }])
    sup_summary.to_csv(tables_dir / "superposition_summary.csv", index=False)

    agreement_curve = [sat_initial / total_f2] + trace_df["agreement_fraction"].tolist() \
        if len(trace_df) else [sat_initial / total_f2]

    n_taxa_selected = int(events_df["taxon_index"].nunique())
    title_suffix = f"{run_name}  (E={E} events, T={n_taxa_selected} taxa, S={md.S} sections)"
    plot_ppl_grid(event_ppl_df, section_df, fig_dir / "rasc_ppl.png",
                  f"RASC probable position lines by section — {title_suffix}")
    plot_superposition_matrix(F2, rank_res["order"], rank_res["final_stats"],
                              fig_dir / "rasc_superposition_matrix.png",
                              f"RASC superposition margins in ranked order — {title_suffix}")
    plot_ranked_vs_scaled(events_out, ranked_pos, scale_res["position"], scaled_rank_pos, kendall,
                          fig_dir / "rasc_ranked_vs_scaled.png",
                          f"RASC ranked vs scaled event positions — {title_suffix}")
    plot_ranking_convergence(agreement_curve, rank_res["final_stats"]["agreement_fraction"],
                             fig_dir / "rasc_ranking_convergence.png",
                             f"RASC pairwise agreement during ranking search — {title_suffix}")
    plot_taxon_ranges_rasc(taxon_df, fig_dir / "rasc_taxon_ranges.png",
                           f"Taxon ranges on RASC scaled sequence — {title_suffix}")
    plot_taxon_ranges_standard(taxon_ranges, fig_dir / "taxon_ranges.png",
                               f"Taxon ranges in the RASC ranked sequence — {title_suffix}",
                               "RASC ranked sequence position (0 = oldest)")
    plot_section_fence(
        lseq, md.base, md.top, md.sections, fig_dir / "section_fence.png",
        f"RASC section fence of local horizons — {title_suffix}",
        "RASC ranked-sequence position (0 = oldest)",
        "Posts: sections; horizontal bars: fossiliferous local horizons at their ranked position; "
        "wire lines: lowest (FAD) and highest (LAD) finds of taxa shared by adjacent sections.\n"
        "Horizon position = mean RASC ranked-sequence position of the local FAD/LAD events at that horizon "
        "(linear in local_h between such horizons).")
    plot_section_fence_computed(
        lseq, taxon_ranges, md.sections, fig_dir / "section_fence_computed.png",
        f"RASC section fence with computed FAD/LAD ties — {title_suffix}",
        "RASC ranked-sequence position (0 = oldest)",
        "Posts: sections; horizontal bars: fossiliferous local horizons at their ranked position; "
        "horizontal ties: computed FAD (blue) and LAD (orange) positions of taxa shared by adjacent "
        "sections; level ties cannot cross.\n"
        "Horizon position = mean RASC ranked-sequence position of the local FAD/LAD events at that horizon "
        "(linear in local_h between such horizons).")
    figs = sorted(p.name for p in fig_dir.glob("*.png"))

    summary = {
        "method": "RASC",
        "run_name": run_name,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime_sec": round(time.time() - t_start, 3),
        "config": cfg,
        "raw_audit": raw_audit,
        "instance": md.audit,
        "events": {
            "E_events": int(E), "T_taxa_selected": n_taxa_selected,
            "mns": rcfg.mns, "taxa_retained_total": int(md.T),
        },
        "superposition": {
            "comparable_event_pairs": n_pairs,
            "total_section_pair_observations": total_section_pair_obs,
            "max_shared_sections_pair": int(N.max()) if E else 0,
            "tie_rule": "coincident FO/LO at the same local horizon scores 0.5 in each direction",
        },
        "ranking": {
            "initial_stats": rank_res["initial_stats"],
            "final_stats": rank_res["final_stats"],
            "n_moves": int(rank_res["n_moves"]),
            "search": "Borda net-score initial order; deterministic single-event insertion hill climb",
        },
        "scaling": {
            "scaling_method": rcfg.scaling_method,
            "end_alpha": rcfg.end_alpha, "end_correction": rcfg.end_correction,
            "weight_mode": rcfg.weight_mode,
            "event_weights": {
                "applied": event_weights is not None,
                "path": weights_path_text or None,
                "n_events_weighted": (int(np.sum(np.abs(event_weights - 1.0) > 0.0))
                                      if event_weights is not None else 0),
                "min": float(event_weights.min()) if event_weights is not None else None,
                "max": float(event_weights.max()) if event_weights is not None else None,
                "pair_rule": "pair WLS weight multiplied by max(w_i, w_j); ranking unaffected",
            },
            "n_pairs": int(scale_res["n_pairs"]), "components": int(scale_res["components"]),
            "p_min": scale_res["p_min"], "p_max": scale_res["p_max"],
            "d_min": scale_res["d_min"], "d_max": scale_res["d_max"],
            "n_shared_min": scale_res["n_shared_min"], "n_shared_max": scale_res["n_shared_max"],
            "scaled_order_stats": scaled_stats,
            "kendall_pair_inversions_vs_ranked": int(kendall),
            "pair_order_changed_fraction": round(kendall / (E * (E - 1) / 2), 6) if E > 1 else 0.0,
            "max_abs_rank_shift": max_shift,
            "method": (
                "probit p from pairwise relative frequency with end correction; "
                "weighted least-squares event positions from pairwise d_ij over the connected event graph"
                if rcfg.scaling_method == "wls" else
                "Agterberg et al. (2013) Eq. (2) self-chosen operationalization: "
                "P(D_ij:k>0) = mean over ranked-sequence neighbour events k (pair rank interval "
                "expanded by eq2_neighbor_margin, both z_ik and z_jk observed) of "
                "1[z_ik - z_jk > eq2_tie_tol] (0.5 for |diff| <= tol); "
                "Delta_ij = Phi^-1(p_ij / q_ij) when q_ij > 0, 0 < p_ij/q_ij < 1 and "
                "the direct distance sign is preserved (ratio above/below 0.5), "
                "else fallback to direct Eq. (1) z_ij; weighted least-squares event positions; "
                "same-taxon FAD/LAD inversions collapsed to their midpoint"
            ),
            **({
                "eq2_neighbor_margin": scale_res["eq2_neighbor_margin"],
                "eq2_tie_tol": scale_res["eq2_tie_tol"],
                "eq2_n_used": scale_res["eq2_n_used"],
                "eq2_n_fallback": scale_res["eq2_n_fallback"],
                "eq2_fallback_reasons": scale_res["eq2_fallback_reasons"],
                "eq2_taxon_ties_collapsed": scale_res["eq2_taxon_ties_collapsed"],
                "eq2_neighbors_min": scale_res["eq2_neighbors_min"],
                "eq2_neighbors_median": scale_res["eq2_neighbors_median"],
                "eq2_neighbors_max": scale_res["eq2_neighbors_max"],
                "eq2_q_min": scale_res["eq2_q_min"],
                "eq2_q_max": scale_res["eq2_q_max"],
                "eq2_ratio_min": scale_res["eq2_ratio_min"],
                "eq2_ratio_max": scale_res["eq2_ratio_max"],
                "direct_d_min": scale_res["direct_d_min"],
                "direct_d_max": scale_res["direct_d_max"],
                "delta_min": scale_res["delta_min"],
                "delta_max": scale_res["delta_max"],
            } if rcfg.scaling_method == "eq2" else {}),
        },
        "ppl": {
            "level_definition": "relative local level = local_h / max(1, H_section - 1)",
            "ppl_degree": int(rcfg.ppl_degree),
            "section_r2_mean": round(float(section_df["ppl_r2"].mean()), 6),
            "section_r2_min": round(float(section_df["ppl_r2"].min()), 6),
            "section_residual_sd_mean": round(float(section_df["residual_sd"].mean()), 6),
            "taxon_s_FAD_median": round(float(taxon_df["s_FAD"].median()), 6),
            "taxon_s_LAD_median": round(float(taxon_df["s_LAD"].median()), 6),
            "taxon_residual_range_median": round(float(taxon_df["residual_range"].median()), 6),
            "taxon_observed_range_median": round(float(taxon_df["observed_range"].median()), 6),
            "taxon_scaled_range_median": round(float(taxon_df["scaled_range"].median()), 6),
        },
        "result": {
            "ranked_agreement_fraction": rank_res["final_stats"]["agreement_fraction"],
            "ranked_violated_pairs": rank_res["final_stats"]["violated_pairs"],
            "scaled_agreement_fraction": scaled_stats["agreement_fraction"],
            "scaled_violated_pairs": scaled_stats["violated_pairs"],
        },
        "deliverables": {
            "taxon_ranges": {
                "table": "tables/taxon_ranges.csv", "figure": "figures/taxon_ranges.png",
                "position_unit": pos_unit, "n_taxa": int(len(taxon_ranges)),
                "n_taxa_with_position": int(np.isfinite(taxon_ranges["FAD_position"].to_numpy(dtype=float)).sum()),
                "note": "FAD_position/LAD_position are the RASC ranked optimum sequence positions; the scaled (probit) positions are kept in scaled_FAD_position/scaled_LAD_position and scaled_rank_FAD_position/scaled_rank_LAD_position",
            },
            "local_sequence": {
                "table": "tables/local_sequence.csv", "figure": "figures/section_fence.png",
                "position_unit": pos_unit,
                "position_rule": "mean ranked-sequence position of the FAD/LAD events recorded at the horizon; linear interpolation in local_h where no event falls on the horizon",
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
        "files": {"tables": sorted(p.name for p in tables_dir.glob("*")), "figures": figs},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log = [
        f"RASC run {run_name} finished at {summary['generated_utc']} in {summary['runtime_sec']} s",
        f"instance: S={md.S} T={md.T} H={md.H}; events={E}; MNS={rcfg.mns}",
        f"superposition: comparable_pairs={n_pairs} observations={total_section_pair_obs}",
        f"ranking: moves={rank_res['n_moves']} agreement {rank_res['initial_stats']['agreement_fraction']:.4f} -> {rank_res['final_stats']['agreement_fraction']:.4f} violated={rank_res['final_stats']['violated_pairs']}",
        f"scaling({rcfg.scaling_method}): pairs={scale_res['n_pairs']} components={scale_res['components']} d=[{scale_res['d_min']:.3f},{scale_res['d_max']:.3f}] kendall_inversions={kendall} max_shift={max_shift}",
        *([] if rcfg.scaling_method != "eq2" else [
            f"scaling eq2: used={scale_res['eq2_n_used']} fallback={scale_res['eq2_n_fallback']} reasons={scale_res['eq2_fallback_reasons']} margin={scale_res['eq2_neighbor_margin']} taxon_ties={scale_res['eq2_taxon_ties_collapsed']}",
        ]),
        *([] if event_weights is None else [
            f"scaling event_weights: path={weights_path_text} n_weighted={int(np.sum(np.abs(event_weights - 1.0) > 0.0))} range=[{event_weights.min():.4g},{event_weights.max():.4g}]",
        ]),
        f"figures: {figs}",
    ]
    (out_dir / "run.log").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
