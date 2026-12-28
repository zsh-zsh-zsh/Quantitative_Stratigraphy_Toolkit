"""Run the UAM (Unitary Associations) pipeline on a configured section subset."""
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

from uam_data import load_dataset_from_config
from uam_core import UAMConfig, run_uam
from uam_plotting import (
    plot_horizon_assignments, plot_path_clique_sizes, plot_section_fence,
    plot_section_fence_computed, plot_section_ua_correlation, plot_taxon_ranges_standard,
    plot_ua_incidence, plot_ua_taxon_ranges,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    t_start = time.time()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    md, raw_audit = load_dataset_from_config(cfg, project_root=ROOT)
    ucfg = UAMConfig(
        merge_threshold=float(cfg.get("merge_threshold", 0.0)),
        restore_residual_virtual_edges=bool(cfg.get("restore_residual_virtual_edges", True)),
        restore_residual_arcs=bool(cfg.get("restore_residual_arcs", True)),
    )
    res = run_uam(md, ucfg)

    run_name = cfg.get("run_name", "uam_run")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "example" / "results" / run_name
    tables_dir, fig_dir = out_dir / "tables", out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    graph = res["graph"]
    horizons = res["horizons"]
    clq = res["cliques"]
    rel = res["relations"]
    cyc = res["cycles"]
    path = res["path"]
    merge = res["merge"]
    ua = res["ua"]
    path_df = res["path_df"]
    taxon_df = res["taxon_df"]
    ident = res["ident"]
    ua_df = res["ua_df"]
    corr_df = ident["corr_df"]
    horizon_df = ident["horizon_df"]

    # ---- tables ----
    graph["arcs_df"].to_csv(tables_dir / "arcs.csv", index=False)
    horizons["section_maximal_df"].to_csv(tables_dir / "section_maximal_horizons.csv", index=False)
    horizons["residual_df"].to_csv(tables_dir / "residual_horizons.csv", index=False)
    clq["cliques_df"].to_csv(tables_dir / "maximal_cliques.csv", index=False)
    rel["relations_df"].to_csv(tables_dir / "clique_relations.csv", index=False)
    cyc["removals_df"].to_csv(tables_dir / "cycle_removals.csv", index=False)
    path_df.to_csv(tables_dir / "longest_path.csv", index=False)
    merge["off_path_df"].to_csv(tables_dir / "off_path_cliques.csv", index=False)
    ua_df.to_csv(tables_dir / "unitary_associations.csv", index=False)
    taxon_df.to_csv(tables_dir / "taxon_ua_ranges.csv", index=False)
    horizon_df.to_csv(tables_dir / "section_horizon_ua.csv", index=False)
    corr_df.to_csv(tables_dir / "section_ua_correlation.csv", index=False)

    restoration = res["restoration"]
    if restoration is not None:
        restoration["virtual_edges_df"].to_csv(tables_dir / "residual_virtual_edges.csv", index=False)
        restoration["residual_arc_actions_df"].to_csv(tables_dir / "residual_arc_actions.csv", index=False)
        restoration["residual_arc_splits_df"].to_csv(tables_dir / "residual_arc_splits.csv", index=False)
        restoration["reduction_removed_df"].to_csv(tables_dir / "restoration_removed_rows.csv", index=False)
        restoration_summary = {
            "enabled_virtual_edges": bool(restoration["enabled_virtual_edges"]),
            "enabled_residual_arcs": bool(restoration["enabled_residual_arcs"]),
            "applied": bool(restoration["applied"]),
            "n_rows_before": int(restoration["n_rows_before"]),
            "n_rows_after_4_13": int(restoration["n_rows_after_4_13"]),
            "n_rows_before_reduction": int(restoration["n_rows_before_reduction"]),
            "n_rows_after": int(restoration["n_rows_after"]),
            "added_cells_4_13": int(restoration["added_cells_4_13"]),
            "removed_cells_4_14": int(restoration["removed_cells_4_14"]),
            "consecutive_ones": bool(restoration["consecutive_ones"]),
            "n_virtual_edges_detected": int(restoration["n_virtual_edges_detected"]),
            "virtual_edge_decisions": restoration["virtual_edge_decisions"],
            "n_rows_split": int(restoration["n_rows_split"]),
            "n_lower_removals": int(restoration["n_lower_removals"]),
            "n_upper_removals": int(restoration["n_upper_removals"]),
            "n_skipped_removals": int(restoration["n_skipped_removals"]),
            "n_rows_removed_by_maximality": int(restoration["n_rows_removed_by_maximality"]),
            "notes": restoration["notes"],
        }
    else:
        restoration_summary = {
            "enabled_virtual_edges": bool(ucfg.restore_residual_virtual_edges),
            "enabled_residual_arcs": bool(ucfg.restore_residual_arcs),
            "applied": False,
            "n_rows_before": int(ua["n_UAs"]),
            "n_rows_after": int(ua["n_UAs"]),
            "note": "Sections 4.13/4.14 restoration is disabled; UAs are the range-through/compaction of the reduced longest maximal path.",
        }

    # ---- unified deliverables: taxon range table and local horizon sequence ----
    pos_unit = "UAM unitary association index (1 = oldest)"
    tx = taxon_df.sort_values("taxon_index").reset_index(drop=True)
    if not (tx["taxon_index"].to_numpy(dtype=int) == np.arange(md.T)).all():
        raise RuntimeError("UAM taxon table must cover every taxon by taxon_index")
    taxon_ranges = pd.DataFrame({
        "taxon_index": tx["taxon_index"].to_numpy(dtype=int),
        "taxon": tx["taxon"].astype(str).to_numpy(),
        "n_sections_present": tx["n_sections_present"].to_numpy(dtype=int),
        "n_observed_horizons": md.presence.sum(axis=0).astype(int),
        "FAD_position": tx["first_UA"].to_numpy(dtype=float),
        "LAD_position": tx["last_UA"].to_numpy(dtype=float),
        "range_span": tx["last_UA"].to_numpy(dtype=float) - tx["first_UA"].to_numpy(dtype=float),
        "position_unit": pos_unit,
        "in_any_UA": tx["in_any_UA"].to_numpy(),
        "first_UA": tx["first_UA"].to_numpy(),
        "last_UA": tx["last_UA"].to_numpy(),
        "n_UAs": tx["n_UAs"].to_numpy(),
        "status": tx["status"].astype(str).to_numpy(),
        "lost_clique_ids": tx["lost_clique_ids"].to_numpy(),
        "possible_L_first": tx["possible_L_first"].to_numpy(),
        "possible_L_last": tx["possible_L_last"].to_numpy(),
    })
    taxon_ranges.to_csv(tables_dir / "taxon_ranges.csv", index=False)

    hz = md.horizons.sort_values("horizon_id").reset_index(drop=True)
    if not (hz["horizon_id"].to_numpy() == np.arange(md.H)).all():
        raise RuntimeError("MethodData horizon_id must match the horizon row order")
    hd = horizon_df.sort_values("horizon_id").reset_index(drop=True)
    if len(hd) != md.H or not (hd["horizon_id"].to_numpy() == hz["horizon_id"].to_numpy()).all():
        raise RuntimeError("UAM horizon table must cover every local horizon")

    def _ua_list(txt):
        if not isinstance(txt, str) or txt.strip() == "":
            return []
        return [int(x) for x in txt.split(";") if x.strip() != ""]

    ua_lists = [_ua_list(t) for t in hd["matching_UAs"]]
    gpos = np.array([np.mean(u) if u else np.nan for u in ua_lists], dtype=float)
    lo = np.array([float(min(u)) if u else np.nan for u in ua_lists], dtype=float)
    hi = np.array([float(max(u)) if u else np.nan for u in ua_lists], dtype=float)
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
    uniq = hd["unique_UA"].to_numpy(dtype=float)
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
        "position_basis": np.where(np.isfinite(gpos), "mean_matching_UA", "no_matching_UA"),
        "n_matching_UAs": hd["n_matching_UAs"].to_numpy(dtype=int),
        "min_matching_UA": lo,
        "max_matching_UA": hi,
        "matching_UAs": hd["matching_UAs"].fillna("").astype(str).to_numpy(),
        "unique_UA": pd.array([int(v) if np.isfinite(v) else pd.NA for v in uniq], dtype="Int64"),
    })
    lseq = lseq.sort_values(["global_position", "section_index", "local_h"], kind="mergesort",
                            na_position="last").reset_index(drop=True)
    lseq.insert(0, "sequence_rank", np.arange(len(lseq), dtype=int))
    lseq = lseq[["sequence_rank", "global_position", "position_unit", "position_basis",
                 "section_index", "section_id", "horizon_id", "local_h",
                 "depth_from", "depth_to", "depth_mid", "n_occ", "n_taxa",
                 "n_local_events", "local_events", "taxa_at_horizon",
                 "n_matching_UAs", "min_matching_UA", "max_matching_UA", "matching_UAs", "unique_UA"]]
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

    mat = pd.DataFrame(ua["compact"].astype(int), columns=list(md.taxa))
    mat.insert(0, "source_L_position", ua_df["source_L_position"].to_numpy(dtype=int))
    mat.insert(0, "UA", ua_df["UA"].to_numpy(dtype=int))
    mat.to_csv(tables_dir / "ua_taxon_matrix.csv", index=False)

    pivot = corr_df.copy()
    pivot["section_id"] = pivot["section_id"].astype(str)
    status_mat = pivot.pivot_table(index="section_id", columns="UA", values="status", aggfunc="first")
    status_mat = status_mat.reindex(index=[str(s) for s in md.sections],
                                    columns=list(range(1, ua["n_UAs"] + 1))).fillna(0).astype(int)
    status_out = status_mat.reset_index()
    status_out.columns = ["section_id"] + [f"UA{k}" for k in range(1, ua["n_UAs"] + 1)]
    status_out.to_csv(tables_dir / "section_ua_matrix.csv", index=False)

    # ---- figures ----
    title_suffix = (f"{run_name}  (S={md.S} sections, T={md.T} taxa, "
                    f"{clq['n_cliques_built']} cliques -> {ua['n_UAs']} UAs)")
    plot_ua_taxon_ranges(taxon_df, ua_df.set_index("UA")["n_taxa"],
                         fig_dir / "uam_ua_taxon_ranges.png",
                         f"UAM taxon ranges on unitary associations — {title_suffix}")
    plot_ua_incidence(ua["compact"], taxon_df, ua_df,
                      fig_dir / "uam_ua_incidence.png",
                      f"UAM unitary association × taxon incidence — {title_suffix}")
    plot_section_ua_correlation(corr_df, md.sections, ua["n_UAs"],
                                fig_dir / "uam_section_ua_correlation.png",
                                f"UAM section × unitary association correlation — {title_suffix}")
    plot_horizon_assignments(horizon_df, md.sections, ua["n_UAs"],
                             fig_dir / "uam_horizon_assignments.png",
                             f"UAM local horizon assignment to unitary associations — {title_suffix}")
    plot_path_clique_sizes(path_df, fig_dir / "uam_path_clique_sizes.png",
                           f"UAM longest maximal path and off-path merge effect — {title_suffix}")
    plot_taxon_ranges_standard(taxon_ranges, fig_dir / "taxon_ranges.png",
                               f"Taxon ranges on UAM unitary associations — {title_suffix}",
                               "Unitary association index (1 = oldest)")
    plot_section_fence(
        lseq, md.base, md.top, md.sections, fig_dir / "section_fence.png",
        f"UAM section fence of local horizons — {title_suffix}",
        "Mean matching UA index (1 = oldest)",
        "Posts: sections; horizontal bars: fossiliferous local horizons at their mean matching UA; "
        "light vertical bars span the matching UA range; wire lines: lowest (FAD) and highest (LAD) finds of taxa shared by adjacent sections.\n"
        "Horizon position = mean index of the unitary associations whose taxon set contains the horizon's observed taxa; "
        "UAM matching ignores within-section order, so a post need not be strictly ordered.",
        range_cols=("min_matching_UA", "max_matching_UA"))
    plot_section_fence_computed(
        lseq, taxon_ranges, md.sections, fig_dir / "section_fence_computed.png",
        f"UAM section fence with computed FAD/LAD ties — {title_suffix}",
        "Mean matching UA index (1 = oldest)",
        "Posts: sections; horizontal bars: fossiliferous local horizons at their mean matching UA; "
        "light vertical bars span the matching UA range; horizontal ties: computed FAD (blue) and LAD (orange) positions of taxa shared by adjacent sections; level ties cannot cross.\n"
        "Horizon position = mean index of the unitary associations whose taxon set contains the horizon's observed taxa; "
        "UAM matching ignores within-section order, so a post need not be strictly ordered.",
        range_cols=("min_matching_UA", "max_matching_UA"))
    figs = sorted(p.name for p in fig_dir.glob("*.png"))

    # ---- summary metrics ----
    status_counts = corr_df["status"].value_counts().to_dict()
    n_status2 = int(status_counts.get(2, 0))
    n_status1 = int(status_counts.get(1, 0))
    n_status0 = int(status_counts.get(0, 0))
    taxa_in_cliques = int(len(set().union(*[c["set"] for c in clq["cliques"]]))) if clq["cliques"] else 0
    ua_status = taxon_df["status"].value_counts().to_dict()
    metrics_ident = ident["metrics"]

    summary = {
        "method": "UAM",
        "run_name": run_name,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime_sec": round(time.time() - t_start, 3),
        "config": cfg,
        "raw_audit": raw_audit,
        "instance": md.audit,
        "graph": {
            "n_taxa": int(md.T),
            "n_pairs": int(md.T * (md.T - 1) // 2),
            "compatible_pairs": int(graph["n_compatible_pairs"]),
            "incompatible_pairs": int(graph["n_incompatible_pairs"]),
            "directed_arcs": int(graph["n_arcs_directed"]),
            "pairs_with_both_arc_directions": int(graph["n_pairs_with_both_arc_directions"]),
            "definitions": {
                "coexistence": "local range [base, top] overlap in a shared section (range-through)",
                "arc": "incompatible pair only; x -> y when top_x < base_y in shared sections",
                "reproducibility": "number of shared sections with strict superposition top_x < base_y",
            },
        },
        "horizons": {
            "section_maximal_horizons": int(horizons["n_section_maximal_horizons"]),
            "residual_maximal_horizons": int(horizons["n_residual_horizons"]),
            "total_local_horizons": int(md.H),
        },
        "cliques": {
            "n_cliques_assembled": int(clq["n_cliques_built"]),
            "n_cliques": int(len(clq["cliques"])),
            "n_seeds_eliminated": int(clq["n_seeds_eliminated"]),
            "n_duplicate_cliques": int(clq["n_duplicate_cliques"]),
            "n_cliques_pruned_after_augmentation": int(clq["n_cliques_pruned"]),
            "clique_size_min": int(min((c["size"] for c in clq["cliques"]), default=0)),
            "clique_size_max": int(max((c["size"] for c in clq["cliques"]), default=0)),
            "taxa_in_any_clique": taxa_in_cliques,
            "construction": "augment each residual maximal horizon greedily (ascending taxon index) with compatible taxa",
        },
        "clique_relations": {
            "n_clique_pairs": int(rel["n_pairs"]),
            "conflict_pairs": int(rel["n_conflict_pairs"]),
            "conflict_resolved_edges": int(rel["n_conflict_resolved_edges"]),
            "conflict_ties": int(rel["n_conflict_ties"]),
            "unambiguous_edges": int(rel["n_unambiguous_edges"]),
            "undetermined_pairs": int(rel["n_undetermined_pairs"]),
            "decision_rule": "V(A)=sum(reproducibility)+number of arcs; conflict resolved to larger V, tie undetermined",
        },
        "cycles": {
            "n_initial_sccs": int(cyc["n_initial_sccs"]),
            "max_initial_scc_size": int(cyc["initial_scc_max_size"]),
            "n_removals": int(cyc["n_removals"]),
            "n_removals_conflict_ratio_rule": int(cyc["n_removals_conflict"]),
            "n_removals_fallback_min_support": int(cyc["n_removals_fallback"]),
            "final_edges": int(cyc["final_n_edges"]),
            "rule": "in the largest nontrivial SCC remove the conflicting edge with maximum C=min(Va,Vb)/max(Va,Vb); fallback remove minimum v_chosen when no conflict edge exists inside the SCC",
        },
        "path": {
            "longest_path_length": int(path["length"]),
            "longest_path_clique_ids": [int(x) for x in path["longest_path"]],
            "n_cliques_off_path": int(merge["n_off_path"]),
            "tie_break": "lexicographically smallest clique-id tuple among longest paths",
        },
        "merge": {
            "merge_threshold_percent": float(ucfg.merge_threshold),
            "n_off_path": int(merge["n_off_path"]),
            "n_merged_best_fit": int(merge["n_merged_best_fit"]),
            "n_merged_sandwiched": int(merge["n_merged_sandwiched"]),
            "n_lost": int(merge["n_lost"]),
            "n_lost_valid_possible_range": int(merge["n_lost_valid"]),
            "similarity": "Jaccard similarity on taxon sets; merge when similarity*100 >= merge_threshold",
            "off_path_classification_counts": merge["off_path_df"]["classification"].value_counts().to_dict()
            if len(merge["off_path_df"]) else {},
        },
        "ua": {
            "n_L_rows_in": int(ua["n_rows_in"]),
            "n_UAs": int(ua["n_UAs"]),
            "range_through_filled_cells": int(ua["n_filled_cells"]),
            "consecutive_ones": bool(ua["consecutive_ones"]),
            "ua_size_min": int(ua_df["n_taxa"].min()),
            "ua_size_max": int(ua_df["n_taxa"].max()),
            "ua_size_median": float(ua_df["n_taxa"].median()),
            "ua_sizes": {f"UA{int(r.UA)}": int(r.n_taxa) for r in ua_df.itertuples(index=False)},
            "taxon_status": {str(k): int(v) for k, v in ua_status.items()},
            "taxa_represented_in_UA": int(ua_status.get("represented_in_UA", 0)),
            "taxon_range_length_median_UAs": float(taxon_df.loc[taxon_df["in_any_UA"], "n_UAs"].median())
            if len(taxon_df) else None,
        },
        "restoration": restoration_summary,
        "identification": {
            "level_fraction_any_match": metrics_ident["fraction_levels_with_any_match"],
            "level_fraction_unique_match": metrics_ident["fraction_levels_uniquely_matched"],
            "level_fraction_unmatched": metrics_ident["fraction_levels_unmatched"],
            "levels_total": int(metrics_ident["n_levels"]),
            "levels_any_match": int(metrics_ident["n_levels_with_any_match"]),
            "levels_unique_match": int(metrics_ident["n_levels_uniquely_matched"]),
            "levels_multiple_matches": int(metrics_ident["n_levels_multiple_matches"]),
            "levels_unmatched": int(metrics_ident["n_levels_unmatched"]),
            "range_through_content": metrics_ident["range_through_content"],
            "section_ua_cells_status2": n_status2,
            "section_ua_cells_status1": n_status1,
            "section_ua_cells_status0": n_status0,
            "identification_rule": "observed local horizon taxon set X assigned to every UA whose taxon set contains X; status 2 = at least one uniquely matching level, 1 = compatible only, 0 = none",
        },
        "simplifications": [
            "Maximal horizons are built from range-through local ranges [base, top] per sampled horizon; duplicated/nested sets are removed per section and globally.",
            "Clique augmentation adds compatible taxa in ascending taxon_index order (deterministic greedy extension of each residual maximal horizon).",
            "Reproducibility of an arc is the number of shared sections with strict superposition top_x < base_y; ties/conflicts use V=sum(reproducibility)+arc count.",
            "Cycle destruction: inside the largest nontrivial SCC remove the conflicting edge with maximum conflict ratio C (tie-break by clique ids); if the SCC contains no conflict edge, remove the edge with minimum v_chosen.",
            "Longest path ties are broken lexicographically by clique-id tuple; UA range-through fills 0s flanked by 1s per column then keeps inclusion-maximal unique rows.",
            "Best-fit merge uses Jaccard similarity >= merge_threshold percent (default 0); sandwiched rescue (4.10) and lost-clique possible ranges (4.11) are implemented and reported, but with threshold 0 all off-path cliques merge and no clique is lost in these runs.",
            "Sections 4.13 (residual virtual edges) and 4.14 (residual arcs) are enabled by default (restore_residual_virtual_edges / restore_residual_arcs default true); they run in that order after base UA compression and before taxon/identification outputs, with documented self-chosen tie and real-edge conventions. Setting either flag false skips that restoration and uses the base UAs (range-through/compaction of the reduced longest maximal path).",
            "UA identification uses observed local-horizon taxon content X subset of UA taxon set; range-through-content matching is reported as an alternative metric.",
        ],
        "deliverables": {
            "taxon_ranges": {
                "table": "tables/taxon_ranges.csv", "figure": "figures/taxon_ranges.png",
                "position_unit": pos_unit, "n_taxa": int(len(taxon_ranges)),
                "n_taxa_with_position": int(np.isfinite(taxon_ranges["FAD_position"].to_numpy(dtype=float)).sum()),
            },
            "local_sequence": {
                "table": "tables/local_sequence.csv", "figure": "figures/section_fence.png",
                "position_unit": pos_unit,
                "position_rule": "mean index of the unitary associations whose taxon set contains the horizon's observed taxa (min/max matching UA kept in min_matching_UA/max_matching_UA); content matching ignores within-section order",
                "n_horizons": int(len(lseq)),
                "position_basis_counts": {str(k): int(v) for k, v in pd.Series(np.asarray(lseq["position_basis"].to_numpy())).value_counts().items()},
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
        f"UAM run {run_name} finished at {summary['generated_utc']} in {summary['runtime_sec']} s",
        f"instance: S={md.S} T={md.T} H={md.H}; taxa_selected={md.T}",
        f"graph: compatible_pairs={graph['n_compatible_pairs']} incompatible_pairs={graph['n_incompatible_pairs']} arcs={graph['n_arcs_directed']} pairs_with_both_directions={graph['n_pairs_with_both_arc_directions']}",
        f"horizons: section_maximal={horizons['n_section_maximal_horizons']} residual={horizons['n_residual_horizons']}",
        f"cliques: built={clq['n_cliques_built']} kept={len(clq['cliques'])} seeds_eliminated={clq['n_seeds_eliminated']} duplicates={clq['n_duplicate_cliques']} pruned={clq['n_cliques_pruned']}",
        f"relations: pairs={rel['n_pairs']} conflicts={rel['n_conflict_pairs']} ties={rel['n_conflict_ties']} unamb={rel['n_unambiguous_edges']} undetermined={rel['n_undetermined_pairs']}",
        f"cycles: initial_sccs={cyc['n_initial_sccs']} max_scc={cyc['initial_scc_max_size']} removals={cyc['n_removals']} conflict={cyc['n_removals_conflict']} fallback={cyc['n_removals_fallback']} final_edges={cyc['final_n_edges']}",
        f"path: longest={path['length']} off_path={merge['n_off_path']} merged_best_fit={merge['n_merged_best_fit']} merged_sandwiched={merge['n_merged_sandwiched']} lost={merge['n_lost']}",
        f"UA: L_rows={ua['n_rows_in']} -> UAs={ua['n_UAs']} filled_cells={ua['n_filled_cells']} consecutive_ones={ua['consecutive_ones']} sizes={ua_df['n_taxa'].tolist()}",
    ]
    if restoration is not None:
        log.append(
            "restoration: virtual_edges="
            f"{restoration['n_virtual_edges_detected']} (cells+{restoration['added_cells_4_13']}) "
            f"rows_split={restoration['n_rows_split']} cells-removed={restoration['removed_cells_4_14']} "
            f"skipped={restoration['n_skipped_removals']} rows={restoration['n_rows_before']}->{restoration['n_rows_after']} "
            f"consecutive_ones={restoration['consecutive_ones']}"
        )
    log += [
        f"taxa: represented_in_UA={summary['ua']['taxa_represented_in_UA']}/{md.T} (lost_only={ua_status.get('lost_clique_only', 0)}, not_in_any_clique={ua_status.get('not_in_any_clique', 0)})",
        f"identification (observed content): levels={metrics_ident['n_levels']} any={metrics_ident['n_levels_with_any_match']} unique={metrics_ident['n_levels_uniquely_matched']} multi={metrics_ident['n_levels_multiple_matches']} unmatched={metrics_ident['n_levels_unmatched']}",
        f"section_ua: cells status2={n_status2} status1={n_status1} status0={n_status0}",
        f"figures: {figs}",
    ]
    (out_dir / "run.log").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
