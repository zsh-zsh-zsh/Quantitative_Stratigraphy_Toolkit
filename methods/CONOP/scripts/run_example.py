"""Run the complete CONOP example pipeline from a JSON configuration."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

METHOD_DIR = Path(__file__).resolve().parents[1]
ROOT = METHOD_DIR.parents[1]
if str(METHOD_DIR / "src") not in sys.path:
    sys.path.insert(0, str(METHOD_DIR / "src"))

from conop import analysis, core, data, nonbiotic, optimize, plotting, timescale  # noqa: E402


class RunLogger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def __call__(self, msg: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}"
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Not JSON serialisable: {type(o)}")


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default),
                    encoding="utf-8")


def _select_profile_events(profile_summary: pd.DataFrame, consensus: pd.DataFrame | None,
                           n_taxa: int = 3) -> list[int]:
    if consensus is not None and len(consensus):
        cons_ids = set(consensus["event_id"].astype(int))
        sub = profile_summary[profile_summary["event_id"].isin(cons_ids)]
    else:
        sub = profile_summary
    if sub.empty:
        sub = profile_summary
    g = (sub.groupby("taxon_index")
            .agg(mean_width=("profile_best_fit_width", "mean"),
                 min_width=("profile_best_fit_width", "min"),
                 n_events=("event_id", "size"))
            .reset_index()
            .sort_values(["mean_width", "min_width", "taxon_index"])
            .reset_index(drop=True))
    if len(g) <= n_taxa:
        chosen = g["taxon_index"].to_numpy()
    else:
        idxs = [int(round(q * (len(g) - 1))) for q in np.linspace(0.1, 0.9, n_taxa)]
        chosen = []
        for i in idxs:
            j = i
            while j < len(g) and int(g.loc[j, "taxon_index"]) in chosen:
                j += 1
            if j >= len(g):
                j = 0
                while int(g.loc[j, "taxon_index"]) in chosen:
                    j += 1
            chosen.append(int(g.loc[j, "taxon_index"]))
    events = sorted({2 * int(t) + k for t in chosen for k in (0, 1)})
    return events


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-root", default=str(ROOT / "example" / "results"))
    args = ap.parse_args()
    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    run_name = cfg["run_name"]
    out_dir = Path(args.out_root) / run_name
    tables_dir, figures_dir, logs_dir = out_dir / "tables", out_dir / "figures", out_dir / "logs"
    for d in (tables_dir, figures_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)
    log = RunLogger(logs_dir / "run.log")
    clock0 = time.perf_counter()
    log(f"=== CONOP run '{run_name}' ===")
    log(f"config: {cfg_path}")

    raw_path = ROOT / cfg.get("raw_path", "data/example/raw/251.9Ma_top20_sections_raw_260612.csv")
    raw, audit = data.load_raw_occurrences(raw_path)
    _write_json(tables_dir / "data_cleaning_audit.json", audit)
    log(f"raw data: {audit['rows_raw']} rows -> {audit['rows_clean']} clean rows; "
        f"{audit['taxa_clean']} taxa; {audit['sections_clean']} sections")

    sections = [str(s) for s in cfg["sections"]]
    inst = data.build_instance(raw, sections, min_sections=int(cfg.get("min_sections", 2)),
                               penalty=cfg.get("penalty", "level"))
    log(f"instance: T={inst.T} taxa, S={inst.S} sections, M={inst.M} events, "
        f"local ranges={inst.meta['n_local_ranges']}, horizons={inst.meta['n_horizons_total']}, "
        f"constraint edges={inst.meta['n_order_constraint_edges']}, "
        f"coexisting pairs={inst.meta['n_coexisting_pairs']}")

    summary_sections = data.section_summary(raw, sections, inst)
    summary_sections.to_csv(tables_dir / "sections_summary.csv", index=False)
    instance_summary = dict(inst.meta)
    instance_summary.update({
        "run_name": run_name,
        "sections": sections,
        "penalty_x_definition": (
            "x[h] = h (local event-horizon index); one unit = one local horizon step"
            if inst.penalty == "level" else
            "x[h] = depth_mid in raw depth units"),
        "T": inst.T, "S": inst.S, "M": inst.M,
        "Hmax": inst.Hmax,
        "taxa": inst.taxa,
    })
    _write_json(tables_dir / "instance_summary.json", instance_summary)

    taxon_stats = (inst.local_ranges.groupby(["taxon_index", "taxon"])
                   .agg(n_sections_observed=("section_id", "nunique"),
                        n_local_ranges=("section_id", "size"),
                        n_singleton_horizon_ranges=("single_horizon_range", "sum"),
                        mean_horizons_spanned=("n_horizons_spanned", "mean"))
                   .reset_index().sort_values("taxon_index"))
    taxon_stats.to_csv(tables_dir / "taxa_selected.csv", index=False)

    thresholds = [float(x) for x in cfg["profile_thresholds"]]
    result = optimize.run_optimization(inst, cfg, thresholds, log_fn=log)
    best_seq, best_eval = result["best_seq"], result["best_eval"]
    best_cost = float(result["best_cost"])
    log(f"best misfit = {best_cost:g}; feasible={best_eval['feasible']}")

    # optional excess-coexistence penalty search (Sec. 2.3 / Sec. 5.3 of Sedgley & Cooper)
    coexist_weight = float(cfg.get("coexist_weight", 0.0))
    coexist_info = None
    if coexist_weight > 0:
        cs = optimize.coexist_search(
            inst, best_seq, coexist_weight,
            steps=int(cfg.get("coexist_search_steps", 5000)),
            max_sweeps=int(cfg.get("coexist_max_sweeps", 2)),
            seed=int(cfg.get("coexist_seed", 20261218)), log_fn=log)
        best_seq, best_eval = cs["best_seq"], cs["best_eval"]
        best_cost = float(best_eval["total"])
        cs["trace"].to_csv(tables_dir / "coexist_search_trace.csv", index=False)
        coexist_info = {
            "weight": float(coexist_weight),
            "steps": int(cs["steps"]),
            "max_sweeps": int(cfg.get("coexist_max_sweeps", 2)),
            "seed": int(cs["seed"]),
            "accepted_moves": int(cs["accepted"]),
            "improving_moves": int(cs["improved"]),
            "initial": {k: (float(v) if isinstance(v, (float, int, np.floating, np.integer)) else v)
                        for k, v in cs["initial_objective"].items()},
            "final": {k: (float(v) if isinstance(v, (float, int, np.floating, np.integer)) else v)
                      for k, v in cs["best_objective"].items()},
        }
        log(f"coexist search adopted: misfit={best_cost:g}, "
            f"excess pairs={int(cs['best_objective']['excess_pairs'])}, "
            f"combined={float(cs['best_objective']['combined_objective']):g}")

    # search logs
    result["chains"].to_csv(logs_dir / "anneal_chains.csv", index=False)
    result["traces"].to_csv(logs_dir / "anneal_traces.csv", index=False)
    result["polish_moves"].to_csv(logs_dir / "polish_moves.csv", index=False)
    result["explore_summary"].to_csv(logs_dir / "explore_runs.csv", index=False)
    result["baseline"].to_csv(tables_dir / "random_baseline.csv", index=False)

    # best sequence table
    best_table = analysis.event_positions_table(inst, best_seq)
    best_table.to_csv(tables_dir / "best_sequence.csv", index=False)

    # adjusted ranges, section ratings and diagnostics
    adjusted = analysis.adjusted_ranges_table(inst, best_seq, best_eval)
    adjusted.to_csv(tables_dir / "local_ranges_adjusted.csv", index=False)

    # ---- unified deliverables: taxon range table and local horizon sequence ----
    pos_unit = "CONOP best-sequence event position (0 = oldest)"
    pos_by_event = best_table.set_index("event_id")["position"].reindex(np.arange(inst.M)).to_numpy(dtype=float)
    fad_t, lad_t = pos_by_event[0::2], pos_by_event[1::2]
    hz = inst.horizons.reset_index(drop=True).rename(columns={"h": "local_h"}).copy()
    H = len(hz)
    hz.insert(0, "horizon_id", np.arange(H, dtype=int))
    tindex = {name: i for i, name in enumerate(inst.taxa)}
    r_sec = raw["section_id"].astype(str)
    sub = raw.loc[r_sec.isin(sections) & raw["name"].isin(set(tindex))].copy()
    sub["section_id"] = r_sec[sub.index]
    gkey = {(str(r.section_id), float(r.depth_from), float(r.depth_to)): int(r.horizon_id)
            for r in hz.itertuples(index=False)}
    hid = np.array([gkey[(sid, float(a), float(b))] for sid, a, b in
                    zip(sub["section_id"], sub["depth_from"], sub["depth_to"])], dtype=int)
    tax = sub["name"].map(tindex).to_numpy(dtype=int)
    pres = np.zeros((H, inst.T), dtype=bool)
    pres[hid, tax] = True
    if not (pres.sum(axis=1) == hz["n_taxa"].to_numpy(dtype=int)).all():
        raise RuntimeError("CONOP observed taxa per horizon do not match instance horizons")
    if not (np.bincount(hid, minlength=H) == hz["n_occ"].to_numpy(dtype=int)).all():
        raise RuntimeError("CONOP occurrence counts per horizon do not match instance horizons")

    n_ranges_t = inst.local_ranges.groupby("taxon_index").size().reindex(np.arange(inst.T)).to_numpy(dtype=int)
    n_adj_t = adjusted.groupby("taxon_index")["n_endpoints_adjusted"].sum().reindex(np.arange(inst.T)).to_numpy(dtype=int)
    taxon_ranges = pd.DataFrame({
        "taxon_index": np.arange(inst.T, dtype=int),
        "taxon": inst.taxa,
        "n_sections_present": (inst.lb >= 0).sum(axis=1).astype(int),
        "n_observed_horizons": pres.sum(axis=0).astype(int),
        "FAD_position": fad_t,
        "LAD_position": lad_t,
        "range_span": lad_t - fad_t,
        "position_unit": pos_unit,
        "FAD_event_id": 2 * np.arange(inst.T, dtype=int),
        "LAD_event_id": 2 * np.arange(inst.T, dtype=int) + 1,
        "n_local_ranges": n_ranges_t,
        "n_endpoints_adjusted": n_adj_t,
    })
    taxon_ranges.to_csv(tables_dir / "taxon_ranges.csv", index=False)

    si = hz["section_index"].to_numpy(dtype=int)
    lh = hz["local_h"].to_numpy(dtype=int)
    ev_at = {(int(s), int(h)): [] for s, h in zip(si, lh)}
    for t in range(inst.T):
        for s in range(inst.S):
            b = int(inst.lb[t, s])
            if b < 0:
                continue
            ev_at[(s, b)].append("FAD|" + inst.taxa[t])
            ev_at[(s, int(inst.lt[t, s]))].append("LAD|" + inst.taxa[t])
    adj_si = adjusted["section_index"].to_numpy(dtype=int)
    adj_b = adjusted["adj_base_horizon"].to_numpy(dtype=int)
    adj_tp = adjusted["adj_top_horizon"].to_numpy(dtype=int)
    adj_gf = adjusted["global_fad_position"].to_numpy(dtype=float)
    adj_gl = adjusted["global_lad_position"].to_numpy(dtype=float)
    gpos = np.full(H, np.nan)
    n_placed = np.zeros(H, dtype=int)
    basis = np.array(["local_h_interpolation"] * H, dtype=object)
    for s in range(inst.S):
        mask = si == s
        hs = lh[mask].astype(float)
        acc = {int(h): [] for h in hs}
        for k in np.nonzero(adj_si == s)[0]:
            acc[int(adj_b[k])].append(float(adj_gf[k]))
            acc[int(adj_tp[k])].append(float(adj_gl[k]))
        anchors = np.array([h for h in hs if acc[int(h)]], dtype=float)
        means = np.array([np.mean(acc[int(h)]) for h in anchors], dtype=float)
        gpos[mask] = np.interp(hs, anchors, means)
        for idx in np.nonzero(mask)[0]:
            n_placed[idx] = len(acc[int(lh[idx])])
            if n_placed[idx]:
                basis[idx] = "relocated_events_mean"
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
        "taxa_at_horizon": [";".join(inst.taxa[j] for j in np.nonzero(pres[i])[0]) for i in range(H)],
        "global_position": gpos,
        "position_unit": pos_unit,
        "position_basis": basis,
        "n_placed_events": n_placed,
    })
    lseq = lseq.sort_values(["global_position", "section_index", "local_h"], kind="mergesort").reset_index(drop=True)
    lseq.insert(0, "sequence_rank", np.arange(len(lseq), dtype=int))
    lseq = lseq[["sequence_rank", "global_position", "position_unit", "position_basis",
                 "section_index", "section_id", "horizon_id", "local_h",
                 "depth_from", "depth_to", "depth_mid", "n_occ", "n_taxa",
                 "n_local_events", "local_events", "taxa_at_horizon", "n_placed_events"]]
    lseq.to_csv(tables_dir / "local_sequence.csv", index=False)
    drops = []
    for s in range(inst.S):
        v = lseq.loc[lseq["section_index"] == s].sort_values("local_h")["global_position"].to_numpy(dtype=float)
        d = np.diff(v)
        d = d[np.isfinite(d)]
        drops.append(float(-d.min()) if len(d) and d.min() < 0 else 0.0)
    seq_diag = {
        "n_sections_with_position_drop": int(sum(1 for x in drops if x > 1e-9)),
        "max_within_section_drop": float(max(drops)) if drops else 0.0,
    }

    # ---- optional non-biotic (fixed marker) events and time scale/age calibration ----
    nonbiotic_summary = None
    timescale_summary = None
    age_calibration_summary = None
    seq_for_scale, eval_for_scale, system_for_scale = best_seq, best_eval, None
    nb_events_path = str(cfg.get("nonbiotic_events_path", "") or "").strip()
    if nb_events_path:
        system_for_scale = nonbiotic.load_nonbiotic_system(
            inst, nb_events_path, cfg.get("nonbiotic_constraints_path"), project_root=ROOT)
        ec = system_for_scale.edge_counts
        log(f"non-biotic system: {ec['n_markers']} markers in {ec['n_marker_occurrences']} occurrences, "
            f"{ec['n_fad_to_marker_edges']} FAD->marker, {ec['n_marker_to_lad_edges']} marker->LAD, "
            f"{ec['n_total_edges']} total precedence edges")
        init_seq = nonbiotic.insert_markers(inst, system_for_scale, best_seq)
        init_eval = nonbiotic.evaluate_marked(inst, system_for_scale, init_seq)
        nb_opt = nonbiotic.optimize_marked(
            inst, system_for_scale, init_seq,
            steps=int(cfg.get("nonbiotic_search_steps", 300)),
            max_sweeps=int(cfg.get("nonbiotic_max_sweeps", 1)),
            seed=int(cfg.get("nonbiotic_seed", 20261218)),
            temperature_start=(None if cfg.get("nonbiotic_sa_t0") is None
                               else float(cfg["nonbiotic_sa_t0"])),
            temperature_end=float(cfg.get("nonbiotic_sa_t1", 0.01)),
            log_fn=log)
        marked_seq, marked_eval = nb_opt["seq"], nb_opt["eval"]
        nb_seq_df = nonbiotic.sequence_table(inst, system_for_scale, marked_seq)
        nb_seq_df.to_csv(tables_dir / "nonbiotic_sequence.csv", index=False)
        nonbiotic.marker_occurrences_table(inst, system_for_scale, marked_seq).to_csv(
            tables_dir / "nonbiotic_markers.csv", index=False)
        system_for_scale.constraints.to_csv(tables_dir / "nonbiotic_constraints.csv", index=False)
        nb_adj = nonbiotic.adjusted_ranges_table(inst, system_for_scale, marked_seq, marked_eval)
        nb_adj.to_csv(tables_dir / "nonbiotic_local_ranges_adjusted.csv", index=False)
        nb_pos = {int(r.event_index): int(r.position) for r in nb_seq_df.itertuples(index=False)}
        nb_n_adj = nb_adj.groupby("taxon_index")["n_endpoints_adjusted"].sum().reindex(
            np.arange(inst.T)).to_numpy(dtype=int)
        nb_tax = pd.DataFrame({
            "taxon_index": np.arange(inst.T, dtype=int),
            "taxon": inst.taxa,
            "n_sections_present": (inst.lb >= 0).sum(axis=1).astype(int),
            "n_observed_horizons": pres.sum(axis=0).astype(int),
            "FAD_position": [nb_pos[2 * t] for t in range(inst.T)],
            "LAD_position": [nb_pos[2 * t + 1] for t in range(inst.T)],
            "range_span": [nb_pos[2 * t + 1] - nb_pos[2 * t] for t in range(inst.T)],
            "position_unit": "CONOP marked-sequence event position (0 = oldest)",
            "FAD_event_id": 2 * np.arange(inst.T, dtype=int),
            "LAD_event_id": 2 * np.arange(inst.T, dtype=int) + 1,
            "n_local_ranges": n_ranges_t,
            "n_endpoints_adjusted": nb_n_adj,
        })
        nb_tax.to_csv(tables_dir / "nonbiotic_taxon_ranges.csv", index=False)
        nb_opt["trace"].to_csv(logs_dir / "nonbiotic_search_trace.csv", index=False)
        nonbiotic_summary = {
            "events_path": nb_events_path,
            "constraints_path": (None if not cfg.get("nonbiotic_constraints_path")
                                 else str(cfg.get("nonbiotic_constraints_path"))),
            "edge_counts": ec,
            "search": {
                "steps": int(nb_opt["steps"]),
                "max_sweeps": int(nb_opt["max_sweeps"]),
                "seed": int(nb_opt["seed"]),
                "accepted_moves": int(nb_opt["accepted"]),
                "improving_moves": int(nb_opt["improved"]),
                "initial_marked_misfit": float(nb_opt["initial_total"]),
                "best_marked_misfit": float(nb_opt["best_total"]),
            },
            "unmarked_standard_misfit": float(best_cost),
            "n_events_full": int(system_for_scale.n_events),
            "tables": ["nonbiotic_sequence.csv", "nonbiotic_markers.csv",
                       "nonbiotic_constraints.csv", "nonbiotic_local_ranges_adjusted.csv",
                       "nonbiotic_taxon_ranges.csv"],
            "note": ("Optional fixed marker-bed extension; standard best_sequence.csv and the other "
                     "standard outputs remain the unmarked biostratigraphic solution. Non-biotic "
                     "tables hold the marked solution (event space 0..2T+K-1) and are heuristic."),
        }
        seq_for_scale, eval_for_scale = marked_seq, marked_eval

    if timescale.is_enabled(cfg):
        ts = timescale.run_time_scale(
            inst, seq_for_scale, eval_for_scale, cfg, system=system_for_scale,
            project_root=ROOT, log_fn=log)
        ts["events"].to_csv(tables_dir / "time_scale.csv", index=False)
        ts["section_scaling"].to_csv(tables_dir / "time_scale_section_scaling.csv", index=False)
        timescale_summary = ts["summary"]["time_scale"]
        if ts["controls"] is not None:
            ts["controls"].to_csv(tables_dir / "age_calibration_controls.csv", index=False)
            age_calibration_summary = ts["summary"]["age_calibration"]
            _write_json(tables_dir / "age_calibration_summary.json", age_calibration_summary)

    diag, section_order = analysis.coexistence_and_contradiction(inst, best_seq)
    ratings = analysis.section_ratings_table(inst, best_seq, best_eval, adjusted,
                                             section_summary=summary_sections)
    ratings = ratings.merge(
        section_order[["section_index", "n_local_events", "n_strict_local_event_pairs",
                       "n_ordinal_inversions", "ordinal_inversion_rate"]],
        on="section_index", how="left")
    ratings.to_csv(tables_dir / "section_ratings.csv", index=False)

    scheme2_samples = int(cfg.get("section_rating_scheme2_samples", 0))
    if scheme2_samples > 0:
        s2 = analysis.section_rating_scheme2(
            inst, n_samples=scheme2_samples,
            seed=int(cfg.get("section_rating_scheme2_seed", 20261218)))
        s2["summary"].to_csv(tables_dir / "section_ratings_scheme2.csv", index=False)
        s2["samples"].to_csv(tables_dir / "section_ratings_scheme2_samples.csv", index=False)
        log(f"section rating scheme 2: {scheme2_samples} sampled single-section sequences per section")

    # single-event relocation profiles
    prof = analysis.profile_analysis(inst, best_seq, best_eval, thresholds)
    if not prof["profile_optimal"] and coexist_weight == 0:
        raise RuntimeError("Best sequence is not a single-event profile local optimum "
                           f"(max improvement {prof['max_single_event_improvement']})")
    prof["summary"].to_csv(tables_dir / "single_event_profile_summary.csv", index=False)
    prof["relaxed_intervals"].to_csv(tables_dir / "relaxed_intervals_profile.csv", index=False)
    prof["full_profiles"].to_csv(tables_dir / "single_event_profiles_long.csv.gz", index=False,
                                 compression="gzip")
    prof["consensus_bestfit"].to_csv(tables_dir / "consensus_profile_bestfit.csv", index=False)
    log(f"profiles: mean best-fit width={prof['summary']['profile_best_fit_width'].mean():.2f}, "
        f"consensus(profile, 0%)={len(prof['consensus_bestfit'])}/{inst.M}")

    # explored near-optimal ensemble
    combined = analysis.combine_explore_results(inst, result["explore_runs"], thresholds)
    exp_tables = analysis.explore_interval_tables(inst, combined, thresholds)
    exp_tables["intervals"].to_csv(tables_dir / "explore_ensemble_intervals.csv", index=False)
    exp_tables["consensus_bestfit"].to_csv(tables_dir / "consensus_explore_bestfit.csv", index=False)
    curve = pd.concat([prof["relaxed_consensus_curve"],
                       exp_tables["relaxed_consensus_curve"]], ignore_index=True)
    curve.to_csv(tables_dir / "relaxed_consensus_curve.csv", index=False)
    members = pd.concat([prof["relaxed_consensus_members"],
                         exp_tables["relaxed_consensus_members"]], ignore_index=True)
    members.to_csv(tables_dir / "relaxed_consensus_members.csv.gz", index=False,
                   compression="gzip")
    explore_state_counts = {f"{thr:g}": int(c) for thr, c in zip(thresholds, combined["counts"])}
    log(f"explore ensemble: {combined['n_runs']} runs, states archived at 0% = "
        f"{combined['counts'][0]}; consensus(explore, 0%)={len(exp_tables['consensus_bestfit'])}/{inst.M}")

    # coexistence / contradiction diagnostics
    diag["coexistence_excess_fraction_of_implied"] = (
        float(diag["excess_coexisting_pairs"] / diag["n_implied_coexisting_pairs"])
        if diag["n_implied_coexisting_pairs"] else None)
    _write_json(tables_dir / "diagnostics.json", diag)

    # representative relaxed-fit profiles
    selected_events = _select_profile_events(prof["summary"], prof["consensus_bestfit"], n_taxa=3)
    meta_map = prof["summary"].set_index("event_id")
    selected_rows = []
    for e in selected_events:
        r = meta_map.loc[e]
        selected_rows.append({
            "event_id": int(e), "event_label": r["event_label"], "event_type": r["event_type"],
            "taxon": r["taxon"], "best_position": int(r["best_position"]),
            "profile_best_fit_width": int(r["profile_best_fit_width"]),
            "bounds_width": int(r["bounds_width"]),
        })
    pd.DataFrame(selected_rows).to_csv(tables_dir / "selected_relaxed_profile_events.csv",
                                       index=False)

    # figures
    run_label = f"{run_name}: {inst.S} sections, {inst.T} taxa, {inst.M} events"
    baseline = result["baseline"]
    best_anneal_cost = float(result["chains"]["best_cost"].min())
    plotting.plot_convergence(result["traces"], result["chains"], best_anneal_cost,
                              figures_dir / "convergence.png", f"Simulated annealing convergence - {run_name}")
    plotting.plot_random_baseline(baseline, best_cost, best_anneal_cost,
                                  figures_dir / "random_baseline.png",
                                  f"Random feasible baseline vs CONOP optimum - {run_name}")
    plotting.plot_fence_diagram(inst, best_seq, adjusted, figures_dir / "fence_diagram.png",
                                f"Local ranges in composite coordinates - {run_label}")
    plotting.plot_best_fit_intervals(
        inst, prof["summary"], prof["consensus_bestfit"],
        exp_tables["intervals"], exp_tables["consensus_bestfit"],
        figures_dir / "best_fit_intervals_consensus.png",
        f"Best-fit intervals and consensus sequence - {run_name}")
    plotting.plot_relaxed_profiles(inst, prof["full_profiles"], selected_events, best_cost,
                                   figures_dir / "relaxed_fit_profiles.png",
                                   f"Single-event relaxed-fit profiles - {run_name}")
    plotting.plot_relaxed_consensus_curve(curve, figures_dir / "relaxed_consensus_curve.png",
                                          f"Relaxed consensus curves - {run_name}")
    plotting.plot_section_ratings(ratings, figures_dir / "section_ratings.png",
                                  f"Section ratings from range-extension misfit - {run_name}")
    plotting.plot_taxon_ranges_standard(
        taxon_ranges, figures_dir / "taxon_ranges.png",
        f"Taxon ranges in the CONOP best sequence - {run_label}",
        "Position in CONOP best event sequence (0 = oldest)")
    plotting.plot_section_fence(
        lseq, inst.lb, inst.lt, inst.section_ids, figures_dir / "section_fence.png",
        f"CONOP section fence of local horizons - {run_label}",
        "CONOP composite position (0 = oldest)",
        "Posts: sections; horizontal bars: fossiliferous local horizons at their composite position;\n"
        "wire lines: lowest (FAD) and highest (LAD) finds of taxa shared by adjacent sections.\n"
        "Horizon position = mean best-sequence position of the range endpoints relocated to that horizon "
        "(linear in local_h between such horizons).")
    plotting.plot_section_fence_computed(
        lseq, taxon_ranges, inst.section_ids, figures_dir / "section_fence_computed.png",
        f"CONOP section fence with computed FAD/LAD ties - {run_label}",
        "CONOP composite position (0 = oldest)",
        "Posts: sections; horizontal bars: fossiliferous local horizons at their composite position;\n"
        "horizontal ties: computed FAD (blue) and LAD (orange) positions of taxa shared by adjacent "
        "sections; level ties cannot cross.\n"
        "Horizon position = mean best-sequence position of the range endpoints relocated to that horizon "
        "(linear in local_h between such horizons).")
    log("figures written")

    # summaries
    b = baseline["total_cost"].astype(float)
    baseline_summary = {
        "n_samples": int(len(b)), "mean": float(b.mean()), "std": float(b.std(ddof=0)),
        "min": float(b.min()), "max": float(b.max()),
        "q05": float(b.quantile(0.05)), "q25": float(b.quantile(0.25)),
        "median": float(b.median()), "q75": float(b.quantile(0.75)),
        "q95": float(b.quantile(0.95)),
    }
    _write_json(tables_dir / "random_baseline_summary.json", baseline_summary)

    ann = result["chains"]
    profile_cons = prof["consensus_bestfit"]
    explore_cons = exp_tables["consensus_bestfit"]
    profile_ids = set(profile_cons["event_id"].astype(int)) if len(profile_cons) else set()
    explore_ids = set(explore_cons["event_id"].astype(int)) if len(explore_cons) else set()
    curve_rows = curve.to_dict(orient="records")
    summary = {
        "run_name": run_name,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config_file": str(cfg_path),
        "raw_audit": audit,
        "instance": {k: v for k, v in inst.meta.items()},
        "search": {
            "baseline": baseline_summary,
            "anneal_best_cost": best_anneal_cost,
            "final_best_cost": best_cost,
            "profile_polish_rounds": int(result["polish_rounds"]),
            "profile_polish_improvement": float(best_anneal_cost - best_cost),
            "explore_improved_best": bool(result["explore_improved_best"]),
            "n_initial_chains": int((ann["phase"] == "initial").sum()),
            "n_refine_chains": int((ann["phase"] == "refine").sum()),
            "initial_chain_best": {
                "min": float(ann.loc[ann["phase"] == "initial", "best_cost"].min()),
                "mean": float(ann.loc[ann["phase"] == "initial", "best_cost"].mean()),
                "max": float(ann.loc[ann["phase"] == "initial", "best_cost"].max()),
            },
            "refine_chain_best_min": (
                float(ann.loc[ann["phase"] == "refine", "best_cost"].min())
                if (ann["phase"] == "refine").any() else None),
            "n_explore_runs": int(combined["n_runs"]),
            "explore_accept_total": int(combined["accept_total"]),
            "explore_recorded_total": int(combined["recorded_total"]),
            "explore_states_archived_by_threshold": explore_state_counts,
            "explore_runtime_total_s": float(result["explore_summary"]["runtime_s"].sum()),
            "explore_final_cost_min": float(result["explore_summary"]["final_cost"].min()),
            "explore_starts": result["explore_starts"],
            "anneal_runtime_total_s": float(ann["runtime_s"].sum()),
            **({"coexist_search": coexist_info} if coexist_info is not None else {}),
            **({"section_rating_scheme2_samples": scheme2_samples}
               if scheme2_samples > 0 else {}),
        },
        "solution": {
            "total_misfit": best_cost,
            "per_section_cost": {sid: float(c) for sid, c in zip(inst.section_ids, best_eval["section_cost"])},
            "mean_extension_per_local_range": float(best_cost / len(adjusted)),
            "n_local_ranges": int(len(adjusted)),
            "n_endpoints": int(2 * len(adjusted)),
            "n_endpoints_adjusted": int(adjusted["n_endpoints_adjusted"].sum()),
            "n_taxa_with_any_extension": int((adjusted.groupby("taxon_index")["n_endpoints_adjusted"].sum() > 0).sum()),
            "profile_mean_best_fit_width": float(prof["summary"]["profile_best_fit_width"].mean()),
            "profile_median_best_fit_width": float(prof["summary"]["profile_best_fit_width"].median()),
            "profile_n_width_1": int((prof["summary"]["profile_best_fit_width"] == 1).sum()),
            "profile_n_disconnected_bestfit": int((~prof["summary"]["profile_best_fit_contiguous"]).sum()),
            "consensus_profile_bestfit_events": int(len(profile_cons)),
            "consensus_profile_bestfit_fraction": float(len(profile_cons) / inst.M),
            "consensus_explore_bestfit_events": int(len(explore_cons)),
            "consensus_explore_bestfit_fraction": float(len(explore_cons) / inst.M),
            "consensus_bestfit_overlap_events": int(len(profile_ids & explore_ids)),
            "consensus_explore_mean_interval_width": float(
                exp_tables["intervals"].loc[exp_tables["intervals"]["threshold"] == 0.0, "interval_width"].mean()
                if len(exp_tables["intervals"]) else np.nan),
        },
        "diagnostics": diag,
        **({"nonbiotic": nonbiotic_summary} if nonbiotic_summary is not None else {}),
        **({"time_scale": timescale_summary} if timescale_summary is not None else {}),
        **({"age_calibration": age_calibration_summary}
           if age_calibration_summary is not None else {}),
        "profile_optimal": bool(prof["profile_optimal"]),
        "relaxed_consensus_curve": curve_rows,
        "deliverables": {
            "taxon_ranges": {
                "table": "tables/taxon_ranges.csv", "figure": "figures/taxon_ranges.png",
                "position_unit": pos_unit, "n_taxa": int(len(taxon_ranges)),
                "n_taxa_with_position": int(np.isfinite(taxon_ranges["FAD_position"].to_numpy(dtype=float)).sum()),
            },
            "local_sequence": {
                "table": "tables/local_sequence.csv", "figure": "figures/section_fence.png",
                "position_unit": pos_unit,
                "position_rule": "mean best-sequence position of the locally relocated (adjusted) FAD/LAD endpoints placed on the horizon; linear interpolation in local_h where no endpoint is relocated to the horizon",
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
        "outputs": {
            "tables": sorted(p.name for p in tables_dir.iterdir()),
            "figures": sorted(p.name for p in figures_dir.iterdir()),
            "logs": sorted(p.name for p in logs_dir.iterdir()),
        },
        "runtime_total_s": float(time.perf_counter() - clock0),
    }
    _write_json(out_dir / "summary.json", summary)
    log(f"done in {summary['runtime_total_s']:.1f}s; outputs in {out_dir}")


if __name__ == "__main__":
    main()
