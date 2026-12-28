"""Run the HORSE horizon-sequencing pipeline on a configured section subset."""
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

from horse_data import load_dataset_from_config, load_raw_occurrences, build_dataset
from horse_core import (HorseGAConfig, HorsePenalty, build_horse_matrix, run_ga,
                        section_of_horizon, python_penalty)
from horse_plotting import (
    plot_convergence, plot_horizon_map, plot_penalty_sections, plot_section_fence,
    plot_section_fence_computed, plot_taxon_ranges, plot_taxon_ranges_standard,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    t_start = time.time()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    raw_path = ROOT / cfg["raw_file"]
    df, raw_audit = load_raw_occurrences(raw_path)
    md = build_dataset(df, cfg["sections"], min_sections=int(cfg.get("min_sections", 2)))
    mat = build_horse_matrix(md)
    engine = HorsePenalty()
    if engine.lib is None:
        print("WARNING: horse_core DLL not found; using slower numpy penalty reference", file=sys.stderr)

    gcfg = cfg["ga"]
    ga_cfg = HorseGAConfig(
        pop_size=int(gcfg["pop_size"]), generations=int(gcfg["generations"]),
        crossover_rate=float(gcfg.get("crossover_rate", 0.9)),
        mutation_rate=float(gcfg.get("mutation_rate", 0.6)),
        local_mutation_share=float(gcfg.get("local_mutation_share", 0.7)),
        tournament_size=int(gcfg.get("tournament_size", 3)),
        elitism=int(gcfg.get("elitism", 2)),
        mutation_window=gcfg.get("mutation_window"),
        teaser_rate=float(cfg.get("teaser_rate", 0.01)),
        seeds=tuple(int(s) for s in gcfg.get("seeds", [1])),
        mutation_mode=str(gcfg.get("mutation_mode", "word")),
        stall_generations=(int(gcfg["stall_generations"])
                           if gcfg.get("stall_generations") is not None else None),
        n_subpopulations=int(gcfg.get("n_subpopulations", 1)),
        migration_interval=int(gcfg.get("migration_interval", 0)),
        migrants_per_island=int(gcfg.get("migrants_per_island", 1)),
    )
    out = run_ga(None, mat, md, ga_cfg, engine)
    best = out["best"]
    seq = np.asarray(best["sequence"], dtype=np.int32)
    penalty_chk, err_chk, tea_chk = engine.evaluate(seq, mat, ga_cfg.teaser_rate)
    # cross-check the final penalty against the pure numpy reference
    py_pen, py_err, py_tea = python_penalty(seq, mat, ga_cfg.teaser_rate)
    if abs(py_pen - penalty_chk) > 1e-6:
        raise RuntimeError(f"Penalty mismatch C++ vs reference: {penalty_chk} vs {py_pen}")

    run_name = cfg.get("run_name", "horse_run")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "example" / "results" / run_name
    tables_dir, fig_dir = out_dir / "tables", out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    pos_of = np.empty(md.H, dtype=np.int32)
    pos_of[seq] = np.arange(md.H, dtype=np.int32)
    ordered = md.horizons.sort_values("horizon_id").reset_index(drop=True).copy()
    ordered["position"] = pos_of[ordered["horizon_id"].to_numpy(dtype=np.int32)]
    ordered["section_index"] = ordered["section_index"].astype(int)
    ordered = ordered.sort_values("position").reset_index(drop=True)
    ordered[["position", "horizon_id", "section_id", "local_h", "depth_from", "depth_to",
             "depth_mid", "n_occ", "n_taxa"]].to_csv(tables_dir / "best_horizon_sequence.csv", index=False)

    m_ord = mat[seq]
    H, T = m_ord.shape
    sec_of_row = ordered["section_index"].to_numpy(dtype=np.int32)
    first = np.empty(T, dtype=np.int64)
    last = np.empty(T, dtype=np.int64)
    err_t = np.zeros(T, dtype=np.int64)
    tea_t = np.zeros(T, dtype=np.int64)
    mask = np.zeros((H, T), dtype=bool)
    for t in range(T):
        rows = np.nonzero(m_ord[:, t] == 1)[0]
        if len(rows) == 0:
            first[t] = last[t] = -1
            continue
        a, b = int(rows[0]), int(rows[-1])
        first[t], last[t] = a, b
        col = m_ord[a:b + 1, t]
        err_t[t] = int(np.sum(col == 0))
        tea_t[t] = int(np.sum(col == -1))
        mask[a:b + 1, t] = True
    if int(err_t.sum()) != int(round(err_chk)) or int(tea_t.sum()) != int(round(tea_chk)):
        raise RuntimeError("Per-taxon penalty sum does not match total")

    ranges = pd.DataFrame({
        "taxon_index": np.arange(T, dtype=int),
        "taxon": md.taxa,
        "global_first_pos": first,
        "global_last_pos": last,
        "global_range_span": last - first + 1,
        "n_sections_present": (md.base >= 0).sum(axis=1),
        "n_observed_horizons": (md.presence.sum(axis=0)),
        "error_cells": err_t,
        "teaser_cells": tea_t,
    })
    ranges.to_csv(tables_dir / "taxa_ranges.csv", index=False)

    events = pd.DataFrame({
        "taxon": md.taxa,
        "FAD_horizon_id": seq[first],
        "FAD_position": first,
        "FAD_section": ordered["section_id"].to_numpy()[first],
        "LAD_horizon_id": seq[last],
        "LAD_position": last,
        "LAD_section": ordered["section_id"].to_numpy()[last],
    })
    events.to_csv(tables_dir / "event_sequence_from_horizons.csv", index=False)

    # ---- unified deliverables: taxon range table ----
    pos_unit = "HORSE best horizon-sequence position (0 = oldest)"
    taxon_ranges = pd.DataFrame({
        "taxon_index": ranges["taxon_index"].to_numpy(dtype=int),
        "taxon": ranges["taxon"].astype(str).to_numpy(),
        "n_sections_present": ranges["n_sections_present"].to_numpy(dtype=int),
        "n_observed_horizons": ranges["n_observed_horizons"].to_numpy(dtype=int),
        "FAD_position": ranges["global_first_pos"].to_numpy(dtype=int),
        "LAD_position": ranges["global_last_pos"].to_numpy(dtype=int),
        "range_span": (ranges["global_last_pos"] - ranges["global_first_pos"]).to_numpy(dtype=int),
        "position_unit": pos_unit,
        "FAD_horizon_id": events["FAD_horizon_id"].to_numpy(dtype=int),
        "FAD_section": events["FAD_section"].to_numpy(),
        "LAD_horizon_id": events["LAD_horizon_id"].to_numpy(dtype=int),
        "LAD_section": events["LAD_section"].to_numpy(),
        "error_cells": ranges["error_cells"].to_numpy(dtype=int),
        "teaser_cells": ranges["teaser_cells"].to_numpy(dtype=int),
    })
    taxon_ranges.to_csv(tables_dir / "taxon_ranges.csv", index=False)

    zero_mat = (m_ord == 0) & mask
    neg_mat = (m_ord == -1) & mask
    row_err = zero_mat.sum(axis=1)
    row_tea = neg_mat.sum(axis=1)
    horizon_pen = ordered[["position", "horizon_id", "section_id", "local_h"]].copy()
    horizon_pen["error_cells"] = row_err
    horizon_pen["teaser_cells"] = row_tea
    horizon_pen.to_csv(tables_dir / "horizon_penalty_breakdown.csv", index=False)

    contrib_rows = []
    for s_idx, sid in enumerate(md.sections):
        rm = sec_of_row == s_idx
        contrib_rows.append({
            "section_id": sid,
            "n_horizons": int(rm.sum()),
            "error": int(row_err[rm].sum()),
            "teaser": int(row_tea[rm].sum()),
            "penalty": float(row_err[rm].sum() + ga_cfg.teaser_rate * row_tea[rm].sum()),
        })
    contrib = pd.DataFrame(contrib_rows).sort_values("penalty", ascending=False).reset_index(drop=True)
    contrib.to_csv(tables_dir / "section_penalty_contribution.csv", index=False)

    traces = pd.DataFrame(out["traces"])
    traces.to_csv(tables_dir / "convergence.csv", index=False)
    runs = []
    for r in out["runs"]:
        d = {k: v for k, v in r.items() if k != "best_sequence"}
        runs.append(d)
    runs_df = pd.DataFrame(runs)
    runs_df.to_csv(tables_dir / "ga_runs.csv", index=False)

    # ---- unified deliverables: local horizon sequence (native horizon positions) ----
    hz = ordered.reset_index(drop=True)
    if len(hz) != md.H:
        raise RuntimeError("Best horizon sequence must cover every local horizon")
    si = hz["section_index"].to_numpy(dtype=int)
    lh = hz["local_h"].to_numpy(dtype=int)
    hid = hz["horizon_id"].to_numpy(dtype=int)
    ev_at = {(int(s), int(h)): [] for s, h in zip(si, lh)}
    for t in range(T):
        for s in range(md.S):
            b = int(md.base[t, s])
            if b < 0:
                continue
            ev_at[(s, b)].append("FAD|" + md.taxa[t])
            ev_at[(s, int(md.top[t, s]))].append("LAD|" + md.taxa[t])
    taxa_str = {int(md.horizons["horizon_id"].iloc[r]): ";".join(md.taxa[j] for j in np.nonzero(md.presence[r])[0])
                for r in range(md.H)}
    pen_by_hid = horizon_pen.set_index("horizon_id")
    lseq = pd.DataFrame({
        "section_index": si,
        "section_id": hz["section_id"].astype(str).to_numpy(),
        "horizon_id": hid,
        "local_h": lh,
        "depth_from": hz["depth_from"].to_numpy(dtype=float),
        "depth_to": hz["depth_to"].to_numpy(dtype=float),
        "depth_mid": hz["depth_mid"].to_numpy(dtype=float),
        "n_occ": hz["n_occ"].to_numpy(dtype=int),
        "n_taxa": hz["n_taxa"].to_numpy(dtype=int),
        "n_local_events": [len(ev_at[(int(s), int(h))]) for s, h in zip(si, lh)],
        "local_events": [";".join(ev_at[(int(s), int(h))]) for s, h in zip(si, lh)],
        "taxa_at_horizon": [taxa_str[int(i)] for i in hid],
        "global_position": hz["position"].to_numpy(dtype=float),
        "position_unit": pos_unit,
        "position_basis": "horizon_sequence_position",
        "error_cells": hz["horizon_id"].map(pen_by_hid["error_cells"]).to_numpy(dtype=int),
        "teaser_cells": hz["horizon_id"].map(pen_by_hid["teaser_cells"]).to_numpy(dtype=int),
    })
    lseq = lseq.sort_values(["global_position", "section_index", "local_h"], kind="mergesort").reset_index(drop=True)
    lseq.insert(0, "sequence_rank", np.arange(len(lseq), dtype=int))
    lseq = lseq[["sequence_rank", "global_position", "position_unit", "position_basis",
                 "section_index", "section_id", "horizon_id", "local_h",
                 "depth_from", "depth_to", "depth_mid", "n_occ", "n_taxa",
                 "n_local_events", "local_events", "taxa_at_horizon", "error_cells", "teaser_cells"]]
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

    counts = {int(v): int((mat == v).sum()) for v in (-1, 0, 1, 2)}
    best_run = out["best"]
    best_row = runs_df.loc[runs_df["seed"] == best_run["seed"]].iloc[0]
    summary = {
        "method": "HORSE",
        "run_name": run_name,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime_sec": round(time.time() - t_start, 3),
        "config": cfg,
        "raw_audit": raw_audit,
        "instance": md.audit,
        "matrix": {
            "H_horizons": int(H), "T_taxa": int(T),
            "cell_counts": {"observed_1": counts.get(1, 0), "local_gap_2": counts.get(2, 0),
                            "absent_0": counts.get(0, 0), "absent_in_section_-1": counts.get(-1, 0)},
            "penalty_formula": "Error = zeros within each taxon's global [first 1, last 1] horizon range; Teaser = -1 cells in that range; penalty = Error + teaser_rate * Teaser",
        },
        "ga": {
            "pop_size": ga_cfg.pop_size, "generations": ga_cfg.generations,
            "crossover_rate": ga_cfg.crossover_rate, "mutation_rate": ga_cfg.mutation_rate,
            "local_mutation_share": ga_cfg.local_mutation_share,
            "tournament_size": ga_cfg.tournament_size, "elitism": ga_cfg.elitism,
            "mutation_window": int(out["mutate_window"]), "teaser_rate": ga_cfg.teaser_rate,
            "seeds": list(ga_cfg.seeds),
            "mutation_mode": ga_cfg.mutation_mode,
            "stall_generations": ga_cfg.stall_generations,
            "n_subpopulations": ga_cfg.n_subpopulations,
            "migration_interval": ga_cfg.migration_interval,
            "migrants_per_island": ga_cfg.migrants_per_island,
        },
        "result": {
            "best_penalty": float(penalty_chk), "error": float(err_chk), "teaser": float(tea_chk),
            "teaser_weighted": float(ga_cfg.teaser_rate * tea_chk),
            "best_seed": int(best_run["seed"]),
            "initial_random_population_best": float(best_row["initial_best"]),
            "initial_random_population_mean": float(best_row["initial_mean"]),
            "relative_reduction_vs_initial_best_pct": round(
                100.0 * (1.0 - penalty_chk / best_row["initial_best"]), 3) if best_row["initial_best"] else None,
            "python_reference_penalty": float(py_pen),
            "per_seed": runs,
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
                "position_rule": "native position of the local horizon in the HORSE best horizon sequence",
                "n_horizons": int(len(lseq)),
                "position_basis_counts": {"horizon_sequence_position": int(len(lseq))},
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
        "files": {
            "tables": sorted(p.name for p in tables_dir.glob("*")),
            "figures": [],
        },
    }

    title_suffix = f"{run_name}  (H={H} horizons, T={T} taxa, S={md.S})"
    plot_convergence(traces, fig_dir / "horse_convergence.png", title_suffix, ga_cfg.teaser_rate)
    plot_horizon_map(ordered, fig_dir / "horse_horizon_map.png", f"HORSE horizon sequence by section — {title_suffix}")
    plot_taxon_ranges(ranges, fig_dir / "horse_taxon_ranges.png", f"Taxon ranges in HORSE horizon sequence — {title_suffix}")
    plot_penalty_sections(contrib, fig_dir / "horse_penalty_by_section.png",
                          f"Penalty contribution by section — {title_suffix}", ga_cfg.teaser_rate)
    plot_taxon_ranges_standard(taxon_ranges, fig_dir / "taxon_ranges.png",
                               f"Taxon ranges in the HORSE best horizon sequence — {title_suffix}",
                               "Position in HORSE horizon sequence (0 = oldest)")
    plot_section_fence(
        lseq, md.base, md.top, md.sections, fig_dir / "section_fence.png",
        f"HORSE section fence of local horizons — {title_suffix}",
        "HORSE horizon-sequence position (0 = oldest)",
        "Posts: sections; horizontal bars: fossiliferous local horizons at their sequence position; "
        "wire lines: lowest (FAD) and highest (LAD) finds of taxa shared by adjacent sections.\n"
        "Horizon position = position of the horizon in the HORSE best horizon sequence.")
    plot_section_fence_computed(
        lseq, taxon_ranges, md.sections, fig_dir / "section_fence_computed.png",
        f"HORSE section fence with computed FAD/LAD ties — {title_suffix}",
        "HORSE horizon-sequence position (0 = oldest)",
        "Posts: sections; horizontal bars: fossiliferous local horizons at their sequence position; "
        "horizontal ties: computed FAD (blue) and LAD (orange) positions of taxa shared by adjacent "
        "sections; level ties cannot cross.\n"
        "Horizon position = position of the horizon in the HORSE best horizon sequence.")
    figs = sorted(p.name for p in fig_dir.glob("*.png"))
    summary["files"]["figures"] = figs

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log = [
        f"HORSE run {run_name} finished at {summary['generated_utc']} in {summary['runtime_sec']} s",
        f"instances: S={md.S} T={md.T} H={md.H}",
        f"best penalty={penalty_chk:g} error={err_chk:g} teaser={tea_chk:g} seed={best_run['seed']}",
        f"figures: {figs}",
    ]
    (out_dir / "run.log").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
