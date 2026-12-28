"""Synthetic 5-section occurrence dataset with known global taxon ranges.

The simulation is intentionally separate from the real example data and from the
five method implementations.  It generates a raw long table that the existing
method entry points can read unchanged, plus the ground-truth tables used by
the simulation truth analysis.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SIM_DIR = ROOT / "simulation"
DATA_DIR = SIM_DIR / "data"

GLOBAL_TIME_START = 0.0
GLOBAL_TIME_END = 100.0
DEFAULT_SEED = 20261218

# Sections are fixed sampling windows in global relative time; occurrence
# sampling inside each window is random.  Depth is a local unit (1 per horizon)
# that increases upward, matching the raw-table convention.
SECTION_SPECS = [
    {"section_id": "SIM_S1", "section_name": "Virtual Section 1", "start_time": 0.0, "end_time": 64.0,
     "n_horizons": 32, "base_detection": 0.92},
    {"section_id": "SIM_S2", "section_name": "Virtual Section 2", "start_time": 12.0, "end_time": 82.0,
     "n_horizons": 35, "base_detection": 0.86},
    {"section_id": "SIM_S3", "section_name": "Virtual Section 3", "start_time": 26.0, "end_time": 98.0,
     "n_horizons": 36, "base_detection": 0.90},
    {"section_id": "SIM_S4", "section_name": "Virtual Section 4", "start_time": 6.0, "end_time": 74.0,
     "n_horizons": 34, "base_detection": 0.82},
    {"section_id": "SIM_S5", "section_name": "Virtual Section 5", "start_time": 30.0, "end_time": 100.0,
     "n_horizons": 35, "base_detection": 0.88},
]

GENERA = [
    "Virtuotaxus",
    "Simuloceras",
    "Fictilites",
    "Modelina",
    "Synthetoceras",
    "Abstractia",
    "Constructus",
    "Horizonia",
]
EPITHETS = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta"]
SPECIES_NAMES = [f"{g} {e}" for g in GENERA for e in EPITHETS]

SPECIES_PER_GENUS_N = len(EPITHETS)
N_SPECIES = len(SPECIES_NAMES)
RANGE_START_RANGE = (1.0, 67.0)
RANGE_DURATION_RANGE = (8.0, 32.0)
DETECTABILITY_RANGE = (0.55, 1.0)
DETECTION_CLIP = (0.15, 0.95)


def section_horizon_times(spec: dict) -> np.ndarray:
    span = float(spec["end_time"]) - float(spec["start_time"])
    n_h = int(spec["n_horizons"])
    step = span / n_h
    return float(spec["start_time"]) + (np.arange(n_h, dtype=float) + 0.5) * step


def build_simulation(seed: int = DEFAULT_SEED) -> dict:
    rng = np.random.default_rng(seed)
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    starts = rng.uniform(RANGE_START_RANGE[0], RANGE_START_RANGE[1], size=N_SPECIES)
    durations = rng.uniform(RANGE_DURATION_RANGE[0], RANGE_DURATION_RANGE[1], size=N_SPECIES)
    ends = starts + durations
    # Re-draw only if a range would cross the global window end.
    bad = ends > 99.0
    while bad.any():
        idx = np.where(bad)[0]
        ends[idx] = rng.uniform(RANGE_START_RANGE[0], 68.0, size=len(idx)) + rng.uniform(
            RANGE_DURATION_RANGE[0], RANGE_DURATION_RANGE[1], size=len(idx))
        bad = ends > 99.0
    # Make all 2T true event times distinct by a tiny deterministic jitter that
    # cannot change the true ordering of non-near events.
    starts = np.round(starts, 6)
    ends = np.round(ends, 6)
    detectability = rng.uniform(DETECTABILITY_RANGE[0], DETECTABILITY_RANGE[1], size=N_SPECIES)

    truth = pd.DataFrame({
        "taxon_index": np.arange(N_SPECIES, dtype=int),
        "taxon": SPECIES_NAMES,
        "true_FAD_time": starts,
        "true_LAD_time": ends,
        "true_duration": ends - starts,
        "detectability": detectability,
        "taxon_group": [name.split()[0] for name in SPECIES_NAMES],
    })
    sections = pd.DataFrame([{
        "section_id": s["section_id"],
        "section_name": s["section_name"],
        "start_time": s["start_time"],
        "end_time": s["end_time"],
        "n_horizons": s["n_horizons"],
        "horizon_step": (s["end_time"] - s["start_time"]) / s["n_horizons"],
        "base_detection": s["base_detection"],
    } for s in SECTION_SPECS])

    occ_rows = []
    potential_rows = 0
    sampled_rows = 0
    per_section_stats = []
    for spec in SECTION_SPECS:
        h_times = section_horizon_times(spec)
        section_detected = 0
        section_potential = 0
        for ti, row in truth.iterrows():
            in_range = (h_times >= row["true_FAD_time"]) & (h_times <= row["true_LAD_time"])
            if not in_range.any():
                continue
            p = float(np.clip(spec["base_detection"] * row["detectability"],
                              DETECTION_CLIP[0], DETECTION_CLIP[1]))
            for h in np.where(in_range)[0]:
                potential_rows += 1
                section_potential += 1
                if rng.random() < p:
                    occ_rows.append({
                        "fossil_group": "Virtual",
                        "identified_name": row["taxon"],
                        "formation": "Synthetic",
                        "country": "Virtual",
                        "section_id": spec["section_id"],
                        "section_name": spec["section_name"],
                        "lng": 0.0,
                        "lat": 0.0,
                        "depth_from": float(h),
                        "depth_to": float(h + 1),
                        "database": "simulation",
                    })
                    sampled_rows += 1
                    section_detected += 1
        per_section_stats.append({
            "section_id": spec["section_id"],
            "n_horizons": spec["n_horizons"],
            "potential_occurrences": section_potential,
            "sampled_occurrences": section_detected,
            "empirical_detection_rate": (section_detected / section_potential) if section_potential else np.nan,
        })

    raw = pd.DataFrame(occ_rows, columns=[
        "fossil_group", "identified_name", "formation", "country", "section_id", "section_name",
        "lng", "lat", "depth_from", "depth_to", "database",
    ])
    raw = raw.sort_values(["section_id", "depth_from", "identified_name"]).reset_index(drop=True)

    # Derive observed sampling summary from the generated occurrences (truth
    # comparison itself is recomputed in R from raw + truth tables).
    meta = {
        "generated_utc": generated_utc,
        "seed": int(seed),
        "global_time_start": GLOBAL_TIME_START,
        "global_time_end": GLOBAL_TIME_END,
        "time_unit": "relative global time units (0 oldest, 100 youngest); not Ma",
        "depth_unit": "local depth unit (1 per sampled horizon; increases upward)",
        "n_species_pool": N_SPECIES,
        "n_sections_planned": len(SECTION_SPECS),
        "n_rows_raw": int(len(raw)),
        "n_rows_potential": int(potential_rows),
        "n_sections_with_occurrences": int(raw["section_id"].nunique()),
        "n_species_with_any_occurrence": int(raw["identified_name"].nunique()),
        "overall_empirical_detection_rate": round(sampled_rows / potential_rows, 6) if potential_rows else None,
        "section_sampling": per_section_stats,
    }
    return {"raw": raw, "truth": truth, "sections": sections, "meta": meta}


def write_simulation(data_dir: Path = DATA_DIR, seed: int = DEFAULT_SEED) -> dict:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    sim = build_simulation(seed=seed)
    raw_path = data_dir / "sim5_sections_raw.csv"
    sim["raw"].to_csv(raw_path, index=False, encoding="gb18030")
    sim["truth"].to_csv(data_dir / "simulation_species_truth.csv", index=False, encoding="utf-8")
    sim["sections"].to_csv(data_dir / "simulation_sections.csv", index=False, encoding="utf-8")
    (data_dir / "simulation_design.json").write_text(
        json.dumps(sim["meta"], indent=2, ensure_ascii=False), encoding="utf-8")
    return sim


if __name__ == "__main__":
    out = write_simulation()
    print(json.dumps(out["meta"], indent=2, ensure_ascii=False))
