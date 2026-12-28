"""Raw-input loading and HORSE horizon-matrix construction (self-contained)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


@dataclass
class MethodData:
    S: int
    T: int
    H: int
    sections: list[str]
    taxa: list[str]
    base: np.ndarray              # int32 [T, S], local min horizon (-1 if absent)
    top: np.ndarray               # int32 [T, S], local max horizon (-1 if absent)
    presence: np.ndarray          # bool [H, T], observed in global horizon row
    horizons: pd.DataFrame        # per-section local horizons (oldest -> youngest)
    audit: dict[str, Any]


def _clean_names(names: pd.Series) -> tuple[pd.Series, int]:
    def fix_one(v):
        s = str(v).strip()
        s = re.sub(r"\s+", " ", s)
        if s.startswith("Lonchodina m") and s.endswith("lleri") and any(ord(c) > 127 for c in s):
            return "Lonchodina muelleri"
        return s

    out = names.map(lambda v: "" if pd.isna(v) else fix_one(v))
    fixed = int(sum(1 for raw, new in zip(names.fillna("").astype(str), out)
                    if any(ord(c) > 127 for c in raw) and raw.strip() != new))
    return out, fixed


_FORMAL_NAME_RE = re.compile(
    r"^[A-Z][A-Za-z-]+(?: \([A-Z][A-Za-z-]+\))? [A-Za-z][A-Za-z-]+(?: [a-z][A-Za-z-]+)?$"
)


def _is_formal_taxon_name(name: str) -> bool:
    s = str(name).strip()
    if not s or "." in s or "?" in s:
        return False
    return _FORMAL_NAME_RE.match(s) is not None


def load_raw_occurrences(path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    path = Path(path)
    raw = pd.read_csv(path, encoding="gb18030")
    audit: dict[str, Any] = {
        "source_file": str(path.as_posix()),
        "rows_raw": int(len(raw)),
        "sections_raw": int(raw["section_id"].nunique()),
        "taxa_raw": int(raw["identified_name"].dropna().nunique()),
        "exact_duplicate_rows": int(raw.duplicated().sum()),
    }
    if (raw["depth_from"] > raw["depth_to"]).any():
        raise ValueError("Found depth_from > depth_to in raw data")

    df = raw.copy()
    names, n_fixed = _clean_names(df["identified_name"])
    audit["nonascii_names_fixed"] = n_fixed
    df["name"] = names
    missing = df["name"].eq("") | df["identified_name"].isna()
    audit["rows_missing_name"] = int(missing.sum())
    df = df.loc[~missing].copy()

    dup_key = ["section_id", "name", "depth_from", "depth_to"]
    dup_mask = df.duplicated(subset=dup_key, keep="first")
    audit["duplicate_section_taxon_interval_rows"] = int(dup_mask.sum())
    df = df.loc[~dup_mask].copy()
    audit["rows_before_formal_filter"] = int(len(df))
    audit["taxa_before_formal_filter"] = int(df["name"].nunique())
    formal_mask = df["name"].map(_is_formal_taxon_name)
    audit["rows_nonformal_removed"] = int((~formal_mask).sum())
    audit["nonformal_taxa_removed"] = int(df.loc[~formal_mask, "name"].nunique())
    df = df.loc[formal_mask].copy()
    df["depth_from"] = df["depth_from"].astype(float)
    df["depth_to"] = df["depth_to"].astype(float)
    df["depth_mid"] = (df["depth_from"] + df["depth_to"]) / 2.0
    audit.update({
        "rows_clean": int(len(df)),
        "taxa_clean": int(df["name"].nunique()),
        "sections_clean": int(df["section_id"].nunique()),
        "rows_remaining_duplicates": int(df.duplicated(subset=dup_key).sum()),
    })
    return df.reset_index(drop=True), audit


def build_dataset(df: pd.DataFrame, sections: Iterable[str], *, min_sections: int = 2) -> MethodData:
    """Horizon-level dataset for selected sections and retained taxa.

    Local horizons are distinct sampled intervals (depth_from, depth_to) that
    contain at least one occurrence of a retained taxon, ordered by depth midpoint.
    Local horizon index 0 is the lowest/oldest level, H_s - 1 the highest/youngest.
    """
    sections = [str(s) for s in sections]
    work = df.copy()
    work["section_id"] = work["section_id"].astype(str)
    missing = [s for s in sections if s not in set(work["section_id"])]
    if missing:
        raise ValueError(f"Unknown sections: {missing}")
    if len(set(sections)) != len(sections):
        raise ValueError("Duplicate section ids in section list")

    sd = work[work["section_id"].isin(sections)].copy()
    pres = sd.groupby("name")["section_id"].nunique()
    keep_taxa = sorted(pres[pres >= int(min_sections)].index.tolist(), key=lambda x: (x.lower(), x))
    taxa_index = {n: i for i, n in enumerate(keep_taxa)}
    T, S = len(keep_taxa), len(sections)
    if T == 0:
        raise ValueError("No taxa satisfy min_sections")
    sd = sd[sd["name"].isin(taxa_index)].copy()

    base = np.full((T, S), -1, dtype=np.int32)
    top = np.full((T, S), -1, dtype=np.int32)
    horizon_rows = []
    presence_parts = []
    per_section_taxa = []
    for s_idx, sid in enumerate(sections):
        sub = sd[sd["section_id"] == sid].copy()
        if sub.empty:
            raise ValueError(f"Section {sid} has no occurrences of retained taxa")
        hz = (sub.groupby(["depth_from", "depth_to"], as_index=False)
                 .agg(n_occ=("name", "size"), n_taxa=("name", "nunique")))
        hz["depth_mid"] = (hz["depth_from"] + hz["depth_to"]) / 2.0
        hz = hz.sort_values(["depth_mid", "depth_from", "depth_to"]).reset_index(drop=True)
        hz["local_h"] = np.arange(len(hz), dtype=np.int32)
        hmap = {(float(r.depth_from), float(r.depth_to)): int(r.local_h) for r in hz.itertuples()}
        sub["local_h"] = [hmap[(float(a), float(b))] for a, b in zip(sub["depth_from"], sub["depth_to"])]
        grp = sub.groupby("name")["local_h"].agg(["min", "max", "size"]).reset_index()
        pres_s = np.zeros((len(hz), T), dtype=bool)
        for r in sub.itertuples(index=False):
            pres_s[int(r.local_h), taxa_index[r.name]] = True
        presence_parts.append(pres_s)
        for r in grp.itertuples(index=False):
            ti = taxa_index[r.name]
            base[ti, s_idx] = int(r.min)
            top[ti, s_idx] = int(r.max)
        horizon_rows.append(pd.DataFrame({
            "section_index": s_idx,
            "section_id": sid,
            "local_h": hz["local_h"].to_numpy(dtype=np.int32),
            "depth_from": hz["depth_from"].to_numpy(dtype=float),
            "depth_to": hz["depth_to"].to_numpy(dtype=float),
            "depth_mid": hz["depth_mid"].to_numpy(dtype=float),
            "n_occ": hz["n_occ"].to_numpy(dtype=np.int32),
            "n_taxa": hz["n_taxa"].to_numpy(dtype=np.int32),
        }))
        per_section_taxa.append(int((base[:, s_idx] >= 0).sum()))

    horizons = pd.concat(horizon_rows, ignore_index=True)
    horizons.insert(0, "horizon_id", np.arange(len(horizons), dtype=np.int32))
    presence = np.vstack(presence_parts).astype(bool)
    audit = {
        "n_sections": S,
        "n_taxa_selected": T,
        "min_sections": int(min_sections),
        "n_horizons": int(len(horizons)),
        "n_local_ranges": int((base >= 0).sum()),
        "per_section_horizons": {sections[i]: int((horizons["section_index"] == i).sum()) for i in range(S)},
        "per_section_taxa": {sections[i]: per_section_taxa[i] for i in range(S)},
    }
    return MethodData(S=S, T=T, H=int(len(horizons)), sections=sections, taxa=keep_taxa,
                      base=base, top=top, presence=presence, horizons=horizons, audit=audit)


def section_ids_from_config(cfg: dict) -> list[str]:
    return [str(s) for s in cfg["sections"]]


def load_dataset_from_config(cfg: dict, project_root: Path | None = None) -> tuple[MethodData, dict[str, Any]]:
    if project_root is None:
        project_root = Path(__file__).resolve().parents[3]
    raw_rel = cfg.get("raw_file") or cfg.get("raw_path")
    if raw_rel is None:
        raise KeyError("config must define raw_file or raw_path")
    raw = project_root / raw_rel
    df, audit = load_raw_occurrences(raw)
    md = build_dataset(df, section_ids_from_config(cfg), min_sections=int(cfg.get("min_sections", 2)))
    return md, audit
