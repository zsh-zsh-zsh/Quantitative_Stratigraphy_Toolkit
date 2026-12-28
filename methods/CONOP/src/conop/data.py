"""Raw occurrence loading, cleaning, and CONOP instance construction.

The only modelling input is the raw record table (section_id, identified_name,
depth_from, depth_to).  Derived age tables under data/example/test are never read.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


@dataclass
class ConopInstance:
    T: int
    S: int
    M: int
    taxa: list[str]
    section_ids: list[str]
    penalty: str
    Hmax: int
    xoff: np.ndarray          # int32 [S+1]
    x: np.ndarray             # float64 [sum H_s]
    lb: np.ndarray            # int32 [T, S] local base horizon, -1 absent
    lt: np.ndarray            # int32 [T, S] local top horizon, -1 absent
    horizons: pd.DataFrame
    local_ranges: pd.DataFrame
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def event_labels(self) -> list[str]:
        labels = []
        for name in self.taxa:
            labels.append(f"FAD|{name}")
            labels.append(f"LAD|{name}")
        return labels

    def presence(self) -> np.ndarray:
        return self.lb >= 0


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
    """Load and clean the raw database export.

    Cleaning steps (all audit counts returned):
      1. repair the single mojibake taxon name (Lonchodina muelleri);
      2. drop rows with missing identified_name;
      3. drop duplicate (section, taxon, depth_from, depth_to) records;
      4. derive depth_mid = (depth_from + depth_to) / 2.
    """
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
    df = df.reset_index(drop=True)
    return df, audit


def build_instance(df: pd.DataFrame, sections: Iterable[str], *, min_sections: int = 2,
                   penalty: str = "level") -> ConopInstance:
    """Build a CONOP instance from cleaned raw occurrences.

    A local horizon is a distinct sampled interval (depth_from, depth_to) that
    contains at least one occurrence of a retained taxon.  Horizons are ordered
    by depth midpoint.  Local ranges are the min/max horizon occupied by a taxon.

    penalty='level'  -> x[h] = h (number of local event horizons crossed)
    penalty='depth'  -> x[h] = interval midpoint in raw depth units
    """
    if penalty not in {"level", "depth"}:
        raise ValueError("penalty must be 'level' or 'depth'")
    sections = [str(s) for s in sections]
    df = df.copy()
    df["section_id"] = df["section_id"].astype(str)
    missing = [s for s in sections if s not in set(df["section_id"])]
    if missing:
        raise ValueError(f"Unknown sections: {missing}")
    if len(set(sections)) != len(sections):
        raise ValueError("Duplicate section ids in section list")

    sd = df[df["section_id"].isin(sections)].copy()
    pres = sd.groupby("name")["section_id"].nunique()
    keep_taxa = sorted(pres[pres >= int(min_sections)].index.tolist(), key=lambda x: (x.lower(), x))
    T, S = len(keep_taxa), len(sections)
    if T == 0:
        raise ValueError("No taxa satisfy min_sections")
    taxon_index = {n: i for i, n in enumerate(keep_taxa)}
    sd = sd[sd["name"].isin(taxon_index)].copy()
    M = 2 * T

    lb = np.full((T, S), -1, dtype=np.int32)
    lt = np.full((T, S), -1, dtype=np.int32)
    horizon_frames = []
    range_rows = []
    xoff = [0]
    xparts = []

    for s_idx, sid in enumerate(sections):
        sub = sd[sd["section_id"] == sid].copy()
        if sub.empty:
            raise ValueError(f"Section {sid} has no occurrences of retained taxa")
        hz = (sub.groupby(["depth_from", "depth_to"], as_index=False)
                 .agg(n_occ=("name", "size"), n_taxa=("name", "nunique")))
        hz["depth_mid"] = (hz["depth_from"] + hz["depth_to"]) / 2.0
        hz = hz.sort_values(["depth_mid", "depth_from", "depth_to"]).reset_index(drop=True)
        hz["h"] = np.arange(len(hz), dtype=np.int32)
        hz["section_id"] = sid
        hz["section_index"] = s_idx
        horizon_frames.append(hz[["section_id", "section_index", "h", "depth_from",
                                  "depth_to", "depth_mid", "n_occ", "n_taxa"]])
        H = len(hz)
        if penalty == "level":
            xparts.append(hz["h"].to_numpy(dtype=np.float64))
        else:
            xparts.append(hz["depth_mid"].to_numpy(dtype=np.float64))
        xoff.append(xoff[-1] + H)

        hmap = {(float(r.depth_from), float(r.depth_to)): int(r.h) for r in hz.itertuples()}
        sub["h"] = [hmap[(float(a), float(b))] for a, b in zip(sub["depth_from"], sub["depth_to"])]
        grp = sub.groupby("name")["h"].agg(["min", "max", "size"]).reset_index()
        for r in grp.itertuples(index=False):
            ti = taxon_index[r.name]
            b, t = int(r.min), int(r.max)
            lb[ti, s_idx] = b
            lt[ti, s_idx] = t
            row = hz.loc[(hz["h"] == b) | (hz["h"] == t)]
            range_rows.append({
                "section_id": sid,
                "section_index": s_idx,
                "taxon": r.name,
                "n_occurrences": int(r.size),
                "base_horizon": b,
                "top_horizon": t,
                "n_horizons_spanned": t - b + 1,
                "single_horizon_range": bool(b == t),
                "base_depth_from": float(row.loc[row["h"] == b, "depth_from"].iloc[0]),
                "base_depth_to": float(row.loc[row["h"] == b, "depth_to"].iloc[0]),
                "top_depth_from": float(row.loc[row["h"] == t, "depth_from"].iloc[0]),
                "top_depth_to": float(row.loc[row["h"] == t, "depth_to"].iloc[0]),
                "section_max_horizon": H - 1,
            })

    horizons = pd.concat(horizon_frames, ignore_index=True)
    local_ranges = pd.DataFrame(range_rows)
    local_ranges["taxon_index"] = local_ranges["taxon"].map(taxon_index).astype(int)
    local_ranges["section_max_horizon"] = local_ranges["section_id"].map(
        horizons.groupby("section_id")["h"].max().to_dict()).astype(int)
    local_ranges = local_ranges.sort_values(["section_index", "taxon"]).reset_index(drop=True)

    # Observed local ranges generate two diagnostics:
    #   * coexisting pairs: ranges overlap at least at one horizon (strictly or at a shared level);
    #   * precedence constraints FAD(k) < LAD(i): in some section, top(i) > base(k)
    #     (strictly above; a shared horizon allows either order and creates no edge).
    pairs: set[int] = set()
    precedence: set[int] = set()
    for s_idx in range(S):
        present = np.nonzero(lb[:, s_idx] >= 0)[0]
        if present.size < 2:
            continue
        b = lb[present, s_idx]
        t = lt[present, s_idx]
        for a in range(len(present) - 1):
            ov = (b[a] <= t[a + 1:]) & (b[a + 1:] <= t[a])
            for k in np.nonzero(ov)[0]:
                i, j = int(present[a]), int(present[a + 1 + k])
                if i > j:
                    i, j = j, i
                pairs.add(i * T + j)
        for a in range(len(present)):
            # taxa whose observed top lies strictly above base of present[a]
            hi = np.nonzero(t > b[a])[0]
            for k in hi:
                j = int(present[k])
                if j != int(present[a]):
                    precedence.add(int(present[a]) * T + j)
    n_constraint_edges = len(precedence) + T  # add taxon self-edges FAD(i) -> LAD(i)

    x = np.asarray(np.concatenate(xparts), dtype=np.float64)
    xoff_arr = np.asarray(xoff, dtype=np.int32)
    Hmax = int(max(np.diff(xoff_arr)))
    meta = {
        "penalty": penalty,
        "min_sections": int(min_sections),
        "n_taxa_selected": T,
        "n_sections": S,
        "n_events": M,
        "n_local_ranges": int(len(local_ranges)),
        "n_horizons_total": int(len(horizons)),
        "n_coexisting_pairs": int(len(pairs)),
        "n_order_constraint_edges": int(n_constraint_edges),
        "n_singleton_horizon_ranges": int(local_ranges["single_horizon_range"].sum()),
    }
    return ConopInstance(
        T=T, S=S, M=M, taxa=keep_taxa, section_ids=sections, penalty=penalty, Hmax=Hmax,
        xoff=xoff_arr, x=x, lb=np.ascontiguousarray(lb), lt=np.ascontiguousarray(lt),
        horizons=horizons, local_ranges=local_ranges, meta=meta,
    )


def section_summary(df: pd.DataFrame, sections: Iterable[str], instance: ConopInstance | None = None) -> pd.DataFrame:
    rows = []
    for s_idx, sid in enumerate(sections):
        sub = df[df["section_id"].astype(str) == str(sid)]
        row = {
            "section_index": s_idx,
            "section_id": sid,
            "section_name": sub["section_name"].iloc[0],
            "country": sub["country"].iloc[0],
            "formations": "|".join(sorted(set(sub["formation"].dropna().astype(str)))),
            "lat": float(sub["lat"].iloc[0]),
            "lng": float(sub["lng"].iloc[0]),
            "n_clean_rows": int(len(sub)),
            "n_taxa_raw_clean": int(sub["name"].nunique()),
            "n_horizons_all": int(sub[["depth_from", "depth_to"]].drop_duplicates().shape[0]),
            "depth_min": float(sub["depth_from"].min()),
            "depth_max": float(sub["depth_to"].max()),
        }
        if instance is not None:
            hz = instance.horizons[instance.horizons["section_id"] == sid]
            row["n_horizons_event_bearing"] = int(len(hz))
            row["n_local_taxa_in_instance"] = int((instance.lb[:, s_idx] >= 0).sum())
            row["n_singleton_horizon_ranges"] = int(
                instance.local_ranges[(instance.local_ranges["section_id"] == sid) & instance.local_ranges["single_horizon_range"]].shape[0])
        rows.append(row)
    return pd.DataFrame(rows)
