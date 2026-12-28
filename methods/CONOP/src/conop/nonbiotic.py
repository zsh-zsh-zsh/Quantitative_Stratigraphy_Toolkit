"""Optional non-biotic (grey marker-bed) fixed events for CONOP.

Sadler & Cooper (2003) allow non-biostratigraphic events (ash beds, marker
beds) in the event list as *fixed* events: their local position cannot be
adjusted like a taxon range end, their order in each section is fixed, and
taxon FADs below / LADs above them must respect that order.  Radiometric ages
or explicit cross-section constraints add further precedence edges.

This module is optional and pure Python.  When the configuration does not set
``nonbiotic_events_path`` the standard C++ pipeline and every standard output
are untouched.

Input files
-----------
``nonbiotic_events_path`` (CSV, UTF-8 or GB18030, relative to the project root
unless absolute)
    ``marker_id``    required, identifier shared by occurrences of one marker
    ``section_id``   required, must be a section of the instance
    ``local_h``      0-based local horizon index in ``instance.horizons``
    ``depth_from``, ``depth_to``
                     alternative to ``local_h``; must match one existing
                     horizon interval of that section exactly
    ``marker_name``  optional display name (defaults to ``marker_id``)
    ``marker_type``  optional, e.g. ``ash`` / ``grey_bed`` (default ``nonbiotic``)
    ``age_Ma``       optional numeric radiometric age in Ma (larger = older);
                     if several occurrences of one marker give ages they must
                     agree within 1e-9 Ma
    ``note``         optional free text
    One row per (marker_id, section_id); matched beds use the same
    ``marker_id`` in several sections.  Markers must fall on an existing
    event-bearing local horizon because the section coordinate grid is fixed.

``nonbiotic_constraints_path`` (optional CSV)
    ``older``, ``younger``  required event references:
        ``marker:<marker_id>``, ``FAD|<taxon>``, ``LAD|<taxon>`` or
        ``event_id:<n>`` (biostratigraphic event id 0..2T-1)
    ``note``                optional
    Each row adds a precedence edge older -> younger.

Outputs of :func:`load_nonbiotic_system` define the full event space
``0 .. 2T+K-1`` (biostratigraphic events unchanged, marker ``m`` at ``2T+m``).
"""
from __future__ import annotations

from dataclasses import dataclass
from math import inf
import heapq
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import reference


@dataclass
class NonbioticSystem:
    markers: pd.DataFrame
    marker_ids: list[str]
    marker_names: dict[str, str]
    marker_types: dict[str, str]
    ages_Ma: dict[str, float | None]
    K: int
    marker_h: np.ndarray            # int32 [K, S], local horizon or -1
    edges: list[tuple[int, int]]
    constraints: pd.DataFrame
    edge_counts: dict[str, int]
    n_events: int


_MARKER_COLUMNS = [
    "marker_index", "marker_id", "marker_name", "marker_type", "age_Ma",
    "section_index", "section_id", "local_h", "depth_from", "depth_to",
    "depth_mid", "note",
]
_CONSTRAINT_COLUMNS = [
    "older_ref", "younger_ref", "older_event", "younger_event",
    "older_label", "younger_label", "rule", "note",
]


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
    if pd.isna(v):
        return ""
    return str(v).strip()


def _num(v: Any) -> float | None:
    if pd.isna(v):
        return None
    return float(v)


def event_label(inst, system: "NonbioticSystem | None", e: int) -> str:
    e = int(e)
    if e < inst.M:
        typ = "FAD" if e % 2 == 0 else "LAD"
        return f"{typ}|{inst.taxa[e // 2]}"
    if system is None or e - inst.M >= system.K:
        raise ValueError(f"Unknown event index {e}")
    return f"MARKER|{system.marker_ids[e - inst.M]}"


def empty_system(inst) -> NonbioticSystem:
    """A marker-free event space equal to the standard biostratigraphic one."""
    markers = pd.DataFrame(columns=_MARKER_COLUMNS)
    constraints = pd.DataFrame(columns=_CONSTRAINT_COLUMNS)
    edges = reference.constraint_edges(inst)
    return NonbioticSystem(
        markers=markers, marker_ids=[], marker_names={}, marker_types={}, ages_Ma={},
        K=0, marker_h=np.full((0, inst.S), -1, dtype=np.int32),
        edges=edges, constraints=constraints,
        edge_counts={
            "n_markers": 0, "n_marker_occurrences": 0,
            "n_biostrat_edges": len(edges), "n_fad_to_marker_edges": 0,
            "n_marker_to_lad_edges": 0, "n_marker_marker_section_edges": 0,
            "n_marker_age_edges": 0, "n_explicit_constraint_edges": 0,
            "n_total_edges": len(edges),
        },
        n_events=inst.M,
    )


def _check_dag(n_events: int, edges: list[tuple[int, int]],
               label_fn: Callable[[int], str]) -> list[int]:
    succ: list[list[int]] = [[] for _ in range(n_events)]
    indeg = [0] * n_events
    for a, b in edges:
        succ[a].append(b)
        indeg[b] += 1
    heap = [i for i in range(n_events) if indeg[i] == 0]
    heapq.heapify(heap)
    order: list[int] = []
    while heap:
        u = heapq.heappop(heap)
        order.append(u)
        for v in succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, v)
    if len(order) != n_events:
        remaining = [i for i in range(n_events) if indeg[i] > 0]
        names = ", ".join(label_fn(e) for e in remaining[:20])
        raise ValueError(f"Non-biotic constraints introduce a precedence cycle involving: {names}")
    return order


def _resolve_ref(ref: str, inst, marker_event: dict[str, int],
                 taxon_event: dict[str, int]) -> int:
    s = str(ref).strip()
    if s in taxon_event:
        return taxon_event[s]
    if s.startswith("marker:"):
        mid = s.split(":", 1)[1].strip()
        if mid in marker_event:
            return marker_event[mid]
        raise ValueError(f"Unknown marker reference '{s}'")
    if s.startswith("event_id:"):
        try:
            eid = int(s.split(":", 1)[1].strip())
        except ValueError as exc:
            raise ValueError(f"Bad event_id reference '{s}'") from exc
        if not 0 <= eid < inst.M:
            raise ValueError(f"event_id reference '{s}' outside 0..{inst.M - 1}")
        return eid
    raise ValueError(
        f"Cannot resolve event reference '{s}'; use marker:<id>, FAD|<taxon>, "
        f"LAD|<taxon> or event_id:<n>")


def load_nonbiotic_system(inst, events_path: str | Path,
                          constraints_path: str | Path | None = None,
                          project_root: str | Path | None = None) -> NonbioticSystem:
    ev_path = _resolve_path(events_path, project_root)
    if not ev_path.exists():
        raise FileNotFoundError(f"Non-biotic events file not found: {ev_path}")
    raw = _read_csv_flex(ev_path)
    cols = set(raw.columns)
    for col in ("marker_id", "section_id"):
        if col not in cols:
            raise ValueError(f"Non-biotic events file needs column '{col}'")
    has_local_h = "local_h" in cols
    has_depths = "depth_from" in cols and "depth_to" in cols
    if not has_local_h and not has_depths:
        raise ValueError("Non-biotic events file needs 'local_h' or both 'depth_from' and 'depth_to'")

    section_index = {sid: i for i, sid in enumerate(inst.section_ids)}
    hz_by_section: dict[str, pd.DataFrame] = {
        sid: inst.horizons[inst.horizons["section_id"].astype(str) == str(sid)]
        for sid in inst.section_ids
    }
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    meta_name: dict[str, str] = {}
    meta_type: dict[str, str] = {}
    meta_age: dict[str, float | None] = {}

    for row_i, r in raw.iterrows():
        mid = _text(r["marker_id"])
        sid = _text(r["section_id"])
        if not mid:
            raise ValueError(f"Non-biotic events row {row_i}: empty marker_id")
        if not sid:
            raise ValueError(f"Non-biotic events row {row_i}: empty section_id")
        if sid not in section_index:
            raise ValueError(f"Non-biotic events row {row_i}: section '{sid}' is not in the instance")
        s_idx = section_index[sid]
        hz = hz_by_section[sid]
        match = None
        if has_local_h:
            val = _num(r["local_h"])
            if val is not None:
                h = int(round(val))
                if abs(val - h) > 1e-6:
                    raise ValueError(f"Non-biotic events row {row_i}: local_h={val} is not an integer")
                hit = hz[hz["h"].astype(int) == h]
                if len(hit) != 1:
                    raise ValueError(
                        f"Non-biotic events row {row_i}: local_h={h} not found in section '{sid}'")
                match = hit.iloc[0]
        if match is None and has_depths:
            a, b = _num(r["depth_from"]), _num(r["depth_to"])
            if a is not None and b is not None:
                hit = hz[np.isclose(hz["depth_from"].astype(float), a, rtol=0.0, atol=1e-6)
                         & np.isclose(hz["depth_to"].astype(float), b, rtol=0.0, atol=1e-6)]
                if len(hit) != 1:
                    raise ValueError(
                        f"Non-biotic events row {row_i}: depth interval ({a}, {b}) does not match "
                        f"exactly one horizon of section '{sid}'")
                if match is not None and int(match["h"]) != int(hit.iloc[0]["h"]):
                    raise ValueError(
                        f"Non-biotic events row {row_i}: local_h and depth interval disagree")
                match = hit.iloc[0]
        if match is None:
            raise ValueError(f"Non-biotic events row {row_i}: no horizon position given")
        key = (mid, s_idx)
        if key in seen:
            raise ValueError(f"Duplicate non-biotic occurrence ({mid}, {sid})")
        seen.add(key)
        name = _text(r["marker_name"]) if "marker_name" in cols else ""
        mtype = _text(r["marker_type"]) if "marker_type" in cols else ""
        age = _num(r["age_Ma"]) if "age_Ma" in cols else None
        note = _text(r["note"]) if "note" in cols else ""
        if name:
            if mid in meta_name and meta_name[mid] != name:
                raise ValueError(f"Inconsistent marker_name for marker '{mid}'")
            meta_name[mid] = name
        if mtype:
            if mid in meta_type and meta_type[mid] != mtype:
                raise ValueError(f"Inconsistent marker_type for marker '{mid}'")
            meta_type[mid] = mtype
        if age is not None:
            old_age = meta_age.get(mid)
            if old_age is not None and abs(float(old_age) - age) > 1e-9:
                raise ValueError(f"Inconsistent age_Ma for marker '{mid}'")
            meta_age[mid] = age
        elif mid not in meta_age:
            meta_age[mid] = None
        records.append({
            "marker_id": mid, "marker_name": name or mid,
            "marker_type": mtype or "nonbiotic", "age_Ma": age,
            "section_index": s_idx, "section_id": sid,
            "local_h": int(match["h"]),
            "depth_from": float(match["depth_from"]),
            "depth_to": float(match["depth_to"]),
            "depth_mid": float(match["depth_mid"]),
            "note": note,
        })

    if not records:
        raise ValueError("Non-biotic events file contains no marker occurrences")

    marker_ids = sorted({r["marker_id"] for r in records})
    marker_index = {mid: m for m, mid in enumerate(marker_ids)}
    for mid in marker_ids:
        meta_name.setdefault(mid, mid)
        meta_type.setdefault(mid, "nonbiotic")
        meta_age.setdefault(mid, None)
    for r in records:
        r["marker_index"] = marker_index[r["marker_id"]]
        r["marker_name"] = meta_name[r["marker_id"]]
        r["marker_type"] = meta_type[r["marker_id"]]
        if r["age_Ma"] is None:
            r["age_Ma"] = meta_age[r["marker_id"]]
    markers_df = pd.DataFrame(records)[_MARKER_COLUMNS]
    markers_df = markers_df.sort_values(["marker_index", "section_index"]).reset_index(drop=True)

    K, T, S = len(marker_ids), inst.T, inst.S
    M = inst.M
    marker_h = np.full((K, S), -1, dtype=np.int32)
    for r in markers_df.itertuples(index=False):
        marker_h[int(r.marker_index), int(r.section_index)] = int(r.local_h)

    marker_event = {mid: M + marker_index[mid] for mid in marker_ids}
    taxon_event: dict[str, int] = {}
    for t, name in enumerate(inst.taxa):
        taxon_event[f"FAD|{name}"] = 2 * t
        taxon_event[f"LAD|{name}"] = 2 * t + 1

    n_events = M + K

    def label(e: int) -> str:
        if e < M:
            return ("FAD|" if e % 2 == 0 else "LAD|") + inst.taxa[e // 2]
        return f"MARKER|{marker_ids[e - M]}"

    bio_edges = set(reference.constraint_edges(inst))
    fad_marker: set[tuple[int, int]] = set()
    marker_lad: set[tuple[int, int]] = set()
    marker_section: set[tuple[int, int]] = set()
    marker_age: set[tuple[int, int]] = set()

    for m in range(K):
        e_m = M + m
        for s in range(S):
            hm = int(marker_h[m, s])
            if hm < 0:
                continue
            for t in range(T):
                b = int(inst.lb[t, s])
                if b < 0:
                    continue
                tp = int(inst.lt[t, s])
                if b < hm:
                    fad_marker.add((2 * t, e_m))
                if tp > hm:
                    marker_lad.add((e_m, 2 * t + 1))
        for m2 in range(m + 1, K):
            shared = (marker_h[m] >= 0) & (marker_h[m2] >= 0)
            for s in np.nonzero(shared)[0]:
                h1, h2 = int(marker_h[m, s]), int(marker_h[m2, s])
                if h1 < h2:
                    marker_section.add((M + m, M + m2))
                elif h2 < h1:
                    marker_section.add((M + m2, M + m))

    for a in range(K):
        for b in range(K):
            if a == b:
                continue
            aa, ab = meta_age[marker_ids[a]], meta_age[marker_ids[b]]
            if aa is not None and ab is not None and aa > ab + 1e-9:
                marker_age.add((M + a, M + b))

    explicit: set[tuple[int, int]] = set()
    cons_rows: list[dict[str, Any]] = []
    if constraints_path:
        cp = _resolve_path(constraints_path, project_root)
        if not cp.exists():
            raise FileNotFoundError(f"Non-biotic constraints file not found: {cp}")
        cdf = _read_csv_flex(cp)
        for col in ("older", "younger"):
            if col not in cdf.columns:
                raise ValueError(f"Non-biotic constraints file needs column '{col}'")
        for row_i, r in cdf.iterrows():
            older = _text(r["older"])
            younger = _text(r["younger"])
            if not older and not younger:
                continue
            if not older or not younger:
                raise ValueError(f"Non-biotic constraints row {row_i}: older/younger must both be set")
            eo = _resolve_ref(older, inst, marker_event, taxon_event)
            ey = _resolve_ref(younger, inst, marker_event, taxon_event)
            if eo == ey:
                raise ValueError(f"Non-biotic constraints row {row_i}: self constraint '{older}'")
            explicit.add((eo, ey))
            cons_rows.append({
                "older_ref": older, "younger_ref": younger,
                "older_event": eo, "younger_event": ey,
                "rule": "explicit_constraint",
                "note": _text(r["note"]) if "note" in cdf.columns else "",
            })

    all_edges = sorted(bio_edges | fad_marker | marker_lad | marker_section | marker_age | explicit)
    _check_dag(n_events, all_edges, label)

    # Structured constraint table for output (one row per distinct precedence edge).
    for rule, edges in (
        ("section_order_taxon_below_marker", fad_marker),
        ("section_order_marker_below_taxon", marker_lad),
        ("section_order_marker_below_marker", marker_section),
        ("age_Ma_older_to_younger", marker_age),
    ):
        for first, second in sorted(edges):
            cons_rows.append({
                "older_ref": label(first), "younger_ref": label(second),
                "older_event": int(first), "younger_event": int(second),
                "rule": rule, "note": "",
            })
    # explicit rows were appended first; sort all rows by event pair/rule for readability
    cons_df = pd.DataFrame(cons_rows, columns=[
        "older_ref", "younger_ref", "older_event", "younger_event", "rule", "note"])
    if len(cons_df):
        cons_df["older_label"] = [label(int(e)) for e in cons_df["older_event"]]
        cons_df["younger_label"] = [label(int(e)) for e in cons_df["younger_event"]]
        cons_df = cons_df[_CONSTRAINT_COLUMNS].sort_values(
            ["older_event", "younger_event", "rule"]).reset_index(drop=True)
    else:
        cons_df["older_label"] = []
        cons_df["younger_label"] = []
        cons_df = cons_df[_CONSTRAINT_COLUMNS]

    edge_counts = {
        "n_markers": int(K),
        "n_marker_occurrences": int(len(markers_df)),
        "n_biostrat_edges": int(len(bio_edges)),
        "n_fad_to_marker_edges": int(len(fad_marker)),
        "n_marker_to_lad_edges": int(len(marker_lad)),
        "n_marker_marker_section_edges": int(len(marker_section)),
        "n_marker_age_edges": int(len(marker_age)),
        "n_explicit_constraint_edges": int(len(explicit)),
        "n_total_edges": int(len(all_edges)),
    }

    return NonbioticSystem(
        markers=markers_df, marker_ids=marker_ids, marker_names=meta_name,
        marker_types=meta_type, ages_Ma=meta_age, K=K, marker_h=marker_h,
        edges=all_edges, constraints=cons_df, edge_counts=edge_counts,
        n_events=n_events,
    )


def _pava_section_general(events: list[int], base_h: dict[int, int],
                          top_h: dict[int, int], marker_h: dict[int, int],
                          xvals: np.ndarray, n_bio: int) -> tuple[float, dict[int, int], bool]:
    """Per-section exact PAVA with fixed marker anchors (zero-cost, fixed x)."""
    # block = [nF, nL, sumB, sumT, L, U, mx, hL, hU, members]
    stack: list[list[Any]] = []
    for e in events:
        e = int(e)
        if e < n_bio:
            taxon = e // 2
            if e % 2 == 0:
                b_h = int(base_h[taxon])
                b = float(xvals[b_h])
                blk: list[Any] = [1, 0, b, 0.0, -inf, b, b, -1, b_h, [e]]
            else:
                t_h = int(top_h[taxon])
                t = float(xvals[t_h])
                blk = [0, 1, 0.0, t, t, inf, t, t_h, -1, [e]]
        else:
            m = e - n_bio
            h = int(marker_h[m])
            xm = float(xvals[h])
            blk = [0, 0, 0.0, 0.0, xm, xm, xm, h, h, [e]]
        stack.append(blk)
        while len(stack) >= 2 and stack[-2][6] > stack[-1][6]:
            b2 = stack.pop()
            b1 = stack.pop()
            nF = b1[0] + b2[0]
            nL = b1[1] + b2[1]
            sumB = b1[2] + b2[2]
            sumT = b1[3] + b2[3]
            if b1[4] >= b2[4]:
                L, hL = b1[4], b1[7]
            else:
                L, hL = b2[4], b2[7]
            if b1[5] <= b2[5]:
                U, hU = b1[5], b1[8]
            else:
                U, hU = b2[5], b2[8]
            if L > U:
                return inf, {}, False
            mx = L if nL > nF else U
            stack.append([nF, nL, sumB, sumT, L, U, mx, hL, hU, b1[9] + b2[9]])
    cost = 0.0
    adj: dict[int, int] = {}
    for blk in stack:
        nF, nL, sumB, sumT, L, U, mx, hL, hU, members = blk
        cost += sumB - sumT + (nL - nF) * mx
        hs = hL if nL > nF else hU
        for e in members:
            if e < n_bio:
                adj[e] = int(hs)
            else:
                adj[e] = int(marker_h[e - n_bio])
    if abs(cost) < 1e-9:
        cost = 0.0
    return float(cost), adj, True


def evaluate_marked(inst, system: NonbioticSystem, seq) -> dict[str, Any]:
    """Exact misfit and adjusted local horizons in the expanded event space."""
    seq = [int(e) for e in seq]
    n_events, n_bio = system.n_events, inst.M
    T, S, K = inst.T, inst.S, system.K
    bad = {
        "feasible": False, "total": inf,
        "section_cost": np.full(S, inf),
        "adj_lb": np.full((T, S), -1, dtype=np.int32),
        "adj_lt": np.full((T, S), -1, dtype=np.int32),
        "marker_adj": np.full((K, S), -1, dtype=np.int32),
        "n_events": int(n_events), "n_markers": int(K),
    }
    if len(seq) != n_events or sorted(seq) != list(range(n_events)):
        raise ValueError("not a permutation of the marked event space")
    pos = np.empty(n_events, dtype=np.int32)
    for p, e in enumerate(seq):
        pos[e] = p
    if any(not (int(pos[a]) < int(pos[b])) for a, b in system.edges):
        return bad

    adj_lb = np.full((T, S), -1, dtype=np.int32)
    adj_lt = np.full((T, S), -1, dtype=np.int32)
    marker_adj = np.full((K, S), -1, dtype=np.int32)
    sec_cost = np.zeros(S, dtype=np.float64)
    total = 0.0
    for s in range(S):
        present_taxa = [t for t in range(T) if inst.lb[t, s] >= 0]
        present_set = set(present_taxa)
        base_h = {t: int(inst.lb[t, s]) for t in present_taxa}
        top_h = {t: int(inst.lt[t, s]) for t in present_taxa}
        marker_h_s: dict[int, int] = {}
        for m in range(K):
            if int(system.marker_h[m, s]) >= 0:
                marker_h_s[m] = int(system.marker_h[m, s])
        xvals = inst.x[inst.xoff[s]:inst.xoff[s + 1]]
        events_s = []
        for e in seq:
            if e < n_bio:
                if (e // 2) in present_set:
                    events_s.append(e)
            else:
                if (e - n_bio) in marker_h_s:
                    events_s.append(e)
        if not events_s:
            continue
        c, adj, ok = _pava_section_general(events_s, base_h, top_h, marker_h_s, xvals, n_bio)
        if not ok:
            return bad
        sec_cost[s] = c
        total += c
        for e in events_s:
            if e < n_bio:
                t = e // 2
                if e % 2 == 0:
                    adj_lb[t, s] = adj[e]
                else:
                    adj_lt[t, s] = adj[e]
            else:
                marker_adj[e - n_bio, s] = marker_h_s[e - n_bio]
    return {
        "feasible": True, "total": float(total), "section_cost": sec_cost,
        "adj_lb": adj_lb, "adj_lt": adj_lt, "marker_adj": marker_adj,
        "n_events": int(n_events), "n_markers": int(K),
    }


def insert_markers(inst, system: NonbioticSystem, bio_seq) -> np.ndarray:
    """Insert markers into a biostratigraphic sequence at feasible low-cost positions."""
    M, K = inst.M, system.K
    bio = [int(e) for e in bio_seq]
    if K == 0:
        if len(bio) != M or sorted(bio) != list(range(M)):
            raise ValueError("bio_seq must be a permutation of 0..2T-1")
        return np.asarray(bio, dtype=np.int32)
    if len(bio) != M or sorted(bio) != list(range(M)):
        raise ValueError("bio_seq must be a permutation of 0..2T-1")
    pos_bio = {e: i for i, e in enumerate(bio)}
    for a, b in reference.constraint_edges(inst):
        if pos_bio[a] >= pos_bio[b]:
            raise ValueError("bio_seq violates a biostratigraphic precedence edge")

    succ_m: list[list[int]] = [[] for _ in range(K)]
    indeg_m = [0] * K
    for a, b in system.edges:
        if a >= M and b >= M:
            ma, mb = a - M, b - M
            succ_m[ma].append(mb)
            indeg_m[mb] += 1
    heap = [m for m in range(K) if indeg_m[m] == 0]
    heapq.heapify(heap)
    morder: list[int] = []
    while heap:
        m = heapq.heappop(heap)
        morder.append(m)
        for v in succ_m[m]:
            indeg_m[v] -= 1
            if indeg_m[v] == 0:
                heapq.heappush(heap, v)
    if len(morder) != K:
        raise ValueError("Marker precedence graph contains a cycle")

    preds: list[list[int]] = [[] for _ in range(system.n_events)]
    succs: list[list[int]] = [[] for _ in range(system.n_events)]
    for a, b in system.edges:
        preds[b].append(a)
        succs[a].append(b)

    seq = list(bio)
    failed = False
    for m in morder:
        e = M + m
        pos = {ev: i for i, ev in enumerate(seq)}
        lo, hi = 0, len(seq)
        for x in preds[e]:
            if x in pos:
                lo = max(lo, pos[x] + 1)
        for y in succs[e]:
            if y in pos:
                hi = min(hi, pos[y])
        if lo > hi:
            failed = True
            break
        best_q, best_total = lo, None
        for q in range(lo, hi + 1):
            cand = np.asarray(seq[:q] + [e] + seq[q:], dtype=np.int32)
            ev = evaluate_marked(inst, system, cand)
            if ev["feasible"] and (best_total is None or ev["total"] < best_total - 1e-9):
                best_q, best_total = q, ev["total"]
        if best_total is None:
            failed = True
            break
        seq.insert(best_q, e)
    if not failed:
        return np.asarray(seq, dtype=np.int32)
    return _topological_marked_seed(inst, system, bio)


def _topological_marked_seed(inst, system: NonbioticSystem, bio: list[int]) -> np.ndarray:
    """Feasible marked sequence close to bio order, used when insertion is blocked."""
    n = system.n_events
    M, K = inst.M, system.K
    pos_bio = {e: i for i, e in enumerate(bio)}
    edges = list(dict.fromkeys((int(a), int(b)) for a, b in system.edges))
    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for a, b in edges:
        adj[a].append(b)
        indeg[b] += 1
    desired = [float(pos_bio[e]) if e < M else float(M) / 2.0 for e in range(n)]
    for m in range(K):
        e = M + m
        pred_pos = [pos_bio[a] for a, b in edges if b == e and a < M]
        succ_pos = [pos_bio[b] for a, b in edges if a == e and b < M]
        if pred_pos and succ_pos:
            lo = max(pred_pos) + 1
            hi = min(succ_pos)
            desired[e] = (lo + hi) / 2.0 if lo <= hi else (max(pred_pos) + min(succ_pos)) / 2.0
        elif pred_pos:
            desired[e] = float(max(pred_pos)) + 1.0
        elif succ_pos:
            desired[e] = float(min(succ_pos)) - 1.0
    heap = [(desired[e], e) for e in range(n) if indeg[e] == 0]
    heapq.heapify(heap)
    out: list[int] = []
    while heap:
        _, e = heapq.heappop(heap)
        out.append(e)
        for v in adj[e]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, (desired[v], v))
    if len(out) != n:
        raise ValueError("Marked precedence graph contains a cycle")
    return np.asarray(out, dtype=np.int32)


def _relocate(seq: np.ndarray, p: int, q: int) -> np.ndarray:
    if q == p:
        return seq
    e = int(seq[p])
    rest = np.delete(seq, p)
    return np.insert(rest, q, e).astype(np.int32)


def _relocation_bounds(pos: np.ndarray, preds: list[list[int]], succs: list[list[int]],
                       e: int, n: int) -> tuple[int, int, int]:
    p = int(pos[e])
    lo, hi = 0, n - 1
    for x in preds[e]:
        px = int(pos[x])
        rx = px - (1 if px > p else 0)
        lo = max(lo, rx + 1)
    for y in succs[e]:
        py = int(pos[y])
        ry = py - (1 if py > p else 0)
        hi = min(hi, ry)
    return p, lo, hi


def optimize_marked(inst, system: NonbioticSystem, init_seq,
                    steps: int = 300, max_sweeps: int = 1, seed: int = 20261218,
                    temperature_start: float | None = None,
                    temperature_end: float = 0.01,
                    log_fn: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Heuristic relocation search in the marked event space (pure Python)."""
    seq = np.asarray(init_seq, dtype=np.int32).copy()
    n = system.n_events
    if len(seq) != n or sorted(int(x) for x in seq) != list(range(n)):
        raise ValueError("init_seq must be a permutation of the marked event space")
    ev = evaluate_marked(inst, system, seq)
    if not ev["feasible"]:
        raise ValueError("init_seq is infeasible under the marked constraints")
    init_total = float(ev["total"])
    preds: list[list[int]] = [[] for _ in range(n)]
    succs: list[list[int]] = [[] for _ in range(n)]
    for a, b in system.edges:
        preds[b].append(a)
        succs[a].append(b)
    pos = np.empty(n, dtype=np.int32)
    pos[seq] = np.arange(n, dtype=np.int32)
    best_seq, best_ev, best_total = seq.copy(), ev, init_total
    accepted = improved = 0
    tol = 1e-9 * max(1.0, abs(init_total))

    def _greedy_sweep():
        nonlocal seq, pos, best_seq, best_ev, best_total, accepted, improved
        best_move = None
        best_move_total = best_total
        cur_total = float(evaluate_marked(inst, system, seq)["total"])
        for e in range(n):
            p, lo, hi = _relocation_bounds(pos, preds, succs, e, n)
            for q in range(lo, hi + 1):
                if q == p:
                    continue
                cand = _relocate(seq, p, q)
                ce = evaluate_marked(inst, system, cand)
                if ce["feasible"] and ce["total"] < best_move_total - 1e-9:
                    best_move_total = float(ce["total"])
                    best_move = (cand, ce)
        if best_move is None or best_move_total >= cur_total - 1e-9:
            return False
        seq, ce = best_move
        pos = np.empty(n, dtype=np.int32)
        pos[seq] = np.arange(n, dtype=np.int32)
        accepted += 1
        if ce["total"] < best_total - tol:
            improved += 1
            best_seq, best_ev, best_total = seq.copy(), ce, float(ce["total"])
        return True

    for _ in range(max(0, int(max_sweeps))):
        before = best_total
        if not _greedy_sweep() and before == best_total:
            break

    rng = np.random.default_rng(int(seed))
    t0 = float(temperature_start) if temperature_start is not None else max(1.0, 0.02 * max(1.0, init_total))
    t1 = float(temperature_end)
    trace_rows = [{"step": 0, "misfit": float(best_total), "temperature": t0}]
    record_every = max(1, int(steps) // 100) if steps > 0 else 1
    cur_total = float(evaluate_marked(inst, system, seq)["total"])
    for it in range(1, int(steps) + 1):
        temp = t0 * (t1 / t0) ** ((it - 1) / max(1, int(steps) - 1))
        e = int(rng.integers(0, n))
        p, lo, hi = _relocation_bounds(pos, preds, succs, e, n)
        if hi > lo:
            q = lo + int(rng.integers(0, hi - lo + 1))
            if q != p:
                cand = _relocate(seq, p, q)
                ce = evaluate_marked(inst, system, cand)
                if ce["feasible"]:
                    delta = float(ce["total"]) - cur_total
                    accept = delta <= 0.0
                    if not accept and temp > 1e-15:
                        accept = bool(rng.random() < np.exp(-delta / temp))
                    if accept:
                        seq = cand
                        pos = np.empty(n, dtype=np.int32)
                        pos[seq] = np.arange(n, dtype=np.int32)
                        cur_total = float(ce["total"])
                        accepted += 1
                        if cur_total < best_total - tol:
                            improved += 1
                            best_seq, best_ev, best_total = seq.copy(), ce, cur_total
        if it % record_every == 0 or it == int(steps):
            trace_rows.append({"step": it, "misfit": float(cur_total), "temperature": temp})
    if log_fn:
        log_fn(
            f"non-biotic search ({system.K} markers, {steps} steps): marked misfit "
            f"{init_total:g} -> {best_total:g} (accepted {accepted})")
    return {
        "seq": best_seq, "eval": best_ev, "initial_total": init_total,
        "best_total": float(best_total), "accepted": int(accepted), "improved": int(improved),
        "steps": int(steps), "max_sweeps": int(max_sweeps), "seed": int(seed),
        "initial_seq": np.asarray(init_seq, dtype=np.int32),
        "trace": pd.DataFrame(trace_rows),
    }


def sequence_table(inst, system: NonbioticSystem, seq) -> pd.DataFrame:
    seq = [int(e) for e in seq]
    rows = []
    for p, e in enumerate(seq):
        if e < inst.M:
            typ = "FAD" if e % 2 == 0 else "LAD"
            t = e // 2
            rows.append({
                "position": p, "event_index": e, "event_kind": "biostrat",
                "event_id": e, "event_type": typ, "taxon": inst.taxa[t],
                "marker_id": "", "marker_name": "", "marker_type": "",
                "age_Ma": np.nan, "event_label": f"{typ}|{inst.taxa[t]}",
            })
        else:
            m = e - inst.M
            mid = system.marker_ids[m]
            rows.append({
                "position": p, "event_index": e, "event_kind": "nonbiotic",
                "event_id": np.nan, "event_type": "MARKER", "taxon": "",
                "marker_id": mid, "marker_name": system.marker_names.get(mid, mid),
                "marker_type": system.marker_types.get(mid, "nonbiotic"),
                "age_Ma": (np.nan if system.ages_Ma.get(mid) is None
                           else float(system.ages_Ma[mid])),
                "event_label": f"MARKER|{mid}",
            })
    return pd.DataFrame(rows, columns=[
        "position", "event_index", "event_kind", "event_id", "event_type", "taxon",
        "marker_id", "marker_name", "marker_type", "age_Ma", "event_label"])


def marker_occurrences_table(inst, system: NonbioticSystem, seq) -> pd.DataFrame:
    pos = {int(e): p for p, e in enumerate(seq)}
    rows = []
    for r in system.markers.itertuples(index=False):
        m = int(r.marker_index)
        rows.append({
            "marker_index": m, "marker_id": r.marker_id,
            "marker_name": r.marker_name, "marker_type": r.marker_type,
            "age_Ma": (np.nan if pd.isna(r.age_Ma) else float(r.age_Ma)),
            "section_index": int(r.section_index), "section_id": r.section_id,
            "local_h": int(r.local_h), "depth_from": float(r.depth_from),
            "depth_to": float(r.depth_to), "depth_mid": float(r.depth_mid),
            "sequence_position": int(pos[inst.M + m]),
            "adjusted_local_h": int(r.local_h), "note": r.note,
        })
    return pd.DataFrame(rows, columns=[
        "marker_index", "marker_id", "marker_name", "marker_type", "age_Ma",
        "section_index", "section_id", "local_h", "depth_from", "depth_to",
        "depth_mid", "sequence_position", "adjusted_local_h", "note"])


def adjusted_ranges_table(inst, system: NonbioticSystem, seq, eval_result) -> pd.DataFrame:
    """Adjusted taxon ranges using the marked sequence and marked evaluation."""
    from . import analysis
    bio_seq = np.asarray([int(e) for e in seq if int(e) < inst.M], dtype=np.int32)
    out = analysis.adjusted_ranges_table(inst, bio_seq, eval_result)
    pos = {int(e): p for p, e in enumerate(seq)}
    ti = out["taxon_index"].to_numpy(dtype=int)
    out["global_fad_position"] = [int(pos[2 * int(t)]) for t in ti]
    out["global_lad_position"] = [int(pos[2 * int(t) + 1]) for t in ti]
    out["global_range_width"] = out["global_lad_position"] - out["global_fad_position"] + 1
    return out
