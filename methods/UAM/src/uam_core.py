"""UAM (Unitary Associations, Guex et al. 2016) core implementation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from uam_data import MethodData


@dataclass
class UAMConfig:
    merge_threshold: float = 0.0  # percent of shared taxa required for best-fit merge (0..100)
    restore_residual_virtual_edges: bool = True  # Guex et al. (2016) section 4.13 (enabled by default)
    restore_residual_arcs: bool = True  # Guex et al. (2016) section 4.14 (enabled by default)


def build_coexistence_and_arcs(md: MethodData) -> dict[str, Any]:
    """Real coexistence graph G and superposition arcs Gs derived from local ranges.

    Local range of a taxon in a section is the closed interval [base, top] in
    local horizon indices (range-through). Two taxa are compatible (real edge)
    if their local ranges overlap in at least one shared section. An arc i->j
    (i below j) exists only for incompatible taxa and has reproducibility equal
    to the number of shared sections where top_i < base_j (strict superposition).
    """
    S, T = md.S, md.T
    present = md.base >= 0
    compat = np.zeros((T, T), dtype=bool)
    for s in range(S):
        p = present[:, s]
        if p.sum() == 0:
            continue
        b = md.base[:, s].astype(np.int64)
        t = md.top[:, s].astype(np.int64)
        lo = np.maximum(b[:, None], b[None, :])
        hi = np.minimum(t[:, None], t[None, :])
        compat |= (lo <= hi) & p[:, None] & p[None, :]
    np.fill_diagonal(compat, True)

    arc_rep: dict[tuple[int, int], int] = {}
    arc_rows = []
    both_directions = 0
    for i in range(T):
        for j in range(i + 1, T):
            if compat[i, j]:
                continue
            shared = np.nonzero(present[i] & present[j])[0]
            ab = 0
            ba = 0
            for s in shared:
                if md.top[i, s] < md.base[j, s]:
                    ab += 1
                elif md.top[j, s] < md.base[i, s]:
                    ba += 1
                else:
                    raise RuntimeError("incompatible pair overlaps in a shared section")
            if ab > 0:
                arc_rep[(i, j)] = int(ab)
                arc_rows.append({"taxon_i_index": int(i), "taxon_i": md.taxa[i],
                                 "taxon_j_index": int(j), "taxon_j": md.taxa[j],
                                 "direction": "i_below_j", "reproducibility": int(ab)})
            if ba > 0:
                arc_rep[(j, i)] = int(ba)
                arc_rows.append({"taxon_i_index": int(i), "taxon_i": md.taxa[i],
                                 "taxon_j_index": int(j), "taxon_j": md.taxa[j],
                                 "direction": "j_below_i", "reproducibility": int(ba)})
            if ab > 0 and ba > 0:
                both_directions += 1
    arcs_df = pd.DataFrame(arc_rows, columns=[
        "taxon_i_index", "taxon_i", "taxon_j_index", "taxon_j", "direction", "reproducibility"])
    n_comp = int(np.triu(compat, 1).sum())
    n_pairs = T * (T - 1) // 2
    return {
        "compat": compat, "arc_rep": arc_rep, "arcs_df": arcs_df,
        "n_compatible_pairs": n_comp,
        "n_incompatible_pairs": int(n_pairs - n_comp),
        "n_arcs_directed": int(len(arc_rep)),
        "n_pairs_with_both_arc_directions": int(both_directions),
    }


def _taxa_string(indices: Any, taxa: list[str]) -> str:
    return "; ".join(taxa[int(i)] for i in indices)


def build_residual_horizons(md: MethodData) -> dict[str, Any]:
    """Section maximal horizon sets (range-through) and residual maximal horizons."""
    T = md.T
    present = md.base >= 0
    section_rows = []
    set_origin: dict[frozenset[int], tuple[int, int]] = {}
    for s in range(md.S):
        hz = md.horizons[md.horizons["section_index"] == s].sort_values("local_h")
        H = int(len(hz))
        horizon_masks: dict[int, frozenset[int]] = {}
        for h in range(H):
            mask = (present[:, s] & (md.base[:, s] >= 0)
                    & (md.base[:, s] <= h) & (md.top[:, s] >= h))
            fs = frozenset(np.nonzero(mask)[0].tolist())
            if len(fs) > 0:
                horizon_masks[h] = fs
        uniq = sorted(set(horizon_masks.values()), key=lambda A: (-len(A), tuple(sorted(A))))
        maximal = [A for A in uniq if not any(A < B for B in uniq)]
        for A in maximal:
            orig_h = min(h for h, fs in horizon_masks.items() if fs == A)
            section_rows.append({
                "section_index": int(s), "section_id": md.sections[s],
                "origin_local_h": int(orig_h), "n_taxa": int(len(A)),
                "taxa": _taxa_string(sorted(A), md.taxa),
            })
            if A not in set_origin or (s, orig_h) < set_origin[A]:
                set_origin[A] = (int(s), int(orig_h))
    all_maximal = list(set_origin.keys())
    residual_sets = [A for A in all_maximal if not any(A < B for B in all_maximal)]
    residual_sets.sort(key=lambda A: (-len(A), tuple(sorted(A))))
    residual = []
    for rid, A in enumerate(residual_sets):
        s, h = set_origin[A]
        residual.append({
            "residual_id": int(rid), "set": A, "size": int(len(A)),
            "origin_section_index": int(s), "origin_section_id": md.sections[s],
            "origin_local_h": int(h),
        })
    residual_df = pd.DataFrame([{
        "residual_id": r["residual_id"], "n_taxa": r["size"],
        "origin_section_index": r["origin_section_index"],
        "origin_section_id": r["origin_section_id"],
        "origin_local_h": r["origin_local_h"],
        "taxa": _taxa_string(sorted(r["set"]), md.taxa),
    } for r in residual], columns=[
        "residual_id", "n_taxa", "origin_section_index", "origin_section_id",
        "origin_local_h", "taxa"])
    section_max_df = pd.DataFrame(section_rows, columns=[
        "section_index", "section_id", "origin_local_h", "n_taxa", "taxa"])
    return {
        "residual": residual, "residual_df": residual_df,
        "section_maximal_df": section_max_df,
        "n_section_maximal_horizons": int(len(section_rows)),
        "n_residual_horizons": int(len(residual)),
    }


def build_maximal_cliques(md: MethodData, compat: np.ndarray,
                          residual: list[dict[str, Any]]) -> dict[str, Any]:
    """Augment residual maximal horizons into maximal cliques of the coexistence graph."""
    T = md.T
    remaining = [dict(r) for r in residual]
    cliques: list[frozenset[int]] = []
    origins: list[dict[str, Any]] = []
    seeds_eliminated = 0
    duplicate_cliques = 0
    while remaining:
        seed = remaining.pop(0)
        K = set(seed["set"])
        for x in range(T):
            if x in K:
                continue
            if all(bool(compat[x, y]) for y in K):
                K.add(x)
        Kf = frozenset(K)
        keep = []
        for r in remaining:
            if r["set"] <= Kf:
                seeds_eliminated += 1
            else:
                keep.append(r)
        remaining = keep
        if Kf in cliques:
            duplicate_cliques += 1
            continue
        cliques.append(Kf)
        origins.append(seed)
    # Any strict containment after augmentation would contradict maximality; prune defensively.
    n_before_prune = len(cliques)
    keep_ids = []
    for i, A in enumerate(cliques):
        if any(A < B for j, B in enumerate(cliques) if i != j):
            continue
        keep_ids.append(i)
    cliques = [cliques[i] for i in keep_ids]
    origins = [origins[i] for i in keep_ids]
    n_pruned = n_before_prune - len(keep_ids)
    entries = []
    for cid, (K, seed) in enumerate(zip(cliques, origins)):
        entries.append({
            "clique_id": int(cid), "set": K, "size": int(len(K)),
            "origin_residual_id": int(seed["residual_id"]),
            "origin_section_index": int(seed["origin_section_index"]),
            "origin_section_id": seed["origin_section_id"],
            "origin_local_h": int(seed["origin_local_h"]),
        })
    cliques_df = pd.DataFrame([{
        "clique_id": e["clique_id"], "n_taxa": e["size"],
        "origin_residual_id": e["origin_residual_id"],
        "origin_section_id": e["origin_section_id"],
        "origin_local_h": e["origin_local_h"],
        "taxa": _taxa_string(sorted(e["set"]), md.taxa),
    } for e in entries], columns=[
        "clique_id", "n_taxa", "origin_residual_id", "origin_section_id",
        "origin_local_h", "taxa"])
    return {
        "cliques": entries, "cliques_df": cliques_df,
        "n_cliques_built": int(len(cliques) + duplicate_cliques),
        "n_seeds_eliminated": int(seeds_eliminated),
        "n_duplicate_cliques": int(duplicate_cliques),
        "n_cliques_pruned": int(max(0, n_pruned)),
    }


def build_clique_relations(cliques: list[dict[str, Any]],
                           arc_rep: dict[tuple[int, int], int]) -> dict[str, Any]:
    """Pairwise clique relations from inter-clique species arcs (sections 4.5.1-4.5.3)."""
    K = len(cliques)
    edges: dict[tuple[int, int], dict[str, Any]] = {}
    rows = []
    for a in range(K):
        A = cliques[a]["set"]
        for b in range(a + 1, K):
            B = cliques[b]["set"]
            ab_n = ab_rep = ba_n = ba_rep = 0
            for x in A:
                for y in B:
                    if x == y:
                        continue
                    if (x, y) in arc_rep:
                        ab_n += 1
                        ab_rep += arc_rep[(x, y)]
                    if (y, x) in arc_rep:
                        ba_n += 1
                        ba_rep += arc_rep[(y, x)]
            va = ab_rep + ab_n
            vb = ba_rep + ba_n
            conflict_ratio = (min(va, vb) / max(va, vb)) if (va > 0 and vb > 0) else None
            relation = "undetermined"
            edge_dir = None
            edge_below = None
            if va > 0 and vb > 0:
                if va > vb:
                    relation = "conflict_resolved_a_below_b"
                    edge_dir = (a, b)
                    edge_below = "a_below_b"
                elif vb > va:
                    relation = "conflict_resolved_b_below_a"
                    edge_dir = (b, a)
                    edge_below = "b_below_a"
                else:
                    relation = "conflict_tie"
            elif va > 0:
                relation = "a_below_b"
                edge_dir = (a, b)
                edge_below = "a_below_b"
            elif vb > 0:
                relation = "b_below_a"
                edge_dir = (b, a)
                edge_below = "b_below_a"
            if edge_dir is not None:
                u, v = edge_dir
                if u == a:
                    chosen_v, other_v = va, vb
                    chosen_n, chosen_rep, other_n, other_rep = ab_n, ab_rep, ba_n, ba_rep
                else:
                    chosen_v, other_v = vb, va
                    chosen_n, chosen_rep, other_n, other_rep = ba_n, ba_rep, ab_n, ab_rep
                edges[(u, v)] = {
                    "source": "conflict" if (va > 0 and vb > 0) else "unambiguous",
                    "pair_a": int(a), "pair_b": int(b),
                    "conflict_ratio": float(conflict_ratio) if conflict_ratio is not None else None,
                    "v_chosen": int(chosen_v), "v_other": int(other_v),
                    "n_arcs_chosen": int(chosen_n), "sum_rep_chosen": int(chosen_rep),
                    "n_arcs_other": int(other_n), "sum_rep_other": int(other_rep),
                }
            rows.append({
                "clique_a": int(a), "clique_b": int(b),
                "n_arcs_a_below_b": int(ab_n), "sum_rep_a_below_b": int(ab_rep),
                "v_a_below_b": int(va),
                "n_arcs_b_below_a": int(ba_n), "sum_rep_b_below_a": int(ba_rep),
                "v_b_below_a": int(vb),
                "relation": relation, "conflict_ratio": conflict_ratio,
                "edge_u": int(edge_dir[0]) if edge_dir else None,
                "edge_v": int(edge_dir[1]) if edge_dir else None,
            })
    rel_df = pd.DataFrame(rows, columns=[
        "clique_a", "clique_b", "n_arcs_a_below_b", "sum_rep_a_below_b", "v_a_below_b",
        "n_arcs_b_below_a", "sum_rep_b_below_a", "v_b_below_a",
        "relation", "conflict_ratio", "edge_u", "edge_v"])
    n_conflict_pairs = int(sum(1 for r in rows if r["v_a_below_b"] > 0 and r["v_b_below_a"] > 0))
    n_conflict_ties = int(sum(1 for r in rows if r["relation"] == "conflict_tie"))
    n_unamb = int(sum(1 for r in rows if r["relation"] in ("a_below_b", "b_below_a")))
    n_undet = int(sum(1 for r in rows if r["relation"] == "undetermined"))
    return {
        "relations_df": rel_df, "edges": edges,
        "n_pairs": int(len(rows)),
        "n_conflict_pairs": n_conflict_pairs,
        "n_conflict_resolved_edges": int(n_conflict_pairs - n_conflict_ties),
        "n_conflict_ties": n_conflict_ties,
        "n_unambiguous_edges": n_unamb,
        "n_undetermined_pairs": n_undet,
    }


def resolve_cycles(n_cliques: int, edges_in: dict[tuple[int, int], dict[str, Any]]) -> dict[str, Any]:
    """Destroy cycles of Gk using the conflicting-pair ratio rule (sections 4.5.5, 4.6)."""
    edges = {k: dict(v) for k, v in edges_in.items()}
    G = nx.DiGraph()
    G.add_nodes_from(range(n_cliques))
    G.add_edges_from(edges.keys())
    initial_sccs = [sorted(c) for c in nx.strongly_connected_components(G) if len(c) > 1]
    removals: list[dict[str, Any]] = []
    step = 0
    while True:
        sccs = [sorted(c) for c in nx.strongly_connected_components(G) if len(c) > 1]
        if not sccs:
            break
        comp = max(sccs, key=lambda c: (len(c), -min(c)))
        comp_set = set(comp)
        cand_conflict = []
        for (u, v), info in edges.items():
            if info["source"] == "conflict" and u in comp_set and v in comp_set:
                cand_conflict.append((u, v, info))
        if cand_conflict:
            u, v, info = max(
                cand_conflict,
                key=lambda t: (t[2]["conflict_ratio"], -min(t[0], t[1]), -max(t[0], t[1]),
                               -t[0], -t[1]),
            )
            reason = "conflict_ratio_max_in_scc"
        else:
            cand_all = [(u, v, info) for (u, v), info in edges.items()
                        if u in comp_set and v in comp_set]
            u, v, info = min(
                cand_all,
                key=lambda t: (t[2]["v_chosen"], -min(t[0], t[1]), -max(t[0], t[1]),
                               -t[0], -t[1]),
            )
            reason = "fallback_min_support_no_conflict_edge_in_scc"
        G.remove_edge(u, v)
        del edges[(u, v)]
        step += 1
        removals.append({
            "step": int(step), "scc_size": int(len(comp)),
            "scc_nodes": ";".join(str(x) for x in comp),
            "edge_u": int(u), "edge_v": int(v),
            "edge_source": info["source"], "conflict_ratio": info.get("conflict_ratio"),
            "v_chosen": int(info["v_chosen"]), "v_other": int(info.get("v_other", 0)),
            "reason": reason,
            "edges_remaining": int(G.number_of_edges()),
        })
    if not nx.is_directed_acyclic_graph(G):
        raise RuntimeError("Gk still cyclic after contradiction resolution")
    removals_df = pd.DataFrame(removals, columns=[
        "step", "scc_size", "scc_nodes", "edge_u", "edge_v", "edge_source",
        "conflict_ratio", "v_chosen", "v_other", "reason", "edges_remaining"])
    return {
        "final_edges": edges, "removals_df": removals_df,
        "n_removals": int(len(removals)),
        "n_removals_conflict": int(sum(1 for r in removals if r["edge_source"] == "conflict")),
        "n_removals_fallback": int(sum(1 for r in removals if r["reason"].startswith("fallback"))),
        "initial_sccs": initial_sccs,
        "n_initial_sccs": int(len(initial_sccs)),
        "initial_scc_max_size": int(max((len(c) for c in initial_sccs), default=0)),
        "final_n_edges": int(len(edges)),
    }


def longest_path_dag(n_nodes: int, final_edges: dict[tuple[int, int], dict[str, Any]]
                     ) -> dict[str, Any]:
    """Longest path (head to tail) in the DAG Gk with deterministic tie-breaking."""
    G = nx.DiGraph()
    G.add_nodes_from(range(n_nodes))
    G.add_edges_from(final_edges.keys())
    topo = list(nx.topological_sort(G))
    paths: dict[int, tuple[int, ...]] = {}
    for v in topo:
        best: tuple[int, ...] = (v,)
        for p in G.predecessors(v):
            cand = paths[p] + (v,)
            if len(cand) > len(best) or (len(cand) == len(best) and cand < best):
                best = cand
        paths[v] = best
    max_len = max((len(p) for p in paths.values()), default=0)
    longest = min((p for p in paths.values() if len(p) == max_len), default=())
    return {
        "longest_path": list(longest), "length": int(len(longest)),
        "topological_order": [int(x) for x in topo],
        "dp_lengths": {int(k): int(len(v)) for k, v in paths.items()},
    }


def classify_and_merge(cliques: list[dict[str, Any]],
                       final_edges: dict[tuple[int, int], dict[str, Any]],
                       longest_path: list[int], merge_threshold: float = 0.0
                       ) -> dict[str, Any]:
    """Classify off-path cliques, best-fit merge, sandwiched rescue and lost ranges (4.8-4.11)."""
    K = len(cliques)
    preds: dict[int, set[int]] = {i: set() for i in range(K)}
    succs: dict[int, set[int]] = {i: set() for i in range(K)}
    for (u, v) in final_edges.keys():
        succs[u].add(v)
        preds[v].add(u)
    L = list(longest_path)
    L_pos = {cid: pos for pos, cid in enumerate(L)}
    orig_L_sets = [set(cliques[cid]["set"]) for cid in L]
    L_taxa = [set(s) for s in orig_L_sets]
    merged_into: dict[int, list[int]] = {pos: [] for pos in range(len(L))}
    rows: dict[int, dict[str, Any]] = {}
    on_path = set(L)
    off_path = [cid for cid in range(K) if cid not in on_path]
    for x in off_path:
        Cx = set(cliques[x]["set"])
        predL = sorted(L_pos[c] for c in preds[x] if c in on_path)
        succL = sorted(L_pos[c] for c in succs[x] if c in on_path)
        if not predL and not succL:
            cls = "island"
        elif not predL:
            cls = "dead_end_down"
        elif not succL:
            cls = "dead_end_up"
        else:
            cls = "side_branch"
        # best-fit similarity against original L cliques
        best_pos = None
        best_sim = -1.0
        best_shared = 0
        for pos, Lset in enumerate(orig_L_sets):
            shared = len(Cx & Lset)
            if shared == 0:
                continue
            sim = shared / len(Cx | Lset)
            if sim > best_sim + 1e-15:
                best_sim = sim
                best_pos = pos
                best_shared = shared
        rows[x] = {
            "clique_id": int(x), "n_taxa": int(len(Cx)), "classification": cls,
            "pred_L_positions": ";".join(str(p + 1) for p in predL),
            "succ_L_positions": ";".join(str(p + 1) for p in succL),
            "best_L_position": int(best_pos + 1) if best_pos is not None else None,
            "best_L_clique_id": int(L[best_pos]) if best_pos is not None else None,
            "best_similarity": float(best_sim) if best_pos is not None else 0.0,
            "best_shared_taxa": int(best_shared),
            "status": "unprocessed", "target_L_position": None, "similarity_used": None,
            "possible_L_first": None, "possible_L_last": None, "possible_range_rule": "",
        }
    # Best-fit merges
    for x in off_path:
        row = rows[x]
        if row["best_L_position"] is None:
            continue
        pos = row["best_L_position"] - 1
        if row["best_shared_taxa"] > 0 and row["best_similarity"] * 100.0 >= merge_threshold - 1e-12:
            L_taxa[pos] |= set(cliques[x]["set"])
            merged_into[pos].append(int(x))
            row["status"] = "merged_best_fit"
            row["target_L_position"] = int(pos + 1)
            row["similarity_used"] = float(row["best_similarity"])
    # Sandwiched rescue of lost cliques (4.10)
    for x in off_path:
        row = rows[x]
        if row["status"] != "unprocessed":
            continue
        target_pos = None
        for pos in range(1, len(L) - 1):
            yp = L[pos - 1]
            ys = L[pos + 1]
            if yp in preds[x] and ys in succs[x]:
                target_pos = pos
                break
        if target_pos is not None:
            L_taxa[target_pos] |= set(cliques[x]["set"])
            merged_into[target_pos].append(int(x))
            row["status"] = "merged_sandwiched"
            row["target_L_position"] = int(target_pos + 1)
            row["possible_range_rule"] = "sandwiched_rescue"
    # Lost cliques and possible ranges (4.11)
    for x in off_path:
        row = rows[x]
        if row["status"] != "unprocessed":
            continue
        predL = sorted(L_pos[c] for c in preds[x] if c in on_path)
        succL = sorted(L_pos[c] for c in succs[x] if c in on_path)
        nL = len(L)
        if not predL and not succL:
            lo, hi, rule = 0, nL - 1, "1_island_whole_L"
        elif not predL:
            lo, hi, rule = 0, min(succL) - 1, "2_dead_end_below_lowest_successor"
        elif not succL:
            lo, hi, rule = max(predL) + 1, nL - 1, "3_dead_end_above_highest_predecessor"
        else:
            lo, hi, rule = max(predL) + 1, min(succL) - 1, "4_between_pred_and_succ"
        row["status"] = "lost"
        row["possible_range_rule"] = rule
        row["possible_L_first"] = int(lo + 1) if nL else None
        row["possible_L_last"] = int(hi + 1) if nL else None
        row["_possible_valid"] = bool(lo <= hi)
    out_rows = []
    for x in off_path:
        r = rows[x]
        out_rows.append({
            "clique_id": r["clique_id"], "n_taxa": r["n_taxa"],
            "classification": r["classification"],
            "pred_L_positions": r["pred_L_positions"], "succ_L_positions": r["succ_L_positions"],
            "best_L_position": r["best_L_position"], "best_L_clique_id": r["best_L_clique_id"],
            "best_similarity": r["best_similarity"], "best_shared_taxa": r["best_shared_taxa"],
            "status": r["status"], "target_L_position": r["target_L_position"],
            "similarity_used": r["similarity_used"],
            "possible_L_first": r["possible_L_first"], "possible_L_last": r["possible_L_last"],
            "possible_range_rule": r["possible_range_rule"],
            "possible_range_valid": r.get("_possible_valid", None) if r["status"] == "lost" else None,
        })
    off_df = pd.DataFrame(out_rows, columns=[
        "clique_id", "n_taxa", "classification", "pred_L_positions", "succ_L_positions",
        "best_L_position", "best_L_clique_id", "best_similarity", "best_shared_taxa",
        "status", "target_L_position", "similarity_used", "possible_L_first",
        "possible_L_last", "possible_range_rule", "possible_range_valid"])
    l_rows = []
    for pos, cid in enumerate(L):
        l_rows.append({
            "L_position": int(pos + 1), "clique_id": int(cid),
            "origin_residual_id": cliques[cid]["origin_residual_id"],
            "origin_section_id": cliques[cid]["origin_section_id"],
            "origin_local_h": cliques[cid]["origin_local_h"],
            "n_taxa_original": int(len(cliques[cid]["set"])),
            "merged_clique_ids": ";".join(str(c) for c in sorted(merged_into[pos])),
            "n_taxa_after_merges": int(len(L_taxa[pos])),
            "taxa_after_merges": _taxa_string(sorted(L_taxa[pos]), cliques[0].get("_taxa", [])) if False else "",
        })
    path_df = pd.DataFrame(l_rows, columns=[
        "L_position", "clique_id", "origin_residual_id", "origin_section_id",
        "origin_local_h", "n_taxa_original", "merged_clique_ids",
        "n_taxa_after_merges", "taxa_after_merges"])
    return {
        "L_ids": L, "L_taxa": L_taxa, "orig_L_sets": orig_L_sets,
        "merged_into": merged_into, "off_path_df": off_df, "path_df": path_df,
        "n_off_path": int(len(off_path)),
        "n_merged_best_fit": int(sum(1 for r in out_rows if r["status"] == "merged_best_fit")),
        "n_merged_sandwiched": int(sum(1 for r in out_rows if r["status"] == "merged_sandwiched")),
        "n_lost": int(sum(1 for r in out_rows if r["status"] == "lost")),
        "n_lost_valid": int(sum(1 for r in out_rows if r["status"] == "lost" and r["possible_range_valid"])),
    }


def range_through_and_compact(rows_bool: np.ndarray) -> dict[str, Any]:
    """Range-through fill columns between first and last 1, then keep inclusion-maximal rows.

    Input rows are ordered oldest -> youngest; output keeps that order so the
    first kept row is UA 1 (oldest) and the last kept row is UA p (youngest).
    """
    mat = np.asarray(rows_bool, dtype=bool)
    n_rows, T = mat.shape
    filled = mat.copy()
    for j in range(T):
        idx = np.nonzero(filled[:, j])[0]
        if len(idx) >= 2:
            filled[idx[0]: idx[-1] + 1, j] = True
    sets = [frozenset(np.nonzero(filled[i])[0].tolist()) for i in range(n_rows)]
    keep = []
    for i in range(n_rows):
        si = sets[i]
        dominated = False
        for j in range(n_rows):
            if i == j:
                continue
            sj = sets[j]
            if si < sj or (si == sj and j < i):
                dominated = True
                break
        if not dominated:
            keep.append(i)
    compact = filled[keep] if keep else np.zeros((0, T), dtype=bool)
    n_filled = int(np.sum(filled & ~mat))
    return {
        "filled": filled, "compact": compact, "kept_rows": keep,
        "n_rows_in": int(n_rows), "n_rows_out": int(len(keep)),
        "n_filled_cells": n_filled,
    }


def build_unitary_associations(md: MethodData, L_taxa: list[set[int]],
                               path_df: pd.DataFrame,
                               off_path_df: pd.DataFrame
                               ) -> dict[str, Any]:
    """Build range-through/compacted UA incidence matrix and taxon UA ranges."""
    T = md.T
    rows_bool = np.zeros((len(L_taxa), T), dtype=bool)
    for i, s in enumerate(L_taxa):
        if s:
            rows_bool[i, list(s)] = True
    rt = range_through_and_compact(rows_bool)
    compact = rt["compact"]
    nU = compact.shape[0]
    ua_sets = [set(np.nonzero(compact[k])[0].tolist()) for k in range(nU)]
    # consecutive-ones check
    consecutive = True
    for t in range(T):
        idx = np.nonzero(compact[:, t])[0]
        if len(idx) >= 2 and not np.all(np.diff(idx) == 1):
            consecutive = False
            break
    ua_rows = []
    for k in range(nU):
        orig_pos = int(rt["kept_rows"][k]) + 1  # 1-based L position
        p_row = path_df.iloc[int(rt["kept_rows"][k])]
        ua_rows.append({
            "UA": int(k + 1), "n_taxa": int(compact[k].sum()),
            "source_L_position": orig_pos,
            "source_clique_id": int(p_row["clique_id"]),
            "origin_section_id": p_row["origin_section_id"],
            "origin_local_h": int(p_row["origin_local_h"]),
            "taxa": _taxa_string(np.nonzero(compact[k])[0], md.taxa),
        })
    ua_df = pd.DataFrame(ua_rows, columns=[
        "UA", "n_taxa", "source_L_position", "source_clique_id",
        "origin_section_id", "origin_local_h", "taxa"])
    return {
        "filled": rt["filled"], "compact": compact, "ua_matrix": compact,
        "kept_rows": rt["kept_rows"], "n_rows_in": rt["n_rows_in"],
        "n_rows_out": rt["n_rows_out"], "n_filled_cells": rt["n_filled_cells"],
        "ua_df": ua_df, "ua_sets": ua_sets, "consecutive_ones": bool(consecutive),
        "n_UAs": int(nU),
    }


def _first_last_rows(rows: list[set[int]]) -> tuple[dict[int, int], dict[int, int]]:
    first: dict[int, int] = {}
    last: dict[int, int] = {}
    for k, s in enumerate(rows):
        for t in sorted(s):
            if t not in first:
                first[t] = k
            last[t] = k
    return first, last


def _maximal_row_indices(sets: list[set[int]]) -> list[int]:
    n = len(sets)
    keep: list[int] = []
    for i in range(n):
        si = sets[i]
        dominated = False
        for j in range(n):
            if i == j:
                continue
            sj = sets[j]
            if si < sj or (si == sj and j < i):
                dominated = True
                break
        if not dominated:
            keep.append(i)
    return keep


def _consecutive_ones(mat: np.ndarray) -> bool:
    if mat.shape[0] == 0:
        return True
    for t in range(mat.shape[1]):
        idx = np.nonzero(mat[:, t])[0]
        if len(idx) >= 2 and not np.all(np.diff(idx) == 1):
            return False
    return True


def restore_unitary_associations(
    compact: np.ndarray,
    compat: np.ndarray,
    arc_rep: dict[tuple[int, int], int],
    base_ua_df: pd.DataFrame,
    taxa: list[str],
    restore_virtual_edges: bool = True,
    restore_arcs: bool = True,
) -> dict[str, Any]:
    """Optional Guex et al. (2016) 4.13 residual virtual edges and 4.14 residual arcs.

    The book does not specify every operational detail, so the following
    self-chosen conventions are fixed and documented in the output/summary:
    - Row indices are zero-based and ordered oldest -> youngest.
    - 4.13 detects an original conflicting arc x_j -> x_i (upper-UA taxon x_j
      to lower-UA taxon x_i, i.e. opposite to their UA order); if
      last[x_i] < first[x_j] with k=last[x_i] and k+n=first[x_j], then
      V(A) = sum arc_rep(x_i, A), V(B) = sum arc_rep(B, x_j), with
      A = (UA k+1 .. k+n) - UA k and B = (UA k .. k+n-1) - UA k+n.
      The book's B upper index k+n+1 is treated as a typographical error
      (Fig. 4.8 uses k .. k+n-1).
    - On V(A) == V(B), mid = k + floor(n/2); x_i is added to k+1..mid and
      x_j to mid..k+n-1 (n=1: x_j is added to row k only).
    - 4.14 removes a species from a split copy only if every compatible pair
      involving it keeps at least one occurrence in the chart (global real-edge
      coverage check, a documented strengthening of the book's local check).
    - Whenever either option is enabled, inclusion-maximal unique rows are
      enforced again after restoration, as in the end of book section 4.14.
    """
    mat = np.asarray(compact, dtype=bool)
    T = mat.shape[1]
    base_sets = [set(np.nonzero(mat[k])[0].tolist()) for k in range(mat.shape[0])]
    rows = [set(s) for s in base_sets]
    origins = list(range(len(base_sets)))
    n_base = len(base_sets)

    virtual_rows: list[dict[str, Any]] = []
    added_cells_413 = 0
    if restore_virtual_edges:
        max_rounds = max(1, T * T * max(1, n_base))
        for _ in range(max_rounds):
            first, last = _first_last_rows(rows)
            candidates = []
            # arc_rep keys are (source below, target above); a conflicting
            # residual arc has upper-UA x_j below lower-UA x_i in the original data.
            for (b, a), rep in arc_rep.items():
                if int(rep) <= 0 or a == b:
                    continue
                if a not in first or b not in first or a not in last or b not in last:
                    continue
                if last[a] >= first[b]:
                    continue  # UA order already agrees with the arc or ranges overlap
                k = last[a]
                kn = first[b]
                n = kn - k
                rows_a = rows[k + 1:kn + 1]
                set_a = set().union(*rows_a) if rows_a else set()
                set_a -= rows[k]
                rows_b = rows[k:kn]
                set_b = set().union(*rows_b) if rows_b else set()
                set_b -= rows[kn]
                v_a = int(sum(int(arc_rep.get((a, s), 0)) for s in sorted(set_a)))
                v_b = int(sum(int(arc_rep.get((s, b), 0)) for s in sorted(set_b)))
                candidates.append((n, int(a), int(b), int(k), int(kn), v_a, v_b))
            if not candidates:
                break
            candidates.sort()
            n, a, b, k, kn, v_a, v_b = candidates[0]
            added_cells = 0
            rows_added_start = None
            rows_added_end = None
            added_taxa: list[int] = []
            if v_a > v_b:
                decision = "V_A_gt_V_B:xj_extended_down"
                added_taxa = [b]
                added_rows = list(range(k, kn))
            elif v_a < v_b:
                decision = "V_A_lt_V_B:xi_extended_up"
                added_taxa = [a]
                added_rows = list(range(k + 1, kn + 1))
            else:
                decision = "V_A_eq_V_B:split_midpoint"
                added_taxa = [a, b]
                mid = k + n // 2
                specs = [(a, range(k + 1, mid + 1)), (b, range(mid, kn))]
            if v_a == v_b:
                for taxon_add, rrange in specs:
                    rlist = list(rrange)
                    if rlist:
                        rows_added_start = rlist[0] if rows_added_start is None else min(rows_added_start, rlist[0])
                        rows_added_end = rlist[-1] if rows_added_end is None else max(rows_added_end, rlist[-1])
                    for r in rlist:
                        if taxon_add not in rows[r]:
                            rows[r].add(taxon_add)
                            added_cells += 1
            else:
                rlist = added_rows
                if rlist:
                    rows_added_start = rlist[0]
                    rows_added_end = rlist[-1]
                for r in rlist:
                    for taxon_add in added_taxa:
                        if taxon_add not in rows[r]:
                            rows[r].add(taxon_add)
                            added_cells += 1
            added_cells_413 += added_cells
            virtual_rows.append({
                "step": len(virtual_rows) + 1,
                "lower_taxon_index": a, "lower_taxon": taxa[a],
                "upper_taxon_index": b, "upper_taxon": taxa[b],
                "conflicting_arc": f"{taxa[b]} -> {taxa[a]}",
                "lower_UA_row": k + 1, "upper_UA_row": kn + 1,
                "gap_rows_n": n, "reproducibility": int(arc_rep.get((b, a), 0)),
                "V_A": v_a, "V_B": v_b, "decision": decision,
                "added_taxa": "; ".join(taxa[t] for t in added_taxa),
                "rows_added_first": (rows_added_start + 1) if rows_added_start is not None else None,
                "rows_added_last": (rows_added_end + 1) if rows_added_end is not None else None,
                "n_cells_added": added_cells,
            })
        else:
            raise RuntimeError("UAM section 4.13 restoration did not converge")
    virtual_df = pd.DataFrame(virtual_rows, columns=[
        "step", "lower_taxon_index", "lower_taxon", "upper_taxon_index", "upper_taxon",
        "conflicting_arc", "lower_UA_row", "upper_UA_row", "gap_rows_n", "reproducibility",
        "V_A", "V_B", "decision", "added_taxa", "rows_added_first", "rows_added_last",
        "n_cells_added"])
    n_rows_after_413 = len(rows)

    arc_records: list[dict[str, Any]] = []
    split_records: list[dict[str, Any]] = []
    reduction_removed: list[dict[str, Any]] = []
    removed_cells_414 = 0
    if restore_arcs:
        first_ent, last_ent = _first_last_rows(rows)
        working = [{"orig_row": i, "set": set(rows[i])} for i in range(len(rows))]
        cover = np.zeros((T, T), dtype=np.int32)
        for item in working:
            ss = sorted(item["set"])
            for ii in range(len(ss)):
                for jj in range(ii + 1, len(ss)):
                    x, y = ss[ii], ss[jj]
                    if compat[x, y]:
                        cover[x, y] += 1
                        cover[y, x] += 1

        def _pair_delta(sset: set[int], side: str) -> None:
            ss = sorted(sset)
            for ii in range(len(ss)):
                for jj in range(ii + 1, len(ss)):
                    x, y = ss[ii], ss[jj]
                    if compat[x, y]:
                        if side == "add":
                            cover[x, y] += 1
                            cover[y, x] += 1
                        else:
                            cover[x, y] -= 1
                            cover[y, x] -= 1

        def _incident_delta(taxon: int, sset: set[int], sgn: int) -> None:
            for z in sset:
                if z != taxon and compat[taxon, z]:
                    cover[taxon, z] += sgn
                    cover[z, taxon] += sgn

        for i in range(len(rows)):
            a_set = [t for t in range(T) if first_ent.get(t) == i]
            d_set = [t for t in range(T) if last_ent.get(t) == i]
            arcs_here = sorted((x, y) for x in d_set for y in a_set
                               if x != y and int(arc_rep.get((x, y), 0)) > 0)
            if not arcs_here:
                continue
            idx = next(k for k, item in enumerate(working) if item["orig_row"] == i)
            lower = working[idx]["set"]
            upper = set(lower)
            working.insert(idx + 1, {"orig_row": i, "set": upper})
            _pair_delta(upper, "add")
            split_info = {
                "orig_UA_row": i + 1,
                "entering_row": i + 1,
                "A_appearing": "; ".join(taxa[t] for t in sorted(a_set)),
                "D_disappearing": "; ".join(taxa[t] for t in sorted(d_set)),
                "arcs_considered": "; ".join(f"{taxa[x]}->{taxa[y]}" for x, y in arcs_here),
                "lower_row_final": None, "upper_row_final": None,
                "n_removed_lower": 0, "n_removed_upper": 0,
                "n_skipped_lower": 0, "n_skipped_upper": 0,
                "collapsed": False,
            }
            for x, y in arcs_here:
                # remove appearing taxon y from the lower copy
                if y in lower:
                    blockers = sorted(z for z in lower
                                      if z != y and compat[y, z] and cover[y, z] <= 1)
                    if blockers:
                        split_info["n_skipped_lower"] += 1
                        arc_records.append({
                            "orig_UA_row": i + 1, "arc_x_index": x, "arc_x": taxa[x],
                            "arc_y_index": y, "arc_y": taxa[y], "side": "lower_remove_y",
                            "taxon_index": y, "taxon": taxa[y], "action": "skipped",
                            "blocking_taxa": "; ".join(taxa[z] for z in blockers),
                            "reason": "compatible_pair_would_lose_last_occurrence"})
                    else:
                        _incident_delta(y, lower, -1)
                        lower.remove(y)
                        removed_cells_414 += 1
                        split_info["n_removed_lower"] += 1
                        arc_records.append({
                            "orig_UA_row": i + 1, "arc_x_index": x, "arc_x": taxa[x],
                            "arc_y_index": y, "arc_y": taxa[y], "side": "lower_remove_y",
                            "taxon_index": y, "taxon": taxa[y], "action": "removed",
                            "blocking_taxa": "", "reason": "removed_from_lower_split_copy"})
                # remove disappearing taxon x from the upper copy
                if x in upper:
                    blockers = sorted(z for z in upper
                                      if z != x and compat[x, z] and cover[x, z] <= 1)
                    if blockers:
                        split_info["n_skipped_upper"] += 1
                        arc_records.append({
                            "orig_UA_row": i + 1, "arc_x_index": x, "arc_x": taxa[x],
                            "arc_y_index": y, "arc_y": taxa[y], "side": "upper_remove_x",
                            "taxon_index": x, "taxon": taxa[x], "action": "skipped",
                            "blocking_taxa": "; ".join(taxa[z] for z in blockers),
                            "reason": "compatible_pair_would_lose_last_occurrence"})
                    else:
                        _incident_delta(x, upper, -1)
                        upper.remove(x)
                        removed_cells_414 += 1
                        split_info["n_removed_upper"] += 1
                        arc_records.append({
                            "orig_UA_row": i + 1, "arc_x_index": x, "arc_x": taxa[x],
                            "arc_y_index": y, "arc_y": taxa[y], "side": "upper_remove_x",
                            "taxon_index": x, "taxon": taxa[x], "action": "removed",
                            "blocking_taxa": "", "reason": "removed_from_upper_split_copy"})
            if lower == upper:
                working.pop(idx + 1)
                _pair_delta(upper, "sub")
                split_info["collapsed"] = True
            else:
                split_info["lower_row_final"] = None
                split_info["upper_row_final"] = None
            split_records.append(split_info)
        rows = [set(item["set"]) for item in working]
        origins = [int(item["orig_row"]) for item in working]

    before_reduction = [set(s) for s in rows]
    keep_idx = _maximal_row_indices(rows)
    final_sets = [set(rows[i]) for i in keep_idx]
    final_origins = [origins[i] for i in keep_idx]
    for i in range(len(rows)):
        if i not in keep_idx:
            dominated_by = None
            for j in range(len(rows)):
                if i == j:
                    continue
                if rows[i] < rows[j] or (rows[i] == rows[j] and j < i):
                    dominated_by = j + 1
                    break
            reduction_removed.append({
                "row_before_reduction": i + 1,
                "orig_UA_row": origins[i] + 1,
                "n_taxa": len(rows[i]),
                "taxa": "; ".join(taxa[t] for t in sorted(rows[i])),
                "dominated_by_row": dominated_by,
            })

    # split row final numbering refers to pre-reduction numbering
    row_label_after = {}
    for new_pos, old_pos in enumerate(keep_idx):
        row_label_after[old_pos] = new_pos + 1
    for sr in split_records:
        # find rows that originated from this base row in pre-reduction order
        matching = [k + 1 for k, orig in enumerate(origins) if orig == sr["orig_UA_row"] - 1]
        if matching:
            sr["lower_row_final"] = matching[0]
            sr["upper_row_final"] = matching[1] if len(matching) > 1 else None

    final_compact = np.zeros((len(final_sets), T), dtype=bool)
    for k, ss in enumerate(final_sets):
        if ss:
            final_compact[k, list(sorted(ss))] = True
    ua_rows = []
    for k, ss in enumerate(final_sets):
        orig = final_origins[k]
        base_row = base_ua_df.iloc[int(orig)]
        ua_rows.append({
            "UA": int(k + 1), "n_taxa": int(len(ss)),
            "source_L_position": int(base_row["source_L_position"]),
            "source_clique_id": int(base_row["source_clique_id"]),
            "origin_section_id": base_row["origin_section_id"],
            "origin_local_h": int(base_row["origin_local_h"]),
            "taxa": _taxa_string(sorted(ss), taxa),
        })
    final_ua_df = pd.DataFrame(ua_rows, columns=[
        "UA", "n_taxa", "source_L_position", "source_clique_id",
        "origin_section_id", "origin_local_h", "taxa"])
    consec = _consecutive_ones(final_compact)
    return {
        "enabled_virtual_edges": bool(restore_virtual_edges),
        "enabled_residual_arcs": bool(restore_arcs),
        "applied": bool(restore_virtual_edges or restore_arcs),
        "compact": final_compact,
        "ua_sets": final_sets,
        "ua_df": final_ua_df,
        "n_rows_before": int(n_base),
        "n_rows_after_4_13": int(n_rows_after_413),
        "n_rows_before_reduction": int(len(rows)),
        "n_rows_after": int(len(final_sets)),
        "added_cells_4_13": int(added_cells_413),
        "removed_cells_4_14": int(removed_cells_414),
        "consecutive_ones": bool(consec),
        "virtual_edges_df": virtual_df,
        "n_virtual_edges_detected": int(len(virtual_df)),
        "virtual_edge_decisions": {
            str(k): int(v) for k, v in virtual_df["decision"].value_counts().items()
        } if len(virtual_df) else {},
        "residual_arc_actions_df": pd.DataFrame(arc_records, columns=[
            "orig_UA_row", "arc_x_index", "arc_x", "arc_y_index", "arc_y", "side",
            "taxon_index", "taxon", "action", "blocking_taxa", "reason"]),
        "residual_arc_splits_df": pd.DataFrame(split_records, columns=[
            "orig_UA_row", "entering_row", "A_appearing", "D_disappearing",
            "arcs_considered", "lower_row_final", "upper_row_final",
            "n_removed_lower", "n_removed_upper", "n_skipped_lower",
            "n_skipped_upper", "collapsed"]),
        "reduction_removed_df": pd.DataFrame(reduction_removed, columns=[
            "row_before_reduction", "orig_UA_row", "n_taxa", "taxa", "dominated_by_row"]),
        "n_rows_split": int(sum(1 for s in split_records if not s["collapsed"])),
        "n_lower_removals": int(sum(1 for a in arc_records if a["action"] == "removed" and a["side"] == "lower_remove_y")),
        "n_upper_removals": int(sum(1 for a in arc_records if a["action"] == "removed" and a["side"] == "upper_remove_x")),
        "n_skipped_removals": int(sum(1 for a in arc_records if a["action"] == "skipped")),
        "n_rows_removed_by_maximality": int(len(reduction_removed)),
        "notes": (
            "4.13: detected when original arc x_j -> x_i links upper-UA x_j to lower-UA x_i "
            "(last[x_i] < first[x_j]); V(A)=sum arc_rep(x_i,A), V(B)=sum arc_rep(B,x_j); "
            "book B index k+n+1 read as k+n-1; tie midpoint floor(n/2); "
            "4.14: lower copy removes appearing y, upper copy removes disappearing x, "
            "with global compatible-pair coverage guard; final maximality applied."
        ),
    }


def taxon_ua_table(md: MethodData, compact: np.ndarray,
                   lost_cliques_taxa: list[tuple[int, set[int]]],
                   lost_ranges: dict[int, tuple[int, int]]) -> pd.DataFrame:
    """Per-taxon UA range table (oldest->youngest UA indices, 1-based)."""
    rows = []
    nU = compact.shape[0]
    for t in range(md.T):
        idx = np.nonzero(compact[:, t])[0] if nU else np.array([], dtype=int)
        in_ua = len(idx) > 0
        lost_ids = []
        possible_l = []
        possible_h = []
        if not in_ua:
            for cid, cset in lost_cliques_taxa:
                if t in cset:
                    lost_ids.append(cid)
                    if cid in lost_ranges:
                        possible_l.append(lost_ranges[cid][0])
                        possible_h.append(lost_ranges[cid][1])
        if in_ua:
            status = "represented_in_UA"
        elif lost_ids:
            status = "lost_clique_only"
        else:
            status = "not_in_any_clique"
        rows.append({
            "taxon_index": int(t), "taxon": md.taxa[t],
            "n_sections_present": int((md.base[t] >= 0).sum()),
            "in_any_UA": bool(in_ua),
            "first_UA": int(idx[0] + 1) if in_ua else None,
            "last_UA": int(idx[-1] + 1) if in_ua else None,
            "n_UAs": int(len(idx)),
            "status": status,
            "lost_clique_ids": ";".join(str(c) for c in lost_ids),
            "possible_L_first": min(possible_l) if possible_l else None,
            "possible_L_last": max(possible_h) if possible_h else None,
        })
    return pd.DataFrame(rows, columns=[
        "taxon_index", "taxon", "n_sections_present", "in_any_UA", "first_UA",
        "last_UA", "n_UAs", "status", "lost_clique_ids", "possible_L_first",
        "possible_L_last"])


def identify_uas(md: MethodData, ua_sets: list[set[int]]
                 ) -> dict[str, Any]:
    """Assign each observed local horizon content Xij to UAs with Xij subset of UA (4.15)."""
    nU = len(ua_sets)
    # observed presence per global horizon row
    horizon_rows = []
    for r in md.horizons.itertuples(index=False):
        hid = int(r.horizon_id)
        s = int(r.section_index)
        h = int(r.local_h)
        obs = set(np.nonzero(md.presence[hid])[0].tolist())
        matches = [k + 1 for k in range(nU) if obs and obs <= ua_sets[k]]
        rt_mask = ((md.base[:, s] >= 0) & (md.base[:, s] <= h) & (md.top[:, s] >= h))
        rt_set = set(np.nonzero(rt_mask)[0].tolist())
        matches_rt = [k + 1 for k in range(nU) if rt_set and rt_set <= ua_sets[k]]
        horizon_rows.append({
            "horizon_id": hid, "section_index": s, "section_id": md.sections[s],
            "local_h": h, "depth_from": float(r.depth_from), "depth_to": float(r.depth_to),
            "depth_mid": float(r.depth_mid), "n_taxa_observed": int(len(obs)),
            "n_matching_UAs": int(len(matches)),
            "matching_UAs": ";".join(str(k) for k in matches),
            "unique_UA": int(matches[0]) if len(matches) == 1 else None,
            "n_taxa_range_through": int(len(rt_set)),
            "n_matching_UAs_range_through": int(len(matches_rt)),
        })
    horizon_df = pd.DataFrame(horizon_rows, columns=[
        "horizon_id", "section_index", "section_id", "local_h", "depth_from",
        "depth_to", "depth_mid", "n_taxa_observed", "n_matching_UAs",
        "matching_UAs", "unique_UA", "n_taxa_range_through",
        "n_matching_UAs_range_through"])
    # section x UA correlation long table
    corr_rows = []
    for s in range(md.S):
        sub = horizon_df[horizon_df["section_index"] == s]
        for k in range(1, nU + 1):
            mask = sub["matching_UAs"].str.split(";").map(lambda xs: str(k) in xs)
            match_h = sub.loc[mask]
            uniq_h = sub.loc[sub["unique_UA"] == k]
            n_match = int(len(match_h))
            n_unique = int(len(uniq_h))
            if n_unique > 0:
                status = 2
            elif n_match > 0:
                status = 1
            else:
                status = 0
            corr_rows.append({
                "section_index": int(s), "section_id": md.sections[s], "UA": int(k),
                "status": int(status), "n_horizons_matching": n_match,
                "n_horizons_unique": n_unique,
                "first_local_h_matching": int(match_h["local_h"].min()) if n_match else None,
                "last_local_h_matching": int(match_h["local_h"].max()) if n_match else None,
            })
    corr_df = pd.DataFrame(corr_rows, columns=[
        "section_index", "section_id", "UA", "status", "n_horizons_matching",
        "n_horizons_unique", "first_local_h_matching", "last_local_h_matching"])
    n_levels = int(len(horizon_df))
    n_with = int((horizon_df["n_matching_UAs"] > 0).sum())
    n_unique = int((horizon_df["n_matching_UAs"] == 1).sum())
    n_multi = int((horizon_df["n_matching_UAs"] > 1).sum())
    n_unmatched = n_levels - n_with
    n_with_rt = int((horizon_df["n_matching_UAs_range_through"] > 0).sum())
    n_unique_rt = int((horizon_df["n_matching_UAs_range_through"] == 1).sum())
    n_multi_rt = int((horizon_df["n_matching_UAs_range_through"] > 1).sum())
    n_unmatched_rt = n_levels - n_with_rt
    return {
        "horizon_df": horizon_df, "corr_df": corr_df,
        "metrics": {
            "n_levels": n_levels, "n_levels_with_any_match": n_with,
            "n_levels_uniquely_matched": n_unique, "n_levels_multiple_matches": n_multi,
            "n_levels_unmatched": n_unmatched,
            "fraction_levels_with_any_match": (n_with / n_levels) if n_levels else None,
            "fraction_levels_uniquely_matched": (n_unique / n_levels) if n_levels else None,
            "fraction_levels_unmatched": (n_unmatched / n_levels) if n_levels else None,
            "range_through_content": {
                "n_levels_with_any_match": n_with_rt,
                "n_levels_uniquely_matched": n_unique_rt,
                "n_levels_multiple_matches": n_multi_rt,
                "n_levels_unmatched": n_unmatched_rt,
                "fraction_levels_with_any_match": (n_with_rt / n_levels) if n_levels else None,
            },
        },
    }


def run_uam(md: MethodData, cfg: UAMConfig | None = None) -> dict[str, Any]:
    if cfg is None:
        cfg = UAMConfig()
    graph = build_coexistence_and_arcs(md)
    horizons = build_residual_horizons(md)
    clq = build_maximal_cliques(md, graph["compat"], horizons["residual"])
    rel = build_clique_relations(clq["cliques"], graph["arc_rep"])
    cyc = resolve_cycles(len(clq["cliques"]), rel["edges"])
    path = longest_path_dag(len(clq["cliques"]), cyc["final_edges"])
    merge = classify_and_merge(clq["cliques"], cyc["final_edges"], path["longest_path"],
                               merge_threshold=cfg.merge_threshold)
    ua = build_unitary_associations(md, merge["L_taxa"], merge["path_df"], merge["off_path_df"])
    restoration = None
    if cfg.restore_residual_virtual_edges or cfg.restore_residual_arcs:
        restoration = restore_unitary_associations(
            ua["compact"], graph["compat"], graph["arc_rep"], ua["ua_df"], md.taxa,
            restore_virtual_edges=cfg.restore_residual_virtual_edges,
            restore_arcs=cfg.restore_residual_arcs,
        )
        ua = dict(ua)
        ua["base_compact"] = ua["compact"]
        ua["base_ua_df"] = ua["ua_df"]
        ua["base_ua_sets"] = ua["ua_sets"]
        ua["compact"] = restoration["compact"]
        ua["ua_matrix"] = restoration["compact"]
        ua["ua_sets"] = restoration["ua_sets"]
        ua["ua_df"] = restoration["ua_df"]
        ua["n_UAs"] = restoration["n_rows_after"]
        ua["n_rows_out"] = restoration["n_rows_after"]
        ua["consecutive_ones"] = restoration["consecutive_ones"]
    # fill taxa strings in path_df and prepare lost clique taxa/ranges
    path_df = merge["path_df"].copy()
    path_df["taxa_after_merges"] = [_taxa_string(sorted(s), md.taxa) for s in merge["L_taxa"]]
    lost_rows = merge["off_path_df"][merge["off_path_df"]["status"] == "lost"]
    lost_cliques_taxa = []
    lost_ranges: dict[int, tuple[int, int]] = {}
    for r in lost_rows.itertuples(index=False):
        cid = int(r.clique_id)
        lost_cliques_taxa.append((cid, set(clq["cliques"][cid]["set"])))
        if r.possible_L_first is not None and r.possible_L_last is not None:
            lost_ranges[cid] = (int(r.possible_L_first), int(r.possible_L_last))
    taxon_df = taxon_ua_table(md, ua["compact"], lost_cliques_taxa, lost_ranges)
    ident = identify_uas(md, ua["ua_sets"])
    # UA-level reproducibility summary
    corr_df = ident["corr_df"]
    ua_df = ua["ua_df"].copy()
    sec_match = corr_df.groupby("UA")["status"].apply(lambda s: int((s >= 1).sum()))
    sec_strict = corr_df.groupby("UA")["status"].apply(lambda s: int((s == 2).sum()))
    n_hz_match = corr_df.groupby("UA")["n_horizons_matching"].sum()
    ua_df["sections_matching"] = [int(sec_match.get(k, 0)) for k in ua_df["UA"]]
    ua_df["sections_strictly_identified"] = [int(sec_strict.get(k, 0)) for k in ua_df["UA"]]
    ua_df["n_horizons_matching"] = [int(n_hz_match.get(k, 0)) for k in ua_df["UA"]]
    return {
        "graph": graph, "horizons": horizons, "cliques": clq, "relations": rel,
        "cycles": cyc, "path": path, "merge": merge, "ua": ua, "path_df": path_df,
        "taxon_df": taxon_df, "ident": ident, "ua_df": ua_df,
        "restoration": restoration,
    }
