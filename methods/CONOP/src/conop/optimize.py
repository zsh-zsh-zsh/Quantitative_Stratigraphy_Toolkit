"""Optimization driver: random baselines, multi-chain simulated annealing,
profile-guided polishing and near-optimal ensemble exploration.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import core, analysis, reference


def _run_anneal_spec(inst, spec: dict[str, Any]) -> dict[str, Any]:
    init_seq = spec.get("init_seq")
    init_cost = np.nan
    if init_seq is not None:
        init_cost = float(core.evaluate(inst, init_seq)["total"])
    t0 = time.perf_counter()
    res = core.anneal(
        inst, init_seq=init_seq, max_iter=int(spec["max_iter"]), t0=float(spec["t0"]),
        t1=float(spec["t1"]), seed=int(spec["seed"]), record_every=int(spec["record_every"]),
    )
    dt = time.perf_counter() - t0
    if not np.isfinite(init_cost):
        init_cost = float(res["trace_cur"][0])
    return {
        "chain_id": spec.get("chain_id", ""),
        "phase": spec.get("phase", "anneal"),
        "seed": int(spec["seed"]),
        "start_label": spec.get("start_label", "random_split"),
        "init_cost": init_cost,
        "best_cost": float(res["best_cost"]),
        "final_cost": float(res["final_cost"]),
        "accept": int(res["accept"]),
        "accept_bad": int(res["accept_bad"]),
        "improve": int(res["improve"]),
        "runtime_s": dt,
        "best_seq": np.asarray(res["best_seq"], dtype=np.int32),
        "final_seq": np.asarray(res["final_seq"], dtype=np.int32),
        "trace_iter": np.asarray(res["trace_iter"]),
        "trace_cur": np.asarray(res["trace_cur"]),
        "trace_best": np.asarray(res["trace_best"]),
        "trace_temp": np.asarray(res["trace_temp"]),
    }


def _run_specs(inst, specs: list[dict[str, Any]], n_workers: int,
               log_fn: Callable[[str], None] | None = None) -> list[dict[str, Any]]:
    n_workers = max(1, min(int(n_workers), len(specs)))
    if log_fn:
        log_fn(f"running {len(specs)} anneal tasks on {n_workers} workers")
    t0 = time.perf_counter()
    if n_workers == 1:
        out = [_run_anneal_spec(inst, s) for s in specs]
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            out = list(ex.map(lambda s: _run_anneal_spec(inst, s), specs))
    if log_fn:
        best = min(r["best_cost"] for r in out) if out else float("nan")
        log_fn(f"finished {len(out)} anneal tasks in {time.perf_counter() - t0:.2f}s; "
               f"best={best:g}")
    return out


def _trace_frame(results: list[dict[str, Any]]) -> pd.DataFrame:
    frames = []
    for r in results:
        n = len(r["trace_iter"])
        frames.append(pd.DataFrame({
            "chain_id": r["chain_id"],
            "phase": r["phase"],
            "seed": r["seed"],
            "start_label": r["start_label"],
            "iter": r["trace_iter"],
            "current_cost": r["trace_cur"],
            "best_cost": r["trace_best"],
            "temperature": r["trace_temp"],
        }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _chain_frame(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append({k: v for k, v in r.items() if not isinstance(v, np.ndarray)})
    return pd.DataFrame(rows)


def run_random_baseline(inst, n_samples: int, seed: int, n_workers: int = 8,
                        log_fn: Callable[[str], None] | None = None) -> pd.DataFrame:
    if log_fn:
        log_fn(f"evaluating {n_samples} random feasible split sequences")
    t0 = time.perf_counter()
    seqs = [core.random_split_sequence(inst, seed=seed + i) for i in range(n_samples)]

    def ev(seq):
        r = core.evaluate(inst, seq)
        return float(r["total"]), np.asarray(r["section_cost"], dtype=float)

    workers = max(1, min(int(n_workers), n_samples))
    if workers == 1:
        out = [ev(s) for s in seqs]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            out = list(ex.map(ev, seqs))
    rows = []
    for i, (tot, sc) in enumerate(out):
        row = {"sample_index": i, "seed": seed + i, "total_cost": tot}
        for s in range(inst.S):
            row[f"section_cost_{inst.section_ids[s]}"] = float(sc[s])
        rows.append(row)
    df = pd.DataFrame(rows)
    if log_fn:
        log_fn(f"baseline done in {time.perf_counter() - t0:.2f}s; "
               f"mean={df['total_cost'].mean():.1f}, min={df['total_cost'].min():.1f}, "
               f"max={df['total_cost'].max():.1f}")
    return df


def profile_polish(inst, seq, max_rounds: int = 5,
                   log_fn: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Deterministic relocation descent using exact single-event profiles."""
    seq = np.asarray(seq, dtype=np.int32).copy()
    cur = core.evaluate(inst, seq)
    if not cur["feasible"]:
        raise ValueError("Initial sequence for polish is infeasible")
    tol = 1e-9 * max(1.0, abs(cur["total"]))
    moves = []
    for rnd in range(1, max_rounds + 1):
        pr = core.profiles(inst, seq)
        prof, bounds = pr["profile"], pr["bounds"]
        pos = analysis.inverse_sequence(inst, seq)
        best_e, best_q, best_gain = -1, -1, 0.0
        for e in range(inst.M):
            lo, hi = int(bounds[e, 0]), int(bounds[e, 1])
            vals = prof[e, lo:hi + 1]
            j = int(np.argmin(vals))
            gain = cur["total"] - float(vals[j])
            if gain > tol and gain > best_gain:
                best_gain, best_e, best_q = gain, e, lo + j
        if best_e < 0:
            break
        p = int(pos[best_e])
        old_seq = seq.copy()
        cand = np.insert(np.delete(seq, p), best_q, best_e).astype(np.int32)
        ce = core.evaluate(inst, cand)
        if not ce["feasible"] or ce["total"] >= cur["total"] - tol:
            raise RuntimeError("Profile polish candidate did not improve as predicted")
        moves.append({
            "round": rnd,
            "event_id": int(best_e),
            "event_label": f"{'FAD' if best_e % 2 == 0 else 'LAD'}|{inst.taxa[best_e // 2]}",
            "from_position": p,
            "to_position": int(best_q),
            "old_total": float(cur["total"]),
            "new_total": float(ce["total"]),
            "improvement": float(cur["total"] - ce["total"]),
            "profile_predicted_improvement": float(best_gain),
        })
        if log_fn:
            log_fn(f"profile polish round {rnd}: {moves[-1]['event_label']} "
                   f"pos {p}->{best_q}, total {cur['total']:g}->{ce['total']:g}")
        seq = cand
        cur = ce
    return {"seq": seq, "eval": cur, "moves": pd.DataFrame(moves),
            "n_rounds": len(moves)}


def _run_explore_spec(inst, spec: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = core.explore(
        inst, spec["init_seq"], float(spec["ref_cost"]), spec["thresholds"],
        max_iter=int(spec["max_iter"]), t0=float(spec["t0"]), t1=float(spec["t1"]),
        seed=int(spec["seed"]), record_stride=int(spec["record_stride"]),
    )
    dt = time.perf_counter() - t0
    return {
        "run_id": spec["run_id"],
        "start_label": spec["start_label"],
        "seed": int(spec["seed"]),
        "final_cost": float(res["final_cost"]),
        "accept": int(res["accept"]),
        "recorded": int(res["recorded"]),
        "runtime_s": dt,
        "final_seq": np.asarray(res["final_seq"], dtype=np.int32),
        "min_pos": res["min_pos"],
        "max_pos": res["max_pos"],
        "counts": res["counts"],
    }


def run_explore_round(inst, starts: list[dict[str, Any]], ref_cost: float, thresholds,
                      *, seeds_per_start: int, max_iter: int, t0: float, t1: float,
                      record_stride: int, seed_start: int, n_workers: int,
                      log_fn: Callable[[str], None] | None = None):
    specs = []
    seed_counter = int(seed_start)
    for si, st in enumerate(starts):
        for k in range(seeds_per_start):
            specs.append({
                "run_id": f"explore_s{si}_{k}",
                "start_label": st["label"],
                "init_seq": st["seq"],
                "ref_cost": float(ref_cost),
                "thresholds": np.asarray(thresholds, dtype=float),
                "max_iter": int(max_iter), "t0": float(t0), "t1": float(t1),
                "record_stride": int(record_stride), "seed": seed_counter,
            })
            seed_counter += 1
    workers = max(1, min(int(n_workers), len(specs)))
    if log_fn:
        log_fn(f"running {len(specs)} explore runs ({len(starts)} starts x "
               f"{seeds_per_start} seeds) on {workers} workers, ref_cost={ref_cost:g}")
    t0_clock = time.perf_counter()
    if workers == 1:
        res = [_run_explore_spec(inst, s) for s in specs]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(lambda s: _run_explore_spec(inst, s), specs))
    if log_fn:
        log_fn(f"explore round done in {time.perf_counter() - t0_clock:.2f}s; "
               f"archived states={sum(r['recorded'] for r in res)}; "
               f"min final cost={min(r['final_cost'] for r in res):g}")
    return res


def coexist_search(inst, init_seq, weight: float, *, steps: int = 5000,
                   max_sweeps: int = 2, seed: int = 1, t0: float = 0.5,
                   t1: float = 0.01, record_every: int = 100,
                   log_fn: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Single-event relocation search on misfit + weight * excess coexistence."""
    steps = int(steps)
    if steps <= 0:
        raise ValueError("steps must be positive")
    seq = np.asarray(init_seq, dtype=np.int32).copy()
    edges = reference.constraint_edges(inst)
    preds: list[list[int]] = [[] for _ in range(inst.M)]
    succs: list[list[int]] = [[] for _ in range(inst.M)]
    for a, b in edges:
        succs[a].append(b)
        preds[b].append(a)
    observed = analysis.coexistence_pair_matrix(inst, inst.lb, inst.lt)

    def _score(sequence, ev=None):
        return analysis.coexist_objective(inst, sequence, weight=weight,
                                          eval_result=ev, observed_matrix=observed)

    ev = core.evaluate(inst, seq)
    if not ev["feasible"]:
        raise ValueError("Initial sequence for coexist search is infeasible")
    cur = _score(seq, ev)
    init_obj = dict(cur)
    best_seq = seq.copy()
    best_ev = ev
    best_obj = dict(cur)
    pos = analysis.inverse_sequence(inst, seq)
    rng = np.random.default_rng(int(seed))
    accepted = improved = 0
    trace_rows = [{
        "step": 0, "misfit": cur["misfit"], "excess_pairs": cur["excess_pairs"],
        "combined_objective": cur["combined_objective"], "temperature": float(t0),
    }]
    tol = 1e-9 * max(1.0, abs(cur["combined_objective"]))
    def _greedy_sweep():
        best_move = None
        best_key = (cur["combined_objective"], cur["misfit"])
        for e in range(inst.M):
            p = int(pos[e])
            lo, hi = 0, inst.M - 1
            for x in preds[e]:
                px = int(pos[x]) - (1 if int(pos[x]) > p else 0)
                lo = max(lo, px + 1)
            for y in succs[e]:
                py = int(pos[y]) - (1 if int(pos[y]) > p else 0)
                hi = min(hi, py - 1)
            for q in range(lo, hi + 1):
                if q == p:
                    continue
                cand = np.insert(np.delete(seq, p), q, e).astype(np.int32)
                ce = core.evaluate(inst, cand)
                if not ce["feasible"]:
                    continue
                cobj = _score(cand, ce)
                key = (cobj["combined_objective"], cobj["misfit"])
                if key[0] < best_key[0] - 1e-9 or (
                        abs(key[0] - best_key[0]) <= 1e-9 and key[1] < best_key[1] - 1e-9):
                    best_key = key
                    best_move = (cand, ce, cobj)
        if best_move is None:
            return None
        cand, ce, cobj = best_move
        return (cand, ce, cobj)

    for _ in range(max(0, int(max_sweeps))):
        payload = _greedy_sweep()
        if payload is None:
            break
        seq, ev, cur = payload
        pos = analysis.inverse_sequence(inst, seq)
        accepted += 1
        improved += 1
        if (cur["combined_objective"] < best_obj["combined_objective"] - tol
                or (abs(cur["combined_objective"] - best_obj["combined_objective"]) <= tol
                    and cur["misfit"] < best_obj["misfit"])):
            best_seq, best_ev, best_obj = seq.copy(), ev, dict(cur)

    for it in range(1, steps + 1):
        temp = t0 * (t1 / t0) ** ((it - 1) / max(1, steps - 1))
        e = int(rng.integers(0, inst.M))
        p = int(pos[e])
        lo, hi = 0, inst.M - 1
        for x in preds[e]:
            px = int(pos[x]) - (1 if int(pos[x]) > p else 0)
            lo = max(lo, px + 1)
        for y in succs[e]:
            py = int(pos[y]) - (1 if int(pos[y]) > p else 0)
            hi = min(hi, py - 1)
        if hi > lo:
            q = lo + int(rng.integers(0, hi - lo + 1))
            if q != p:
                cand = np.insert(np.delete(seq, p), q, e).astype(np.int32)
                ce = core.evaluate(inst, cand)
                if ce["feasible"]:
                    cobj = _score(cand, ce)
                    delta = cobj["combined_objective"] - cur["combined_objective"]
                    accept = delta <= 0.0
                    if not accept and temp > 1e-15:
                        accept = bool(rng.random() < np.exp(-delta / temp))
                    if accept:
                        seq, pos, ev, cur = cand, analysis.inverse_sequence(inst, cand), ce, cobj
                        accepted += 1
                        if (cur["combined_objective"] < best_obj["combined_objective"] - tol
                                or (abs(cur["combined_objective"] - best_obj["combined_objective"]) <= tol
                                    and cur["misfit"] < best_obj["misfit"])):
                            best_seq, best_ev, best_obj = seq.copy(), ev, dict(cur)
                            improved += 1
        if it % max(1, int(record_every)) == 0 or it == steps:
            trace_rows.append({
                "step": it, "misfit": cur["misfit"], "excess_pairs": cur["excess_pairs"],
                "combined_objective": cur["combined_objective"], "temperature": float(temp),
            })
    if log_fn:
        log_fn(
            f"coexist search (weight={weight:g}, {steps} steps): combined "
            f"{init_obj['combined_objective']:g} -> {best_obj['combined_objective']:g} "
            f"(misfit {init_obj['misfit']:g} -> {best_obj['misfit']:g}, "
            f"excess {init_obj['excess_pairs']} -> {best_obj['excess_pairs']})")
    return {
        "seq": best_seq, "eval": best_ev, "objective": best_obj,
        "initial_objective": init_obj, "best_seq": best_seq, "best_eval": best_ev,
        "best_objective": best_obj, "accepted": int(accepted), "improved": int(improved),
        "steps": steps, "weight": float(weight), "seed": int(seed),
        "trace": pd.DataFrame(trace_rows),
    }


def run_optimization(inst, config: dict[str, Any], thresholds,
                     log_fn: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Full stochastic search + deterministic polish + ensemble exploration."""
    core.load_library()
    out: dict[str, Any] = {}
    # 1) random feasible baseline
    bcfg = config["baseline"]
    baseline = run_random_baseline(inst, bcfg["n_samples"], bcfg["seed"],
                                   n_workers=bcfg.get("n_workers", 8), log_fn=log_fn)
    out["baseline"] = baseline

    # 2) independent multi-chain annealing
    acfg = config["anneal"]
    specs = []
    for i in range(int(acfg["n_chains"])):
        specs.append({
            "chain_id": f"init_{i:03d}", "phase": "initial", "seed": int(acfg["seed_start"]) + i,
            "max_iter": int(acfg["max_iter"]), "t0": float(acfg["t0"]),
            "t1": float(acfg["t1"]), "record_every": int(acfg["record_every"]),
            "start_label": "random_split",
        })
    initial = _run_specs(inst, specs, acfg["n_workers"], log_fn)
    out["initial"] = initial
    ranked = sorted(initial, key=lambda r: r["best_cost"])

    # 3) refinement chains initialized from the best initial solutions
    rcfg = config.get("refine")
    refined: list[dict[str, Any]] = []
    if rcfg and int(rcfg.get("n_top", 0)) > 0:
        n_top = min(int(rcfg["n_top"]), len(ranked))
        rspecs = []
        for rank_i, r in enumerate(ranked[:n_top]):
            for k in range(int(rcfg.get("n_chains_each", 1))):
                rspecs.append({
                    "chain_id": f"refine_{rank_i:02d}_{k}",
                    "phase": "refine",
                    "seed": int(rcfg["seed_start"]) + rank_i * 100 + k,
                    "max_iter": int(rcfg["max_iter"]), "t0": float(rcfg["t0"]),
                    "t1": float(rcfg["t1"]), "record_every": int(rcfg["record_every"]),
                    "init_seq": r["best_seq"],
                    "start_label": f"best_of_init_rank_{rank_i + 1}",
                })
        refined = _run_specs(inst, rspecs, rcfg.get("n_workers", acfg["n_workers"]), log_fn)
    out["refine"] = refined

    all_anneal = initial + refined
    best_rec = min(all_anneal, key=lambda r: r["best_cost"])
    best_seq = best_rec["best_seq"].copy()
    best_cost = float(best_rec["best_cost"])
    if log_fn:
        log_fn(f"best anneal solution: cost={best_cost:g} from {best_rec['chain_id']}")

    # 4) deterministic polish via exact profiles
    pcfg = config.get("profile_polish", {"max_rounds": 5})
    pol = profile_polish(inst, best_seq, max_rounds=int(pcfg.get("max_rounds", 5)), log_fn=log_fn)
    best_seq, best_eval = pol["seq"], pol["eval"]
    best_cost = float(best_eval["total"])
    polish_moves = [pol["moves"]]
    polish_rounds = int(pol["n_rounds"])
    if log_fn:
        log_fn(f"after profile polish: cost={best_cost:g} ({pol['n_rounds']} moves)")

    out["polish_moves"] = pd.DataFrame()
    out["polish_rounds"] = 0

    # 5) near-optimal ensemble exploration around the best distinct sequences
    ecfg = config["explore"]
    n_starts = int(ecfg.get("n_starts", 1))
    ranked_all = sorted(all_anneal, key=lambda r: r["best_cost"])
    starts = [{"label": "best_polished", "seq": best_seq, "cost": best_cost}]
    seen = {tuple(int(x) for x in best_seq)}
    for r in ranked_all:
        if len(starts) >= n_starts:
            break
        key = tuple(int(x) for x in r["best_seq"])
        if key in seen:
            continue
        if r["best_cost"] <= best_cost * (1.0 + float(ecfg.get("start_cost_tol", 0.002))):
            seen.add(key)
            starts.append({"label": f"{r['chain_id']}_cost_{r['best_cost']:.0f}",
                           "seq": r["best_seq"], "cost": float(r["best_cost"])})

    explore_improved = False
    explore_runs: list[dict[str, Any]] = []
    max_rounds = 1 + int(ecfg.get("max_improve_rounds", 5))
    improved_this_round = False
    for attempt in range(max_rounds):
        explore_runs = run_explore_round(
            inst, starts, best_cost, thresholds,
            seeds_per_start=int(ecfg["seeds_per_start"]), max_iter=int(ecfg["max_iter"]),
            t0=float(ecfg["t0"]), t1=float(ecfg["t1"]), record_stride=int(ecfg["record_stride"]),
            seed_start=int(ecfg["seed_start"]) + attempt * 1000,
            n_workers=ecfg.get("n_workers", acfg["n_workers"]), log_fn=log_fn,
        )
        best_explore = min(explore_runs, key=lambda r: r["final_cost"])
        tol = 1e-9 * max(1.0, abs(best_cost))
        if best_explore["final_cost"] < best_cost - tol:
            explore_improved = True
            improved_this_round = True
            if log_fn:
                log_fn(f"explore found a better final sequence: {best_explore['final_cost']:g} "
                       f"< {best_cost:g}; adopting, polishing and re-running explore "
                       f"(round {attempt + 1}/{max_rounds})")
            best_seq = best_explore["final_seq"].copy()
            pol2 = profile_polish(inst, best_seq, max_rounds=int(pcfg.get("max_rounds", 5)),
                                  log_fn=log_fn)
            best_seq, best_eval = pol2["seq"], pol2["eval"]
            best_cost = float(best_eval["total"])
            polish_moves.append(pol2["moves"])
            polish_rounds += int(pol2["n_rounds"])
            starts = [{"label": "best_polished", "seq": best_seq, "cost": best_cost}]
            continue
        improved_this_round = False
        break
    if improved_this_round:
        # A final round around the current best ensures the archived ensemble is
        # always relative to the reported best cost.
        if log_fn:
            log_fn("explore improvement cap reached; running a final confirmation round")
        explore_runs = run_explore_round(
            inst, starts, best_cost, thresholds,
            seeds_per_start=int(ecfg["seeds_per_start"]), max_iter=int(ecfg["max_iter"]),
            t0=float(ecfg["t0"]), t1=float(ecfg["t1"]), record_stride=int(ecfg["record_stride"]),
            seed_start=int(ecfg["seed_start"]) + max_rounds * 1000,
            n_workers=ecfg.get("n_workers", acfg["n_workers"]), log_fn=log_fn,
        )

    out["explore_runs"] = explore_runs
    out["explore_starts"] = [{"label": s["label"], "cost": s["cost"]} for s in starts]
    out["explore_improved_best"] = bool(explore_improved)
    nonempty = [m for m in polish_moves if len(m)]
    out["polish_moves"] = pd.concat(nonempty, ignore_index=True) if nonempty else pd.DataFrame(
        columns=["round", "event_id", "event_label", "from_position", "to_position",
                 "old_total", "new_total", "improvement", "profile_predicted_improvement"])
    out["polish_rounds"] = int(polish_rounds)

    out["best_seq"] = np.asarray(best_seq, dtype=np.int32)
    out["best_eval"] = best_eval
    out["best_cost"] = best_cost
    out["anneal_results"] = all_anneal
    out["chains"] = _chain_frame(all_anneal)
    out["traces"] = _trace_frame(all_anneal)
    out["explore_summary"] = pd.DataFrame([
        {k: v for k, v in r.items()
         if k not in {"final_seq", "min_pos", "max_pos", "counts"}}
        for r in explore_runs
    ])
    return out
