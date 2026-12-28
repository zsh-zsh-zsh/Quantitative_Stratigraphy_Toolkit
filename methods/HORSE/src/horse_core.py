"""HORSE core: penalty, feasibility-preserving encodings, genetic-algorithm operators."""
from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from horse_data import MethodData

_INT8 = np.int8
_ORDER_DTYPE = np.int32


def build_horse_matrix(md: MethodData) -> np.ndarray:
    """Encode each horizon x taxon cell as 1 / 2 / 0 / -1 (HORSE Fig. 1)."""
    H, T = md.H, md.T
    mat = np.zeros((H, T), dtype=np.int8)
    for s_idx in range(md.S):
        rows = np.nonzero(md.horizons["section_index"].to_numpy() == s_idx)[0]
        if len(rows) == 0:
            continue
        local_h = md.horizons["local_h"].to_numpy()[rows]
        order = np.argsort(local_h)
        rows = rows[order]
        h = local_h[order]
        pres = md.presence[rows]  # [H_s, T]
        b = md.base[:, s_idx]
        t = md.top[:, s_idx]
        in_section = b >= 0
        # default 0; then absent-in-section -> -1; gaps inside local range -> 2; observed -> 1
        block = np.zeros((len(rows), T), dtype=np.int8)
        block[:, ~in_section] = -1
        in_range = (h[:, None] > b[None, :]) & (h[:, None] < t[None, :]) & in_section[None, :]
        block[in_range & ~pres] = 2
        block[pres] = 1
        mat[rows] = block
    return np.ascontiguousarray(mat)


def python_penalty(order: np.ndarray, mat: np.ndarray, teaser_rate: float = 0.0
                   ) -> tuple[float, float, float]:
    """Reference implementation (matches horse_core.cpp). Returns (penalty, error, teaser)."""
    m = mat[np.asarray(order, dtype=np.int64)]
    one = m == 1
    error = 0
    teaser = 0
    for t in range(m.shape[1]):
        idx = np.nonzero(one[:, t])[0]
        if len(idx) == 0:
            continue
        a, b = int(idx[0]), int(idx[-1])
        col = m[a:b + 1, t]
        error += int(np.sum(col == 0))
        teaser += int(np.sum(col == -1))
    return error + teaser_rate * teaser, float(error), float(teaser)


class HorsePenalty:
    """ctypes wrapper around horse_core.dll; falls back to numpy if unavailable."""

    def __init__(self) -> None:
        here = Path(__file__).resolve().parent
        name = "horse_core.dll" if os.name == "nt" else "horse_core.so"
        lib_path = here / name
        self.lib = None
        if lib_path.exists():
            lib = ctypes.CDLL(str(lib_path))
            lib.horse_version.restype = ctypes.c_int
            if lib.horse_version() != 1:
                raise RuntimeError("horse_core ABI mismatch")
            lib.horse_penalty.argtypes = [
                ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8),
                ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ]
            lib.horse_penalty.restype = ctypes.c_double
            self.lib = lib

    def evaluate(self, order: np.ndarray, mat: np.ndarray, teaser_rate: float = 0.0
                 ) -> tuple[float, float, float]:
        order = np.ascontiguousarray(order, dtype=np.int32)
        if self.lib is None:
            return python_penalty(order, mat, teaser_rate)
        err = ctypes.c_double(0.0)
        tea = ctypes.c_double(0.0)
        val = self.lib.horse_penalty(
            order.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            mat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            int(mat.shape[0]), int(mat.shape[1]), float(teaser_rate),
            ctypes.byref(err), ctypes.byref(tea),
        )
        return float(val), float(err.value), float(tea.value)


def section_horizon_lists(md: MethodData) -> list[np.ndarray]:
    """Global horizon ids grouped by section, in local order (oldest -> youngest)."""
    out = []
    for s_idx in range(md.S):
        sub = md.horizons[md.horizons["section_index"] == s_idx].sort_values("local_h")
        out.append(sub["horizon_id"].to_numpy(dtype=np.int32))
    return out


def section_of_horizon(md: MethodData) -> np.ndarray:
    return md.horizons["section_index"].to_numpy(dtype=np.int32)


def is_feasible(seq: np.ndarray, sec_of: np.ndarray, md: MethodData) -> bool:
    """True iff horizons of each section appear in ascending local order."""
    pos = np.empty(md.H, dtype=np.int64)
    pos[np.asarray(seq, dtype=np.int64)] = np.arange(md.H)
    for s_idx in range(md.S):
        ids = md.horizons.loc[md.horizons["section_index"] == s_idx].sort_values("local_h")["horizon_id"].to_numpy()
        if len(ids) > 1 and np.any(np.diff(pos[ids]) <= 0):
            return False
    return True


def expand_word(word: np.ndarray, sec_lists: list[np.ndarray]) -> np.ndarray:
    """Map a section-label word (counts matching each section) to a feasible horizon sequence."""
    ptr = np.zeros(len(sec_lists), dtype=np.int64)
    out = np.empty(len(word), dtype=np.int32)
    for i, s in enumerate(np.asarray(word, dtype=np.int64)):
        out[i] = sec_lists[s][ptr[s]]
        ptr[s] += 1
    return out


def repair_to_feasible(seq: np.ndarray, sec_of: np.ndarray, sec_lists: list[np.ndarray]) -> np.ndarray:
    """Project an arbitrary horizon permutation onto a feasible sequence via its section word."""
    return expand_word(sec_of[np.asarray(seq, dtype=np.int64)], sec_lists)


def random_feasible_sequence(md: MethodData, rng: np.random.Generator) -> np.ndarray:
    """Uniform random interleaving of per-section local horizon orders."""
    sec_lists = section_horizon_lists(md)
    counts = np.array([len(x) for x in sec_lists], dtype=np.int64)
    ptr = np.zeros(md.S, dtype=np.int64)
    seq = np.empty(md.H, dtype=np.int32)
    for i in range(md.H):
        remaining = counts - ptr
        total = remaining.sum()
        probs = remaining / total
        s = int(rng.choice(md.S, p=probs))
        seq[i] = sec_lists[s][ptr[s]]
        ptr[s] += 1
    return seq


def crossover_pmx(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(p1)
    l, r = sorted(rng.choice(n, size=2, replace=False))
    child = np.full(n, -1, dtype=np.int32)
    child[l:r + 1] = p1[l:r + 1]
    seg_values = set(int(v) for v in p1[l:r + 1])
    mapping = {int(p1[i]): int(p2[i]) for i in range(l, r + 1)}
    for i in range(n):
        if l <= i <= r:
            continue
        gene = int(p2[i])
        while gene in seg_values:
            gene = mapping[gene]
        child[i] = gene
    return child


def crossover_ox(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(p1)
    l, r = sorted(rng.choice(n, size=2, replace=False))
    child = np.full(n, -1, dtype=np.int32)
    child[l:r + 1] = p1[l:r + 1]
    seg_values = set(int(v) for v in p1[l:r + 1])
    fill = [int(v) for v in p2 if int(v) not in seg_values]
    k = 0
    for i in list(range(r + 1, n)) + list(range(0, l)):
        child[i] = fill[k]
        k += 1
    return child


def crossover_cx(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(p1)
    pos2 = {int(v): i for i, v in enumerate(p2)}
    start = int(rng.integers(0, n))
    cycle = set()
    i = start
    while True:
        cycle.add(i)
        j = pos2[int(p1[i])]
        if j == start:
            break
        i = j
    child = p2.copy().astype(np.int32)
    for i in cycle:
        child[i] = p1[i]
    return child


def mutate_word(word: np.ndarray, rng: np.random.Generator, window: int,
                local: bool) -> np.ndarray:
    """Swap two section labels: local -> both inside window around random position; global -> outside."""
    n = len(word)
    w = max(1, int(window))
    i_l = int(rng.integers(0, n))
    lo, hi = max(0, i_l - w), min(n - 1, i_l + w)
    for _ in range(20):
        if local:
            if hi - lo < 1:
                return word
            p, q = rng.choice(np.arange(lo, hi + 1), size=2, replace=False)
        else:
            outside = np.array([i for i in range(n) if not (lo <= i <= hi)], dtype=np.int64)
            if len(outside) < 2:
                # window covers almost everything: fall back to two arbitrary distant positions
                p, q = sorted(rng.choice(n, size=2, replace=False))
            else:
                p, q = rng.choice(outside, size=2, replace=False)
        p, q = int(p), int(q)
        if word[p] != word[q]:
            out = word.copy()
            out[p], out[q] = out[q], out[p]
            return out
    return word


def _swap_is_feasible(seq: np.ndarray, sec_of: np.ndarray, p: int, q: int) -> bool:
    """True iff swapping the two horizon tokens at positions p and q keeps section orders."""
    if p == q:
        return False
    a, b = int(seq[p]), int(seq[q])
    sa, sb = int(sec_of[a]), int(sec_of[b])
    if sa == sb:
        return False
    if p > q:
        p, q = q, p
        sa, sb = sb, sa
    mid = seq[p + 1:q]
    if len(mid):
        ms = sec_of[mid]
        if np.any(ms == sa) or np.any(ms == sb):
            return False
    return True


def mutate_horizons(seq: np.ndarray, sec_of: np.ndarray, rng: np.random.Generator,
                    window: int, local: bool) -> np.ndarray:
    """Swap two actual horizons within/outside the mutation window, keeping feasibility.

    Local: both positions inside [il - L', il + L']; global: both positions
    outside that window. Swaps that would reorder a section's local horizons
    are rejected and resampled (with a deterministic exhaustive fallback).
    """
    n = len(seq)
    if n < 2:
        return seq.copy()
    w = max(1, int(window))
    i_l = int(rng.integers(0, n))
    lo, hi = max(0, i_l - w), min(n - 1, i_l + w)
    if local:
        pool = np.arange(lo, hi + 1, dtype=np.int64)
    else:
        pool = np.array([i for i in range(n) if not (lo <= i <= hi)], dtype=np.int64)
    if len(pool) < 2:
        return seq.copy()
    for _ in range(100):
        p, q = rng.choice(pool, size=2, replace=False)
        p, q = int(p), int(q)
        if _swap_is_feasible(seq, sec_of, p, q):
            out = seq.copy()
            out[p], out[q] = out[q], out[p]
            return out
    pairs: list[tuple[int, int]] = []
    if len(pool) <= 64:
        for a in range(len(pool)):
            for b in range(a + 1, len(pool)):
                p, q = int(pool[a]), int(pool[b])
                if _swap_is_feasible(seq, sec_of, p, q):
                    pairs.append((p, q))
    else:
        for k in range(len(pool) - 1):
            p, q = int(pool[k]), int(pool[k + 1])
            if q == p + 1 and _swap_is_feasible(seq, sec_of, p, q):
                pairs.append((p, q))
    if not pairs:
        return seq.copy()
    p, q = pairs[int(rng.integers(0, len(pairs)))]
    out = seq.copy()
    out[p], out[q] = out[q], out[p]
    return out


@dataclass
class HorseGAConfig:
    pop_size: int = 160
    generations: int = 250
    crossover_rate: float = 0.9
    mutation_rate: float = 0.6
    local_mutation_share: float = 0.7
    tournament_size: int = 3
    elitism: int = 2
    mutation_window: int | None = None
    teaser_rate: float = 0.01
    seeds: tuple[int, ...] = (1, 2, 3)
    mutation_mode: str = "word"          # "word" (section-label swap) or "horizon_swap"
    stall_generations: int | None = None  # stop a seed after N generations without best improvement
    n_subpopulations: int = 1             # >1: island model with ring migration
    migration_interval: int = 0           # generations between migrations (when n_subpopulations > 1)
    migrants_per_island: int = 1


def _next_generation(pop: list[np.ndarray], results: list[tuple[float, float, float]],
                     rng: np.random.Generator, cfg: HorseGAConfig, evaluate, sec_of: np.ndarray,
                     sec_lists: list[np.ndarray], mutation_window: int
                     ) -> tuple[list[np.ndarray], list[tuple[float, float, float]]]:
    ranked = np.argsort([r[0] for r in results], kind="stable")
    n_elite = min(cfg.elitism, len(pop) - 1) if len(pop) > 0 else 0
    new_pop = [pop[i].copy() for i in ranked[:n_elite]]
    new_res = [results[i] for i in ranked[:n_elite]]
    while len(new_pop) < len(pop):
        def tournament() -> int:
            cand = rng.integers(0, len(pop), size=cfg.tournament_size)
            return int(cand[np.argmin([results[c][0] for c in cand])])

        p1 = pop[tournament()]
        p2 = pop[tournament()]
        if rng.random() < cfg.crossover_rate:
            op = int(rng.integers(0, 3))
            if op == 0:
                child = crossover_pmx(p1, p2, rng)
            elif op == 1:
                child = crossover_ox(p1, p2, rng)
            else:
                child = crossover_cx(p1, p2, rng)
            child = repair_to_feasible(child, sec_of, sec_lists)
        else:
            child = p1.copy()
        if rng.random() < cfg.mutation_rate:
            is_local = rng.random() < cfg.local_mutation_share
            if cfg.mutation_mode == "horizon_swap":
                child = mutate_horizons(child, sec_of, rng, mutation_window, local=is_local)
            else:
                word = sec_of[child].astype(np.int64)
                word = mutate_word(word, rng, mutation_window, local=is_local)
                child = expand_word(word, sec_lists)
        new_pop.append(child)
        new_res.append(evaluate(child))
    return new_pop, new_res


def run_ga(order_init: np.ndarray, mat: np.ndarray, md: MethodData, cfg: HorseGAConfig,
           penalty_engine: HorsePenalty | None = None) -> dict[str, Any]:
    """Run HORSE-style GA across seeds; returns best sequence, trace and run summaries."""
    if penalty_engine is None:
        penalty_engine = HorsePenalty()
    if cfg.mutation_mode not in ("word", "horizon_swap"):
        raise ValueError(f"Unknown mutation_mode: {cfg.mutation_mode}")
    if cfg.n_subpopulations < 1:
        raise ValueError("n_subpopulations must be >= 1")
    sec_of = section_of_horizon(md)
    sec_lists = section_horizon_lists(md)
    mutation_window = cfg.mutation_window or max(2, md.H // 20)
    all_runs = []
    traces = []
    best_overall = None
    for seed in cfg.seeds:
        rng = np.random.default_rng(seed)
        cache: dict[bytes, tuple[float, float, float]] = {}

        def evaluate(seq: np.ndarray) -> tuple[float, float, float]:
            key = seq.astype(np.int32).tobytes()
            if key not in cache:
                cache[key] = penalty_engine.evaluate(seq, mat, cfg.teaser_rate)
            return cache[key]

        if cfg.n_subpopulations > 1:
            K = int(cfg.n_subpopulations)
            if cfg.pop_size % K != 0:
                raise ValueError("pop_size must be divisible by n_subpopulations")
            n_island = cfg.pop_size // K
            if n_island <= cfg.elitism:
                raise ValueError("island subpopulation size must exceed elitism")
            islands = [[random_feasible_sequence(md, rng) for _ in range(n_island)] for _ in range(K)]
            island_res = [[evaluate(s) for s in isl] for isl in islands]
            flat_res = [r for res in island_res for r in res]
            flat_seqs = [s for isl in islands for s in isl]
            init_vals = np.array([r[0] for r in flat_res], dtype=float)
            best_idx = int(np.argmin(init_vals))
            run_best_seq = flat_seqs[best_idx].copy()
            run_best = flat_res[best_idx]
            traces.append({"seed": seed, "generation": 0, "best": run_best[0],
                           "mean": float(init_vals.mean()), "min_pop": float(init_vals.min()),
                           "error": run_best[1], "teaser": run_best[2]})
            n_migrants = min(int(cfg.migrants_per_island), n_island)
            gens_since = 0
            gen_run = 0
            for gen in range(1, cfg.generations + 1):
                gen_run = gen
                prev_best = run_best[0]
                for i in range(K):
                    islands[i], island_res[i] = _next_generation(
                        islands[i], island_res[i], rng, cfg, evaluate, sec_of, sec_lists,
                        mutation_window)
                for isl, res in zip(islands, island_res):
                    bi = int(np.argmin([r[0] for r in res]))
                    if res[bi][0] < run_best[0]:
                        run_best = res[bi]
                        run_best_seq = isl[bi].copy()
                if (cfg.migration_interval and cfg.migration_interval > 0
                        and gen % cfg.migration_interval == 0 and gen < cfg.generations):
                    migrants = []
                    for i in range(K):
                        vals_i = np.array([r[0] for r in island_res[i]], dtype=float)
                        order = np.argsort(vals_i, kind="stable")[:n_migrants]
                        migrants.append([islands[i][int(j)].copy() for j in order])
                    for i in range(K):
                        dest = (i + 1) % K
                        vals_d = np.array([r[0] for r in island_res[dest]], dtype=float)
                        worst = np.argsort(vals_d, kind="stable")[::-1][:n_migrants]
                        for slot, mig in zip(worst, migrants[i]):
                            islands[dest][int(slot)] = mig.copy()
                            island_res[dest][int(slot)] = evaluate(mig)
                vals = np.array([r[0] for res in island_res for r in res], dtype=float)
                traces.append({"seed": seed, "generation": gen, "best": float(run_best[0]),
                               "mean": float(vals.mean()), "min_pop": float(vals.min()),
                               "error": float(run_best[1]), "teaser": float(run_best[2])})
                gens_since = 0 if run_best[0] < prev_best else gens_since + 1
                if cfg.stall_generations is not None and gens_since >= cfg.stall_generations:
                    break
            all_runs.append({
                "seed": int(seed), "best_penalty": float(run_best[0]), "error": float(run_best[1]),
                "teaser": float(run_best[2]), "initial_best": float(init_vals.min()),
                "initial_mean": float(init_vals.mean()),
                "best_sequence": run_best_seq.tolist(), "n_evaluations": len(cache),
                "generations_run": int(gen_run), "n_subpopulations": K,
            })
            if best_overall is None or run_best[0] < best_overall["best_penalty"]:
                best_overall = {"seed": int(seed), "best_penalty": float(run_best[0]),
                                "error": float(run_best[1]), "teaser": float(run_best[2]),
                                "sequence": run_best_seq.copy()}
            continue

        pop = [random_feasible_sequence(md, rng) for _ in range(cfg.pop_size)]
        results = [evaluate(s) for s in pop]
        # initial population summary (before selection)
        init_vals = np.array([r[0] for r in results], dtype=float)
        best_idx = int(np.argmin(init_vals))
        run_best_seq = pop[best_idx].copy()
        run_best = results[best_idx]
        traces.append({"seed": seed, "generation": 0, "best": run_best[0], "mean": float(init_vals.mean()),
                       "min_pop": float(init_vals.min()), "error": run_best[1], "teaser": run_best[2]})
        gens_since = 0
        gen_run = 0
        for gen in range(1, cfg.generations + 1):
            gen_run = gen
            prev_best = run_best[0]
            pop, results = _next_generation(pop, results, rng, cfg, evaluate, sec_of, sec_lists,
                                            mutation_window)
            bi = int(np.argmin([r[0] for r in results]))
            if results[bi][0] < run_best[0]:
                run_best = results[bi]
                run_best_seq = pop[bi].copy()
            vals = np.array([r[0] for r in results], dtype=float)
            traces.append({"seed": seed, "generation": gen, "best": float(run_best[0]),
                           "mean": float(vals.mean()), "min_pop": float(vals.min()),
                           "error": float(run_best[1]), "teaser": float(run_best[2])})
            gens_since = 0 if run_best[0] < prev_best else gens_since + 1
            if cfg.stall_generations is not None and gens_since >= cfg.stall_generations:
                break
        all_runs.append({
            "seed": int(seed), "best_penalty": float(run_best[0]), "error": float(run_best[1]),
            "teaser": float(run_best[2]), "initial_best": float(init_vals.min()),
            "initial_mean": float(init_vals.mean()),
            "best_sequence": run_best_seq.tolist(), "n_evaluations": len(cache),
            "generations_run": int(gen_run), "n_subpopulations": 1,
        })
        if best_overall is None or run_best[0] < best_overall["best_penalty"]:
            best_overall = {"seed": int(seed), "best_penalty": float(run_best[0]),
                            "error": float(run_best[1]), "teaser": float(run_best[2]),
                            "sequence": run_best_seq.copy()}
    return {"best": best_overall, "runs": all_runs, "traces": traces, "mutate_window": mutation_window}
