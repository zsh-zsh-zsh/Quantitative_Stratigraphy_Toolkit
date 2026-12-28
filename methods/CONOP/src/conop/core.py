"""ctypes wrapper around the compiled C++ CONOP search core."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

import numpy as np

_THIS = Path(__file__).resolve().parent
_CPP_DIR = _THIS.parent / "cpp"
_LIB_NAME = "conop_core.dll" if os.name == "nt" else "conop_core.so"
_lib: Optional[ctypes.CDLL] = None


def _pointer(arr: Optional[np.ndarray]):
    if arr is None:
        return None
    return arr.ctypes.data_as(ctypes.c_void_p)


def load_library() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    path = _CPP_DIR / _LIB_NAME
    if not path.exists():
        raise FileNotFoundError(
            f"Compiled core not found at {path}. Run `py -3.14 methods/CONOP/scripts/build_core.py` first."
        )
    lib = ctypes.CDLL(str(path))
    lib.conop_version.restype = ctypes.c_int
    if lib.conop_version() != 2:
        raise RuntimeError("Unexpected conop_core ABI version (expected 2; rebuild the core)")

    P = ctypes.c_void_p
    I = ctypes.c_int
    LL = ctypes.c_longlong
    ULL = ctypes.c_ulonglong
    D = ctypes.c_double
    instance = [I, I, I, P, P, P, P]  # T,S,M,xoff,x,lb,lt

    lib.conop_eval.argtypes = instance + [P, P, P, P, P, P]
    lib.conop_eval.restype = I

    lib.conop_anneal.argtypes = (
        instance
        + [P, LL, D, D, ULL, I, I, I]  # init_seq,max_iter,t0,t1,seed,record_every,pin_event,pin_pos
        + [P, P, P, P, I, P, P, P, P, P, P, P, P]  # outputs and trace
    )
    lib.conop_anneal.restype = I

    lib.conop_explore.argtypes = (
        instance
        + [P, D, I, P, LL, D, D, ULL, I]  # init,ref,K,thresholds,max_iter,t0,t1,seed,stride
        + [P, P, P, P, P, P, P]  # final_seq,final_cost,min,max,counts,accept,recorded
    )
    lib.conop_explore.restype = I

    lib.conop_profiles.argtypes = instance + [P, P, P]  # base_seq, profiles, bounds
    lib.conop_profiles.restype = I
    _lib = lib
    return lib


def _inst_pointers(inst):
    return (
        inst.T, inst.S, inst.M,
        _pointer(inst.xoff), _pointer(inst.x), _pointer(inst.lb),
        _pointer(inst.lt),
    )


def _check(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"C++ core error {rc} in {what}")


def random_split_sequence(inst, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fads = 2 * np.arange(inst.T, dtype=np.int32)
    lads = 2 * np.arange(inst.T, dtype=np.int32) + 1
    rng.shuffle(fads)
    rng.shuffle(lads)
    return np.concatenate([fads, lads]).astype(np.int32)


def evaluate(inst, seq) -> dict:
    """Exact misfit of a sequence plus per-section costs and adjusted horizons."""
    lib = load_library()
    seq = np.ascontiguousarray(seq, dtype=np.int32)
    total = np.zeros(1, dtype=np.float64)
    section_cost = np.zeros(inst.S, dtype=np.float64)
    adj_lb = np.full((inst.T, inst.S), -1, dtype=np.int32)
    adj_lt = np.full((inst.T, inst.S), -1, dtype=np.int32)
    feasible = np.zeros(1, dtype=np.int32)
    rc = lib.conop_eval(
        *_inst_pointers(inst),
        _pointer(seq), _pointer(total), _pointer(section_cost),
        _pointer(adj_lb), _pointer(adj_lt), _pointer(feasible),
    )
    _check(rc, "conop_eval")
    return {
        "total": float(total[0]),
        "section_cost": section_cost,
        "adj_lb": adj_lb,
        "adj_lt": adj_lt,
        "feasible": bool(feasible[0]),
    }


def anneal(inst, *, init_seq=None, max_iter: int = 200_000, t0: float = 50.0,
           t1: float = 0.01, seed: int = 1, record_every: int = 200,
           pin_event: int = -1, pin_pos: int = -1) -> dict:
    lib = load_library()
    init = None if init_seq is None else np.ascontiguousarray(init_seq, dtype=np.int32)
    max_trace = int(max(8, max_iter // max(1, record_every) + 16))
    tr_iter = np.zeros(max_trace, dtype=np.int64)
    tr_cur = np.zeros(max_trace, dtype=np.float64)
    tr_best = np.zeros(max_trace, dtype=np.float64)
    tr_temp = np.zeros(max_trace, dtype=np.float64)
    tr_len = np.zeros(1, dtype=np.int64)
    final_seq = np.zeros(inst.M, dtype=np.int32)
    best_seq = np.zeros(inst.M, dtype=np.int32)
    final_cost = np.zeros(1, dtype=np.float64)
    best_cost = np.zeros(1, dtype=np.float64)
    acc = np.zeros(3, dtype=np.int64)  # accept, accept_bad, improve
    rc = lib.conop_anneal(
        *_inst_pointers(inst),
        _pointer(init), int(max_iter), float(t0), float(t1), int(seed),
        int(record_every), int(pin_event), int(pin_pos),
        _pointer(final_seq), _pointer(best_seq), _pointer(final_cost), _pointer(best_cost),
        max_trace, _pointer(tr_iter), _pointer(tr_cur), _pointer(tr_best), _pointer(tr_temp),
        _pointer(tr_len), _pointer(acc[0:1]), _pointer(acc[1:2]), _pointer(acc[2:3]),
    )
    _check(rc, "conop_anneal")
    n = int(tr_len[0])
    return {
        "final_seq": final_seq,
        "best_seq": best_seq,
        "final_cost": float(final_cost[0]),
        "best_cost": float(best_cost[0]),
        "trace_iter": tr_iter[:n].copy(),
        "trace_cur": tr_cur[:n].copy(),
        "trace_best": tr_best[:n].copy(),
        "trace_temp": tr_temp[:n].copy(),
        "accept": int(acc[0]),
        "accept_bad": int(acc[1]),
        "improve": int(acc[2]),
    }


def explore(inst, init_seq, ref_cost: float, thresholds, *, max_iter: int = 300_000,
            t0: float = 1.0, t1: float = 0.01, seed: int = 1,
            record_stride: int = 1) -> dict:
    lib = load_library()
    init = np.ascontiguousarray(init_seq, dtype=np.int32)
    thr = np.ascontiguousarray(thresholds, dtype=np.float64)
    K = int(thr.size)
    final_seq = np.zeros(inst.M, dtype=np.int32)
    final_cost = np.zeros(1, dtype=np.float64)
    min_pos = np.zeros((K, inst.M), dtype=np.int32)
    max_pos = np.zeros((K, inst.M), dtype=np.int32)
    counts = np.zeros(K, dtype=np.int64)
    acc = np.zeros(2, dtype=np.int64)
    rc = lib.conop_explore(
        *_inst_pointers(inst), _pointer(init), float(ref_cost), K, _pointer(thr),
        int(max_iter), float(t0), float(t1), int(seed), int(record_stride),
        _pointer(final_seq), _pointer(final_cost), _pointer(min_pos), _pointer(max_pos),
        _pointer(counts), _pointer(acc[0:1]), _pointer(acc[1:2]),
    )
    _check(rc, "conop_explore")
    return {
        "final_seq": final_seq,
        "final_cost": float(final_cost[0]),
        "min_pos": min_pos,
        "max_pos": max_pos,
        "counts": counts,
        "accept": int(acc[0]),
        "recorded": int(acc[1]),
    }


def profiles(inst, base_seq) -> dict:
    lib = load_library()
    base = np.ascontiguousarray(base_seq, dtype=np.int32)
    prof = np.full((inst.M, inst.M), np.inf, dtype=np.float64)
    bounds = np.zeros((inst.M, 2), dtype=np.int32)
    rc = lib.conop_profiles(*_inst_pointers(inst), _pointer(base), _pointer(prof), _pointer(bounds))
    _check(rc, "conop_profiles")
    return {"profile": prof, "bounds": bounds}
