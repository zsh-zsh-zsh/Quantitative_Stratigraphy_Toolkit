"""Run all five method pipelines on the synthetic 5-section dataset."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SIM_DIR = ROOT / "simulation"
RESULTS_ROOT = SIM_DIR / "results" / "sim5"


def run(cmd: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as fh:
        fh.write("$ " + " ".join(cmd) + "\n")
        fh.flush()
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, text=True)
        elapsed = time.perf_counter() - t0
        fh.write(f"\n[simulation runner] returncode={proc.returncode} elapsed={elapsed:.3f}s\n")
    if proc.returncode != 0:
        raise SystemExit(f"Command failed ({proc.returncode}); see {log_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=["CONOP", "UAM", "HORSE", "AEO", "RASC"])
    args = ap.parse_args()
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    logs = SIM_DIR / "logs"
    py = sys.executable
    summary = {}
    for method in args.methods:
        m = method.upper()
        cfg = SIM_DIR / "configs" / f"{m.lower()}_sim5.json"
        if m == "CONOP":
            cmd = [py, "methods/CONOP/scripts/run_example.py", "--config", str(cfg),
                   "--out-root", str(RESULTS_ROOT)]
            run_dir = RESULTS_ROOT / "conop_sim5"
        else:
            cmd = [py, f"methods/{m}/scripts/run_example.py", "--config", str(cfg),
                   "--out-dir", str(RESULTS_ROOT / f"{m.lower()}_sim5")]
            run_dir = RESULTS_ROOT / f"{m.lower()}_sim5"
        log = logs / f"{m.lower()}_sim5.log"
        print(f"[simulation] running {m} ...", flush=True)
        t0 = time.perf_counter()
        run(cmd, log)
        elapsed = time.perf_counter() - t0
        print(f"[simulation] {m} done in {elapsed:.1f}s -> {run_dir}", flush=True)
        summary[m] = {"runner_elapsed_s": elapsed, "run_dir": str(run_dir.relative_to(ROOT)), "log": str(log.relative_to(ROOT))}
    (SIM_DIR / "results" / f"runner_summary_{'_'.join(m.lower() for m in args.methods)}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
