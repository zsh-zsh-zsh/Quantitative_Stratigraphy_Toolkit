"""Generate the deterministic synthetic 5-section dataset and ground truth."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parents[1]
if str(SIM_DIR / "src") not in sys.path:
    sys.path.insert(0, str(SIM_DIR / "src"))

from simulation_core import DATA_DIR, DEFAULT_SEED, write_simulation  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(DATA_DIR))
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    sim = write_simulation(Path(args.out_dir), seed=args.seed)
    print(json.dumps(sim["meta"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
