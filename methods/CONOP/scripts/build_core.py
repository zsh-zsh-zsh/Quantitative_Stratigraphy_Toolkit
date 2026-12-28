"""Compile the C++ CONOP core into a shared library callable via ctypes."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

METHOD_DIR = Path(__file__).resolve().parents[1]
SRC = METHOD_DIR / "src" / "cpp" / "conop_core.cpp"
OUT = METHOD_DIR / "src" / "cpp" / ("conop_core.dll" if os.name == "nt" else "conop_core.so")

CANDIDATES = [
    os.environ.get("CONOP_CXX", ""),
    r"C:\rtools45\x86_64-w64-mingw32.static.posix\bin\g++.exe",
    shutil.which("g++") or "",
    shutil.which("c++") or "",
]


def find_compiler() -> str:
    for c in CANDIDATES:
        if c and Path(c).exists():
            return c
    raise SystemExit("No C++ compiler found. Set CONOP_CXX to a g++/clang++ executable.")


def main() -> None:
    cxx = find_compiler()
    cmd = [cxx, "-O3", "-std=c++17", "-shared", "-fPIC", "-static-libgcc", "-static-libstdc++",
           str(SRC), "-o", str(OUT)]
    env = os.environ.copy()
    env["PATH"] = str(Path(cxx).parent) + os.pathsep + env.get("PATH", "")
    print(" ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(Path(cxx).parent))
    if r.stdout:
        print(r.stdout)
    if r.stderr:
        print(r.stderr, file=sys.stderr)
    if r.returncode != 0:
        raise SystemExit(r.returncode)
    print(f"Built {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
