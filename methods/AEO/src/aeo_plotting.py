"""AEO diagnostic figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAL_INK = "#1B1D3A"
PAL_LIMESTONE = "#8E888E"
PAL_FOAM = "#D8DFEE"
PAL_GOLD = "#F4C14A"
PAL_ORANGE = "#F28A4B"
PAL_CORAL = "#E4614F"
PAL_AZURE = "#2E77A3"
PAL_CYAN = "#4E9CBD"
PAL_DEEP = "#2B4A68"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "text.color": PAL_INK,
    "axes.labelcolor": PAL_INK,
    "axes.titlecolor": PAL_INK,
    "axes.edgecolor": PAL_LIMESTONE,
    "xtick.color": PAL_INK,
    "ytick.color": PAL_INK,
    "grid.color": PAL_FOAM,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 170,
    "savefig.bbox": "tight",
})


def plot_convergence(trace: pd.DataFrame, path: Path, title: str, meta: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    ax.plot(trace["iteration"], trace["max_delta"], color=PAL_AZURE, lw=1.4)
    ax.set_yscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Max |score change| (log scale)")
    ax.set_title("Score change per iteration")
    if meta.get("cycle_start"):
        ax.axvline(meta["cycle_start"], color=PAL_CORAL, ls="--", lw=1.0,
                   label=f"cycle start ({meta['cycle_start']}); stop {meta['n_iter']}")
        ax.legend(frameon=False)
    elif meta.get("converged"):
        ax.axvline(meta["n_iter"], color=PAL_GOLD, ls="--", lw=1.0, label="converged")
        ax.legend(frameon=False)
    ax.grid(alpha=0.2, lw=0.5)

    ax = axes[1]
    ax.plot(trace["iteration"], trace["mean_fae"], color=PAL_AZURE, lw=1.3, label="mean FAE score")
    ax.plot(trace["iteration"], trace["mean_lae"], color=PAL_ORANGE, lw=1.3, label="mean LAE score")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Mean score")
    ax.set_title("Mean score trajectory")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2, lw=0.5)
    fig.suptitle(title, fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_score_profiles(scores: pd.DataFrame, path: Path, title: str) -> None:
    df = scores.sort_values(["LAE_score", "taxon_index"]).reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    x = np.arange(len(df))
    ax.plot(x, df["LAE_score"], color=PAL_ORANGE, lw=1.4, label="LAE score")
    ax.plot(x, df["FAE_score"], color=PAL_AZURE, lw=1.4, label="FAE score")
    ax.set_xlabel("Taxon rank (sorted by LAE score)")
    ax.set_ylabel("Score (0-1)")
    ax.set_title("LAE and FAE score profiles")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2, lw=0.5)

    ax = axes[1]
    ax.scatter(df["FAE_score"], df["LAE_score"], s=8, alpha=0.55, color=PAL_DEEP, edgecolor="none")
    ax.set_xlabel("FAE score")
    ax.set_ylabel("LAE score")
    ax.set_title("FAE vs LAE scores")
    ax.grid(alpha=0.2, lw=0.5)
    fig.suptitle(title, fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_taxon_ranges(scores: pd.DataFrame, path: Path, title: str, max_taxa: int = 140) -> None:
    df = scores.sort_values(["FAD_position", "LAD_position", "taxon"]).reset_index(drop=True)
    if len(df) > max_taxa:
        idx = np.unique(np.linspace(0, len(df) - 1, max_taxa).round().astype(int))
        df = df.iloc[idx].reset_index(drop=True)
    h = max(8.0, 0.075 * len(df) + 2.0)
    fig, ax = plt.subplots(figsize=(10.5, h))
    y = np.arange(len(df))
    for yi, r in df.iterrows():
        ax.plot([r["FAD_position"], r["LAD_position"]], [yi, yi], color=PAL_AZURE, lw=0.8, alpha=0.8)
        ax.scatter([r["FAD_position"], r["LAD_position"]], [yi, yi], s=5, color=PAL_DEEP, zorder=3)
    step = max(1, len(df) // 40)
    ticks = list(range(0, len(df), step))
    ax.set_yticks(ticks)
    ax.set_yticklabels([df.loc[i, "taxon"] for i in ticks], fontsize=5.5, fontstyle="italic")
    ax.set_xlabel("Position in AEO appearance-event sequence (0 = oldest)")
    ax.set_ylabel("Taxon (sorted by FAD position)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.2, lw=0.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_fl_coverage(stats: dict, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    labels = ["Known self", "Known non-self", "Implied unknown"]
    vals = [stats["known_self"], stats["known_nonself"], stats["unknown_implied"]]
    colors = [PAL_CYAN, PAL_AZURE, PAL_GOLD]
    y = np.arange(len(labels))
    ax.barh(y, vals, color=colors, edgecolor=PAL_LIMESTONE, lw=0.4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:,}", va="center", ha="left", fontsize=8)
    ax.set_xlim(0, max(vals) * 1.25 if max(vals) > 0 else 1)
    ax.set_xlabel("Number of F/L statements")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.2, lw=0.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_taxon_ranges_standard(ranges: pd.DataFrame, path: Path, title: str, xlabel: str) -> None:
    df = ranges[np.isfinite(ranges["FAD_position"].to_numpy(dtype=float))
                & np.isfinite(ranges["LAD_position"].to_numpy(dtype=float))].copy()
    df = df.sort_values(["FAD_position", "LAD_position", "taxon"]).reset_index(drop=True)
    n = len(df)
    h = max(8.0, 0.075 * n + 2.0)
    fig, ax = plt.subplots(figsize=(10.5, h))
    for yi, r in df.iterrows():
        ax.plot([r["FAD_position"], r["LAD_position"]], [yi, yi], color=PAL_AZURE, lw=0.8, alpha=0.8)
        ax.scatter([r["FAD_position"], r["LAD_position"]], [yi, yi], s=5, color=PAL_DEEP, zorder=3)
    step = max(1, n // 40)
    ticks = list(range(0, n, step))
    ax.set_yticks(ticks)
    ax.set_yticklabels([df.loc[i, "taxon"] for i in ticks], fontsize=5.5, fontstyle="italic")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Taxon (sorted by FAD position)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.2, lw=0.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_section_fence(local_sequence: pd.DataFrame, base: np.ndarray, top: np.ndarray,
                       sections: list[str], path: Path, title: str, ylabel: str, note: str,
                       range_cols: tuple[str, str] | None = None) -> None:
    from matplotlib.patches import Rectangle
    S = len(sections)
    sec_idx = local_sequence["section_index"].to_numpy(dtype=int)
    lh = local_sequence["local_h"].to_numpy(dtype=int)
    gpos = local_sequence["global_position"].to_numpy(dtype=float)
    ymap = {(int(s), int(h)): float(v) for s, h, v in zip(sec_idx, lh, gpos) if np.isfinite(v)}
    w, tl = 0.030, 0.105
    fig, ax = plt.subplots(figsize=(1.35 * S + 1.2, 8.4))
    for s in range(S - 1):
        for t in range(base.shape[0]):
            b0, b1 = int(base[t, s]), int(base[t, s + 1])
            ya, yb = ymap.get((s, b0)), ymap.get((s + 1, b1))
            if b0 >= 0 and b1 >= 0 and ya is not None and yb is not None:
                ax.plot([s, s + 1], [ya, yb], color="black", lw=0.3, alpha=0.6, zorder=1)
            t0, t1 = int(top[t, s]), int(top[t, s + 1])
            ya, yb = ymap.get((s, t0)), ymap.get((s + 1, t1))
            if t0 >= 0 and t1 >= 0 and ya is not None and yb is not None:
                ax.plot([s, s + 1], [ya, yb], color="black", lw=0.3, alpha=0.6, zorder=1)
    if range_cols is not None:
        lo_arr = local_sequence[range_cols[0]].to_numpy(dtype=float)
        hi_arr = local_sequence[range_cols[1]].to_numpy(dtype=float)
        for s_i, lo, hi in zip(sec_idx, lo_arr, hi_arr):
            if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                ax.plot([s_i, s_i], [lo, hi], color=PAL_CYAN, lw=1.2, zorder=2.5, solid_capstyle="butt")
    bottoms = {}
    for s in range(S):
        ys = np.array([ymap[(s, int(h))] for h in lh[sec_idx == s] if (s, int(h)) in ymap], dtype=float)
        if len(ys) == 0:
            continue
        y0, y1 = float(ys.min()), float(ys.max())
        bottoms[s] = y0
        ax.add_patch(Rectangle((s - w, y0), 2 * w, y1 - y0, facecolor="white", edgecolor="black", lw=0.7, zorder=2))
        for yv in ys:
            ax.plot([s - tl, s + tl], [yv, yv], color="black", lw=0.55, zorder=3, solid_capstyle="butt")
    allv = gpos[np.isfinite(gpos)]
    span = float(allv.max() - allv.min())
    pad = 0.04 * span if span > 0 else 0.5
    ax.set_ylim(float(allv.min()) - pad, float(allv.max()) + pad)
    ax.set_xlim(-0.45, S - 0.55)
    fs = 8.0 if S <= 6 else 7.2
    stagger = max(len(str(s)) for s in sections) > 7
    for s in range(S):
        if s not in bottoms:
            continue
        dy = -4.0 - (11.0 if (stagger and s % 2 == 1) else 0.0)
        ax.annotate(str(sections[s]), xy=(s, bottoms[s]), xytext=(0, dy), textcoords="offset points",
                    ha="center", va="top", fontsize=fs, annotation_clip=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_ylabel(ylabel, fontsize=8.5)
    ax.set_title(title, fontsize=10.5)
    fig.tight_layout(rect=(0.0, 0.035, 1.0, 1.0))
    fig.text(0.5, 0.004, note, ha="center", va="bottom", fontsize=7.2, color=PAL_LIMESTONE)
    fig.savefig(path)
    plt.close(fig)


def plot_section_fence_computed(local_sequence: pd.DataFrame, taxon_ranges: pd.DataFrame,
                                sections: list[str], path: Path, title: str, ylabel: str, note: str,
                                range_cols: tuple[str, str] | None = None) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    S = len(sections)
    sec_idx = local_sequence["section_index"].to_numpy(dtype=int)
    lh = local_sequence["local_h"].to_numpy(dtype=int)
    gpos = local_sequence["global_position"].to_numpy(dtype=float)
    ymap = {(int(s), int(h)): float(v) for s, h, v in zip(sec_idx, lh, gpos) if np.isfinite(v)}
    present: dict[str, set[int]] = {}
    for s_i, names in zip(sec_idx, local_sequence["taxa_at_horizon"].fillna("").astype(str)):
        for name in names.split(";"):
            name = name.strip()
            if name:
                present.setdefault(name, set()).add(int(s_i))
    w, tl = 0.030, 0.105
    fad_col, lad_col = PAL_AZURE, PAL_ORANGE
    fig, ax = plt.subplots(figsize=(1.35 * S + 1.2, 8.4))
    y_seen = [float(v) for v in gpos if np.isfinite(v)]
    for name, fad, lad in zip(taxon_ranges["taxon"].astype(str),
                              taxon_ranges["FAD_position"].to_numpy(dtype=float),
                              taxon_ranges["LAD_position"].to_numpy(dtype=float)):
        secs = sorted(present.get(name, ()))
        pairs = [(a, b) for a, b in zip(secs[:-1], secs[1:]) if b == a + 1]
        if not pairs:
            continue
        for yv, col in ((fad, fad_col), (lad, lad_col)):
            if not np.isfinite(yv):
                continue
            for a, b in pairs:
                ax.plot([a, b], [yv, yv], color=col, lw=0.55, alpha=0.85, zorder=1,
                        solid_capstyle="butt")
            y_seen.append(float(yv))
    if range_cols is not None:
        lo_arr = local_sequence[range_cols[0]].to_numpy(dtype=float)
        hi_arr = local_sequence[range_cols[1]].to_numpy(dtype=float)
        for s_i, lo, hi in zip(sec_idx, lo_arr, hi_arr):
            if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                ax.plot([s_i, s_i], [lo, hi], color=PAL_CYAN, lw=1.2, zorder=2.5, solid_capstyle="butt")
    bottoms = {}
    for s in range(S):
        ys = np.array([ymap[(s, int(h))] for h in lh[sec_idx == s] if (s, int(h)) in ymap], dtype=float)
        if len(ys) == 0:
            continue
        y0, y1 = float(ys.min()), float(ys.max())
        bottoms[s] = y0
        ax.add_patch(Rectangle((s - w, y0), 2 * w, y1 - y0, facecolor="white", edgecolor="black", lw=0.7, zorder=2))
        for yv in ys:
            ax.plot([s - tl, s + tl], [yv, yv], color="black", lw=0.55, zorder=3, solid_capstyle="butt")
    allv = np.array(y_seen, dtype=float)
    span = float(allv.max() - allv.min())
    pad = 0.04 * span if span > 0 else 0.5
    ax.set_ylim(float(allv.min()) - pad, float(allv.max()) + pad)
    ax.set_xlim(-0.45, S - 0.55)
    fs = 8.0 if S <= 6 else 7.2
    stagger = max(len(str(s)) for s in sections) > 7
    for s in range(S):
        if s not in bottoms:
            continue
        dy = -4.0 - (11.0 if (stagger and s % 2 == 1) else 0.0)
        ax.annotate(str(sections[s]), xy=(s, bottoms[s]), xytext=(0, dy), textcoords="offset points",
                    ha="center", va="top", fontsize=fs, annotation_clip=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_ylabel(ylabel, fontsize=8.5)
    ax.set_title(title, fontsize=10.5, pad=16)
    handles = [
        Line2D([], [], color=fad_col, lw=1.1, label="computed FAD tie"),
        Line2D([], [], color=lad_col, lw=1.1, label="computed LAD tie"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              frameon=False, fontsize=7.8, handlelength=1.8, columnspacing=1.8, borderaxespad=0.2)
    fig.tight_layout(rect=(0.0, 0.035, 1.0, 1.0))
    fig.text(0.5, 0.004, note, ha="center", va="bottom", fontsize=7.2, color=PAL_LIMESTONE)
    fig.savefig(path)
    plt.close(fig)
