"""UAM diagnostic figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import pandas as pd

PAL_INK = "#1B1D3A"
PAL_LIMESTONE = "#8E888E"
PAL_FOAM = "#D8DFEE"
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


def plot_ua_taxon_ranges(taxa: pd.DataFrame, ua_sizes: pd.Series, path: Path, title: str,
                         max_taxa: int = 320) -> None:
    df = taxa[taxa["in_any_UA"]].copy()
    df = df.sort_values(["first_UA", "last_UA", "taxon"]).reset_index(drop=True)
    if len(df) > max_taxa:
        idx = np.unique(np.linspace(0, len(df) - 1, max_taxa).round().astype(int))
        df = df.iloc[idx].reset_index(drop=True)
    h = max(7.0, 0.055 * len(df) + 2.2)
    fig, ax = plt.subplots(figsize=(10.8, h))
    for yi, r in df.iterrows():
        f, l = int(r["first_UA"]), int(r["last_UA"])
        ax.plot([f, l], [yi, yi], color=PAL_AZURE, lw=0.75, alpha=0.8, solid_capstyle="butt")
        ax.scatter([f, l], [yi, yi], s=4, color=PAL_DEEP, zorder=3)
    step = max(1, len(df) // 42)
    ticks = list(range(0, len(df), step))
    ax.set_yticks(ticks)
    ax.set_yticklabels([df.loc[i, "taxon"] for i in ticks], fontsize=5.5, fontstyle="italic")
    ax.set_xlim(0.4, float(ua_sizes.index.max()) + 0.6)
    ax.set_xticks(list(ua_sizes.index))
    if len(ua_sizes) > 12:
        ax.set_xticklabels([f"UA{k}\n(n={int(ua_sizes.loc[k])})" for k in ua_sizes.index],
                           fontsize=6.2, rotation=90, ha="center")
    else:
        ax.set_xticklabels([f"UA{k}\n(n={int(ua_sizes.loc[k])})" for k in ua_sizes.index],
                           fontsize=6.5)
    ax.set_xlabel("Unitary association (oldest -> youngest)")
    ax.set_ylabel("Taxon (sorted by first UA)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_ua_incidence(compact: np.ndarray, taxa: pd.DataFrame, ua_df: pd.DataFrame,
                      path: Path, title: str) -> None:
    # columns sorted by (first_UA, last_UA, name)
    tx = taxa[taxa["in_any_UA"]].sort_values(["first_UA", "last_UA", "taxon"]).reset_index(drop=True)
    order = tx["taxon_index"].to_numpy(dtype=int)
    M = compact[:, order].astype(int)  # oldest -> youngest rows
    fig, ax = plt.subplots(figsize=(12.0, max(4.8, 0.28 * M.shape[0] + 1.6)))
    cmap = ListedColormap([PAL_FOAM, PAL_CYAN])
    ax.imshow(M, origin="lower", aspect="auto", cmap=cmap, vmin=-0.5, vmax=1.5,
              interpolation="nearest")
    ax.set_yticks(np.arange(M.shape[0]))
    ax.set_yticklabels([f"UA{int(u)} ({int(n)})" for u, n in zip(ua_df["UA"], ua_df["n_taxa"])],
                       fontsize=7.5)
    step = max(1, M.shape[1] // 30)
    xticks = list(range(0, M.shape[1], step))
    names = [tx.iloc[i]["taxon"] for i in xticks]
    ax.set_xticks(xticks)
    ax.set_xticklabels(names, rotation=70, ha="right", fontsize=5.2, fontstyle="italic")
    ax.set_xlabel("Taxon (sorted by first UA, then last UA)")
    ax.set_ylabel("Unitary association (oldest at bottom)")
    ax.set_title(title)
    # white grid lines between rows
    for y in np.arange(-0.5, M.shape[0], 1.0):
        ax.axhline(y, color="white", lw=0.6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_section_ua_correlation(corr: pd.DataFrame, sections: list[str], n_ua: int,
                                path: Path, title: str) -> None:
    sub = corr.copy()
    sub["section_id"] = sub["section_id"].astype(str)
    pivot = sub.pivot_table(index="section_id", columns="UA", values="status", aggfunc="first")
    pivot = pivot.reindex(index=[str(s) for s in sections], columns=list(range(1, n_ua + 1)))
    counts = sub.pivot_table(index="section_id", columns="UA", values="n_horizons_matching",
                             aggfunc="first")
    counts = counts.reindex(index=[str(s) for s in sections], columns=list(range(1, n_ua + 1)))
    fig, ax = plt.subplots(figsize=(max(7.5, 0.48 * n_ua + 3.0), max(3.2, 0.42 * len(sections) + 1.6)))
    cmap = ListedColormap(["white", PAL_FOAM, PAL_AZURE])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
    ax.imshow(pivot.to_numpy(dtype=float), origin="upper", aspect="auto", cmap=cmap, norm=norm,
              interpolation="nearest")
    for i in range(len(sections)):
        for j in range(n_ua):
            v = pivot.iloc[i, j]
            c = counts.iloc[i, j]
            txt = "-" if pd.isna(v) or int(v) == 0 else (f"{int(v)}/{int(c)}" if not pd.isna(c) else str(int(v)))
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.0,
                    color="white" if (not pd.isna(v) and int(v) == 2) else PAL_INK)
    ax.set_xticks(np.arange(n_ua))
    ax.set_xticklabels([f"UA{k}" for k in range(1, n_ua + 1)], rotation=0, fontsize=7.5)
    ax.set_yticks(np.arange(len(sections)))
    ax.set_yticklabels([str(s) for s in sections], fontsize=7.5)
    ax.set_xlabel("Unitary association (oldest -> youngest)")
    ax.set_ylabel("Section")
    ax.set_title(title + "\ncells: status 2 = unique match (dark), 1 = compatible only (light), '-' = none; label status/matching levels")
    for x in np.arange(-0.5, n_ua, 1.0):
        ax.axvline(x, color="white", lw=0.5)
    for y in np.arange(-0.5, len(sections), 1.0):
        ax.axhline(y, color="white", lw=0.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_horizon_assignments(horizon_df: pd.DataFrame, sections: list[str], n_ua: int,
                             path: Path, title: str) -> None:
    secs = [str(s) for s in sections]
    n = len(secs)
    ncols = 3 if n <= 6 else 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 2.9 * nrows + 0.7),
                             squeeze=False, sharex=False)
    rng = np.random.default_rng(0)
    for k, sid in enumerate(secs):
        ax = axes[k // ncols][k % ncols]
        sub = horizon_df[horizon_df["section_id"].astype(str) == sid].sort_values("local_h")
        ua_pts = []
        h_pts = []
        is_uniq = []
        for r in sub.itertuples(index=False):
            ms = [int(x) for x in str(r.matching_UAs).split(";") if x.strip() != ""]
            for m in ms:
                ua_pts.append(m + rng.uniform(-0.16, 0.16))
                h_pts.append(int(r.local_h))
                is_uniq.append(len(ms) == 1)
        ua_pts = np.asarray(ua_pts, dtype=float)
        h_pts = np.asarray(h_pts, dtype=float)
        is_uniq = np.asarray(is_uniq, dtype=bool)
        if len(ua_pts):
            ax.scatter(ua_pts[~is_uniq], h_pts[~is_uniq], s=9, color=PAL_CYAN,
                       edgecolor="none", alpha=0.75, label="compatible")
            ax.scatter(ua_pts[is_uniq], h_pts[is_uniq], s=14, color=PAL_AZURE,
                       edgecolor="none", alpha=0.9, label="unique")
        # highlight levels with no match
        unmatched = sub[sub["n_matching_UAs"] == 0]
        if len(unmatched):
            ax.scatter(np.full(len(unmatched), n_ua + 0.35), unmatched["local_h"],
                       marker="x", s=14, color=PAL_CORAL, lw=0.8, label="unmatched")
        ax.set_title(f"{sid}  (levels={len(sub)})", fontsize=8.5)
        ax.set_xlim(0.3, n_ua + 0.8)
        tick_step = 1 if n_ua <= 16 else 2
        ax.set_xticks(range(1, n_ua + 1, tick_step))
        ax.set_xticklabels([str(k) for k in range(1, n_ua + 1, tick_step)], fontsize=6.0)
        ax.set_ylabel("Local horizon (0 = oldest)")
        ax.grid(alpha=0.2, lw=0.5)
        if k == 0:
            ax.legend(frameon=False, loc="lower right", fontsize=6.3)
    for k in range(n, nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")
    fig.suptitle(title + "  (x = matching UA index, jittered)", fontsize=11, y=1.01)
    fig.supxlabel("Unitary association index (1 = oldest)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_path_clique_sizes(path_df: pd.DataFrame, path: Path, title: str) -> None:
    x = path_df["L_position"].to_numpy(dtype=int)
    orig = path_df["n_taxa_original"].to_numpy(dtype=int)
    after = path_df["n_taxa_after_merges"].to_numpy(dtype=int)
    fig, ax = plt.subplots(figsize=(max(7.2, 0.36 * len(x) + 1.8), 3.4))
    w = 0.38
    ax.bar(x - w / 2, orig, width=w, color=PAL_CYAN, edgecolor=PAL_AZURE, lw=0.5,
           label="original clique size")
    ax.bar(x + w / 2, after, width=w, color=PAL_AZURE, edgecolor=PAL_DEEP, lw=0.5,
           label="after off-path merges")
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in x], fontsize=7.5)
    ax.set_xlabel("Longest maximal path position L (1 = oldest)")
    ax.set_ylabel("Number of taxa in clique")
    ax.set_title(title)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.2, lw=0.5)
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
