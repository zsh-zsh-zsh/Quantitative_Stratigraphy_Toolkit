"""RASC diagnostic figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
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
PAL_DIVERGING = LinearSegmentedColormap.from_list(
    "qs_sea_sunset", [PAL_DEEP, PAL_AZURE, PAL_CYAN, PAL_FOAM, PAL_GOLD, PAL_ORANGE, PAL_CORAL]
)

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


def plot_ppl_grid(event_ppl: pd.DataFrame, sections: pd.DataFrame, path: Path, title: str) -> None:
    secs = list(sections["section_id"].astype(str))
    n = len(secs)
    ncols = 3 if n <= 6 else 5
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.0 * nrows + 0.8), squeeze=False)
    for k, sid in enumerate(secs):
        ax = axes[k // ncols][k % ncols]
        sub = event_ppl[event_ppl["section_id"].astype(str) == sid]
        is_fad = sub["event_type"] == "FAD"
        ax.scatter(sub.loc[is_fad, "ranked_position"], sub.loc[is_fad, "relative_level"],
                   s=7, color=PAL_AZURE, alpha=0.65, label="FAD", edgecolor="none")
        ax.scatter(sub.loc[~is_fad, "ranked_position"], sub.loc[~is_fad, "relative_level"],
                   s=7, color=PAL_ORANGE, alpha=0.65, label="LAD", edgecolor="none")
        row = sections[sections["section_id"].astype(str) == sid].iloc[0]
        xs = np.array([sub["ranked_position"].min(), sub["ranked_position"].max()], dtype=float)
        coef_txt = row.get("ppl_coef") if "ppl_coef" in row.index else ""
        if isinstance(coef_txt, str) and coef_txt.strip():
            coef = np.array([float(v) for v in coef_txt.split(";")], dtype=float)
            ax.plot(xs, np.polyval(coef, xs), color=PAL_INK, lw=1.0)
        elif np.isfinite(row["ppl_slope"]) and np.isfinite(row["ppl_intercept"]):
            ax.plot(xs, row["ppl_intercept"] + row["ppl_slope"] * xs, color=PAL_INK, lw=1.0)
        deg = int(row["ppl_degree"]) if "ppl_degree" in row.index else 1
        ax.set_title(f"{sid}  (n={int(row['n_events_observed'])}, R2={row['ppl_r2']:.2f}, deg={deg})",
                     fontsize=8.5)
        ax.set_xlabel("Ranked sequence position")
        ax.set_ylabel("Relative local level")
        ax.set_ylim(-0.08, 1.08)
        ax.grid(alpha=0.2, lw=0.5)
        if k == 0:
            ax.legend(frameon=False, loc="upper left", fontsize=7)
    for k in range(n, nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")
    fig.suptitle(title, fontsize=11, y=1.01)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_superposition_matrix(F2: np.ndarray, order: list[int], stats: dict, path: Path, title: str) -> None:
    M = F2[np.ix_(np.asarray(order, dtype=np.int64), np.asarray(order, dtype=np.int64))]
    diff = (M - M.T).astype(float)
    vmax = max(1.0, float(np.percentile(np.abs(diff), 99.5)) if diff.size else 1.0)
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    im = ax.imshow(diff, origin="upper", cmap=PAL_DIVERGING, vmin=-vmax, vmax=vmax,
                   interpolation="nearest", aspect="equal")
    ax.set_xlabel("Event rank (0 = oldest, left -> right)")
    ax.set_ylabel("Event rank (0 = oldest, top -> bottom)")
    agree = stats.get("agreement_fraction")
    agree_txt = f"{agree:.3f}" if agree is not None else "n/a"
    ax.set_title(f"{title}\nagreement={agree_txt}, violated pairs={stats.get('violated_pairs')}")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("f_upper - f_lower (doubled; blue = agrees with order)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_ranked_vs_scaled(events: pd.DataFrame, ranked_position: np.ndarray,
                          scaled_position: np.ndarray, scaled_rank_position: np.ndarray,
                          kendall: int, path: Path, title: str) -> None:
    df = events.copy()
    df["ranked_position"] = ranked_position
    df["scaled_position"] = scaled_position
    df["scaled_rank"] = scaled_rank_position
    df["shift"] = scaled_rank_position - ranked_position
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))
    ax = axes[0]
    for typ, color in (("FAD", PAL_AZURE), ("LAD", PAL_ORANGE)):
        sub = df[df["event_type"] == typ]
        ax.scatter(sub["ranked_position"], sub["scaled_position"], s=10, alpha=0.6,
                   color=color, label=typ, edgecolor="none")
    ax.set_xlabel("Ranked optimum sequence position (oldest -> youngest)")
    ax.set_ylabel("Scaled position (probit units)")
    ax.set_title("Ranked vs scaled event position")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2, lw=0.5)

    ax = axes[1]
    bins = int(max(10, min(60, len(df) // 6)))
    ax.hist(df["shift"], bins=bins, color=PAL_FOAM, edgecolor=PAL_AZURE, lw=0.4)
    ax.axvline(0, color=PAL_INK, lw=0.8)
    ax.set_xlabel("Scaled rank - ranked rank")
    ax.set_ylabel("Number of events")
    ax.set_title(f"Rank displacement (pair inversions={kendall}, max |shift|={int(np.max(np.abs(df['shift'])))})")
    ax.grid(alpha=0.2, lw=0.5)
    fig.suptitle(title, fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_ranking_convergence(agreement_curve: list[float], final_agreement: float | None,
                             path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 3.2))
    xs = np.arange(0, len(agreement_curve))
    ax.plot(xs, agreement_curve, color=PAL_AZURE, lw=1.3, marker="o", ms=3)
    ax.set_xlabel("Insertion move")
    ax.set_ylabel("Pairwise agreement fraction")
    if final_agreement is not None:
        ax.axhline(final_agreement, color=PAL_CORAL, ls="--", lw=0.9,
                   label=f"final={final_agreement:.4f}")
        ax.legend(frameon=False)
    ax.set_title(title)
    ax.grid(alpha=0.2, lw=0.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_taxon_ranges_rasc(taxa: pd.DataFrame, path: Path, title: str, max_taxa: int = 140) -> None:
    df = taxa[np.isfinite(taxa["scaled_FAD_position"].to_numpy(dtype=float))
              & np.isfinite(taxa["scaled_LAD_position"].to_numpy(dtype=float))].copy()
    df = df.sort_values(["scaled_FAD_position", "scaled_LAD_position", "taxon"]).reset_index(drop=True)
    if len(df) > max_taxa:
        idx = np.unique(np.linspace(0, len(df) - 1, max_taxa).round().astype(int))
        df = df.iloc[idx].reset_index(drop=True)
    h = max(8.0, 0.075 * len(df) + 2.0)
    fig, ax = plt.subplots(figsize=(10.5, h))
    for yi, r in df.iterrows():
        ax.plot([r["scaled_FAD_position"], r["scaled_LAD_position"]], [yi, yi],
                color=PAL_AZURE, lw=0.8, alpha=0.8)
        ax.scatter([r["scaled_FAD_position"], r["scaled_LAD_position"]], [yi, yi],
                   s=5, color=PAL_DEEP, zorder=3)
    step = max(1, len(df) // 40)
    ticks = list(range(0, len(df), step))
    ax.set_yticks(ticks)
    ax.set_yticklabels([df.loc[i, "taxon"] for i in ticks], fontsize=5.5, fontstyle="italic")
    ax.set_xlabel("RASC scaled event position (probit units, older -> younger)")
    ax.set_ylabel("Taxon (sorted by scaled FAD position)")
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
