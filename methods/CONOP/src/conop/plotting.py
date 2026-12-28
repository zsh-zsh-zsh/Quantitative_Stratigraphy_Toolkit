"""Publication-style diagnostic figures for the CONOP example runs."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

PAL_INK = "#1B1D3A"
PAL_LIMESTONE = "#8E888E"
PAL_FOAM = "#D8DFEE"
PAL_GOLD = "#F4C14A"
PAL_ORANGE = "#F28A4B"
PAL_CORAL = "#E4614F"
PAL_PLUM = "#8B74A6"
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


def _italic_taxon(name: str) -> str:
    text = str(name).strip().replace("\\", "").replace("$", "")
    text = text.replace("-", r"\text{-}")
    return rf"$\mathit{{{text.replace(' ', r'\ ')}}}$"


def plot_convergence(traces: pd.DataFrame, chains: pd.DataFrame, best_cost: float,
                     path: Path, title: str) -> None:
    path = Path(path)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2),
                             gridspec_kw={"width_ratios": [1.7, 1.0]})
    ax = axes[0]
    # highlight the chain that produced the best anneal cost
    best_chain = chains.sort_values("best_cost").iloc[0]["chain_id"]
    for cid, sub in traces.groupby("chain_id"):
        sub = sub.sort_values("iter")
        is_best = cid == best_chain
        ax.plot(sub["iter"], sub["best_cost"],
                color=PAL_CORAL if is_best else (PAL_CYAN if sub["phase"].iloc[0] == "initial" else PAL_PLUM),
                lw=1.8 if is_best else 0.7, alpha=1.0 if is_best else 0.35,
                zorder=5 if is_best else 1)
    ax.axhline(best_cost, color=PAL_INK, ls="--", lw=0.9, alpha=0.8)
    ax.text(0.99, best_cost, f" best {best_cost:g}", transform=ax.get_yaxis_transform(),
            va="bottom", ha="right", fontsize=8)
    ax.set_xlabel("Annealing iteration")
    ax.set_ylabel("Best misfit (range-extension levels)")
    ax.set_title("Annealing convergence (best-so-far per chain)")
    handles = [
        Line2D([], [], color=PAL_CYAN, lw=1.2, label="initial chains"),
        Line2D([], [], color=PAL_PLUM, lw=1.2, label="refinement chains"),
        Line2D([], [], color=PAL_CORAL, lw=1.8, label="best chain"),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper right")
    ax.grid(alpha=0.2, lw=0.5)

    ax = axes[1]
    for phase, color in [("initial", PAL_CYAN), ("refine", PAL_PLUM)]:
        vals = chains.loc[chains["phase"] == phase, "best_cost"].to_numpy(dtype=float)
        if len(vals):
            ax.hist(vals, bins=10, color=color, alpha=0.55, label=f"{phase} (n={len(vals)})")
    ax.axvline(best_cost, color=PAL_CORAL, lw=1.4, label="global best")
    ax.set_xlabel("Chain best misfit")
    ax.set_ylabel("Number of chains")
    ax.set_title("Chain-end misfit spread")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2, lw=0.5)
    fig.suptitle(title, fontsize=11, y=1.02)
    fig.savefig(path)
    plt.close(fig)


def plot_random_baseline(baseline: pd.DataFrame, best_cost: float, best_anneal_cost: float,
                         path: Path, title: str) -> None:
    path = Path(path)
    costs = baseline["total_cost"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.hist(costs, bins=30, color=PAL_FOAM, edgecolor=PAL_AZURE, lw=0.5, alpha=0.9)
    ax.axvline(costs.mean(), color=PAL_DEEP, lw=1.2, ls="-",
               label=f"random mean = {costs.mean():.0f}")
    ax.axvline(costs.min(), color=PAL_AZURE, lw=1.2, ls=":",
               label=f"random minimum = {costs.min():.0f}")
    ax.axvline(best_anneal_cost, color=PAL_GOLD, lw=1.4, ls="--",
               label=f"best anneal = {best_anneal_cost:g}")
    ax.axvline(best_cost, color=PAL_CORAL, lw=1.6, ls="-",
               label=f"final best (after polish) = {best_cost:g}")
    ax.set_xlabel("Total misfit (levels)")
    ax.set_ylabel("Random feasible split sequences")
    ax.set_title(title)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(alpha=0.2, lw=0.5)
    fig.savefig(path)
    plt.close(fig)


def plot_fence_diagram(inst, seq, adjusted: pd.DataFrame, path: Path, title: str) -> None:
    """Composite-coordinate fence/range chart of local ranges by section."""
    path = Path(path)
    pos = np.empty(inst.M, dtype=np.int32)
    seq = np.asarray(seq, dtype=np.int32)
    pos[seq] = np.arange(inst.M, dtype=np.int32)
    # map taxon index -> global endpoints
    fad_pos = pos[0::2]
    lad_pos = pos[1::2]
    rng = np.random.default_rng(0)
    M = inst.M
    height = max(9.0, min(22.0, 0.035 * M + 4.0))
    fig, ax = plt.subplots(figsize=(max(8.0, 1.15 * inst.S + 3.0), height))
    for s_idx, sid in enumerate(inst.section_ids):
        sub = adjusted[adjusted["section_index"] == s_idx]
        # deterministic horizontal jitter inside the section column
        jitter = (np.arange(len(sub)) + 0.5) / max(1, len(sub)) - 0.5
        jitter = jitter * 0.72
        xs = s_idx + jitter
        f = fad_pos[sub["taxon_index"].to_numpy()]
        l = lad_pos[sub["taxon_index"].to_numpy()]
        adj_flag = sub["n_endpoints_adjusted"].to_numpy() > 0
        for x, y0, y1, fl in zip(xs, f, l, adj_flag):
            ax.plot([x, x], [y0, y1], color=PAL_ORANGE if fl else PAL_AZURE,
                    lw=0.55, alpha=0.55 if fl else 0.45, zorder=2)
        # mark local observed (unadjusted) range ends? show observed ranks with tick markers
        # Observed local base/top horizon rank in composite terms is approximated by the
        # event's own global position; the fitted range always spans [pos(FAD), pos(LAD)].
        ax.scatter(xs[~adj_flag], np.full((~adj_flag).sum(), M + 1), s=5, color=PAL_AZURE,
                   marker="|", alpha=0.6)
        n_adj = int(sub["n_endpoints_adjusted"].sum())
        n_tot = int(2 * len(sub))
        sid = str(sid)
        sid_label = sid if len(sid) <= 12 else sid[:len(sid) // 2] + "\n" + sid[len(sid) // 2:]
        ax.text(s_idx, M + 0.018 * M, f"{sid_label}\nlocal taxa {len(sub)}\nendpoints adj. {n_adj}/{n_tot}",
                ha="center", va="bottom", fontsize=6.8, color=PAL_INK, linespacing=1.25)
    ax.set_xticks(range(inst.S))
    ax.set_xticklabels([f"S{i + 1}" for i in range(inst.S)])
    ax.set_ylabel("Composite sequence position (0 = oldest)")
    ax.set_ylim(-1, M + 0.105 * M)
    ax.set_xlim(-0.6, inst.S - 0.4)
    ax.set_title(title)
    handles = [
        Line2D([], [], color=PAL_AZURE, lw=1.4, label="local range (no endpoint adjusted)"),
        Line2D([], [], color=PAL_ORANGE, lw=1.4, label="local range (>=1 endpoint extended)"),
    ]
    ax.legend(handles=handles, frameon=False, loc="lower left")
    ax.grid(axis="y", alpha=0.18, lw=0.5)
    fig.savefig(path)
    plt.close(fig)


def plot_best_fit_intervals(inst, profile_summary: pd.DataFrame, profile_consensus: pd.DataFrame,
                            explore_intervals: pd.DataFrame | None,
                            explore_consensus: pd.DataFrame | None,
                            path: Path, title: str) -> None:
    path = Path(path)
    M = inst.M
    order = profile_summary.sort_values(["best_position", "event_id"]).reset_index(drop=True)
    y = np.arange(M)
    height = max(9.0, min(24.0, 0.032 * M + 4.5))
    fig, ax = plt.subplots(figsize=(10.5, height))
    cons_prof = set(profile_consensus["event_id"].astype(int)) if profile_consensus is not None and len(profile_consensus) else set()
    cons_exp = set(explore_consensus["event_id"].astype(int)) if explore_consensus is not None and len(explore_consensus) else set()

    if explore_intervals is not None and len(explore_intervals):
        thr0 = explore_intervals[explore_intervals["threshold"] == explore_intervals["threshold"].min()]
        mp = thr0.set_index("event_id")
        for yi, row in order.iterrows():
            e = int(row["event_id"])
            if e in mp.index:
                lo, hi = int(mp.at[e, "min_pos"]), int(mp.at[e, "max_pos"])
                in_cons = e in cons_exp
                ax.plot([lo, hi], [yi, yi], color=PAL_CORAL if in_cons else PAL_LIMESTONE,
                        lw=2.2 if in_cons else 1.4, solid_capstyle="butt",
                        alpha=0.9 if in_cons else 0.65, zorder=1,
                        label="explored best-fit interval (consensus)" if False else None)
    # one-event profile exact best-fit intervals
    for yi, row in order.iterrows():
        e = int(row["event_id"])
        lo, hi = int(row["profile_best_fit_lo"]), int(row["profile_best_fit_hi"])
        ax.plot([lo, hi], [yi, yi], color=PAL_AZURE, lw=1.0, alpha=0.9, zorder=2)
    ax.scatter(order["best_position"], y, s=7, color=PAL_INK, zorder=3, marker="|")
    ax.set_xlim(-1, M)
    ax.set_ylim(-1, M)
    # label a subset of y ticks so that the axis stays readable
    step = max(1, M // 48)
    tick_idx = list(range(0, M, step))
    labels = [("FAD " if order.loc[i, "event_type"] == "FAD" else "LAD ") +
              _italic_taxon(order.loc[i, "taxon"]) for i in tick_idx]
    ax.set_yticks(tick_idx)
    ax.set_yticklabels(labels, fontsize=6.2)
    ax.set_xlabel("Position in best-fit sequence")
    ax.set_ylabel("Events ordered by best-fit position (oldest at bottom)")
    ax.set_title(title)
    handles = [
        Line2D([], [], color=PAL_LIMESTONE, lw=2.0, label="explored ensemble best-fit interval (non-consensus)"),
        Line2D([], [], color=PAL_CORAL, lw=2.4, label="explored interval, consensus member"),
        Line2D([], [], color=PAL_AZURE, lw=1.2, label="one-event profile best-fit interval (fixed others)"),
        Line2D([], [], color=PAL_INK, marker="|", lw=0, markersize=7, label="best-fit position"),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper left", fontsize=7.5)
    ax.grid(axis="x", alpha=0.2, lw=0.5)
    ax.text(0.995, 0.01,
            f"consensus: profile-based {len(cons_prof)}/{M} events; explored-ensemble {len(cons_exp)}/{M} events",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PAL_FOAM, alpha=0.9))
    fig.savefig(path)
    plt.close(fig)


def plot_relaxed_profiles(inst, profile_full: pd.DataFrame, selected_events: list[int],
                          base_cost: float, path: Path, title: str,
                          ymax_pct: float = 50.0) -> None:
    path = Path(path)
    n = len(selected_events)
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    sel_max = float(profile_full.loc[profile_full["event_id"].isin(selected_events),
                                     "cost_increase_pct"].max())
    ylim_top = min(ymax_pct, max(1.5, np.ceil(sel_max * 1.18 * 10) / 10))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10.5, 2.7 * nrows), squeeze=False)
    for k, e in enumerate(selected_events):
        ax = axes[k // ncols][k % ncols]
        sub = profile_full[profile_full["event_id"] == e].sort_values("position")
        label = f"{'FAD' if e % 2 == 0 else 'LAD'} {_italic_taxon(inst.taxa[e // 2])}"
        ax.plot(sub["position"], sub["cost_increase_pct"], color=PAL_AZURE, lw=1.5)
        ref_lines = []
        for lvl, ls in [(1, ":"), (5, "--"), (10, "-.")]:
            if lvl < ylim_top:
                ax.axhline(lvl, color=PAL_LIMESTONE, lw=0.7, ls=ls)
                ref_lines.append(f"{lvl}%")
        ax.set_xlim(sub["position"].min() - 1, sub["position"].max() + 1)
        ax.set_ylim(-0.02 * ylim_top, ylim_top)
        ax.set_title(f"{label}  (event {e})", fontsize=9)
        ax.set_ylabel("Misfit increase (%)")
        ax.set_xlabel("Sequence position")
        ax.text(0.01, 0.96, " / ".join(ref_lines) + " reference", transform=ax.transAxes,
                fontsize=7, va="top", ha="left", color=PAL_LIMESTONE)
        ax.grid(alpha=0.2, lw=0.5)
    for k in range(n, nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")
    fig.suptitle(title, fontsize=11, y=1.01)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_relaxed_consensus_curve(curve_df: pd.DataFrame, path: Path, title: str) -> None:
    path = Path(path)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    styles = {
        "profile_fixed_other_order": dict(color=PAL_AZURE, marker="o", label="one-event profile intervals"),
        "explored_ensemble": dict(color=PAL_CORAL, marker="s", label="explored ensemble intervals"),
    }
    for basis, sub in curve_df.groupby("basis"):
        sub = sub.sort_values("threshold_pct")
        st = styles.get(basis, dict(label=basis))
        x = sub["threshold_pct"].to_numpy()
        axes[0].plot(x, sub["n_consensus_events"], lw=1.5, ms=4, **st)
        axes[1].plot(x, sub["mean_interval_width"], lw=1.5, ms=4, **st)
    for ax, ylab, ttl in [
        (axes[0], "Events in consensus sequence (max non-overlapping set)", "Consensus resolution vs misfit relaxation"),
        (axes[1], "Mean interval width (positions)", "Mean best-fit / relaxed interval width"),
    ]:
        ax.set_xscale("symlog", linthresh=0.01, linscale=0.8)
        ticks = sorted(set(np.round(curve_df["threshold_pct"].to_numpy(), 4)))
        ticks = [t for t in ticks if t <= max(curve_df["threshold_pct"]) * 1.01]
        if len(ticks) > 9:
            ticks = ticks[::max(1, len(ticks) // 8)]
            if 0.0 not in ticks:
                ticks = [0.0] + ticks
        ax.set_xticks(ticks)
        ax.set_xticklabels([("0" if t == 0 else f"{t:g}") for t in ticks])
        ax.set_xlabel("Allowed misfit increase above best (%)")
        ax.set_ylabel(ylab)
        ax.set_title(ttl)
        ax.grid(alpha=0.2, lw=0.5)
        ax.legend(frameon=False)
    fig.suptitle(title, fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_section_ratings(ratings: pd.DataFrame, path: Path, title: str) -> None:
    path = Path(path)
    df = ratings.sort_values("mean_extension_per_taxon", ascending=True).reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.0, 1.2]})
    y = np.arange(len(df))
    labels = [str(s) for s in df["section_id"]]
    axes[0].barh(y, df["total_extension_cost"], color=PAL_CYAN, edgecolor=PAL_AZURE, lw=0.5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].set_xlabel("Total extension misfit (levels)")
    axes[0].set_title("Section total range-extension misfit")
    for yi, v in zip(y, df["total_extension_cost"]):
        axes[0].text(v, yi, f" {v:.0f}", va="center", ha="left", fontsize=7)
    axes[0].grid(axis="x", alpha=0.2, lw=0.5)

    axes[1].barh(y, df["mean_extension_per_taxon"], color=PAL_GOLD, edgecolor=PAL_ORANGE, lw=0.5)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(labels)
    axes[1].set_xlabel("Mean extension per local taxon (levels)")
    axes[1].set_title("Section rating (lower mean extension = better fit)")
    for yi, v, n in zip(y, df["mean_extension_per_taxon"], df["n_local_taxa"]):
        axes[1].text(v, yi, f" {v:.2f} (n={int(n)})", va="center", ha="left", fontsize=7)
    axes[1].grid(axis="x", alpha=0.2, lw=0.5)
    fig.suptitle(title, fontsize=11, y=1.02)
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
