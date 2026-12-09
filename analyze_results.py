#!/usr/bin/env python3
"""Turn raw measurements into summary tables, statistics and figures.

    python analyze_results.py                    # uses results/raw
    python analyze_results.py --results results --quick   # uses results/raw_quick

Outputs (all under --results):
    summary/*.csv      mean and std of every metric (E1, E2, E3)
    stats/*.csv|txt    Friedman + Wilcoxon-Holm tests, empirical exponents,
                       energy-ranking sensitivity
    tables/*.tex       LaTeX tables used by the paper (\\input{...})
    figures/*.pdf|png  scaling curves, E = P*T plot, trade-off plots, profile, threads
    tables/numbers.tex LaTeX macros with the key numbers quoted in the text
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from aibench import config  # noqa: E402

MODELS = config.MODELS
# categorical palette (validated: adjacent CVD dE >= 11.8, normal-vision dE >= 20.5)
COLORS = {"LR": "#257de0", "KNN": "#f47230", "SVM": "#00b894",
          "DT": "#f2a600", "RF": "#ee7fac", "HGB": "#008a17"}
MARKERS = {"LR": "o", "KNN": "s", "SVM": "^", "DT": "D", "RF": "v", "HGB": "P"}
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "lines.linewidth": 1.4,
    "lines.markersize": 4,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load(raw_dir: str) -> pd.DataFrame:
    frames = []
    for exp in ("main", "scaling", "threads"):
        p = os.path.join(raw_dir, f"{exp}.jsonl")
        if os.path.isfile(p) and os.path.getsize(p) > 0:
            frames.append(pd.read_json(p, lines=True))
    if not frames:
        sys.exit(f"no raw results in {raw_dir}")
    df = pd.concat(frames, ignore_index=True)
    df["model_MB"] = df["model_bytes"] / 2**20
    df["fit_energy_mWh"] = df["fit_energy_J"] / 3.6
    df["ram_share_fit"] = df["fit_ram_energy_J"] / df["fit_energy_J"]
    df["ram_share_pred"] = df["pred_ram_energy_J"] / df["pred_energy_J"]
    df["model"] = pd.Categorical(df["model"], categories=MODELS, ordered=True)
    return df


SUMMARY_COLS = [
    "fit_time_s", "pred_time_s", "pred_latency_us", "fit_cpu_s", "pred_cpu_s",
    "fit_util_cores", "pred_util_cores", "fit_dpeak_MB", "pred_dpeak_MB",
    "fit_peak_rss_MB", "pred_peak_rss_MB", "fit_base_rss_MB", "model_MB",
    "fit_energy_J", "fit_cpu_energy_J", "fit_ram_energy_J", "pred_energy_J",
    "pred_cpu_energy_J", "pred_ram_energy_J", "pred_energy_uJ_per_sample",
    "fit_p_avg_W", "pred_p_avg_W", "fit_co2_mg", "pred_co2_mg",
    "ram_share_fit", "ram_share_pred", "fit_batch_k", "pred_batch_k",
    "accuracy", "precision", "recall", "f1", "roc_auc",
    "n_stored", "n_sv", "n_nodes", "n_leaves", "depth", "n_iter",
]


def summarise(df: pd.DataFrame, keys) -> pd.DataFrame:
    cols = [c for c in SUMMARY_COLS if c in df.columns]
    g = df.groupby(keys, observed=True)[cols]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std"))
    out["reps"] = g.size()
    return out.reset_index()


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (m - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def paired_tests(main: pd.DataFrame, metrics):
    """Friedman omnibus + pairwise Wilcoxon signed-rank (Holm) per metric.

    Blocks = repetitions (same seed, same data for all models)."""
    rows, pairs_rows = [], []
    for met in metrics:
        wide = main.pivot_table(index="rep", columns="model", values=met, observed=True)[MODELS]
        wide = wide.dropna()
        if len(wide) < 3:
            continue
        fr = stats.friedmanchisquare(*[wide[m].values for m in MODELS])
        rows.append({"metric": met, "blocks": len(wide), "friedman_chi2": fr.statistic,
                     "friedman_p": fr.pvalue})
        ps, recs = [], []
        for a, b in itertools.combinations(MODELS, 2):
            dif = wide[a].values - wide[b].values
            if np.allclose(dif, 0):
                p, rbc = 1.0, 0.0
            else:
                res = stats.wilcoxon(wide[a].values, wide[b].values, zero_method="wilcox",
                                     alternative="two-sided", method="auto")
                p = res.pvalue
                nz = dif[dif != 0]
                ranks = stats.rankdata(np.abs(nz))
                rbc = (ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum()
            ps.append(p)
            recs.append({"metric": met, "A": a, "B": b, "median_A": np.median(wide[a]),
                         "median_B": np.median(wide[b]), "p_raw": p, "rank_biserial": rbc})
        for r, pa in zip(recs, holm(ps)):
            r["p_holm"] = pa
            r["significant"] = pa < 0.05
            pairs_rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(pairs_rows)


def exponent(n, y):
    """OLS slope of log10(y) on log10(n) with 95% CI (rep-level points)."""
    n, y = np.asarray(n, float), np.asarray(y, float)
    ok = (y > 0) & np.isfinite(y)
    n, y = n[ok], y[ok]
    if len(np.unique(n)) < 3:
        return dict(b=np.nan, lo=np.nan, hi=np.nan, r2=np.nan, k=len(n))
    res = stats.linregress(np.log10(n), np.log10(y))
    t = stats.t.ppf(0.975, len(n) - 2)
    return dict(b=res.slope, lo=res.slope - t * res.stderr, hi=res.slope + t * res.stderr,
                r2=res.rvalue ** 2, k=len(n))


EXP_METRICS = {
    "fit_time_s": "training time",
    "pred_time_s": "inference time",
    "fit_energy_J": "training energy",
    "pred_energy_J": "inference energy",
    "fit_dpeak_MB": "training peak RAM",
    "pred_dpeak_MB": "inference peak RAM",
    "model_bytes": "model size",
    "n_stored": "stored values",
    "n_sv": "support vectors",
    "n_nodes": "tree nodes",
    "n_iter": "LR iterations",
    "depth": "tree depth",
    "fit_cpu_s": "training CPU time",
}


def exponents(sc: pd.DataFrame, n_upper: int) -> pd.DataFrame:
    rows = []
    for m in MODELS:
        d = sc[sc["model"] == m]
        for met in EXP_METRICS:
            if met not in d.columns or d[met].isna().all():
                continue
            # memory increments below 1 MB are dominated by allocator noise
            if met.endswith("dpeak_MB") and d[met].median() < 1.0:
                continue
            for rng, nmin in (("all", 0), ("upper", n_upper)):
                dd = d[d["n_train"] >= nmin]
                e = exponent(dd["n_train"], dd[met])
                rows.append({"model": m, "metric": met, "range": rng, **e})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def fmt(x, sig=3):
    """Compact number with `sig` significant digits (no scientific notation for tables)."""
    if x is None or not np.isfinite(x):
        return "--"
    if x == 0:
        return "0"
    mag = int(np.floor(np.log10(abs(x))))
    dec = max(0, sig - 1 - mag)
    s = f"{x:.{dec}f}"
    if abs(x) >= 1e4:
        s = f"{x:,.0f}".replace(",", "{,}")
    return s


def pm(mean, std, sig=3):
    """'mean +- std' with the std rounded to the same decimals as the mean."""
    if not np.isfinite(mean):
        return "--"
    if mean == 0:
        return "0"
    mag = int(np.floor(np.log10(abs(mean))))
    dec = min(4, max(0, sig - 1 - mag))
    if not np.isfinite(std):
        return f"{mean:.{dec}f}"
    return f"{mean:.{dec}f}$\\pm${std:.{dec}f}"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _save(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, name + ".pdf"))
    fig.savefig(os.path.join(outdir, name + ".png"), dpi=220)
    plt.close(fig)


def fig_scaling(scs: pd.DataFrame, outdir: str):
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    panels = [
        ("fit_time_s", "(a) Training time (s)", "log"),
        ("pred_time_s", "(b) Inference time (s)", "log"),
        ("fit_energy_J", "(c) Training energy (J)", "log"),
        ("pred_energy_uJ_per_sample", "(d) Inference energy (µJ/window)", "log"),
        ("fit_dpeak_MB", "(e) Training ΔRAM (MB)", "linear"),
        ("pred_dpeak_MB", "(f) Inference ΔRAM (MB)", "linear"),
        ("model_MB", "(g) Model size (MB)", "log"),
        ("f1", "(h) Macro F1", "linear"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.6))
    for ax, (met, label, yscale) in zip(axes.flat, panels):
        for m in MODELS:
            d = scs[scs["model"] == m].sort_values("n_train")
            ax.errorbar(d["n_train"], d[f"{met}_mean"], yerr=d[f"{met}_std"],
                        color=COLORS[m], marker=MARKERS[m], ms=3.0, lw=1.1,
                        capsize=0, elinewidth=0.8, label=m)
        ax.set_xscale("log")
        ax.set_yscale(yscale)
        ax.set_title(label, loc="left", color=INK)
        ax.xaxis.set_major_locator(FixedLocator([500, 1000, 2000, 4000, 7352]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticklabels(["500", "1k", "2k", "4k", "7.4k"])
        if yscale == "log":
            ax.yaxis.set_minor_formatter(NullFormatter())
    for ax in axes[1]:
        ax.set_xlabel("Training-set size $n$")
    handles = [Line2D([], [], color=COLORS[m], marker=MARKERS[m], lw=1.1, ms=3.5, label=m) for m in MODELS]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 1.04), handlelength=1.8, columnspacing=1.4)
    fig.tight_layout(h_pad=0.8, w_pad=0.5)
    _save(fig, outdir, "fig_scaling")


def fig_energy_time(df: pd.DataFrame, outdir: str):
    """E vs T for every measured operation: points lie on lines of constant P_avg."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.05), gridspec_kw={"width_ratios": [1.25, 1]})
    d = df[df["exp"].isin(["main", "scaling"])]
    for m in MODELS:
        dm = d[d["model"] == m]
        ax.scatter(dm["fit_time_s"], dm["fit_energy_J"], s=9, marker=MARKERS[m],
                   facecolor=COLORS[m], edgecolor="white", linewidth=0.3, label=f"{m}", zorder=3)
        ax.scatter(dm["pred_time_s"], dm["pred_energy_J"], s=9, marker=MARKERS[m],
                   facecolor="none", edgecolor=COLORS[m], linewidth=0.6, zorder=3)
    tmin = 0.5 * np.nanmin(np.concatenate([d["fit_time_s"], d["pred_time_s"]]))
    tmax = 2.0 * np.nanmax(np.concatenate([d["fit_time_s"], d["pred_time_s"]]))
    t = np.logspace(np.log10(tmin), np.log10(tmax), 50)
    pmin = np.nanmin(np.concatenate([d["fit_p_avg_W"], d["pred_p_avg_W"]]))
    pmax = np.nanmax(np.concatenate([d["fit_p_avg_W"], d["pred_p_avg_W"]]))
    ax.fill_between(t, pmin * t, pmax * t, color="#cce3fd", lw=0, zorder=1)
    ax.text(t[3], pmax * t[3] * 6, f"band: $\\bar{{P}}$ = {pmin:.0f}–{pmax:.0f} W",
            fontsize=6, color=INK2, va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Time per operation $T$ (s)")
    ax.set_ylabel("Energy per operation $E$ (J)")
    ax.set_title("(a) Energy vs. time; fit = filled, predict = hollow", loc="left")
    handles = [Line2D([], [], color=COLORS[m], marker=MARKERS[m], lw=0, ms=3.8, label=m) for m in MODELS]
    ax.legend(handles=handles, loc="lower right", ncol=2, frameon=False, handletextpad=0.2)

    # (b) average power vs CPU utilisation
    for m in MODELS:
        dm = d[d["model"] == m]
        ax2.scatter(dm["fit_util_cores"], dm["fit_p_avg_W"], s=9, marker=MARKERS[m],
                    facecolor=COLORS[m], edgecolor="white", linewidth=0.3, zorder=3)
        ax2.scatter(dm["pred_util_cores"], dm["pred_p_avg_W"], s=9, marker=MARKERS[m],
                    facecolor="none", edgecolor=COLORS[m], linewidth=0.6, zorder=3)
    u = np.linspace(0, 2.1, 10)
    x = np.concatenate([d["fit_util_cores"], d["pred_util_cores"]])
    y = np.concatenate([d["fit_p_avg_W"], d["pred_p_avg_W"]])
    ok = np.isfinite(x) & np.isfinite(y)
    fit = stats.linregress(x[ok], y[ok])
    ax2.plot(u, fit.intercept + fit.slope * u, color=INK2, lw=0.8, zorder=2)
    ax2.text(0.05, fit.intercept + fit.slope * 1.95, f"$\\bar{{P}}$ = {fit.intercept:.1f} + {fit.slope:.2f}$u$  (R²={fit.rvalue**2:.3f})",
             fontsize=6, color=INK2, va="bottom")
    ax2.set_xlabel("CPU utilisation $u$ = CPU time / wall time (cores)")
    ax2.set_ylabel("Average power $\\bar{P}$ (W)")
    ax2.set_title("(b) Power follows CPU utilisation", loc="left")
    ax2.set_xlim(0, 2.15)
    fig.tight_layout(w_pad=1.2)
    _save(fig, outdir, "fig_energy_time")
    return {"intercept": fit.intercept, "slope": fit.slope, "r2": fit.rvalue ** 2}


def pareto_front(x, y):
    """Indices of points not dominated (lower x better, higher y better)."""
    idx = []
    for i in range(len(x)):
        dominated = any((x[j] <= x[i] and y[j] >= y[i]) and (x[j] < x[i] or y[j] > y[i])
                        for j in range(len(x)))
        if not dominated:
            idx.append(i)
    return idx


def _place_labels(ax, xs, ys, names, weights):
    """Direct labels with a tiny collision-avoidance search (display coordinates)."""
    fig = ax.figure
    fig.canvas.draw()
    pts = ax.transData.transform(np.column_stack([xs, ys]))
    cands = [(5, 3), (5, -9), (-6, 4), (-6, -9), (5, 9), (-6, 10), (0, -13), (0, 8)]
    placed = []
    for i, name in enumerate(names):
        w, h = 6.0 * len(name) + 2, 9.0          # rough label box in points
        best = None
        for dx, dy in cands:
            x0 = pts[i, 0] + dx * fig.dpi / 72 - (w * fig.dpi / 72 if dx < 0 else 0)
            y0 = pts[i, 1] + dy * fig.dpi / 72
            box = (x0, y0, x0 + w * fig.dpi / 72, y0 + h * fig.dpi / 72)
            hit = any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in placed)
            hit = hit or any(box[0] - 3 < p[0] < box[2] + 3 and box[1] - 3 < p[1] < box[3] + 3
                             for j, p in enumerate(pts) if j != i)
            if not hit:
                best = (dx, dy, box)
                break
        if best is None:
            dx, dy = cands[0]
            best = (dx, dy, (0, 0, 0, 0))
        placed.append(best[2])
        ax.annotate(name, (xs[i], ys[i]), xytext=(best[0], best[1]), textcoords="offset points",
                    ha="right" if best[0] < 0 else "left", fontsize=6.5, color=INK,
                    fontweight=weights[i])


def fig_tradeoff(ms: pd.DataFrame, outdir: str):
    panels = [
        ("fit_energy_J", "Training energy (J)"),
        ("pred_energy_uJ_per_sample", "Inference energy (µJ/window)"),
        ("model_MB", "Model size (MB)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.95), sharey=True)
    ms = ms.set_index("model").loc[MODELS].reset_index()
    for k, (ax, (met, label)) in enumerate(zip(axes, panels)):
        x = ms[f"{met}_mean"].values
        y = ms["f1_mean"].values
        front = sorted(pareto_front(x, y), key=lambda i: x[i])
        ax.step(x[front], y[front], where="post", color=INK2, lw=0.8, zorder=1)
        for i, m in enumerate(ms["model"]):
            ax.errorbar(x[i], y[i], xerr=ms[f"{met}_std"].values[i], yerr=ms["f1_std"].values[i],
                        fmt=MARKERS[m], color=COLORS[m], ms=5, mec="white", mew=0.5,
                        elinewidth=0.8, capsize=0, zorder=3)
        ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.margins(x=0.3, y=0.12)
        ax.set_title(f"({'abc'[k]})", loc="left")
        _place_labels(ax, x, y, list(ms["model"]), ["bold" if i in front else "normal" for i in range(len(x))])
    axes[0].set_ylabel("Macro F1")
    fig.tight_layout(w_pad=0.8)
    _save(fig, outdir, "fig_tradeoff")
    return {met: [ms["model"].iloc[i] for i in pareto_front(ms[f"{met}_mean"].values, ms["f1_mean"].values)]
            for met, _ in panels}


def fig_profile(ms: pd.DataFrame, outdir: str):
    """Time-Space-Energy-Performance profile: rank 1 (best) .. 6 (worst) per criterion."""
    crit = [
        ("fit_time_s", "Train\ntime"), ("pred_time_s", "Infer.\ntime"),
        ("fit_dpeak_MB", "Train\nRAM"), ("pred_dpeak_MB", "Infer.\nRAM"),
        ("model_MB", "Model\nsize"), ("fit_energy_J", "Train\nenergy"),
        ("pred_energy_J", "Infer.\nenergy"), ("f1", "Macro\nF1"),
    ]
    ms = ms.set_index("model").loc[MODELS]
    ranks = pd.DataFrame(index=MODELS)
    norm = pd.DataFrame(index=MODELS)
    for met, lab in crit:
        v = ms[f"{met}_mean"].astype(float)
        better_high = met == "f1"
        ranks[lab] = v.rank(ascending=not better_high, method="min").astype(int)
        lv = -v if better_high else v
        if met != "f1":
            lv = np.log10(v.clip(lower=1e-6))
        norm[lab] = (lv - lv.min()) / (lv.max() - lv.min() + 1e-12)
    fig, ax = plt.subplots(figsize=(3.45, 2.2))
    ax.imshow(norm.values, cmap="Blues", vmin=-0.15, vmax=1.0, aspect="auto")
    for i in range(len(MODELS)):
        for j in range(len(crit)):
            val = norm.values[i, j]
            ax.text(j, i, str(ranks.values[i, j]), ha="center", va="center", fontsize=6.5,
                    color="white" if val > 0.6 else INK)
    ax.set_xticks(range(len(crit)))
    ax.set_xticklabels(norm.columns, fontsize=6)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels(MODELS)
    mean_rank = ranks.mean(axis=1)
    ax.text(len(crit) - 0.35, -0.75, "Mean\nrank", ha="left", va="bottom", fontsize=6, color=INK2)
    for i, m in enumerate(MODELS):
        ax.text(len(crit) - 0.35, i, f"{mean_rank[m]:.2f}", ha="left", va="center", fontsize=6.5,
                color=INK, fontweight="bold" if mean_rank[m] == mean_rank.min() else "normal")
    ax.set_xlim(-0.5, len(crit) - 0.5)
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Rank per criterion (1 = best); darker = worse", loc="left", fontsize=6.8)
    fig.tight_layout()
    _save(fig, outdir, "fig_profile")
    ranks["mean_rank"] = ranks.mean(axis=1)
    return ranks


def fig_threads(ts: pd.DataFrame, outdir: str):
    from matplotlib.ticker import FixedLocator, NullLocator
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.0), sharey=True)
    x = np.arange(len(ts))
    w = 0.36
    for ax, phase, title in ((axes[0], "fit", "(a) Training"), (axes[1], "pred", "(b) Inference")):
        sp, sps = ts[f"{phase}_speedup"].values, ts[f"{phase}_speedup_std"].values
        er, ers = ts[f"{phase}_energy_ratio"].values, ts[f"{phase}_energy_ratio_std"].values
        # bars start at ratio 1 (no change) so that gains go up and losses go down
        ax.bar(x - w / 2 - 0.02, sp - 1, w, bottom=1, color="#257de0", yerr=sps,
               error_kw=dict(elinewidth=0.7, ecolor=INK2), label="Speed-up $T_1/T_{\\mathrm{all}}$")
        ax.bar(x + w / 2 + 0.02, er - 1, w, bottom=1, color="#f47230", yerr=ers,
               error_kw=dict(elinewidth=0.7, ecolor=INK2), label="Energy ratio $E_{\\mathrm{all}}/E_1$")
        ax.axhline(1.0, color=INK, lw=0.7)
        ax.set_yscale("log", base=2)
        ax.yaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2, 4]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels(["¼", "½", "1", "2", "4"])
        ax.set_xticks(x)
        ax.set_xticklabels(ts["model"], fontsize=6)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Ratio, all cores vs. 1 thread")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
               fontsize=6, bbox_to_anchor=(0.55, 1.07), handlelength=1.0)
    fig.tight_layout(w_pad=0.4)
    _save(fig, outdir, "fig_threads")


# ---------------------------------------------------------------------------
# LaTeX tables
# ---------------------------------------------------------------------------
def tex_main_cost(ms: pd.DataFrame, path: str):
    ms = ms.set_index("model").loc[MODELS]
    lines = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Time} & \multicolumn{3}{c}{Space (MB)} & \multicolumn{3}{c}{Energy} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
        r"Model & Train (s) & Infer. ($\mu$s/w) & Train $\Delta$RAM & Infer. $\Delta$RAM & Model & Train (J) & Infer. ($\mu$J/w) & $\bar{P}_{\mathrm{train}}$ (W) \\",
        r"\midrule",
    ]
    for m, r in ms.iterrows():
        lines.append(" & ".join([
            m,
            pm(r.fit_time_s_mean, r.fit_time_s_std),
            pm(r.pred_latency_us_mean, r.pred_latency_us_std),
            pm(r.fit_dpeak_MB_mean, r.fit_dpeak_MB_std, 2),
            pm(r.pred_dpeak_MB_mean, r.pred_dpeak_MB_std, 2),
            fmt(r.model_MB_mean, 3),
            pm(r.fit_energy_J_mean, r.fit_energy_J_std),
            pm(r.pred_energy_uJ_per_sample_mean, r.pred_energy_uJ_per_sample_std),
            pm(r.fit_p_avg_W_mean, r.fit_p_avg_W_std),
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def tex_main_perf(ms: pd.DataFrame, path: str):
    ms = ms.set_index("model").loc[MODELS]
    cols = ("accuracy", "precision", "recall", "f1", "roc_auc")
    lines = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r"Model & Accuracy & Precision & Recall & F1 & ROC-AUC \\", r"\midrule"]
    best = {c: ms[f"{c}_mean"].max() for c in cols}
    for m, r in ms.iterrows():
        cells = [m]
        for c in cols:
            s_ = f"{r[f'{c}_mean']:.3f}"
            if abs(r[f"{c}_mean"] - best[c]) < 1e-9:
                s_ = r"\textbf{" + s_ + "}"
            cells.append(s_)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return float(np.nanmax([ms[f"{c}_std"].max() for c in cols]))


THEORY = {  # expected local exponent of n (d, K fixed) - see paper Table I
    "LR": ("$1{+}b_I$", "0", "0"),
    "KNN": ("0--1", "1", "1"),
    "SVM": ("$1{+}b_{SV}$", "$b_{SV}$", "$b_{SV}$"),
    "DT": ("$1{+}\\epsilon{+}b_D$", "$b_D$", "$\\le$1"),
    "RF": ("$1{+}\\epsilon{+}b_D$", "$b_D$", "$\\le$1"),
    "HGB": ("$<$1", "0", "0"),
}


def tex_exponents(ex: pd.DataFrame, path: str):
    """Measured growth exponent b (T ~ n^b) with 95% CI half-width, next to theory."""
    def cell(m, met, rng="upper"):
        r = ex[(ex.model == m) & (ex.metric == met) & (ex.range == rng)]
        if r.empty or not np.isfinite(r.b.iloc[0]):
            return "--"
        r = r.iloc[0]
        if not np.isfinite(r.hi - r.lo):           # zero variance, e.g. constant model size
            return f"{abs(r.b):.2f}"
        return f"{r.b:.2f}$\\pm${(r.hi - r.lo) / 2:.2f}"
    lines = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Training time} & \multicolumn{2}{c}{Inference time} & \multicolumn{2}{c}{Model size} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"Model & Th. & Measured & Th. & Measured & Th. & Measured \\", r"\midrule"]
    for m in MODELS:
        th = THEORY[m]
        lines.append(" & ".join([m, th[0], cell(m, "fit_time_s"), th[1],
                                 cell(m, "pred_time_s"), th[2],
                                 cell(m, "model_bytes")]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def tex_threads(ts: pd.DataFrame, path: str):
    def star(p):
        return "$^{*}$" if np.isfinite(p) and p < 0.05 else ""
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r" & \multicolumn{3}{c}{Training} & \multicolumn{3}{c}{Inference} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Model & $u_{\mathrm{all}}$ & $S$ & $E_{\mathrm{all}}/E_1$ & $u_{\mathrm{all}}$ & $S$ & $E_{\mathrm{all}}/E_1$ \\",
             r"\midrule"]
    for _, r in ts.iterrows():
        lines.append(" & ".join([
            r.model,
            f"{r.fit_uall:.2f}", f"{r.fit_speedup:.2f}",
            f"{r.fit_energy_ratio:.2f}" + star(r.get("fit_energy_wilcoxon_p", np.nan)),
            f"{r.pred_uall:.2f}", f"{r.pred_speedup:.2f}",
            f"{r.pred_energy_ratio:.2f}" + star(r.get("pred_energy_wilcoxon_p", np.nan)),
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def tex_system(sysinfo: dict, ds: dict, overhead: dict, path: str):
    pk = sysinfo.get("packages", {})
    ob_versions, archs, others = [], [], []
    for p in sysinfo.get("thread_pools", []):
        if p.get("internal_api") == "openblas":
            v = ".".join((p.get("version") or "").split(".dev")[0].split(".")[:3])
            ob_versions.append(v)
            if p.get("architecture"):
                archs.append(p["architecture"])
        elif p.get("internal_api") == "openmp":
            others.append("GNU OpenMP")
        elif p.get("internal_api"):
            others.append(str(p["internal_api"]))
    parts = []
    if ob_versions:
        arch = f" ({'/'.join(dict.fromkeys(archs))} kernels)" if archs else ""
        parts.append("OpenBLAS " + "/".join(sorted(dict.fromkeys(ob_versions), reverse=True)) + arch)
    blas = ", ".join(parts + list(dict.fromkeys(others)))
    rows = [
        ("CPU", f"{sysinfo['cpu_model']} ({sysinfo['logical_cpus']} vCPU, KVM virtual machine)"
                if sysinfo.get("hypervisor") else f"{sysinfo['cpu_model']} ({sysinfo['logical_cpus']} logical CPUs)"),
        ("RAM", f"{sysinfo['ram_total_GB']:.1f} GB"),
        ("GPU", "none (CPU-only study; no VRAM measured)" if str(sysinfo.get("gpu", "")).startswith("none")
                else "present but not used (CPU-only study)"),
        ("OS", sysinfo.get("os_pretty", sysinfo["os"]) + f" (kernel {sysinfo['os'].split()[-1]})"),
        ("Python", sysinfo["python"]),
        ("Libraries", f"scikit-learn {pk.get('sklearn')}, NumPy {pk.get('numpy')}, SciPy {pk.get('scipy')}, "
                      f"pandas {pk.get('pandas')}"),
        ("Measurement", f"CodeCarbon {pk.get('codecarbon')} (process mode), psutil {pk.get('psutil')}, "
                        f"threadpoolctl {pk.get('threadpoolctl')}"),
        ("Math kernels", blas),
        ("Power counters", "Intel RAPL readable (hardware counters)" if sysinfo.get("rapl_available")
                           else "Intel RAPL not available $\\Rightarrow$ load-based estimation"),
    ]
    lines = [r"\begin{tabular}{@{}lp{6.0cm}@{}}", r"\toprule"]
    for k, v in rows:
        lines.append(f"{k} & {v} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def tex_numbers(macros: dict, path: str):
    with open(path, "w") as fh:
        fh.write("% generated by analyze_results.py - do not edit by hand\n")
        for k, v in macros.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    ap.add_argument("--quick", action="store_true", help="analyse results/raw_quick")
    ap.add_argument("--n-upper", type=int, default=1838,
                    help="smallest n of the 'upper' range used for exponent fits")
    args = ap.parse_args()

    R = args.results
    raw = os.path.join(R, "raw_quick" if args.quick else "raw")
    dirs = {k: os.path.join(R, k) for k in ("summary", "stats", "tables", "figures")}
    for p in dirs.values():
        os.makedirs(p, exist_ok=True)

    df = load(raw)
    main_all = df[df["exp"] == "main"].copy()
    main_df = main_all[main_all["threads"] == 1].copy()     # primary: sequential execution
    multi_df = main_all[main_all["threads"] == 0].copy()    # all cores (library defaults)
    sc_df = df[df["exp"] == "scaling"].copy()

    # ---------------- E1 summary + tests --------------------------------
    ms = summarise(main_df, ["model"])
    ms.to_csv(os.path.join(dirs["summary"], "main_summary_1thread.csv"), index=False)
    ms_multi = summarise(multi_df, ["model"]) if len(multi_df) else pd.DataFrame()
    if len(ms_multi):
        ms_multi.to_csv(os.path.join(dirs["summary"], "main_summary_allcores.csv"), index=False)
    test_metrics = ["fit_time_s", "pred_time_s", "fit_energy_J", "pred_energy_J",
                    "fit_dpeak_MB", "pred_dpeak_MB", "f1"]
    fr, pw = paired_tests(main_df, test_metrics)
    fr.to_csv(os.path.join(dirs["stats"], "friedman.csv"), index=False)
    pw.to_csv(os.path.join(dirs["stats"], "wilcoxon_holm.csv"), index=False)

    # energy ranking sensitivity (Kendall tau between model rankings)
    sens = []
    for cfg, tab in (("1 thread", ms), ("all cores", ms_multi)):
        if not len(tab):
            continue
        for ph in ("fit", "pred"):
            e = tab[f"{ph}_energy_J_mean"].values
            for alt, lab in ((f"{ph}_time_s_mean", "wall time"), (f"{ph}_cpu_s_mean", "CPU time")):
                tau = stats.kendalltau(e, tab[alt].values)
                sens.append({"config": cfg, "phase": ph, "compared_with": lab,
                             "kendall_tau": tau.statistic, "p": tau.pvalue})
    sens = pd.DataFrame(sens)
    sens.to_csv(os.path.join(dirs["stats"], "energy_rank_sensitivity.csv"), index=False)

    # ---------------- E2 scaling (single thread) ----------------------------
    reps_sc = int(sc_df["rep"].max()) + 1 if len(sc_df) else 0
    full_for_scaling = main_df[main_df["rep"] < max(reps_sc, 1)]   # balanced: same reps
    sc_all = pd.concat([sc_df, full_for_scaling], ignore_index=True)
    scs = summarise(sc_all, ["model", "n_train"])
    scs.to_csv(os.path.join(dirs["summary"], "scaling_summary.csv"), index=False)
    ex = exponents(sc_all, args.n_upper)
    ex.to_csv(os.path.join(dirs["stats"], "exponents.csv"), index=False)

    # ---------------- threads: 1 thread vs all cores, paired by repetition ----
    ts_rows = []
    if len(multi_df):
        for m in MODELS:
            one = main_df[main_df["model"] == m].set_index("rep").sort_index()
            allc = multi_df[multi_df["model"] == m].set_index("rep").sort_index()
            common = one.index.intersection(allc.index)
            if len(common) == 0:
                continue
            one, allc = one.loc[common], allc.loc[common]
            row = {"model": m, "pairs": len(common)}
            for ph in ("fit", "pred"):
                sp = one[f"{ph}_time_s"] / allc[f"{ph}_time_s"]
                er = allc[f"{ph}_energy_J"] / one[f"{ph}_energy_J"]
                row.update({
                    f"{ph}_T1": one[f"{ph}_time_s"].mean(), f"{ph}_Tall": allc[f"{ph}_time_s"].mean(),
                    f"{ph}_speedup": sp.mean(), f"{ph}_speedup_std": sp.std(ddof=1),
                    f"{ph}_E1": one[f"{ph}_energy_J"].mean(), f"{ph}_Eall": allc[f"{ph}_energy_J"].mean(),
                    f"{ph}_energy_ratio": er.mean(), f"{ph}_energy_ratio_std": er.std(ddof=1),
                    f"{ph}_P1": one[f"{ph}_p_avg_W"].mean(), f"{ph}_Pall": allc[f"{ph}_p_avg_W"].mean(),
                    f"{ph}_u1": one[f"{ph}_util_cores"].mean(), f"{ph}_uall": allc[f"{ph}_util_cores"].mean(),
                    f"{ph}_RAM1": one[f"{ph}_dpeak_MB"].mean(), f"{ph}_RAMall": allc[f"{ph}_dpeak_MB"].mean(),
                })
                if len(common) >= 6:
                    row[f"{ph}_energy_wilcoxon_p"] = stats.wilcoxon(
                        one[f"{ph}_energy_J"].values, allc[f"{ph}_energy_J"].values).pvalue
                    row[f"{ph}_time_wilcoxon_p"] = stats.wilcoxon(
                        one[f"{ph}_time_s"].values, allc[f"{ph}_time_s"].values).pvalue
            ts_rows.append(row)
    ts = pd.DataFrame(ts_rows)
    if len(ts):
        ts.to_csv(os.path.join(dirs["summary"], "threads_summary.csv"), index=False)

    # ---------------- figures --------------------------------------------
    fig_scaling(scs, dirs["figures"])
    pfit = fig_energy_time(df, dirs["figures"])
    fronts = fig_tradeoff(ms, dirs["figures"])
    ranks = fig_profile(ms, dirs["figures"])
    ranks.to_csv(os.path.join(dirs["stats"], "profile_ranks.csv"))
    if len(ts):
        fig_threads(ts, dirs["figures"])

    # ---------------- tables ---------------------------------------------
    tex_main_cost(ms, os.path.join(dirs["tables"], "tab_main_cost.tex"))
    perf_sd_max = tex_main_perf(ms, os.path.join(dirs["tables"], "tab_main_perf.tex"))
    tex_exponents(ex, os.path.join(dirs["tables"], "tab_exponents.tex"))
    if len(ts):
        tex_threads(ts, os.path.join(dirs["tables"], "tab_threads.tex"))
    with open(os.path.join(R, "system.json")) as fh:
        sysinfo = json.load(fh)
    with open(os.path.join(R, "dataset.json")) as fh:
        ds = json.load(fh)
    overhead = {}
    if os.path.isfile(os.path.join(R, "tracker_overhead.json")):
        with open(os.path.join(R, "tracker_overhead.json")) as fh:
            overhead = json.load(fh)
    tex_system(sysinfo, ds, overhead, os.path.join(dirs["tables"], "tab_system.tex"))

    # ---------------- key numbers for the text -----------------------------
    mi = ms.set_index("model")
    macros = {}
    letters = {"LR": "LR", "KNN": "KNN", "SVM": "SVM", "DT": "DT", "RF": "RF", "HGB": "HGB"}
    for m in MODELS:
        L = letters[m]
        r = mi.loc[m]
        macros[f"F{L}"] = f"{r.f1_mean:.3f}"
        macros[f"Acc{L}"] = f"{100 * r.accuracy_mean:.1f}"
        macros[f"Tfit{L}"] = fmt(r.fit_time_s_mean, 3)
        macros[f"Efit{L}"] = fmt(r.fit_energy_J_mean, 3)
        macros[f"Lat{L}"] = fmt(r.pred_latency_us_mean, 3)
        macros[f"Einf{L}"] = fmt(r.pred_energy_uJ_per_sample_mean, 3)
        macros[f"Pfit{L}"] = f"{r.fit_p_avg_W_mean:.1f}"
        macros[f"RAMfit{L}"] = fmt(r.fit_dpeak_MB_mean, 3)
        macros[f"RAMinf{L}"] = fmt(r.pred_dpeak_MB_mean, 3)
        macros[f"Size{L}"] = fmt(r.model_MB_mean, 3)
        macros[f"COfit{L}"] = fmt(r.fit_co2_mg_mean, 3)
        for met, key in (("fit_time_s", "bFit"), ("pred_time_s", "bInf"), ("model_bytes", "bSize"),
                         ("fit_energy_J", "bEfit"), ("pred_energy_J", "bEinf"), ("n_sv", "bNsv"),
                         ("n_nodes", "bNodes"), ("n_iter", "bIter"), ("fit_dpeak_MB", "bRAM")):
            e = ex[(ex.model == m) & (ex.metric == met) & (ex.range == "upper")]
            if len(e) and np.isfinite(e.b.iloc[0]):
                macros[f"{key}{L}"] = f"{e.b.iloc[0]:.2f}"
                ea = ex[(ex.model == m) & (ex.metric == met) & (ex.range == "all")]
                if len(ea) and np.isfinite(ea.b.iloc[0]):
                    macros[f"{key}All{L}"] = f"{ea.b.iloc[0]:.2f}"
    macros["BaseRSS"] = f"{main_df['fit_base_rss_MB'].median():.0f}"
    macros["PerfSDmax"] = f"{perf_sd_max:.3f}"
    # structure-adjusted predictions of the training exponent (see paper Sec. V-B)
    def bget(m, met, rng="upper"):
        e = ex[(ex.model == m) & (ex.metric == met) & (ex.range == rng)]
        return float(e.b.iloc[0]) if len(e) else float("nan")
    up = sc_all[sc_all["n_train"] >= args.n_upper]["n_train"]
    eps = 1.0 / np.log(np.exp(np.log(up).mean()))          # 1/ln(n) at the geometric mean n
    macros["EpsLogN"] = f"{eps:.2f}"
    pred = {"LR": 1 + bget("LR", "n_iter"), "SVM": 1 + bget("SVM", "n_sv"),
            "DT": 1 + eps + bget("DT", "depth"), "RF": 1 + eps + bget("RF", "depth")}
    for m, v in pred.items():
        macros[f"PredbFit{m}"] = f"{v:.2f}"
    for m in ("DT", "RF"):
        macros[f"bDepth{m}"] = f"{bget(m, 'depth'):.2f}"
        macros[f"bDepthLo{m}"] = f"{ex[(ex.model == m) & (ex.metric == 'depth') & (ex.range == 'upper')].lo.iloc[0]:.2f}"
    for m in MODELS:
        e = ex[(ex.model == m) & (ex.metric == "fit_time_s") & (ex.range == "upper")]
        if len(e):
            macros[f"bFitCI{m}"] = f"{(e.hi.iloc[0] - e.lo.iloc[0]) / 2:.2f}"
        e = ex[(ex.model == m) & (ex.metric == "pred_time_s") & (ex.range == "upper")]
        if len(e):
            macros[f"bInfCI{m}"] = f"{(e.hi.iloc[0] - e.lo.iloc[0]) / 2:.2f}"
    dmin = sc_all.groupby(["model", "n_train"], observed=True)["depth"].mean()
    macros["DepthDTmin"] = f"{dmin.loc[('DT', sc_all.n_train.min())]:.0f}"
    macros["DepthDTmax"] = f"{dmin.loc[('DT', sc_all.n_train.max())]:.0f}"
    macros["NsvSVMmin"] = f"{sc_all[(sc_all.model == 'SVM') & (sc_all.n_train == sc_all.n_train.min())]['n_sv'].mean():.0f}"
    macros["FKNNmin"] = f"{sc_all[(sc_all.model == 'KNN') & (sc_all.n_train == sc_all.n_train.min())]['f1'].mean():.3f}"
    macros["FLRmin"] = f"{sc_all[(sc_all.model == 'LR') & (sc_all.n_train == sc_all.n_train.min())]['f1'].mean():.3f}"
    macros["FSVMmin"] = f"{sc_all[(sc_all.model == 'SVM') & (sc_all.n_train == sc_all.n_train.min())]['f1'].mean():.3f}"
    macros["FHGBmin"] = f"{sc_all[(sc_all.model == 'HGB') & (sc_all.n_train == sc_all.n_train.min())]['f1'].mean():.3f}"
    macros["TfitHGBmin"] = fmt(sc_all[(sc_all.model == "HGB") & (sc_all.n_train == sc_all.n_train.min())]["fit_time_s"].mean(), 3)
    for m in MODELS:
        r = mi.loc[m]
        macros[f"AUC{m}"] = f"{r.roc_auc_mean:.3f}"
        macros[f"Tinf{m}"] = fmt(1e3 * r.pred_time_s_mean, 3)          # ms for the whole test set
        macros[f"Uinf{m}"] = f"{r.pred_util_cores_mean:.2f}"
        macros[f"Ufit{m}"] = f"{r.fit_util_cores_mean:.2f}"
    def ratio(a, b, col, digits=0):
        v = mi.loc[a, col] / mi.loc[b, col]
        return f"{v:,.{digits}f}".replace(",", "{,}")
    macros["RatioEinfSVMLR"] = ratio("SVM", "LR", "pred_energy_uJ_per_sample_mean")
    macros["RatioEinfKNNLR"] = ratio("KNN", "LR", "pred_energy_uJ_per_sample_mean")
    macros["RatioSizeSVMLR"] = ratio("SVM", "LR", "model_MB_mean")
    macros["RatioSizeKNNLR"] = ratio("KNN", "LR", "model_MB_mean")
    macros["RatioEfitHGBLR"] = ratio("HGB", "LR", "fit_energy_J_mean")
    macros["RatioEfitLRKNN"] = ratio("LR", "KNN", "fit_energy_J_mean")
    macros["RatioTfitHGBKNN"] = ratio("HGB", "KNN", "fit_time_s_mean")
    macros["RatioEinfRFDT"] = ratio("RF", "DT", "pred_energy_uJ_per_sample_mean")
    macros["RatioEinfHGBDT"] = ratio("HGB", "DT", "pred_energy_uJ_per_sample_mean")
    macros["PminW"] = f"{min(df['fit_p_avg_W'].min(), df['pred_p_avg_W'].min()):.1f}"
    macros["PmaxW"] = f"{max(df['fit_p_avg_W'].max(), df['pred_p_avg_W'].max()):.1f}"
    cvs = pd.concat([main_df.groupby("model", observed=True)[c].std() / main_df.groupby("model", observed=True)[c].mean()
                     for c in ("fit_time_s", "pred_time_s")])
    macros["CVmaxPct"] = f"{100 * cvs.max():.0f}"
    macros["CVminPct"] = f"{100 * cvs.min():.0f}"
    macros["CVmedPct"] = f"{100 * cvs.median():.0f}"
    # continuous monitoring of one user: a new 2.56 s window every 1.28 s (50 % overlap)
    windows_per_year = 365 * 24 * 3600 / 1.28
    macros["WindowsYearM"] = f"{windows_per_year / 1e6:.1f}"
    for m in MODELS:
        wh = mi.loc[m, "pred_energy_uJ_per_sample_mean"] * 1e-6 * windows_per_year / 3600
        macros[f"YearWh{m}"] = fmt(wh, 2)
    if "n_iter_mean" in mi.columns:
        macros["IterLR"] = f"{mi.loc['LR', 'n_iter_mean']:.0f}"
    if "depth_mean" in mi.columns:
        macros["DepthDT"] = f"{mi.loc['DT', 'depth_mean']:.0f}"
        macros["DepthRF"] = f"{mi.loc['RF', 'depth_mean']:.1f}"
    if "n_nodes_mean" in mi.columns:
        macros["NodesDT"] = f"{mi.loc['DT', 'n_nodes_mean']:,.0f}".replace(",", "{,}")
        macros["NodesRF"] = f"{mi.loc['RF', 'n_nodes_mean']:,.0f}".replace(",", "{,}")
        macros["NodesHGB"] = f"{mi.loc['HGB', 'n_nodes_mean']:,.0f}".replace(",", "{,}")
    if "n_sv_mean" in mi.columns:
        macros["NsvSVM"] = f"{mi.loc['SVM', 'n_sv_mean']:,.0f}".replace(",", "{,}")
    macros["Pintercept"] = f"{pfit['intercept']:.1f}"
    macros["Pslope"] = f"{pfit['slope']:.2f}"
    macros["PRsq"] = f"{pfit['r2']:.3f}"
    macros["CIkg"] = f"{main_df['fit_ci_kg_per_kWh'].median():.3f}"
    macros["RepsMain"] = str(int(main_df["rep"].nunique()))
    macros["RepsScaling"] = str(reps_sc)
    macros["NBlocksTotal"] = str(int(df.groupby(["exp", "n_train", "rep", "threads"]).ngroups))
    macros["NRuns"] = str(len(df))
    if overhead:
        macros["OverheadmJ"] = f"{1e3 * overhead['empty_window_energy_J_median']:.0f}"
    for _, r in ts.iterrows() if len(ts) else []:
        macros[f"SpFit{r.model}"] = f"{r.fit_speedup:.2f}"
        macros[f"ErFit{r.model}"] = f"{r.fit_energy_ratio:.2f}"
        macros[f"SpInf{r.model}"] = f"{r.pred_speedup:.2f}"
        macros[f"ErInf{r.model}"] = f"{r.pred_energy_ratio:.2f}"
        macros[f"UallFit{r.model}"] = f"{r.fit_uall:.2f}"
        macros[f"TallFit{r.model}"] = fmt(r.fit_Tall, 3)
        macros[f"EallFit{r.model}"] = fmt(r.fit_Eall, 3)
        macros[f"RAMallFit{r.model}"] = fmt(r.fit_RAMall, 3)
        macros[f"SaveFit{r.model}"] = f"{100 * (1 - r.fit_energy_ratio):.0f}"
        macros[f"SaveInf{r.model}"] = f"{100 * (1 - r.pred_energy_ratio):.0f}"
        macros[f"UallInf{r.model}"] = f"{r.pred_uall:.2f}"
        macros[f"PredErFit{r.model}"] = f"{r.fit_Pall / (r.fit_speedup * r.fit_P1):.2f}"
        macros[f"PallFit{r.model}"] = f"{r.fit_Pall:.1f}"
        macros[f"POneFit{r.model}"] = f"{r.fit_P1:.1f}"
    macros["RamShareFit"] = f"{100 * main_df['ram_share_fit'].mean():.0f}"
    if len(pw):
        macros["SigPairsEfit"] = f"{int(pw[pw.metric == 'fit_energy_J'].significant.sum())}"
        macros["SigPairsEinf"] = f"{int(pw[pw.metric == 'pred_energy_J'].significant.sum())}"
    for _, r in fr.iterrows():
        key = {"fit_time_s": "Tfit", "pred_time_s": "Tinf", "fit_energy_J": "Efit",
               "pred_energy_J": "Einf", "fit_dpeak_MB": "Rfit", "pred_dpeak_MB": "Rinf", "f1": "F"}[r.metric]
        macros[f"Fried{key}Chi"] = f"{r.friedman_chi2:.1f}"
        macros[f"Fried{key}P"] = f"{r.friedman_p:.1e}".replace("e-0", "e-").replace("e-", "\\times10^{-") + "}"
    tex_numbers(macros, os.path.join(dirs["tables"], "numbers.tex"))
    with open(os.path.join(dirs["stats"], "key_numbers.json"), "w") as fh:
        json.dump({"macros": macros, "pareto": fronts, "power_fit": pfit,
                   "energy_rank_sensitivity": sens.to_dict(orient="records")}, fh, indent=2)

    # ---------------- console report ---------------------------------------
    pd.set_option("display.width", 200)
    print(ms[["model", "fit_time_s_mean", "pred_time_s_mean", "fit_dpeak_MB_mean", "pred_dpeak_MB_mean",
              "model_MB_mean", "fit_energy_J_mean", "pred_energy_J_mean", "fit_p_avg_W_mean",
              "f1_mean"]].round(4).to_string(index=False))
    print("\nFriedman:\n", fr.round(5).to_string(index=False))
    print("\nExponents (upper range):")
    print(ex[ex.range == "upper"].pivot_table(index="model", columns="metric", values="b", observed=True).round(2))
    if len(ts):
        print("\nThreads:\n", ts[["model", "fit_speedup", "fit_energy_ratio", "pred_speedup", "pred_energy_ratio"]].round(3))
    print("\nPareto:", fronts)
    print("Power fit:", pfit)
    print("\nEnergy ranking sensitivity:\n", sens.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
