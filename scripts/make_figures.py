#!/usr/bin/env python
"""Report figures from results that already exist. Nothing is re-run or re-evaluated.

    python scripts/make_figures.py            # your own run: project/results -> project/figures/
    python scripts/make_figures.py --release  # shipped results: results/ -> results/figures/

Reads <results>/*.csv and the per-epoch logs (project/checkpoints/stage*_seed*/ or
results/training_logs/stage*_seed*/); a figure whose inputs are missing is skipped.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if "--release" in sys.argv:
    RES = ROOT / "results"
    CK, FIG = RES / "training_logs", RES / "figures"
else:
    PROJECT = ROOT / "project"
    RES, CK, FIG = PROJECT / "results", PROJECT / "checkpoints", PROJECT / "figures"
SEEDS = (0, 1, 2)
DIST = [4.2, 2.6, 1.0]

# Validated categorical slots (light): blue, orange, aqua. Text stays in text inks.
C = {"zs": "#257de0", "ft": "#f47230", 0: "#257de0", 1: "#f47230", 2: "#00b894"}
MARK = {0: "o", 1: "s", 2: "^"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 1.6, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
COL = 3.5  # IEEE single-column width, inches


def save(fig, name):
    import time
    for attempt in range(5):  # OneDrive briefly locks a PNG while syncing it (OSError 22)
        try:
            fig.savefig(FIG / f"{name}.png")
            break
        except OSError:
            if attempt == 4:
                raise
            time.sleep(1)
    plt.close(fig)
    print("  wrote", FIG / f"{name}.png")


def need(*paths):
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        print("  SKIP: missing", ", ".join(str(m.relative_to(ROOT)) for m in missing))
    return not missing


def fig_primary(split="dev"):
    """Zero-shot vs partial fine-tuning, overall Rank-1/Rank-5 (mean ± std, seeds shown)."""
    zs_f, ft_f = RES / f"stage0_overall_tinyface_{split}.csv", RES / f"stage2_{split}_summary.csv"
    if not need(zs_f, ft_f):
        return
    zs, ft = pd.read_csv(zs_f).iloc[0], pd.read_csv(ft_f)
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    for i, m in enumerate(("rank1", "rank5")):
        ax.plot(i - 0.15, zs[m], "o", ms=7, color=C["zs"], mec="white", mew=1.5,
                label="Zero-shot (TinyFace)" if i == 0 else None, zorder=3)
        ax.annotate(f"{zs[m]:.2f}", (i - 0.15, zs[m]), xytext=(-8, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=7, color=INK)
        v = ft[f"{split}_{m}"]
        ax.errorbar(i + 0.15, v.mean(), yerr=v.std(ddof=1), fmt="s", ms=7, color=C["ft"],
                    mec="white", mew=1.5, ecolor=INK2, elinewidth=1, capsize=3, zorder=3,
                    label="Partial FT (mean ± std, 3 seeds)" if i == 0 else None)
        ax.scatter(np.full(len(v), i + 0.27), v, s=10, color=INK2, zorder=2,
                   label="Individual seeds" if i == 0 else None)
        ax.annotate(f"{v.mean():.2f} ± {v.std(ddof=1):.2f}", (i + 0.15, v.mean() + v.std(ddof=1)),
                    xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7, color=INK)
    ax.set_xticks([0, 1], ["Rank-1", "Rank-5"])
    ax.set_xlim(-0.6, 1.5)
    ax.set_ylim(95.5, 101)
    ax.set_ylabel(f"{split.title()} identification accuracy (%)")
    ax.legend(loc="lower right")
    save(fig, f"fig_primary_comparison_{split}")


def fig_distance(split="dev"):
    """Per-distance accuracy: zero-shot vs partial FT (mean ± std over seeds)."""
    zs_f, ft_f = RES / f"stage0_distance_tinyface_{split}.csv", RES / f"stage2_{split}_distance_results.csv"
    if not need(zs_f, ft_f):
        return
    zs = pd.read_csv(zs_f).set_index("distance_m")
    ft = pd.read_csv(ft_f).groupby("distance_m")[["rank1", "rank5"]].agg(["mean", "std"])
    fig, axes = plt.subplots(1, 2, figsize=(COL * 2, 2.2), sharey=True)
    x = np.arange(len(DIST))
    for ax, m, title in zip(axes, ("rank1", "rank5"), ("Rank-1", "Rank-5")):
        ax.plot(x, zs.loc[DIST, m], "-o", color=C["zs"], ms=6, mec="white", mew=1.2,
                label="Zero-shot (TinyFace)")
        ax.errorbar(x, ft.loc[DIST, (m, "mean")], yerr=ft.loc[DIST, (m, "std")], fmt="-s",
                    color=C["ft"], ms=6, mec="white", mew=1.2, ecolor=INK2, elinewidth=1,
                    capsize=3, label="Partial FT (mean ± std)")
        for xi, d in enumerate(DIST):
            a, b, sd = zs.loc[d, m], ft.loc[d, (m, "mean")], ft.loc[d, (m, "std")]
            if abs(a - b) > 0.5:  # label only where the two visibly differ
                ax.annotate(f"{a:.1f}", (xi, a), xytext=(0, -11), textcoords="offset points",
                            ha="center", fontsize=7, color=INK)
                ax.annotate(f"{b:.1f}", (xi, b + sd), xytext=(0, 4), textcoords="offset points",
                            ha="center", fontsize=7, color=INK)
        ax.set_xticks(x, [f"{d} m" for d in DIST])
        ax.set_xlabel("Capture distance")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel(f"{split.title()} identification accuracy (%)")
    axes[0].set_ylim(91.5, 101)
    axes[1].legend(loc="lower right")
    save(fig, f"fig_accuracy_by_distance_{split}")


def fig_stage2_curves():
    """Stage 2: Dev Rank-1 and training loss per epoch, per seed."""
    logs = {s: CK / f"stage2_seed{s}" / "stage2_log.csv" for s in SEEDS}
    if not need(*logs.values()):
        return
    summ = pd.read_csv(RES / "stage2_dev_summary.csv").set_index("seed") \
        if (RES / "stage2_dev_summary.csv").is_file() else None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL * 2, 2.3))
    for s, f in logs.items():
        df = pd.read_csv(f)
        a1.plot(df.epoch, df.dev_rank1, "-", marker=MARK[s], ms=4, color=C[s], label=f"Seed {s}")
        if summ is not None:
            be = int(summ.loc[s, "best_epoch"])
            a1.plot(be, df.set_index("epoch").loc[be, "dev_rank1"], marker=MARK[s], ms=9,
                    mfc="none", mec=C[s], mew=1.5)
        t = df[df.epoch > 0]
        a2.plot(t.epoch, t.loss, "-", marker=MARK[s], ms=4, color=C[s], label=f"Seed {s}")
    zs = pd.read_csv(RES / "stage2_dev_summary.csv").dev0_rank1.iloc[0]
    a1.axhline(zs, ls="--", lw=1, color=INK2)
    a1.annotate(f"Zero-shot {zs:.2f}", (6, zs), xytext=(0, 3),  # empty region: all epochs >= 1 sit above 98
                textcoords="offset points", ha="center", va="bottom", fontsize=7, color=INK2)
    a1.set(xlabel="Epoch", ylabel="Dev Rank-1 (%)")
    a1.set_title("Dev Rank-1 (hollow marker = selected epoch)", loc="left")
    a1.legend(loc="lower right")
    a2.set(xlabel="Epoch", ylabel="CosFace training loss")
    a2.set_title("Training loss", loc="left")
    a2.legend(loc="upper right")
    for a in (a1, a2):
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    save(fig, "fig_stage2_training_curves")


def fig_stage1_curves():
    """Stage 1 classifier warm-up: loss and training accuracy per epoch, per seed."""
    logs = {s: CK / f"stage1_seed{s}" / "stage1_log.csv" for s in SEEDS}
    if not need(*logs.values()):
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL * 2, 2.1))
    for s, f in logs.items():
        df = pd.read_csv(f)
        a1.plot(df.epoch, df.loss, "-", marker=MARK[s], ms=4, color=C[s], label=f"Seed {s}")
        a2.plot(df.epoch, 100 * df.train_acc, "-", marker=MARK[s], ms=4, color=C[s],
                label=f"Seed {s}")
    a1.set(xlabel="Epoch", ylabel="CosFace training loss")
    a1.set_title("Training loss (backbone frozen)", loc="left")
    a2.set(xlabel="Epoch", ylabel="World training accuracy (%)", ylim=(0, 102))
    a2.set_title("Training accuracy", loc="left")
    a1.legend(loc="upper right")
    for a in (a1, a2):
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    save(fig, "fig_stage1_training_curves")


def fig_camera_heatmap():
    """Zero-shot Dev Rank-1 per camera x distance (from per-probe predictions)."""
    f = RES / "stage0_predictions_tinyface_dev.csv"
    if not need(f):
        return
    df = pd.read_csv(f)
    grid = (df.assign(distance_m=df.distance_label.map({1: 4.2, 2: 2.6, 3: 1.0}))
              .pivot_table(index="camera", columns="distance_m", values="rank1_correct",
                           aggfunc="mean")[DIST] * 100)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue_seq", ["#cce3fd", "#6aabf1", "#1b64be", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    im = ax.imshow(grid.values, cmap=cmap, vmin=80, vmax=100, aspect="auto")
    for (i, j), v in np.ndenumerate(grid.values):
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5,
                color="white" if v > 92 else INK)
    ax.set_xticks(range(len(DIST)), [f"{d} m" for d in DIST])
    ax.set_yticks(range(len(grid)), [f"Cam {int(c)}" for c in grid.index])
    ax.set_xlabel("Capture distance")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Rank-1 (%)  (44 probes per cell)")
    cb.outline.set_visible(False)
    save(fig, "fig_zero_shot_camera_distance_dev")


def fig_parameters():
    """Total vs active parameters, and what Stage 2 trains."""
    f, s2 = RES / "efficiency_tinyface_dev.csv", RES / "stage2_dev_summary.csv"
    if not need(f, s2):
        return
    e = pd.read_csv(f).iloc[0]
    trainable = pd.read_csv(s2).trainable_params.iloc[0]
    M = 1e6
    shared = (e.total_params - e.expert_params) / M
    active_exp = e.expert_params * e.top_k / e.num_experts / M
    idle_exp = e.expert_params / M - active_exp
    rows = [("Per token\n(inference)", [(shared, "Non-expert", "#257de0"),
                                         (active_exp, "Experts, active (top-2 of 3)", "#f47230"),
                                         (idle_exp, "Experts, inactive", "#cfcfcf")]),
            ("Stage 2\n(partial FT)", [(trainable / M, "Trainable", "#00b894"),
                                       (e.total_params / M - trainable / M, "Frozen", "#cfcfcf")])]
    fig, ax = plt.subplots(figsize=(COL * 2, 1.6))
    for y, (name, segs) in enumerate(rows):
        left = 0.0
        for w, lab, col in segs:
            ax.barh(y, w, left=left, height=0.55, color=col, edgecolor="white", linewidth=2)
            ax.text(left + w / 2, y, f"{lab}\n{w:.1f}M", ha="center", va="center", fontsize=6.8,
                    color="white" if col not in ("#cfcfcf",) else INK)
            left += w
    ax.set_yticks([0, 1], [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Parameters (millions)")
    ax.set_xlim(0, e.total_params / M)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Total {e.total_params / M:.1f}M; active per token {e.active_params / M:.1f}M "
                 f"({100 * e.active_fraction:.1f}%); latency {e.ms_per_image_mean:.1f} ms/image",
                 loc="left")
    save(fig, "fig_parameters_active_trainable")


# ------------------------------------------------------------ full-FT ablation

ABL = {"zs": ("Zero-shot (TinyFace)", C["zs"], "o"), "briar": ("Zero-shot (BRIAR)", "#7b61c9", "D"),
       "stage2": ("Partial FT", C["ft"], "s"), "full_ft": ("Full FT", C[2], "^")}
ZS_TAG = {"zs": "tinyface", "briar": "briar"}  # zero-shot rows: stage0_*_<tag>_<split>.csv


def _logs(label):
    sub = "stage2_seed{}" if label == "stage2" else "ablations/full_ft_seed{}"
    return {s: CK / sub.format(s) / f"{label}_log.csv" for s in SEEDS}


def fig_ablation_accuracy():
    """Ablation: TinyFace / BRIAR zero-shot vs partial FT vs full FT, Rank-1 (Dev, Test)."""
    files = [RES / name.format(sp) for sp in ("dev", "test") for name in (
        "stage0_overall_tinyface_{}.csv", "stage0_distance_tinyface_{}.csv",
        "stage0_overall_briar_{}.csv", "stage0_distance_briar_{}.csv",
        "stage2_{}_summary.csv", "stage2_{}_distance_results.csv",
        "full_ft_{}_summary.csv", "full_ft_{}_distance_results.csv")]
    if not need(*files):
        return
    fig, axes = plt.subplots(1, 2, figsize=(COL * 2, 2.6), sharey=True)
    cats = ["Overall"] + [f"{d} m" for d in DIST]
    x = np.arange(len(cats))
    for ax, sp in zip(axes, ("dev", "test")):
        for j, (lab, (name, col, mk)) in enumerate(ABL.items()):
            if lab in ZS_TAG:
                o = pd.read_csv(RES / f"stage0_overall_{ZS_TAG[lab]}_{sp}.csv").rank1.iloc[0]
                d = pd.read_csv(RES / f"stage0_distance_{ZS_TAG[lab]}_{sp}.csv").set_index("distance_m").rank1
                mean, sd = np.r_[o, d.loc[DIST].values], np.zeros(4)
            else:
                o = pd.read_csv(RES / f"{lab}_{sp}_summary.csv")[f"{sp}_rank1"]
                d = pd.read_csv(RES / f"{lab}_{sp}_distance_results.csv").groupby("distance_m").rank1
                mean = np.r_[o.mean(), d.mean().loc[DIST].values]
                sd = np.r_[o.std(ddof=1), d.std(ddof=1).loc[DIST].values]
            xs = x + (j - 1.5) * 0.21
            ax.errorbar(xs, mean, yerr=sd, fmt=mk, ms=6, color=col, mec="white", mew=1.2,
                        ecolor=INK2, elinewidth=1, capsize=2.5, label=name, zorder=3)
            # partial FT labels above, full FT and zero-shot below, so neighbours never collide
            dy, va = (8, "bottom") if lab == "stage2" else (-8, "top")
            for xi, m, s in zip(xs, mean, sd):
                if m < 99.95:  # 100s are self-evident; labelling them only adds clutter
                    ax.annotate(f"{m:.1f}", (xi, m + (s if dy > 0 else -s)), xytext=(0, dy),
                                textcoords="offset points", ha="center", va=va, fontsize=6,
                                color=INK2)
        ax.set_xticks(x, cats)
        ax.set_title(f"{'Development' if sp == 'dev' else 'Test'} Rank-1", loc="left")
    axes[0].set_ylabel("Rank-1 identification accuracy (%)")
    axes[0].set_ylim(80, 101.5)
    axes[1].legend(loc="lower right", ncol=2, fontsize=6.5)
    save(fig, "fig_ablation_accuracy")


def fig_ablation_curves():
    """Ablation: Dev Rank-1 and training loss per epoch, partial FT vs full FT (mean ± std)."""
    logs = {lab: _logs(lab) for lab in ("stage2", "full_ft")}
    if not need(*[f for d in logs.values() for f in d.values()]):
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL * 2, 2.3))
    for lab, files in logs.items():
        name, col, mk = ABL[lab]
        df = pd.concat(pd.read_csv(f) for f in files.values()).groupby("epoch")
        r, l = df.dev_rank1.agg(["mean", "std"]), df.loss.agg(["mean", "std"]).dropna()
        a1.plot(r.index, r["mean"], "-", marker=mk, ms=4, color=col, label=name)
        a1.fill_between(r.index, r["mean"] - r["std"], r["mean"] + r["std"], color=col, alpha=0.15, lw=0)
        a2.plot(l.index, l["mean"], "-", marker=mk, ms=4, color=col, label=name)
        a2.fill_between(l.index, l["mean"] - l["std"], l["mean"] + l["std"], color=col, alpha=0.15, lw=0)
    a1.set(xlabel="Epoch", ylabel="Dev Rank-1 (%)", ylim=(96, 100))
    a1.set_title("Dev Rank-1 (mean ± std over 3 runs)", loc="left")
    a1.legend(loc="lower right")
    a2.set(xlabel="Epoch", ylabel="CosFace training loss")
    a2.set_title("Training loss", loc="left")
    a2.legend(loc="upper right")
    for a in (a1, a2):
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    save(fig, "fig_ablation_training_curves")


def fig_ablation_cost():
    """Ablation: trainable parameters, time per epoch and total training time per run."""
    logs = {lab: _logs(lab) for lab in ("stage2", "full_ft")}
    summ = {lab: RES / f"{lab}_dev_summary.csv" for lab in logs}
    if not need(*[f for d in logs.values() for f in d.values()], *summ.values()):
        return
    rows = {}
    for lab, files in logs.items():
        t = pd.concat(pd.read_csv(f).assign(run=s) for s, f in files.items()).query("epoch > 0")
        rows[lab] = (pd.read_csv(summ[lab]).trainable_params.iloc[0] / 1e6,
                     t.epoch_time_s.mean(), t.groupby("run").epoch_time_s.sum().mean() / 60)
    panels = [("Trainable parameters (M)", "{:.1f}M"), ("Seconds per epoch (incl. Dev eval)", "{:.0f} s"),
              ("Training time per run (min)", "{:.1f} min")]
    fig, axes = plt.subplots(1, 3, figsize=(COL * 2, 1.7))
    for k, (ax, (title, fmt)) in enumerate(zip(axes, panels)):
        for y, lab in enumerate(rows):
            v = rows[lab][k]
            ax.barh(y, v, height=0.6, color=ABL[lab][1])
            ax.text(v, y, " " + fmt.format(v), va="center", fontsize=7, color=INK)
        ax.set_yticks([0, 1], [ABL[lab][0] for lab in rows] if k == 0 else ["", ""])
        ax.invert_yaxis()
        ax.set_xlim(0, max(r[k] for r in rows.values()) * 1.45)
        ax.set_title(title, loc="left", fontsize=7.5)
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
    save(fig, "fig_ablation_cost")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for fn in (fig_primary, fig_distance, lambda: fig_primary("test"), lambda: fig_distance("test"),
               fig_stage2_curves, fig_stage1_curves,
               fig_camera_heatmap, fig_parameters,
               fig_ablation_accuracy, fig_ablation_curves, fig_ablation_cost):
        print((fn.__doc__ or "Test split").strip().splitlines()[0])
        fn()
