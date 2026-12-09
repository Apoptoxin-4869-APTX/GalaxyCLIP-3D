"""Stage F slide figures: the leaderboard of independent-rotation runs, the encoders at the same budget, the
points-per-cloud lever, training curves of the best runs, what more negatives did (a larger batch, the memory queue),
runs still training against f14 at the same epochs, the orientation shortcut, and, once tools/stage_f_analysis.py has
run on f14, where its misses go, its R@1 by redshift and by stellar mass, and linear probes of its embeddings.

    PYTHONPATH=pylibs:. python -s tools/stage_f_figures.py [--out outputs/clip/stage_f/slides]

Reads each run's history.json in outputs/clip/stage_f (run it again when runs finish: runs still training are marked
as such), f01's latent/summary.json for the shortcut, and outputs/clip/stage_f/analysis/f14/analysis.json and
latent/summary.json for the analysis figures (skipped until they exist). R@1 is the mean of the six retrieval
directions over the 4,561 validation entries (898 distinct z = 0 galaxies at six snapshots, z = 0-1, searched all at
once), chance 0.02 %; "best" is the best validation epoch, "last 100" the mean of the last 100 epochs (20
validations). Single seeds: in Stage E, seeds of one setup differed by about 1 point, so gaps under 2 points are ties.
Writes PDF and PNG files named stage_f_*.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from clip_report import AQUA, AXIS, BAND, BLUE, GRID, INK, INK2, MUTED, ORANGE, RED, axis_labels, save, style  # noqa
from galaxyclip3d.train_clip import TrainConfig, queue_rows                                                    # noqa

import matplotlib.pyplot as plt                                                                                # noqa
from matplotlib.lines import Line2D                                                                            # noqa
from matplotlib.patches import Patch                                                                           # noqa

STAGE_F = REPO / "outputs" / "clip" / "stage_f"
ANALYSIS = STAGE_F / "analysis" / "f14"
OTHER = "#5f5e59"                                   # other encoders (the dark neutral of the Stage E figures)
BLUES = ("#9cc3ee", "#5b9be3", BLUE)                # PointNet++ at 8,192 / 16,384 / 32,768 points: light to dark
CHANCE = 0.02
NOISE = 2.0                                         # gaps under 2 points between single seeds are ties
FAMILY = {"pointnet2": BLUE, "pointnet": AQUA, "other": OTHER}
# id: (folder, label, encoder family)
RUNS = {
    "f02": ("f02_full_independent_principal_p8192", "PointNet + principal axes", "pointnet"),
    "f03": ("f03_full_pointnet2_independent_p8192", "PointNet++", "pointnet2"),
    "f04": ("f04_full_vn_independent_p8192", "Vector Neurons", "other"),
    "f05": ("f05_full_patch_independent_p8192", "patch transformer", "other"),
    "f06": ("f06_full_pointnet2_independent_principal_p8192", "PointNet++ + principal axes", "pointnet2"),
    "f07": ("f07_full_independent_principal_p8192_e1200", "PointNet + principal axes, 1,200 epochs", "pointnet"),
    "f08": ("f08_full_pointnet2_independent_p8192_e1200", "PointNet++, 1,200 epochs", "pointnet2"),
    "f09": ("f09_full_pointnet2_independent_p8192_e300", "PointNet++, 300 epochs", "pointnet2"),
    "f10": ("f10_full_pointnext_independent_p8192", "PointNeXt", "other"),
    "f11": ("f11_full_pointnet2_independent_p16384", "PointNet++, 16,384 points", "pointnet2"),
    "f12": ("f12_full_patch_independent_p16384", "patch transformer, 16,384 points", "other"),
    "f13": ("f13_full_independent_learnedframe_p8192", "PointNet + learned frame", "pointnet"),
    "f14": ("f14_full_pointnet2_independent_p32768", "PointNet++, 32,768 points", "pointnet2"),
    "f15": ("f15_full_pointnet2_independent_p32768_b1024", "f14 with batch 1,024 (4 GPUs, lr 2e-3)", "pointnet2"),
    "f16": ("f16_full_pointnet2_independent_p32768_q4864", "f14 + memory queue, +64 every epoch", "pointnet2"),
    "f17": ("f17_full_pointnet2_independent_p32768_q4864_every5", "f14 + memory queue, +64 every 5 epochs",
            "pointnet2"),
    "f18": ("f18_full_pointnet2_independent_principal_p32768", "f14 + principal axes", "pointnet2"),
    "f19": ("f19_full_pointnet2_independent_p32768_q4864_fixedtau", "f16 with the temperature fixed at 0.07",
            "pointnet2"),
    "f20": ("f20_full_pointnet2_independent_p32768_q4864_every10", "f14 + memory queue, +64 every 10 epochs",
            "pointnet2"),
    "f21": ("f21_full_pointnet2_independent_p32768_q4864_every10_fixedtau", "f20 with the temperature fixed at 0.07",
            "pointnet2"),
    "f22": ("f22_full_pointnet2_independent_p32768_q4864_step16_every10_fixedtau", "f21 with +16 every 10 epochs",
            "pointnet2"),
}
STOPPED = {"f16", "f17", "f19", "f20"}              # collapsed and cancelled
GROUPS = (("Encoders and frames · 8,192 points, 600 epochs", ("f02", "f06", "f03", "f13", "f10", "f04", "f05")),
          ("More points per cloud", ("f14", "f11", "f12")),
          ("Training length · 8,192 points", ("f07", "f09", "f08")),
          ("More negatives · 32,768 points", ("f15", "f20", "f17", "f19", "f16")),
          ("Still training · best so far, not yet comparable", ("f18", "f21", "f22")))
PAIRS = (("stars-dm", "stars – dark matter"), ("stars-gas", "stars – gas"), ("dm-gas", "dark matter – gas"))


# ----------------------------------------------------------------------------------------------------------- data
def history(rid: str) -> dict | None:
    """Validation entries (epoch > 0, the last entry per epoch), training epochs done and the config of one run;
    None when it has no history yet."""
    folder = STAGE_F / RUNS[rid][0]
    if not (folder / "history.json").exists():
        return None
    h = json.loads((folder / "history.json").read_text())
    cfg = json.loads((folder / "config.json").read_text())
    val = sorted({v["epoch"]: v for v in h["val"] if v and v["epoch"] > 0}.values(), key=lambda v: v["epoch"])
    return {"val": val, "done": int(h["epoch"][-1]), "epochs": int(cfg["epochs"]), "cfg": cfg}


def pair_r1(v: dict, p: str) -> float:
    a, b = p.split("-")
    return 50 * (v[f"r1/{a}->{b}"] + v[f"r1/{b}->{a}"])


def scores(rid: str) -> dict | None:
    """Best and last-100 R@1 (%), the best epoch's pairs and mass-matched R@1, epochs done and the run's status."""
    h = history(rid)
    if h is None or not h["val"]:
        return None
    val = h["val"]
    best = max(val, key=lambda v: v["r1/mean"])
    last = val[-1]["epoch"]
    status = "finished" if h["done"] >= h["epochs"] else ("stopped" if rid in STOPPED else "training")
    return {"id": rid, "label": RUNS[rid][1], "family": RUNS[rid][2], "best": 100 * best["r1/mean"],
            "best_epoch": int(best["epoch"]), "last100": 100 * float(np.mean([v["r1/mean"] for v in val
                                                                               if v["epoch"] > last - 100])),
            "massbin": 100 * best.get("massbin_r1/mean", np.nan), "pairs": {p: pair_r1(best, p) for p, _ in PAIRS},
            "done": h["done"], "epochs": h["epochs"], "status": status}


def series(rid: str, key: str = "r1/mean") -> tuple[np.ndarray, np.ndarray]:
    h = history(rid)
    return np.array([v["epoch"] for v in h["val"]]), np.array([100 * v[key] for v in h["val"]])


def smooth(y: np.ndarray, k: int = 3) -> np.ndarray:
    """Centred moving mean over k validations (shorter at the ends)."""
    h = k // 2
    return np.array([y[max(0, i - h):i + h + 1].mean() for i in range(len(y))])


def negatives(rid: str, epochs: np.ndarray) -> np.ndarray:
    """Candidates each query is scored against during each epoch: the batch plus the memory queue."""
    cfg_file = REPO / "configs" / f"clip_stage_f_{rid}.json"
    cfg = TrainConfig.from_file(str(cfg_file), [])
    return np.array([cfg.batch_size + queue_rows(cfg, int(e)) for e in epochs])


def legend_below(fig, handles, ncol: int, y: float = 0.0, x: float = 0.5, size: float = 7.4) -> None:
    leg = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(x, y), ncol=ncol, frameon=False,
                     fontsize=size, handletextpad=0.4, columnspacing=1.4)
    for t in leg.get_texts():
        t.set_color(INK2)


def note(fig, text: str, y: float = -0.06) -> None:
    fig.text(0.5, y, text, ha="center", va="top", fontsize=6.8, color=MUTED)


# --------------------------------------------------------------------------------------------- leaderboard figures
def detail(s: dict) -> str:
    if s["status"] == "finished":
        return f"{s['id']} · best at epoch {s['best_epoch']}"
    if s["status"] == "stopped":
        return f"{s['id']} · collapsed, stopped at epoch {s['done']}"
    return f"{s['id']} · still training: epoch {s['done']} of {s['epochs']}"


def fig_leaderboard(out: Path, groups, name: str, row_h: float = 0.36, xmax: float = 88) -> None:
    """Best (filled) and last-100 (hollow) R@1 of each run, grouped by the question it answers."""
    items = []
    for title, ids in groups:
        rows = [s for s in (scores(r) for r in ids) if s is not None]
        if not rows:
            continue
        if len(groups) > 1:
            items.append(("header", title))
        if not title.startswith("Still"):
            rows.sort(key=lambda s: -s["best"])
        items += [("row", s) for s in rows]
    n = len(items)
    fig, ax = plt.subplots(figsize=(8.8, row_h * n + 1.0))
    fig.subplots_adjust(bottom=0.62 / fig.get_figheight(), top=1 - 0.3 / fig.get_figheight())
    labels = []
    best_f14 = scores("f14")["best"]
    for i, (kind, s) in enumerate(items):
        if kind == "header":
            labels.append(s)
            continue
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color=BAND, lw=0, zorder=0)
        colour = RED if s["status"] == "stopped" else FAMILY[s["family"]]
        ax.plot([s["last100"], s["best"]], [i, i], color=colour, lw=1.0, alpha=0.6, zorder=2, solid_capstyle="butt")
        ax.plot([s["last100"]], [i], ls="", marker="o", ms=5.4, mfc="white", mec=colour, mew=1.3, zorder=3)
        ax.plot([s["best"]], [i], ls="", marker="o", ms=6.0, color=colour, mec="white", mew=0.6, zorder=4)
        ax.text(max(s["best"], s["last100"]) + 1.2, i, f"{s['best']:.1f}", va="center", ha="left", fontsize=7.6,
                color=INK, zorder=5, bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none",
                                           "alpha": 0.85})
        labels.append(f"{s['label']}\n{detail(s)}")
    ax.axvline(best_f14, color=BLUE, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ref = f"best: f14 {best_f14:.1f}" if len(groups) > 1 else f"best overall: f14 (PointNet++, 32,768 points) {best_f14:.1f}"
    side = 0.6 if len(groups) > 1 else -0.6
    ax.text(best_f14 + side, -0.95, ref, fontsize=7, color=BLUE, va="bottom", ha="left" if side > 0 else "right")
    if len(groups) == 1:
        ax.set_title(groups[0][0], fontsize=9, color=INK, loc="left", pad=14)
    style(ax, grid="x")
    ax.set_xlim(0, xmax)
    ax.set_ylim(n - 0.5, -1.1)
    ax.set_yticks(range(n), labels, fontsize=7.0, color=INK2)
    for t, (kind, _) in zip(ax.get_yticklabels(), items):
        if kind == "header":
            t.set_fontweight("bold")
            t.set_color(INK)
            t.set_fontsize(7.6)
    ax.tick_params(axis="y", length=0)
    axis_labels(ax, "validation R@1 (%)")
    fams = sorted({s["family"] for k, s in items if k == "row"}, key=list(FAMILY).index)
    names = {"pointnet2": "PointNet++", "pointnet": "PointNet", "other": "other encoders"}
    handles = [Line2D([], [], ls="", marker="o", ms=6, color=INK2, mec="white", label="best epoch"),
               Line2D([], [], ls="", marker="o", ms=5.4, mfc="white", mec=INK2, mew=1.3,
                      label="mean of the last 100 epochs")]
    handles += [Line2D([], [], ls="", marker="s", ms=6, color=FAMILY[f], label=names[f]) for f in fams]
    if any(k == "row" and s["status"] == "stopped" for k, s in items):
        handles.append(Line2D([], [], ls="", marker="s", ms=6, color=RED, label="collapsed"))
    legend_below(fig, handles, ncol=len(handles), x=0.6, size=7.1)
    fig.text(0.6, -0.32 / fig.get_figheight(), "independent rotations; 4,561 validation entries (898 galaxies at six "
             f"snapshots, z = 0–1), chance {CHANCE} %; one seed each, gaps under {NOISE:.0f} points are ties",
             ha="center", va="top", fontsize=6.8, color=MUTED)
    save(fig, out, name)


def fig_points(out: Path) -> None:
    """Points per cloud: best R@1 of PointNet++ and the patch transformer at 8,192 / 16,384 / 32,768 points, and
    PointNet++'s pairs at each."""
    pts = (8192, 16384, 32768)
    lines = {"PointNet++": (("f03", "f11", "f14"), BLUE), "patch transformer": (("f05", "f12"), OTHER)}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.2, 3.6), gridspec_kw={"width_ratios": [1.0, 1.25], "wspace": 0.42})
    for label, (ids, colour) in lines.items():
        s = [scores(r) for r in ids]
        x = list(range(len(s)))
        y = [v["best"] for v in s]
        ax.plot(x, y, color=colour, lw=2.0, solid_capstyle="round", label=label)
        for xi, yi, v in zip(x, y, s):
            ax.text(xi, yi + 1.3, f"{yi:.1f}", ha="center", va="bottom", fontsize=7.8, color=INK)
    ref = scores("f02")
    ax.axhline(ref["best"], color=AQUA, lw=1.1, ls=(0, (3, 2)))
    ax.text(2.05, ref["best"] - 1.0, f"PointNet + principal\naxes, 8,192 points: {ref['best']:.1f}", ha="right",
            va="top", fontsize=6.8, color=AQUA)
    style(ax, grid="y")
    ax.set_xlim(-0.25, 2.25)
    ax.set_ylim(45, 80)
    ax.set_xticks(range(3), [f"{p:,}" for p in pts], fontsize=8, color=INK2)
    axis_labels(ax, "points per cloud", "best validation R@1 (%)")
    ax.set_title("best R@1", fontsize=8.5, color=INK, loc="left")
    leg = ax.legend(loc="lower right", frameon=False, fontsize=7.6)
    for t in leg.get_texts():
        t.set_color(INK2)
    s = [scores(r) for r in ("f03", "f11", "f14")]
    rows = [("mean (6 directions)", None)] + [(n, p) for p, n in PAIRS]
    h = 0.26
    for i, (name, key) in enumerate(rows):
        if i % 2 == 0:
            bx.axhspan(i - 0.5, i + 0.5, color=BAND, lw=0, zorder=0)
        for j, (v, c) in enumerate(zip(s, BLUES)):
            val = v["best"] if key is None else v["pairs"][key]
            y = i + (j - 1) * h
            bx.barh(y, val, height=h * 0.86, color=c, zorder=2)
            bx.text(val + 0.8, y, f"{val:.1f}", va="center", ha="left", fontsize=6.9, color=INK)
    style(bx, grid="x")
    bx.set_xlim(0, 100)
    bx.set_ylim(len(rows) - 0.5, -0.5)
    bx.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7.8, color=INK2)
    bx.tick_params(axis="y", length=0)
    axis_labels(bx, "R@1 at the best epoch (%)")
    bx.set_title("PointNet++ per modality pair", fontsize=8.5, color=INK, loc="left")
    legend_below(fig, [Patch(color=c, label=f"{p:,} points ({v['id']})") for c, p, v in zip(BLUES, pts, s)], 3,
                 x=0.71, y=0.02)
    note(fig, "GPU memory of PointNet++ at batch 256: 52.9 / 53.1 / 53.5 GB (512 and 128 group centres whatever the "
              "point count); one seed each", y=-0.1)
    save(fig, out, "stage_f_points")


def fig_curves(out: Path) -> None:
    """Validation R@1 over training of the best runs: raw validations (thin) and a 3-validation mean."""
    runs = (("f14", BLUES[2]), ("f11", BLUES[1]), ("f03", BLUES[0]), ("f02", AQUA))
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    for rid, colour in runs:
        x, y = series(rid)
        ax.plot(x, y, color=colour, lw=0.7, alpha=0.35)
        name = RUNS[rid][1] if "points" in RUNS[rid][1] else f"{RUNS[rid][1]}, 8,192 points"
        ax.plot(x, smooth(y), color=colour, lw=1.8, label=f"{rid} · {name}  (best {y.max():.1f})")
    style(ax, grid="y")
    ax.set_xlim(0, 600)
    ax.set_ylim(0, 80)
    axis_labels(ax, "epoch", "validation R@1 (%)")
    leg = ax.legend(loc="lower right", frameon=False, fontsize=7.6)
    for t in leg.get_texts():
        t.set_color(INK2)
    note(fig, "thin: every validation (each 5 epochs); thick: mean of 3 validations · cosine learning-rate schedule "
              "over 600 epochs · one seed each", y=-0.03)
    save(fig, out, "stage_f_curves")


def fig_negatives(out: Path) -> None:
    """More negatives per query: a larger batch (f15) and the memory-queue runs, each against f14, with the number of
    candidates per query above each panel."""
    ids = [r for r in ("f15", "f16", "f17", "f19", "f20", "f21") if scores(r) is not None]
    titles = {"f15": "batch 1,024 on 4 GPUs (lr 2e-3)", "f16": "queue +64 every epoch",
              "f17": "queue +64 every 5 epochs", "f19": "f16, temperature fixed at 0.07",
              "f20": "queue +64 every 10 epochs", "f21": "f20, temperature fixed at 0.07"}
    cols = 3
    rows = int(np.ceil(len(ids) / cols))
    fig = plt.figure(figsize=(9.6, 3.0 * rows))
    outer = fig.add_gridspec(rows, cols, hspace=0.62, wspace=0.28)
    x14, y14 = series("f14")
    for k, rid in enumerate(ids):
        inner = outer[k // cols, k % cols].subgridspec(2, 1, height_ratios=[1, 3.2], hspace=0.08)
        top, ax = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
        s = scores(rid)
        x, y = series(rid)
        xmax = 600 if rid == "f15" else max(100, int(np.ceil((s["done"] + 10) / 50) * 50))
        sel = x14 <= xmax
        ax.plot(x14[sel], smooth(y14)[sel], color=MUTED, lw=1.3, label="f14 (batch 256, no queue)")
        colour = RED if s["status"] == "stopped" else ORANGE
        ax.plot(x, y, color=colour, lw=0.7, alpha=0.35)
        ax.plot(x, smooth(y), color=colour, lw=1.7, label=rid)
        style(ax, grid="y")
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, 80)
        axis_labels(ax, "epoch", "R@1 (%)" if k % cols == 0 else None)
        e = np.arange(1, (xmax if s["status"] == "finished" else s["done"]) + 1)
        cand = negatives(rid, e) if rid != "f15" else np.full(len(e), 1024)
        top.fill_between(e, 0, cand, step="pre", color=colour, alpha=0.25, lw=0)
        top.plot(e, cand, color=colour, lw=1.0, drawstyle="steps-pre")
        top.axhline(256, color=MUTED, lw=0.8, ls=(0, (2, 2)))
        style(top, grid=None)
        top.set_xlim(0, xmax)
        top.set_ylim(0, max(1200, cand.max() * 1.1))
        top.set_xticks([])
        top.tick_params(labelsize=6.5)
        top.set_yticks([256, int(cand.max())] if cand.max() > 400 else [256])
        status = {"finished": f"best {s['best']:.1f}", "stopped": f"peak {s['best']:.1f}, then collapsed",
                  "training": f"still training (epoch {s['done']}), best so far {s['best']:.1f}"}[s["status"]]
        top.set_title(f"{rid} · {titles[rid]}\n{status}", fontsize=7.6, color=INK, loc="left")
    handles = [Line2D([], [], color=MUTED, lw=1.3, label="f14: batch 256, no queue (73.5)"),
               Line2D([], [], color=ORANGE, lw=1.7, label="run (finished or still training)"),
               Line2D([], [], color=RED, lw=1.7, label="run that collapsed"),
               Patch(color=ORANGE, alpha=0.25, label="candidates per query (batch + queue; dashed: 256)")]
    legend_below(fig, handles, 4, y=0.02)
    note(fig, "thin: every validation; thick: mean of 3 validations · the queue holds embeddings of recent training "
              "galaxies as extra negatives (no momentum encoder)", y=-0.02)
    save(fig, out, "stage_f_negatives")


def fig_matched(out: Path) -> None:
    """Runs still training against f14 at the same epochs: R@1 over training and the gap at each validation."""
    ids = [r for r in ("f18", "f21", "f22") if (s := scores(r)) is not None and s["status"] == "training"]
    if not ids:
        return
    x14, y14 = series("f14")
    fig, axes = plt.subplots(len(ids), 2, figsize=(9.0, 2.9 * len(ids)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.6, 1.0], "wspace": 0.3, "hspace": 0.55})
    for (ax, bx), rid in zip(axes, ids):
        x, y = series(rid)
        s = scores(rid)
        sel = x14 <= x.max()
        ax.plot(x14[sel], smooth(y14)[sel], color=MUTED, lw=1.5, label="f14")
        ax.plot(x, smooth(y), color=ORANGE, lw=1.7, label=rid)
        style(ax, grid="y")
        ax.set_xlim(0, x.max())
        ax.set_ylim(0, 80)
        axis_labels(ax, "epoch", "R@1 (%)")
        ax.set_title(f"{rid} · {RUNS[rid][1]}\nepoch {s['done']} of {s['epochs']} · lines: mean of 3 validations",
                     fontsize=8, color=INK, loc="left")
        leg = ax.legend(loc="lower right", frameon=False, fontsize=7.4)
        for t in leg.get_texts():
            t.set_color(INK2)
        common = np.intersect1d(x, x14)
        d = np.array([y[x == e][0] - y14[x14 == e][0] for e in common])
        bx.bar(common, d, width=4.2, color=np.where(d > 0, ORANGE, AXIS), lw=0)
        bx.axhline(0, color=INK2, lw=0.8)
        style(bx, grid="y")
        bx.set_xlim(0, x.max() + 5)
        axis_labels(bx, "epoch", f"{rid} − f14 (points)")
        late = common >= max(5, common.max() - 100)
        bx.set_title(f"ahead at {int((d > 0).sum())} of {len(d)} validations; last 100 epochs: "
                     f"{np.mean(d[late]):+.1f}", fontsize=8, color=INK, loc="left")
    note(fig, "the same validation entries and epochs for both runs; single validations swing by 5–10 points", y=0.0)
    save(fig, out, "stage_f_in_progress")


def fig_shortcut(out: Path) -> None:
    """f01 (one shared rotation for all modalities) scored as trained and with each modality rotated on its own, at
    z = 0; f14 (trained and scored with independent rotations) on the same gallery when its analysis exists."""
    f01 = STAGE_F / "f01_full_shared_p8192" / "latent" / "summary.json"
    if not f01.exists():
        print(f"no {f01}: shortcut figure skipped")
        return
    d = json.loads(f01.read_text())
    shared = d["retrieval_by_snapshot"]["99 (z=0.00)"]
    indep = d["r1_z0_independent_rotation"]
    ref = ANALYSIS / "latent" / "summary.json"
    f14 = json.loads(ref.read_text())["retrieval_by_snapshot"]["99 (z=0.00)"] if ref.exists() else None
    fig, ax = plt.subplots(figsize=(7.8, 2.6))
    for i, (p, name) in enumerate(PAIRS):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color=BAND, lw=0, zorder=0)
        a, b = shared[p]["r1"], indep[p]["r1"]
        ax.plot([b, a], [i, i], color=AXIS, lw=1.4, zorder=1, solid_capstyle="butt")
        ax.plot([a], [i], ls="", marker="o", ms=6.4, mfc="white", mec=INK2, mew=1.3, zorder=3)
        ax.plot([b], [i], ls="", marker="o", ms=6.6, color=INK2, mec="white", mew=0.6, zorder=4)
        txt = f"{a:.1f} → {b:.1f}"
        if f14 is not None:
            c = f14[p]["r1"]
            ax.plot([c], [i], ls="", marker="D", ms=5.6, color=BLUE, mec="white", mew=0.6, zorder=5)
            txt += f"   (f14: {c:.1f})"
        ax.text(103, i, txt, ha="left", va="center", fontsize=7.6, color=INK)
    style(ax, grid="x")
    ax.set_xlim(0, 135)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(len(PAIRS) - 0.5, -0.5)
    ax.set_yticks(range(len(PAIRS)), [n for _, n in PAIRS], fontsize=7.8, color=INK2)
    ax.tick_params(axis="y", length=0)
    axis_labels(ax, "R@1 among the z = 0 validation galaxies (%)")
    handles = [Line2D([], [], ls="", marker="o", ms=6.4, mfc="white", mec=INK2, mew=1.3,
                      label="f01 scored as trained (one shared rotation)"),
               Line2D([], [], ls="", marker="o", ms=6.6, color=INK2, mec="white",
                      label="f01 scored with independent rotations")]
    if f14 is not None:
        handles.append(Line2D([], [], ls="", marker="D", ms=5.6, color=BLUE, mec="white",
                              label="f14, trained and scored with independent rotations"))
    legend_below(fig, handles, len(handles), y=-0.04, size=7.0)
    note(fig, "a shared rotation lets a model match galaxies by the direction they point; rotating each modality on "
              "its own removes that shortcut · 808 galaxies at z = 0 (713 with gas)", y=-0.15)
    save(fig, out, "stage_f_shortcut")


# ------------------------------------------------------------------------------------------------ analysis figures
def fig_misses(out: Path, a: dict) -> None:
    """Where f14's top-1 answers go: right, the same galaxy at another snapshot, or another galaxy; R@1 with the
    twins taken out of the gallery; and how far apart the twins it picks are."""
    m = a["misses"]
    rows = [("mean (6 directions)", m["mean"])] + [(n, m["pairs"][p]) for p, n in PAIRS]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.2, 3.0), gridspec_kw={"width_ratios": [2.3, 1.0], "wspace": 0.42})
    fig.subplots_adjust(bottom=0.24)
    for i, (name, r) in enumerate(rows):
        hit, twin, other = 100 * r["r1"], 100 * r["twin_miss"], 100 * r["other_miss"]
        ax.barh(i, hit, color=BLUE, height=0.62, zorder=2)
        ax.barh(i, twin, left=hit, color=AQUA, height=0.62, zorder=2)
        ax.barh(i, other, left=hit + twin, color=AXIS, height=0.62, zorder=2)
        ax.text(hit / 2, i, f"{hit:.1f}", ha="center", va="center", fontsize=7.8, color="white", zorder=3)
        ax.text(hit + twin / 2, i, f"{twin:.1f}", ha="center", va="center", fontsize=7.0, color=INK, zorder=3)
        ax.text(hit + twin + other / 2, i, f"{other:.1f}", ha="center", va="center", fontsize=7.4, color=INK, zorder=3)
        ax.text(104, i, f"{100 * r['r1_twin_free']:.1f}", ha="left", va="center", fontsize=8.2, color=INK)
    ax.text(104, -0.62, "R@1 with twins\nout of the gallery", ha="left", va="bottom", fontsize=7.0, color=INK2)
    style(ax, grid=None)
    ax.set_xlim(0, 100)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7.8, color=INK2)
    ax.tick_params(axis="y", length=0)
    axis_labels(ax, "share of queries (%)")
    ax.set_title("what the top-1 answer is", fontsize=8.5, color=INK, loc="left", pad=16)
    share = m["directions"]
    offs = sorted({k for d in share.values() for k in d["twin_offset_share"]}, key=int)
    vals = [100 * np.mean([d["twin_offset_share"].get(k, 0.0) for d in share.values()]) for k in offs]
    bx.bar(range(len(offs)), vals, color=AQUA, width=0.62)
    for j, v in enumerate(vals):
        bx.text(j, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.4, color=INK)
    style(bx, grid="y")
    bx.set_xticks(range(len(offs)), offs, fontsize=7.8, color=INK2)
    bx.set_ylim(0, 100)
    axis_labels(bx, "snapshots apart")
    bx.set_title("when it picks a twin: snapshots apart\n(% of twin answers)", fontsize=8.5, color=INK, loc="left")
    handles = [Patch(color=BLUE, label="right galaxy, right snapshot (R@1)"),
               Patch(color=AQUA, label="same galaxy, another snapshot (twin)"),
               Patch(color=AXIS, label="another galaxy")]
    legend_below(fig, handles, 3, y=0.06, x=0.42, size=7.2)
    note(fig, f"f14 (epoch {a['epoch']}), 4,561 validation queries; {100 * m['mean']['with_twin']:.0f} % of them have "
              "the same galaxy at another snapshot in the gallery · snapshots 50, 67, 78, 84, 91, 99 (z = 1.0, 0.5, "
              "0.3, 0.2, 0.1, 0)", y=-0.02)
    save(fig, out, "stage_f_misses")


def fig_redshift_mass(out: Path, a: dict) -> None:
    """f14's R@1 by the query's redshift and by its stellar mass, with and without twins in the gallery."""
    sn, ms = a["snapshots"], a["mass"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"wspace": 0.26})
    z = np.array(sn["redshift"])
    o = np.argsort(z)
    x = np.arange(len(z))
    for key, label, colour, lw in (("r1", "R@1", BLUE, 2.0), ("r1_twin_free", "R@1, twins out of the gallery",
                                                                AQUA, 1.6)):
        ax.plot(x, 100 * np.array(sn[key])[o], color=colour, lw=lw, label=label, zorder=3)
    for p, name in PAIRS:
        y = 100 * np.array(sn["pairs"][p]["r1"])[o]
        ax.plot(x, y, color=MUTED, lw=0.8, alpha=0.75, zorder=2)
        ax.text(x[-1] + 0.12, y[-1], name, fontsize=6.6, color=MUTED, va="center")
    style(ax, grid="y")
    ax.set_xlim(-0.25, len(z) + 1.3)
    ax.set_xticks(x, [f"{abs(v):.1f}" for v in z[o]], fontsize=7.8, color=INK2)
    ax.set_ylim(50, 100)
    axis_labels(ax, "redshift of the query (one snapshot each)", "R@1 (%)")
    ax.set_title("by redshift (grey: R@1 per pair)", fontsize=8.5, color=INK, loc="left")
    leg = ax.legend(loc="upper left", frameon=False, fontsize=7.2)
    for t in leg.get_texts():
        t.set_color(INK2)
    lo = np.array(ms["log_mstar_lo"])
    mid = lo + ms["bin_dex"] / 2
    n = np.array(ms["galaxies"])
    keep = n >= 30
    rep = np.array([np.nan if v is None else v for v in ms["repeated_share"]])
    most = keep & (rep > 0.5)
    if most.any():
        edge = lo[most].max() + ms["bin_dex"]
        bx.axvspan(mid[keep].min() - ms["bin_dex"] / 2, edge, color=BAND, lw=0, zorder=0)
        bx.text(mid[keep].min() - ms["bin_dex"] / 2 + 0.04, 98, "most queries here repeat\nparticles: fewer than "
                f"{a['points']:,}\nin a modality", fontsize=6.5, color=INK2, va="top", ha="left")
    for key, label, colour, lw in (("r1", "R@1", BLUE, 2.0), ("r1_twin_free", "R@1, twins out", AQUA, 1.6)):
        y = np.array([np.nan if v is None else 100 * v for v in ms[key]])
        bx.plot(mid[keep], y[keep], color=colour, lw=lw, label=label, zorder=3)
    for xi, ni in zip(mid[keep], n[keep]):
        bx.text(xi, 51, f"{ni}", ha="center", va="bottom", fontsize=6.0, color=MUTED, rotation=90)
    style(bx, grid="y")
    bx.set_ylim(50, 100)
    bx.set_xlim(mid[keep].min() - ms["bin_dex"] / 2, mid[keep].max() + ms["bin_dex"] / 2)
    axis_labels(bx, "log stellar mass of the query (M$_\\odot$)")
    bx.set_title(f"by stellar mass ({ms['bin_dex']} dex bins; queries per bin at the bottom)", fontsize=8.5,
                 color=INK, loc="left")
    leg = bx.legend(loc="lower right", bbox_to_anchor=(1.0, 0.12), frameon=False, fontsize=7.2)
    for t in leg.get_texts():
        t.set_color(INK2)
    r = a["repeated"]
    note(fig, f"f14 (epoch {a['epoch']}), {a['points']:,} points per cloud · R@1 {100 * r['r1_repeated']:.1f} % for the "
              f"{r['galaxies_repeated']:,} queries whose galaxy repeats particles in some modality, "
              f"{100 * r['r1_not']:.1f} % for the {r['galaxies_not']:,} that do not; mass and repetition go together, "
              "so this does not separate them", y=-0.04)
    save(fig, out, "stage_f_redshift_mass")


PROBE_ROWS = (("log_mstar_total", "stellar mass"), ("log_mdm_total", "dark-matter mass"),
              ("log_m200c", "halo mass M200c"), ("log_mgas_total", "gas mass"), ("gas_fraction", "gas fraction"),
              ("log_mbh", "black-hole mass"), ("log_sfr", "star-formation rate"), ("log_ssfr", "specific SFR"),
              ("quenched", "quenched (AUC)"), ("age_mean_gyr", "stellar age"), ("g_minus_r", "g − r colour"),
              ("log_z_stars", "stellar metallicity"), ("log_z_gas", "gas metallicity"),
              ("rhalf_star_kpc", "stellar half-mass radius"), ("vmax", "v_max"), ("veldisp", "velocity dispersion"),
              ("spin", "spin"), ("central", "central (AUC)"), ("redshift", "redshift"))


def fig_probes(out: Path, a: dict) -> None:
    """Linear probes: how well each property can be read off each modality's trained embedding, the same
    architecture untrained, and ~20 hand-made statistics per cloud, within snapshots (features and targets with each
    snapshot's mean removed before the fit, so telling the snapshots apart earns nothing; mean AUC over snapshots
    for yes/no properties). Redshift itself is scored across snapshots."""
    res = a["probes"]["results"]
    rows = [(k, n) for k, n in PROBE_ROWS if k in res]
    rows = [(k, n if k != "redshift" else "redshift (across snapshots)") for k, n in rows]
    mods = [m for m in ("stars", "dm", "gas") if any(m in res[k] for k, _ in rows)]

    def value(per: dict, k: str) -> float | None:
        w = per.get("score_within")
        return per["score"] if k == "redshift" or w is None else w

    fig, axes = plt.subplots(1, len(mods), figsize=(3.2 * len(mods), 0.3 * len(rows) + 1.3), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    marks = {"trained": ("o", BLUE, "f14 embedding"), "statistics": ("s", ORANGE, "hand-made statistics"),
             "untrained": ("o", AXIS, "same network, untrained")}
    for ax, m in zip(np.atleast_1d(axes), mods):
        for i, (k, _) in enumerate(rows):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color=BAND, lw=0, zorder=0)
            if k == "redshift":
                ax.axhline(i - 0.5, color=AXIS, lw=0.8, zorder=1)
            per = res[k].get(m, {})
            for f in ("untrained", "statistics", "trained"):
                v = value(per[f], k) if f in per else None
                if v is not None:
                    mk, c, _ = marks[f]
                    ax.plot([max(v, -0.05)], [i], ls="", marker=mk, ms=5.6 if f != "trained" else 6.2,
                            color=c, mec="white", mew=0.5, zorder=3 if f != "trained" else 4)
        style(ax, grid="x")
        ax.set_xlim(-0.05, 1.02)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_title({"stars": "from the stars embedding", "dm": "from the dark-matter embedding",
                      "gas": "from the gas embedding"}[m], fontsize=8.5, color=INK, loc="left")
        axis_labels(ax, "R² within snapshots")
    first = np.atleast_1d(axes)[0]
    first.set_yticks(range(len(rows)), [n for _, n in rows], fontsize=7.6, color=INK2)
    first.tick_params(axis="y", length=0)
    handles = [Line2D([], [], ls="", marker=mk, ms=6, color=c, mec="white", label=lab)
               for mk, c, lab in marks.values()]
    legend_below(fig, handles, 3, y=0.03)
    p = a["probes"]
    n_gas = res["log_mstar_total"].get("gas", {}).get("trained", {}).get("n_val", p["val"])
    note(fig, f"ridge regression fitted on {p['fit']:,} training entries of all six snapshots, its strength chosen on "
              f"{p['select']:,} held-out training entries (other galaxies), scored once on the {p['val']:,} "
              f"validation entries ({n_gas:,} with gas)\nwithin snapshots: each snapshot's mean removed from features "
              "and targets before the fit, so telling the snapshots apart earns nothing · yes/no properties: mean AUC "
              "over snapshots (0.5 = chance) · values below 0 drawn at the left edge", y=-0.01)
    save(fig, out, "stage_f_probes")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=STAGE_F / "slides")
    ap.add_argument("--analysis", type=Path, default=ANALYSIS, help="tools/stage_f_analysis.py output folder")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "axes.unicode_minus": True})
    for title, ids in GROUPS:
        for r in ids:
            s = scores(r)
            if s is not None:
                print(f"{r} {s['label']:44s} best {s['best']:5.1f} (epoch {s['best_epoch']:4d})  last100 "
                      f"{s['last100']:5.1f}  {s['status']} at {s['done']}/{s['epochs']}")
    fig_leaderboard(args.out, GROUPS, "stage_f_leaderboard", row_h=0.36)
    fig_leaderboard(args.out, GROUPS[:1], "stage_f_encoders", row_h=0.45, xmax=84)
    fig_points(args.out)
    fig_curves(args.out)
    fig_negatives(args.out)
    fig_matched(args.out)
    fig_shortcut(args.out)
    path = args.analysis / "analysis.json"
    if path.exists():
        a = json.loads(path.read_text())
        fig_misses(args.out, a)
        fig_redshift_mass(args.out, a)
        if "probes" in a:
            fig_probes(args.out, a)
    else:
        print(f"no {path}: run tools/stage_f_analysis.py first; analysis figures skipped")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
