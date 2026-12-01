"""Stage E slide figures: the leaderboard of independent-rotation runs, the two levers that worked (data size and
principal axes), and the orientation shortcut of shared-rotation runs.

    PYTHONPATH=pylibs:. python -s tools/stage_e_figures.py [--out outputs/clip/stage_e/slides]

Reads each run's history.json in outputs/clip/stage_e and, for the shortcut figure and the leaderboard's PointNet++
row, outputs/clip/stage_e/points_8192/points_comparison.json (from tools/compare_points.py --evaluate). Runs still
training are marked as such; run the script again when they finish. R@1 is the mean of the six retrieval directions
on snapshot 99's 406 validation galaxies, without gas-HI; "best" is the best validation epoch, "last 100" the mean of
the last 100 epochs (20 validations).

Writes OUT/stage_e_leaderboard, OUT/stage_e_levers and OUT/stage_e_shortcut (PDF and PNG).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from clip_report import AXIS, BAND, BLUE, INK, INK2, MUTED, axis_labels, save, style                  # noqa: E402

import matplotlib.pyplot as plt                                                                      # noqa: E402
from matplotlib.lines import Line2D                                                                  # noqa: E402

STAGE_E = REPO / "outputs" / "clip" / "stage_e"
POINTS = STAGE_E / "points_8192" / "points_comparison.json"
REFERENCE = 42.4                 # the final Phase D setup (C21 settings, 3 seeds, ±0.4) on the same 406 galaxies
CHANCE = 0.3
OTHER = "#5f5e59"                # other encoders: the dark neutral of the age figures
GROUPS = {"v3": "v3 · 3,036 training galaxies (z = 0)",
          "complete": "complete · 17,480 training galaxies (6 snapshots, z = 0–1)"}
# (dataset, label, run folders (replicates are averaged), family); "eval:<pair>" = a shared-rotation run scored with
# independent rotations by compare_points.py
LEADERBOARD = [
    ("v3", "PointNet + principal axes", ["e14_principal_zc20", "e15_principal_seed2", "e16_principal_seed3"],
     "pointnet"),
    ("v3", "PointNet", ["e01_independent", "e12_independent_zc20"], "pointnet"),
    ("v3", "PointNet++", ["e03_pointnet2_independent"], "other"),
    ("v3", "PointNeXt", ["e05_pointnext_independent"], "other"),
    ("v3", "Vector Neurons", ["e17_vn"], "other"),
    ("complete", "PointNet + principal axes", ["e32_complete_principal"], "pointnet"),
    ("complete", "PointNet", ["e18_complete_independent"], "pointnet"),
    ("complete", "PointNet++, 8,192 points", "eval:PointNet++", "other"),
    ("complete", "Vector Neurons, 8,192 points", ["e29_complete_vn_p8192"], "other"),
    ("complete", "PointNeXt + principal axes", ["e33_complete_pointnext_principal"], "other"),
    ("complete", "Vector Neurons", ["e22_complete_vn"], "other"),
    ("complete", "patch transformer", ["e20_complete_patch_independent"], "other"),
]


def history_of(name: str) -> tuple[list, str]:
    """(validation entries after epoch 0, the R@1 key) of one run."""
    h = json.loads((STAGE_E / name / "history.json").read_text())
    val = [v for v in h["val"] if v["epoch"] > 0]
    return val, ("r1/mean_no_gas_hi" if "r1/mean_no_gas_hi" in val[0] else "r1/mean")


def run_scores(name: str) -> dict:
    """Best and last-100 R@1 (%) of one run, and whether it is still training."""
    h = json.loads((STAGE_E / name / "history.json").read_text())
    cfg = json.loads((STAGE_E / name / "config.json").read_text())
    val = [v for v in h["val"] if v["epoch"] > 0]
    key = "r1/mean_no_gas_hi" if "r1/mean_no_gas_hi" in val[0] else "r1/mean"
    best = max(val, key=lambda v: v[key])
    last = val[-1]["epoch"]
    tail = [v[key] for v in val if v["epoch"] > last - 100]
    done = len(h["train_loss"])
    return {"best": 100 * best[key], "best_epoch": int(best["epoch"]), "last100": 100 * float(np.mean(tail)),
            "done": done, "finished": done >= int(cfg["epochs"])}


def short(names: list[str]) -> str:
    ids = [n.split("_")[0] for n in names]
    return ids[0] if len(ids) == 1 else (f"{ids[0]}–{ids[-1]}" if len(ids) > 2 else ", ".join(ids))


def leaderboard_rows(points: dict | None, groups=tuple(GROUPS)) -> list[dict]:
    rows = []
    for group, label, runs, family in (x for x in LEADERBOARD if x[0] in groups):
        if isinstance(runs, str):                                  # a shared-rotation run scored with independent
            if points is None:
                continue
            pair = next(p for p in points["pairs"] if p["label"] == runs.split(":", 1)[1])
            ev = pair["evaluation"]["independent"]["all"]
            rows.append({"group": group, "label": label, "family": family, "best": ev["new"], "last100": None,
                         "detail": f"{pair['new']['run'].split('_')[0]}: trained with shared rotations, scored with "
                                   f"independent ones"})
            continue
        s = [run_scores(r) for r in runs]
        detail = short(runs) + (f", {len(runs)} seeds, best {min(x['best'] for x in s):.1f}–"
                                f"{max(x['best'] for x in s):.1f}" if len(runs) > 2 else "")
        if not all(x["finished"] for x in s):
            detail += f" · still training (epoch {min(x['done'] for x in s)})"
        rows.append({"group": group, "label": label, "family": family, "best": float(np.mean([x["best"] for x in s])),
                     "last100": float(np.mean([x["last100"] for x in s])), "detail": detail})
    ordered = []
    for g in groups:                                               # best first within each dataset
        ordered += sorted((r for r in rows if r["group"] == g), key=lambda r: -r["best"])
    return ordered


# ------------------------------------------------------------------------------------------------------- figures
def fig_leaderboard(out: Path, rows: list[dict], reference: bool = True) -> None:
    """Best (filled) and last-100 (hollow) R@1 of every independent-rotation setup, grouped by training data (one
    group: no header); `reference` draws the Phase D line."""
    groups = list(dict.fromkeys(r["group"] for r in rows))
    items = []                                                     # (kind, payload): group headers between rows
    for g in groups:
        if len(groups) > 1:
            items.append(("header", GROUPS[g]))
        items += [("row", r) for r in rows if r["group"] == g]
    n = len(items)
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * n + 1.1))
    labels = []
    for i, (kind, x) in enumerate(items):
        if kind == "header":
            labels.append(x)
            continue
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color=BAND, lw=0, zorder=0)
        colour = BLUE if x["family"] == "pointnet" else OTHER
        if x["last100"] is not None:
            ax.plot([x["last100"], x["best"]], [i, i], color=colour, lw=1.0, alpha=0.6, zorder=2,
                    solid_capstyle="butt")
            ax.plot([x["last100"]], [i], ls="", marker="o", ms=5.6, mfc="white", mec=colour, mew=1.3, zorder=3)
        ax.plot([x["best"]], [i], ls="", marker="o", ms=6.2, color=colour, mec="white", mew=0.6, zorder=4)
        ax.text(max(x["best"], x["last100"] or 0) + 1.2, i, f"{x['best']:.1f}", va="center", ha="left",
                fontsize=7.6, color=INK, zorder=5,
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.85})
        labels.append(f"{x['label']}\n{x['detail']}")
    if reference:
        ax.axvline(REFERENCE, color=MUTED, lw=0.9, ls=(0, (3, 2)), zorder=1)
        ax.text(REFERENCE + 0.6, -0.95, f"Phase D final setup {REFERENCE}", fontsize=7, color=MUTED, va="bottom",
                ha="left")
    style(ax, grid="x")
    ax.set_xlim(0, 72)
    ax.set_ylim(n - 0.5, -1.1 if reference else -0.5)
    ax.set_yticks(range(n), labels, fontsize=7.2, color=INK2)
    for t, (kind, _) in zip(ax.get_yticklabels(), items):
        if kind == "header":
            t.set_fontweight("bold")
            t.set_color(INK)
            t.set_fontsize(7.8)
    ax.tick_params(axis="y", length=0)
    axis_labels(ax, "validation R@1 with independent rotations (%)")
    handles = [Line2D([], [], ls="", marker="o", ms=6.2, color=BLUE, mec="white", label="best epoch"),
               Line2D([], [], ls="", marker="o", ms=5.6, mfc="white", mec=BLUE, mew=1.3, label="mean of last 100 epochs"),
               Line2D([], [], ls="", marker="s", ms=6, color=BLUE, label="PointNet family"),
               Line2D([], [], ls="", marker="s", ms=6, color=OTHER, label="other encoders")]
    if reference:
        handles.append(Line2D([], [], color=MUTED, lw=0.9, ls=(0, (3, 2)), label="Phase D reference"))
    leg = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.6, 0.0), ncol=len(handles),
                     frameon=False, fontsize=7.3, handletextpad=0.3, columnspacing=1.2)
    for t in leg.get_texts():
        t.set_color(INK2)
    data = "" if len(groups) > 1 else f"trained on {GROUPS[groups[0]]}; "
    fig.text(0.6, -0.30 / fig.get_figheight(), f"{data}406 validation galaxies at z = 0; chance {CHANCE}%",
             ha="center", va="top", fontsize=7, color=MUTED)          # below the legend, whatever the height
    save(fig, out, "stage_e_leaderboard")


def fig_axes_complete(out: Path) -> None:
    """The lever measured within the complete dataset: PointNet without (e18) and with principal axes (e32) —
    validation R@1 over training, and R@1 per modality pair at each run's best epoch."""
    runs = {"PointNet (e18)": ("e18_complete_independent", MUTED),
            "PointNet + principal axes (e32)": ("e32_complete_principal", BLUE)}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.8, 3.5), gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.5})
    best = {}
    for label, (name, colour) in runs.items():
        val, key = history_of(name)
        ep = [v["epoch"] for v in val]
        r1 = [100 * v[key] for v in val]
        ax.plot(ep, r1, color=colour, lw=1.4, label=label)
        b = max(val, key=lambda v: v[key])
        best[label] = {"mean": 100 * b[key], **{f"{a}-{c}": 50 * (b[f"r1/{a}->{c}"] + b[f"r1/{c}->{a}"])
                                                for a, c in (("stars", "dm"), ("stars", "gas"), ("dm", "gas"))}}
    style(ax, grid="y")
    ax.set_xlim(0, 600)
    ax.set_ylim(0, 70)
    axis_labels(ax, "epoch", "validation R@1 (%)")
    ax.set_title("over training", fontsize=8.5, color=INK, loc="left")
    leg = ax.legend(loc="lower right", frameon=False, fontsize=7.6)
    for t in leg.get_texts():
        t.set_color(INK2)
    rows = [("mean (6 directions)", "mean"), ("stars–DM", "stars-dm"), ("stars–gas", "stars-gas"),
            ("DM–gas", "dm-gas")]
    (l0, c0), (l1, c1) = [(lab, col) for lab, (_, col) in runs.items()]
    for i, (name, k) in enumerate(rows):
        if i % 2 == 0:
            bx.axhspan(i - 0.5, i + 0.5, color=BAND, lw=0, zorder=0)
        o, n = best[l0][k], best[l1][k]
        bx.plot([o, n], [i, i], color=AXIS, lw=1.6, zorder=1, solid_capstyle="butt")
        bx.plot([o], [i], ls="", marker="o", ms=6, color=c0, mec="white", mew=0.6, zorder=3)
        bx.plot([n], [i], ls="", marker="o", ms=6, color=c1, mec="white", mew=0.6, zorder=3)
        right = max(o, n) < 80
        bx.text(max(o, n) + 2 if right else min(o, n) - 2, i, f"{n - o:+.1f}", ha="left" if right else "right",
                va="center", fontsize=7.8, color=BLUE if n > o else INK2)
    style(bx, grid="x")
    bx.set_xlim(0, 100)
    bx.set_ylim(len(rows) - 0.5, -0.5)
    bx.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7.8, color=INK2)
    bx.tick_params(axis="y", length=0)
    axis_labels(bx, "R@1 at the best epoch (%)")
    bx.set_title("per modality pair", fontsize=8.5, color=INK, loc="left")
    fig.text(0.5, -0.05, "complete dataset (17,480 training galaxies), independent rotations, 406 validation "
             "galaxies at z = 0; one seed each", ha="center", va="top", fontsize=6.8, color=MUTED)
    save(fig, out, "stage_e_axes")


def fig_levers(out: Path) -> None:
    """Training data (v3 → complete) and principal axes, the two changes that helped: best R@1 of PointNet."""
    plain = [run_scores(r)["best"] for r in ("e01_independent", "e12_independent_zc20")]
    axes_v3 = [run_scores(r)["best"] for r in ("e14_principal_zc20", "e15_principal_seed2", "e16_principal_seed3")]
    big_plain, big_axes = run_scores("e18_complete_independent")["best"], run_scores("e32_complete_principal")["best"]
    r = lambda v: round(float(v), 1)                                # noqa: E731  gains from the values shown
    lines = {"PointNet": (r(np.mean(plain)), r(big_plain), MUTED),
             "PointNet + principal axes": (r(np.mean(axes_v3)), r(big_axes), BLUE)}
    fig, ax = plt.subplots(figsize=(5.4, 3.9))
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(35, 66)
    ax.plot([0, 0], [min(axes_v3), max(axes_v3)], color=BLUE, lw=6, alpha=0.22, solid_capstyle="butt")  # seed range
    (p0, p1, _), (a0, a1, _) = lines["PointNet"], lines["PointNet + principal axes"]
    for name, (a, b, c) in lines.items():
        ax.plot([0, 1], [a, b], color=c, lw=2.2, solid_capstyle="round")
        (x0, y0), (x1, y1) = ax.transData.transform([(0, a), (1, b)])
        angle = np.degrees(np.arctan2(y1 - y0, x1 - x0))       # the line's slope as drawn
        up = 1 if c == BLUE else -1                             # blue label above its line, grey below
        off = 7 * up * np.array([-np.sin(np.radians(angle)), np.cos(np.radians(angle))])
        ax.annotate(f"more data +{b - a:.1f}", xy=(0.5, (a + b) / 2), xytext=off, textcoords="offset points",
                    rotation=angle, rotation_mode="anchor", ha="center", va="bottom" if up > 0 else "top",
                    fontsize=7.8, color=BLUE if c == BLUE else INK2)
    for x, lo, hi, ha in ((-0.04, p0, a0, "right"), (1.04, p1, a1, "left")):     # end values, the axes gain between
        ax.text(x, hi, f"{hi:.1f}", ha=ha, va="center", fontsize=8.5, color=INK)
        ax.text(x, lo, f"{lo:.1f}", ha=ha, va="center", fontsize=8.5, color=INK)
        ax.text(x, (lo + hi) / 2, f"axes +{hi - lo:.1f}", ha=ha, va="center", fontsize=7.6, color=BLUE)
    ax.set_xticks([0, 1], ["v3\n3,036 galaxies, z = 0", "complete\n17,480 galaxies, z = 0–1"], fontsize=8,
                  color=INK2)
    style(ax, grid="y")
    axis_labels(ax, None, "best validation R@1 (%)")
    handles = [Line2D([], [], color=MUTED, lw=2.2, label="PointNet"),
               Line2D([], [], color=BLUE, lw=2.2, label="PointNet + principal axes")]
    leg = ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=8)
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.text(0.5, -0.04, "independent rotations, 406 validation galaxies at z = 0; principal axes on v3: mean of 3 "
             f"seeds (band: {min(axes_v3):.1f}–{max(axes_v3):.1f}), on complete: 1 seed", ha="center", va="top",
             fontsize=6.8, color=MUTED)
    save(fig, out, "stage_e_levers")


def fig_shortcut(out: Path, points: dict) -> None:
    """Shared-rotation runs scored as trained and with every modality rotated on its own."""
    rows = []
    for p in points["pairs"]:
        if p["old"]["rotation"] != "shared":
            continue
        for side, pts in (("old", "4,096"), ("new", "8,192")):
            ev = p["evaluation"]
            s = p[side]
            rows.append({"label": f"{p['label']}, {pts} points", "run": s["run"].split("_")[0],
                         "shared": ev["own"]["all"][side], "independent": ev["independent"]["all"][side],
                         "running": not s["finished"], "epoch": s["epochs_done"]})
    best_indep = run_scores("e32_complete_principal")["best"]
    n = len(rows)
    fig, ax = plt.subplots(figsize=(8.0, 0.42 * n + 1.2))
    for i, r in enumerate(rows):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color=BAND, lw=0, zorder=0)
        keeps = r["independent"] > 0.8 * r["shared"]                # the one that did not take the shortcut
        c = BLUE if keeps else INK2
        ax.plot([r["independent"], r["shared"]], [i, i], color=AXIS, lw=1.4, zorder=1, solid_capstyle="butt")
        ax.plot([r["shared"]], [i], ls="", marker="o", ms=6, mfc="white", mec=c, mew=1.3, zorder=3)
        ax.plot([r["independent"]], [i], ls="", marker="o", ms=6.4, color=c, mec="white", mew=0.6, zorder=4)
        ax.text(104, i, f"{r['shared']:.1f} → {r['independent']:.1f}", ha="left", va="center", fontsize=7.6,
                color=BLUE if keeps else INK)
    ax.axvline(best_indep, color=BLUE, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.text(best_indep - 0.8, -0.9, f"best run trained with independent rotations (e32): {best_indep:.1f}",
            ha="right", va="bottom", fontsize=7, color=BLUE)
    style(ax, grid="x")
    ax.set_xlim(0, 124)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(n - 0.5, -1.05)
    labels = [f"{r['label']} ({r['run']})" + (f"\nstill training (epoch {r['epoch']})" if r["running"] else "")
              for r in rows]
    ax.set_yticks(range(n), labels, fontsize=7.4, color=INK2)
    ax.tick_params(axis="y", length=0)
    axis_labels(ax, "validation R@1 (%)")
    handles = [Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec=INK2, mew=1.3,
                      label="scored as trained (shared rotations)"),
               Line2D([], [], ls="", marker="o", ms=6.4, color=INK2, mec="white",
                      label="scored with independent rotations")]
    leg = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False,
                     fontsize=7.5, handletextpad=0.3, columnspacing=1.6)
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.text(0.5, -0.045, "shared rotations let a model match galaxies by their orientation; rotating each modality "
             f"on its own removes that shortcut · 406 galaxies at z = 0, chance {CHANCE}%", ha="center", va="top",
             fontsize=6.8, color=MUTED)
    save(fig, out, "stage_e_shortcut")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=None, help="default outputs/clip/stage_e/slides (with "
                                                               "--complete-only: slides_complete)")
    ap.add_argument("--complete-only", action="store_true",
                    help="only runs trained on the complete dataset: no v3 rows, no Phase D line, and the "
                         "principal-axes comparison e18/e32 (stage_e_axes) in place of the v3-vs-complete levers")
    args = ap.parse_args(argv)
    args.out = args.out or STAGE_E / ("slides_complete" if args.complete_only else "slides")
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "axes.unicode_minus": True})
    points = json.loads(POINTS.read_text()) if POINTS.exists() else None
    if points is not None and not all("evaluation" in p for p in points["pairs"]):
        points = None
    rows = leaderboard_rows(points, ("complete",) if args.complete_only else tuple(GROUPS))
    for r in rows:
        print(f"{r['group']:9s} {r['label']:30s} best {r['best']:5.1f}  last100 "
              f"{'' if r['last100'] is None else format(r['last100'], '5.1f'):>5s}  {r['detail']}")
    fig_leaderboard(args.out, rows, reference=not args.complete_only)
    (fig_axes_complete if args.complete_only else fig_levers)(args.out)
    if points is not None:
        fig_shortcut(args.out, points)                     # every pair there is trained on the complete dataset
    else:
        print(f"no evaluated {POINTS}: run tools/compare_points.py --evaluate first; shortcut figure skipped")
    print(f"wrote {args.out}/stage_e_leaderboard, " + ("stage_e_axes" if args.complete_only else "stage_e_levers")
          + (", stage_e_shortcut" if points else ""))


if __name__ == "__main__":
    main()
