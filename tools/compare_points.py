"""How much going from 4,096 to 8,192 points per cloud changed each architecture: pairs of Stage E runs that differ
only in `points` (e19 -> e27 PointNet, e21 -> e28 patch transformer, e22 -> e29 Vector Neurons, e25 -> e30 PointNet++,
e26 -> e31 PointNeXt; all on the complete dataset, validated on snapshot 99's 406 galaxies).

    PYTHONPATH=pylibs:. python -s tools/compare_points.py [--out outputs/clip/stage_e/points_8192] \
        [--evaluate --data /cluster/projects/ska/illustris/tng50-1.pointclouds/complete --device cuda]
        [--pairs "PointNet=e19_complete_shared,e27_complete_shared_p8192" ...]

From the training histories (always): best validation R@1 and its epoch, the mean of the last 100 epochs (20
validations, one every 5 epochs), R@1 per modality pair at the best epoch, the GPU memory peak and the median time per
epoch with the GPU it ran on, and whether a run is still going (its numbers are then provisional).

With --evaluate (a GPU node: figures go to fresko): each run's best.pt embeds snapshot 99's frozen validation clouds
again, in the run's own rotation mode and with every modality rotated on its own. Four of the five pairs were trained
with shared rotations, where R@1 is mostly the orientation shortcut (near 96%); independent rotations remove it, so
that column says whether the extra points help the actual alignment. Every retrieval hit is kept per galaxy, and a
paired bootstrap over galaxies (the same resampled galaxies for both runs of a pair) gives a 95% interval for each
8,192 - 4,096 difference. The own-mode score must reproduce the logged best R@1 (printed as a check). Embeddings are
cached in OUT/cache and recomputed when a best.pt changes.

Writes OUT/points_comparison.json and .csv, and the figures OUT/points_curves (validation R@1 per epoch, one panel
per architecture) and OUT/points_summary (4,096 against 8,192 per architecture; `--with-memory` adds a GPU memory
panel, which is always in the tables), PDF and PNG.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from clip_report import AXIS, BAND, BLUE, INK, INK2, MUTED, axis_labels, save, style                  # noqa: E402

import matplotlib.pyplot as plt                                                                      # noqa: E402
from matplotlib.lines import Line2D                                                                  # noqa: E402

STAGE_E = REPO / "outputs" / "clip" / "stage_e"
DEFAULT_PAIRS = [("PointNet", "e19_complete_shared", "e27_complete_shared_p8192"),
                 ("patch transformer", "e21_complete_patch_shared", "e28_complete_patch_shared_p8192"),
                 ("Vector Neurons", "e22_complete_vn", "e29_complete_vn_p8192"),
                 ("PointNet++", "e25_complete_pointnet2_shared", "e30_complete_pointnet2_shared_p8192"),
                 ("PointNeXt", "e26_complete_pointnext_shared", "e31_complete_pointnext_shared_p8192")]
MODS = ("stars", "dm", "gas")
DIRS = [("stars", "dm"), ("dm", "stars"), ("stars", "gas"), ("gas", "stars"), ("dm", "gas"), ("gas", "dm")]
MOD_PAIRS = [("stars", "dm"), ("stars", "gas"), ("dm", "gas")]
PAIR_NAME = {"stars-dm": "stars–DM", "stars-gas": "stars–gas", "dm-gas": "DM–gas"}
OLD, NEW = MUTED, BLUE                     # 4,096 points: grey (before); 8,192: blue (after)
LOG_DIR = REPO / "slurm" / "log"


# ------------------------------------------------------------------------------------------------------ histories
def find_log(run_name: str) -> Path | None:
    """The SLURM log of a run: the clip_*.out whose first line sets run_name=<run_name>."""
    pat = re.compile(r"run_name=" + re.escape(run_name) + r"(\s|$)")
    for f in sorted(LOG_DIR.glob("clip_*.out")):
        with f.open(errors="replace") as fh:
            if pat.search(fh.readline()):
                return f
    return None


def gpus_of(log: Path | None) -> list[str]:
    """The GPU model(s) a run used, from nvidia-smi's line after each job start (a requeue appends another)."""
    if log is None:
        return []
    names = re.findall(r"^NVIDIA ([^,\n]+), \d+ MiB", log.read_text(errors="replace"), flags=re.M)
    return list(dict.fromkeys(names))


def summarise(run: Path) -> dict:
    """The numbers of one run from its history.json and config.json (R@1 in %, without gas-HI)."""
    h = json.loads((run / "history.json").read_text())
    cfg = json.loads((run / "config.json").read_text())
    val = [v for v in h["val"] if v["epoch"] > 0]
    key = "r1/mean_no_gas_hi" if "r1/mean_no_gas_hi" in val[0] else "r1/mean"
    best = max(val, key=lambda v: v[key])
    last = val[-1]["epoch"]
    tail = [v[key] for v in val if v["epoch"] > last - 100]
    done = len(h["train_loss"])
    epoch_s = h.get("epoch_s", [])
    peak = h.get("gpu_peak_gb")
    return {
        "run": run.name, "rotation": cfg["rotation"], "points": int(cfg["points"]), "encoder": cfg["encoder"],
        "epochs_planned": int(cfg["epochs"]), "epochs_done": done, "finished": done >= int(cfg["epochs"]),
        "best": 100 * best[key], "best_epoch": int(best["epoch"]), "last100": 100 * float(np.mean(tail)),
        "final": 100 * val[-1][key],
        "pairs_at_best": {f"{a}-{b}": 50 * (best[f"r1/{a}->{b}"] + best[f"r1/{b}->{a}"]) for a, b in MOD_PAIRS},
        "curve": [[int(v["epoch"]), 100 * v[key]] for v in val],
        "gpu_peak_gib": float(max(peak)) if isinstance(peak, list) and peak else (float(peak) if peak else None),
        "epoch_s_median": float(np.median(epoch_s[1:])) if len(epoch_s) > 1 else None,
        "gpus": gpus_of(find_log(cfg["run_name"])),
    }


# ----------------------------------------------------------------------------------------------------- evaluation
def embeddings(run: Path, mode: str, args) -> dict:
    """Embeddings of snapshot 99's validation galaxies by the run's best.pt, every modality rotated as `mode` says;
    cached until best.pt changes."""
    best = run / "best.pt"
    meta = {"run": str(run.resolve()), "mode": mode, "best_mtime": best.stat().st_mtime, "best_size": best.stat().st_size}
    cache = args.out / "cache" / f"{run.name}__{mode}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            if json.loads(str(z["meta"])) == meta:
                return {k: z[k] for k in z.files if k != "meta"}
    import torch                                                                                     # noqa: F401
    from galaxyclip3d.evaluation import embed, load_run, run_dataset
    cfg, model, ck = load_run(run, data=args.data, overrides=["snapshots=[99]"])
    res = embed({"run": model}, run_dataset(cfg, "val", rotation=mode), device=args.device, batch_size=args.batch,
                workers=args.workers)
    e = {m: res["run"][m] for m in MODS}
    e.update(mask=res["mask"], subhalo=res["subhalo"], epoch=np.int64(ck.get("epoch", -1)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, meta=json.dumps(meta), **e)
    print(f"  embedded {run.name} ({mode} rotations, best.pt of epoch {int(e['epoch'])})", flush=True)
    return e


def hits(e: dict) -> tuple[np.ndarray, dict]:
    """(subhalo ids, {direction: 1/0 per galaxy whether its partner is the nearest of the gallery, NaN where the
    galaxy lacks one of the two modalities}). The gallery of a direction is every galaxy with both modalities."""
    from galaxyclip3d.multimodal import MODALITIES
    has = {m: e["mask"][:, MODALITIES.index(m)].astype(bool) for m in MODS}
    out = {}
    for a, b in DIRS:
        rows = np.flatnonzero(has[a] & has[b])
        sims = e[a][rows] @ e[b][rows].T                  # unit vectors: cosine similarity
        h = np.full(len(e["mask"]), np.nan)
        h[rows] = (sims.argmax(axis=1) == np.arange(len(rows))).astype(float)
        out[f"{a}->{b}"] = h
    return e["subhalo"], out


def r1(h: dict, idx: np.ndarray | None = None, directions=None):
    """Mean R@1 (%) over the directions (default all six), on all galaxies or on resampled ones (idx: n_boot x n)."""
    directions = directions or list(h)
    if idx is None:
        return 100 * float(np.mean([np.nanmean(h[d]) for d in directions]))
    return 100 * np.mean([np.nanmean(h[d][idx], axis=1) for d in directions], axis=0)


def compare(h_old: dict, h_new: dict, n_boot: int, seed: int = 0) -> dict:
    """R@1 of both runs, overall and per modality pair, with 95% intervals, and the paired difference new - old."""
    n = len(next(iter(h_old.values())))
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    groups = {"all": None, **{f"{a}-{b}": [f"{a}->{b}", f"{b}->{a}"] for a, b in MOD_PAIRS}}
    out = {}
    for g, dirs in groups.items():
        bo, bn = r1(h_old, idx, dirs), r1(h_new, idx, dirs)
        out[g] = {"old": r1(h_old, None, dirs), "new": r1(h_new, None, dirs),
                  "old_ci": np.percentile(bo, [2.5, 97.5]).tolist(), "new_ci": np.percentile(bn, [2.5, 97.5]).tolist(),
                  "delta": r1(h_new, None, dirs) - r1(h_old, None, dirs),
                  "delta_ci": np.percentile(bn - bo, [2.5, 97.5]).tolist()}
    return out


def evaluate_pair(old: Path, new: Path, rotation: str, args) -> dict:
    """{mode: comparison} for the run's own mode and, for shared-rotation runs, for independent rotations too."""
    modes = [rotation] + (["independent"] if rotation != "independent" else [])
    res = {}
    for mode in modes:
        sub_o, h_o = hits(embeddings(old, mode, args))
        sub_n, h_n = hits(embeddings(new, mode, args))
        if not np.array_equal(sub_o, sub_n):                 # align by subhalo if the frozen sets differ in order
            common, io, inn = np.intersect1d(sub_o, sub_n, return_indices=True)
            h_o = {d: v[io] for d, v in h_o.items()}
            h_n = {d: v[inn] for d, v in h_n.items()}
            print(f"  note: {old.name} and {new.name} share {len(common)} galaxies", flush=True)
        res["own" if mode == rotation else "independent"] = {"mode": mode, **compare(h_o, h_n, args.boot)}
    return res


# -------------------------------------------------------------------------------------------------------- figures
def label_of(p: dict) -> str:
    rot = "shared" if p["old"]["rotation"] == "shared" else "independent"
    running = [s for s in (p["old"], p["new"]) if not s["finished"]]
    extra = "".join(f" · {s['points']:,} still training" for s in running)
    return f"{p['label']}\n{rot} rotations{extra}"


def fig_curves(out: Path, pairs: list) -> None:
    """Validation R@1 per epoch, one panel per architecture, 4,096 against 8,192 points (lines, no markers)."""
    cols = 3
    rows = (len(pairs) + cols) // cols                  # one slot more than panels: the legend sits there
    fig, axes = plt.subplots(rows, cols, figsize=(8.4, 2.55 * rows + 0.4), squeeze=False,
                             gridspec_kw={"wspace": 0.28, "hspace": 0.62})
    for ax, p in zip(axes.flat, pairs):
        for s, colour, lw in ((p["old"], OLD, 1.1), (p["new"], NEW, 1.3)):
            ep, v = np.array(s["curve"]).T
            ax.plot(ep, v, color=colour, lw=lw, solid_joinstyle="round")
        style(ax, grid="y")
        ax.set_xlim(0, max(p["old"]["epochs_planned"], p["new"]["epochs_planned"]))
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        rot = "shared" if p["old"]["rotation"] == "shared" else "independent"
        ax.set_title(f"{p['label']}\n{rot} rotations", fontsize=8.5, color=INK, loc="left", linespacing=1.25)
        d = p["new"]["best"] - p["old"]["best"]
        run = "" if p["new"]["finished"] else f"\n8,192 still training (epoch {p['new']['epochs_done']})"
        ax.text(0.98, 0.04, f"best {p['old']['best']:.1f} → {p['new']['best']:.1f} ({d:+.1f}){run}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=6.8, color=INK2, linespacing=1.3)
        axis_labels(ax, "epoch", "val R@1 (%)")
    for ax in axes.flat[len(pairs):]:
        ax.set_axis_off()
    spare = axes.flat[len(pairs)] if len(pairs) < rows * cols else None
    handles = [Line2D([], [], color=OLD, lw=1.1, label="4,096 points"), Line2D([], [], color=NEW, lw=1.3,
                                                                                  label="8,192 points")]
    if spare is not None:
        leg = spare.legend(handles=handles, loc="center left", frameon=False, fontsize=8)
        spare.text(0.0, 0.18, "R@1: mean of the six retrieval\ndirections, snapshot 99's 406\nvalidation galaxies, "
                   "each run's own\nrotation mode", transform=spare.transAxes, fontsize=7, color=MUTED, va="top")
    else:
        leg = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False,
                         fontsize=8)
    for t in leg.get_texts():
        t.set_color(INK2)
    save(fig, out, "points_curves")


def dumbbell(ax, pairs: list, values: list, cis: list | None, xlabel: str, xlim: tuple, notes: list | None) -> None:
    """One row per architecture: the 4,096 value (grey) joined to the 8,192 value (blue)."""
    for i in range(len(pairs)):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color=BAND, lw=0, zorder=0)
    for i, (o, n) in enumerate(values):
        if o is None or n is None:
            continue
        if cis is None:                            # plain dumbbell: one connector on the row
            ax.plot([o, n], [i, i], color=AXIS, lw=1.6, zorder=1, solid_capstyle="butt")
            lo_all, hi_all = min(o, n), max(o, n)
        else:                                      # each value on its own line with its interval
            for (lo, hi), c, dy in zip(cis[i], (OLD, NEW), (-0.16, 0.16)):
                ax.plot([lo, hi], [i + dy, i + dy], color=c, lw=0.9, zorder=2, solid_capstyle="butt")
            lo_all, hi_all = min(cis[i][0][0], cis[i][1][0]), max(cis[i][0][1], cis[i][1][1])
        ax.plot([o], [i - (0.16 if cis else 0)], ls="", marker="o", ms=5.2, color=OLD, mec="white", mew=0.5, zorder=3)
        ax.plot([n], [i + (0.16 if cis else 0)], ls="", marker="o", ms=5.2, color=NEW, mec="white", mew=0.5, zorder=3)
        if notes is not None and notes[i]:
            span = xlim[1] - xlim[0]
            right = hi_all < xlim[0] + 0.62 * span       # room on the right of the dots, else on their left
            ax.text(hi_all + 0.02 * span if right else lo_all - 0.02 * span, i, notes[i],
                    ha="left" if right else "right", va="center", fontsize=6.8, color=INK2, zorder=4)
    style(ax, grid="x")
    ax.set_xlim(*xlim)
    ax.set_ylim(len(pairs) - 0.5, -0.5)
    axis_labels(ax, xlabel)


def fig_summary(out: Path, pairs: list, memory: bool = False) -> None:
    """Per architecture: best R@1 as trained, R@1 with independent rotations (if evaluated) and, with `memory`, the
    GPU memory (always in the tables)."""
    evaluated = all("evaluation" in p for p in pairs)
    panels = ["own"] + (["independent"] if evaluated else []) + (["memory"] if memory else [])
    widths = {"own": 1.0, "independent": 1.0, "memory": 0.62}
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 + 2.6 * len(panels), 0.62 * len(pairs) + 1.3),
                             sharey=True, gridspec_kw={"wspace": 0.10, "width_ratios": [widths[k] for k in panels]})
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, panels):
        if k == "memory":
            vals = [(p["old"]["gpu_peak_gib"], p["new"]["gpu_peak_gib"]) for p in pairs]
            notes = [f"×{n / o:.1f}" if o and n else "" for o, n in vals]
            top = max(v for pair in vals for v in pair if v)
            dumbbell(ax, pairs, vals, None, "GPU memory, batch 256 (GiB)", (0, top * 1.12), None)
            for i, note in enumerate(notes):
                ax.text(vals[i][1], i - 0.32, note, ha="center", va="bottom", fontsize=6.8, color=INK2)
            ax.set_title("memory", fontsize=8.5, color=INK, loc="left")
            continue
        if k == "own":
            if evaluated:
                comps = [p["evaluation"]["own"]["all"] for p in pairs]
            else:
                comps = [{"old": p["old"]["best"], "new": p["new"]["best"], "delta": p["new"]["best"] - p["old"]["best"]}
                         for p in pairs]
            title = "as trained: best val R@1"
        else:
            comps = [p["evaluation"]["independent"]["all"] if "independent" in p["evaluation"]
                     else p["evaluation"]["own"]["all"] for p in pairs]
            title = "independent rotations (shortcut removed)"
        vals = [(c["old"], c["new"]) for c in comps]
        cis = [(c["old_ci"], c["new_ci"]) for c in comps] if evaluated else None
        notes = [f"{c['delta']:+.1f}" + (f" [{c['delta_ci'][0]:+.1f}, {c['delta_ci'][1]:+.1f}]" if "delta_ci" in c
                                          else "") for c in comps]
        dumbbell(ax, pairs, vals, cis, "R@1 (%)", (0, 112), notes)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    axes[0].set_yticks(range(len(pairs)), [label_of(p) for p in pairs], fontsize=7.4, color=INK2)
    axes[0].tick_params(axis="y", length=0)
    handles = [Line2D([], [], ls="", marker="o", ms=5.2, color=OLD, mec="white", mew=0.5, label="4,096 points"),
               Line2D([], [], ls="", marker="o", ms=5.2, color=NEW, mec="white", mew=0.5, label="8,192 points")]
    leg = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.0), ncol=2, frameon=False,
                     fontsize=7.5)
    for t in leg.get_texts():
        t.set_color(INK2)
    note = ("number: 8,192 − 4,096" + (", [95% interval, paired bootstrap over galaxies]; lines: 95% intervals"
                                         if evaluated else ""))
    fig.text(0.55, -0.045, note, ha="center", va="top", fontsize=7, color=MUTED)
    save(fig, out, "points_summary")


# -------------------------------------------------------------------------------------------------------- outputs
def write_tables(out: Path, pairs: list) -> None:
    clean = [{k: ({kk: vv for kk, vv in v.items() if kk != "curve"} if k in ("old", "new") else v)
              for k, v in p.items()} for p in pairs]
    (out / "points_comparison.json").write_text(json.dumps({"pairs": clean}, indent=1) + "\n")
    cols = ["architecture", "rotation", "run_4096", "run_8192", "status", "best_4096", "best_8192", "delta_best",
            "last100_4096", "last100_8192", "delta_last100",
            *[f"{k}_{n}" for n in PAIR_NAME for k in ("delta_best",)],
            "indep_4096", "indep_8192", "indep_delta", "indep_delta_lo", "indep_delta_hi",
            "gpu_gib_4096", "gpu_gib_8192", "epoch_s_4096", "epoch_s_8192", "gpus_4096", "gpus_8192"]
    with (out / "points_comparison.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for p in pairs:
            o, n = p["old"], p["new"]
            ind = (p.get("evaluation", {}).get("independent") or p.get("evaluation", {}).get("own") or {}).get("all")
            status = "finished" if o["finished"] and n["finished"] else "running: " + ", ".join(
                f"{s['run']} epoch {s['epochs_done']}" for s in (o, n) if not s["finished"])
            w.writerow([p["label"], o["rotation"], o["run"], n["run"], status, f"{o['best']:.1f}", f"{n['best']:.1f}",
                        f"{n['best'] - o['best']:+.1f}", f"{o['last100']:.1f}", f"{n['last100']:.1f}",
                        f"{n['last100'] - o['last100']:+.1f}",
                        *[f"{n['pairs_at_best'][k] - o['pairs_at_best'][k]:+.1f}" for k in PAIR_NAME],
                        *([f"{ind['old']:.1f}", f"{ind['new']:.1f}", f"{ind['delta']:+.1f}",
                           f"{ind['delta_ci'][0]:+.1f}", f"{ind['delta_ci'][1]:+.1f}"] if ind else [""] * 5),
                        f"{o['gpu_peak_gib']:.1f}" if o["gpu_peak_gib"] else "",
                        f"{n['gpu_peak_gib']:.1f}" if n["gpu_peak_gib"] else "",
                        f"{o['epoch_s_median']:.0f}" if o["epoch_s_median"] else "",
                        f"{n['epoch_s_median']:.0f}" if n["epoch_s_median"] else "",
                        " / ".join(o["gpus"]), " / ".join(n["gpus"])])


def print_table(pairs: list) -> None:
    print(f"{'architecture':18s} {'rot':5s} {'best 4k':>8s} {'best 8k':>8s} {'Δ':>6s} {'last100 Δ':>9s}  "
          f"{'S-DM Δ':>7s} {'S-gas Δ':>7s} {'DM-gas Δ':>8s}  {'GiB 4k→8k':>12s}  status")
    for p in pairs:
        o, n = p["old"], p["new"]
        pd = {k: n["pairs_at_best"][k] - o["pairs_at_best"][k] for k in PAIR_NAME}
        status = "finished" if o["finished"] and n["finished"] else ", ".join(
            f"{s['points']} at epoch {s['epochs_done']}" for s in (o, n) if not s["finished"])
        mem = (f"{o['gpu_peak_gib']:.0f}→{n['gpu_peak_gib']:.0f}" if o["gpu_peak_gib"] and n["gpu_peak_gib"] else "")
        print(f"{p['label']:18s} {o['rotation'][:5]:5s} {o['best']:8.1f} {n['best']:8.1f} {n['best'] - o['best']:+6.1f} "
              f"{n['last100'] - o['last100']:+9.1f}  {pd['stars-dm']:+7.1f} {pd['stars-gas']:+7.1f} "
              f"{pd['dm-gas']:+8.1f}  {mem:>12s}  {status}")
        for mode, ev in p.get("evaluation", {}).items():
            a = ev["all"]
            print(f"{'':18s} {mode:11s} R@1 {a['old']:.1f} → {a['new']:.1f}  Δ {a['delta']:+.1f} "
                  f"[{a['delta_ci'][0]:+.1f}, {a['delta_ci'][1]:+.1f}]" +
                  (f"   (logged best {o['best']:.1f} / {n['best']:.1f})" if mode == "own" else ""))


# ----------------------------------------------------------------------------------------------------------- main
def parse_pairs(items: list[str] | None) -> list[tuple[str, Path, Path]]:
    if not items:
        return [(lab, STAGE_E / a, STAGE_E / b) for lab, a, b in DEFAULT_PAIRS]
    out = []
    for item in items:
        lab, _, runs = item.partition("=")
        a, _, b = runs.partition(",")
        if not (lab and a and b):
            raise SystemExit(f"--pairs entries look like 'label=run_4096,run_8192', got {item!r}")
        out.append((lab, *(Path(r) if "/" in r else STAGE_E / r for r in (a, b))))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pairs", nargs="+", help="'label=run_4096,run_8192' (folder names in outputs/clip/stage_e or "
                                               "paths); default: the five Stage E pairs")
    ap.add_argument("--out", type=Path, default=STAGE_E / "points_8192")
    ap.add_argument("--evaluate", action="store_true", help="re-embed the validation galaxies with each best.pt "
                                                            "(own and independent rotations) for paired intervals")
    ap.add_argument("--data", type=Path, default=Path("/cluster/projects/ska/illustris/tng50-1.pointclouds/complete"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--with-memory", action="store_true", help="add the GPU memory panel to points_summary")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "axes.unicode_minus": True})

    pairs = []
    for label, old, new in parse_pairs(args.pairs):
        o, n = summarise(old), summarise(new)
        if (o["points"], n["points"]) != (4096, 8192):
            print(f"note: {label} compares {o['points']:,} with {n['points']:,} points", flush=True)
        if o["rotation"] != n["rotation"] or o["encoder"] != n["encoder"]:
            raise SystemExit(f"{label}: the two runs differ in more than the points ({o['encoder']}/{o['rotation']} "
                             f"vs {n['encoder']}/{n['rotation']})")
        p = {"label": label, "old": o, "new": n}
        if args.evaluate:
            p["evaluation"] = evaluate_pair(old, new, o["rotation"], args)
        pairs.append(p)
    print_table(pairs)
    write_tables(args.out, pairs)
    fig_curves(args.out, pairs)
    fig_summary(args.out, pairs, args.with_memory)
    print(f"wrote {args.out}/points_comparison.json, .csv, points_curves and points_summary")


if __name__ == "__main__":
    main()
