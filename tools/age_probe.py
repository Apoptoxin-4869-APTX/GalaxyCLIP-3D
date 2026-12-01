"""How well a galaxy property (default: the mean stellar age) can be read off frozen embeddings, next to simple
baselines. Probes are fitted on the training galaxies and scored on the validation galaxies.

    PYTHONPATH=pylibs:. python -s tools/age_probe.py \
        --runs outputs/clip/stage_e/e19_complete_shared outputs/clip/stage_e/e23_complete_shared_noage \
               outputs/clip/stage_e/e21_complete_patch_shared outputs/clip/stage_e/e24_complete_patch_shared_noage \
        --labels "e19 PointNet, age seen" "e23 PointNet, age hidden" "e21 patch, age seen" "e24 patch, age hidden" \
        --untrained outputs/clip/stage_e/e23_complete_shared_noage \
        --data /cluster/projects/ska/illustris/tng50-1.pointclouds/complete \
        --targets /cluster/projects/ska/illustris/tng50-1.pointclouds/v3 \
        --out outputs/clip/stage_e/age_probe [--property age_mean_gyr] [--device cuda]

Galaxies: snapshot 99, the only one with a targets.h5. age_mean_gyr there is the mass-weighted mean age of the stars
inside the training sphere, i.e. of the stars the clouds are drawn from. Training galaxies: one seeded draw each;
validation galaxies: their frozen clouds; every modality rotated on its own. The test set stays untouched. Every
setting of a probe (ridge strength, number of neighbours, MLP weight decay) is chosen by cross-validation on the
training galaxies; validation galaxies are only scored.

Features per modality:
  each run's best.pt embedding; --untrained: that run's architecture with its initial weights
  stats  the orientation-free numbers of clip_baselines.statistics (radii, shape, speeds, rotation, mean and spread of
         each physical value) of the cloud as the encoders get it; for the stars without the age column ("stats, no
         age"), split into its metallicity and its structure + kinematics numbers, and with the age column ("stats with
         age": a ceiling, as the mean age of the drawn stars estimates the target directly)
  mass   the stellar mass alone (log M*)
Probes: ridge regression (linear), k nearest neighbours (cosine on embeddings), an MLP with one hidden layer of 128
(5 seeds averaged). Scores on validation: R², RMSE and MAE with 95% bootstrap intervals over galaxies; for the linear
probe also the R² of what is left after the stellar-mass trend ("at fixed mass").

Writes OUT/results.json, OUT/predictions.npz (every validation prediction), OUT/cache/ (embeddings and statistics)
and the figures OUT/age_scatter, OUT/age_r2 and OUT/age_within_<tolerance> (PDF and PNG; the last also as JSON): the
share of validation galaxies predicted within ±--tolerance (default 0.5 Gyr) of the truth, with 95% bootstrap
intervals, next to what guessing the mean reaches. The scatter figure is landscape with two rows: each consecutive
pair of runs forms one column (e.g. with age on top, without age below), and the statistics with and without age
form the last. `--redraw --out OUT [--tolerance T]` draws all three figures again from results.json and
predictions.npz, without fitting anything.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from clip_baselines import statistics                                                       # noqa: E402
from clip_report import (AQUA, AXIS, BAND, BLUE, INK, INK2, MAGENTA, MUTED, NEUTRAL, ORANGE, RED,  # noqa: E402
                         YELLOW, axis_labels, save, style)
from galaxyclip3d.evaluation import embed, load_run, run_dataset, untrained_model          # noqa: E402
from galaxyclip3d.multimodal import MODALITIES                                              # noqa: E402
from galaxyclip3d.pointclouds.config import Config                                          # noqa: E402
from galaxyclip3d.probes import load_targets, lookup                                        # noqa: E402
from galaxyclip3d.train_clip import TrainConfig                                             # noqa: E402

import matplotlib.pyplot as plt                                                              # noqa: E402
from matplotlib.lines import Line2D                                                          # noqa: E402
from sklearn.exceptions import ConvergenceWarning                                            # noqa: E402
from sklearn.linear_model import Ridge                                                       # noqa: E402
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict                  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor                                            # noqa: E402
from sklearn.neural_network import MLPRegressor                                              # noqa: E402
from sklearn.pipeline import make_pipeline                                                   # noqa: E402
from sklearn.preprocessing import StandardScaler                                             # noqa: E402

MODS = ("stars", "dm", "gas")
MOD_NAME = {"stars": "stars", "dm": "dark matter", "gas": "gas"}
DATA_KEYS = ("radius", "points", "common_radii", "gas_required", "dm_aperture", "rvmax_subset", "min_particles",
             "modalities")
PROBES = ("linear", "knn", "mlp")
PROBE_NAME = {"linear": "linear (ridge)", "knn": "nearest neighbours", "mlp": "MLP"}
PROBE_SHORT = {"linear": "linear", "knn": "kNN", "mlp": "MLP"}
FEW = ("stellar mass", "stats: metallicity only")      # one or two numbers: no MLP
PROBE_COLOUR = {"linear": BLUE, "knn": ORANGE, "mlp": AQUA}      # categorical slots 1-3 in their fixed order
COLUMN_COLOUR = (BLUE, ORANGE, AQUA, YELLOW, MAGENTA, RED)       # scatter: one per column (technique), fixed order
BASELINE = "#5f5e59"            # untrained network and stellar mass: a neutral dark enough to stay apart from AQUA
PROBE_MARKER = {"linear": "o", "knn": "s", "mlp": "^"}           # R² figure: colour is the technique, shape the probe
GRIDS = {"linear": {"ridge__alpha": list(np.logspace(-3, 5, 17))},
         "knn": {"kneighborsregressor__n_neighbors": [5, 10, 20, 40, 80]},
         "mlp": {"mlpregressor__alpha": [1e-3, 1e-1, 1e1]}}
N_STRUCT = 13          # clip_baselines.statistics: 13 structure + kinematics numbers, then mean and spread per value
STAR_AGE, STAR_Z = [13, 14], [15, 16]                       # the stars' age and metallicity numbers
STAT_ROWS = ("stats, no age", "stats: metallicity only", "stats: structure + kinematics", "stats with age")


# ------------------------------------------------------------------------------------------------------- features
def features(args, runs: dict, untrained) -> tuple[dict, dict]:
    """({split: {feature name: {modality: array}}}, {split: per-galaxy items}), embedded once and cached."""
    cfgs = {name: cfg for name, (cfg, _, _) in runs.items()}
    ref = next(iter(cfgs.values()))
    for name, cfg in cfgs.items():
        differ = [k for k in DATA_KEYS if getattr(cfg, k) != getattr(ref, k)]
        if differ:
            raise SystemExit(f"{name} uses other data settings ({differ}); probe it separately")
    seed = Config.load(args.data / "config.json").seed           # the dataset seed (the frozen clouds use it too)
    models = {name: model for name, (_, model, _) in runs.items()}
    if untrained is not None:
        models["untrained"] = untrained
    meta_runs = {n: {"run": str(Path(r).resolve()), "epoch": runs[n][2].get("epoch")} for n, r in zip(runs, args.runs)}
    feats, items = {}, {}
    for split in ("train", "val"):
        meta = {"split": split, "draw_seed": seed if split == "train" else None, "limit": args.limit,
                "rotation": "independent", "runs": meta_runs, "untrained": str(args.untrained)}
        cache = args.out / "cache" / f"{split}{'' if args.limit is None else f'_spread{args.limit}'}.npz"
        if cache.exists():
            with np.load(cache, allow_pickle=False) as z:
                if json.loads(str(z["meta"])) == meta:
                    feats[split] = {n: {m: z[f"{n}__{m}"] for m in MODS} for n in [*models, "stats"]}
                    items[split] = {k: z[k] for k in ("mask", "subhalo", "snapshot")}
                    print(f"{split}: {len(items[split]['subhalo']):,} galaxies from {cache}", flush=True)
                    continue
        ds = run_dataset(ref, split, rotation="independent", draw_seed=meta["draw_seed"])
        out = embed(models, ds, device=args.device, batch_size=args.batch, workers=args.workers, limit=args.limit,
                    per_cloud=statistics)
        feats[split] = {n: {m: out[n][m] for m in MODS} for n in models}
        feats[split]["stats"] = {m: out["per_cloud"][m] for m in MODS}
        items[split] = {k: out[k] for k in ("mask", "subhalo", "snapshot")}
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, meta=json.dumps(meta), **items[split],
                 **{f"{n}__{m}": v for n, d in feats[split].items() for m, v in d.items()})
        print(f"{split}: {len(items[split]['subhalo']):,} galaxies embedded", flush=True)
    return feats, items


def feature_sets(feats: dict, m: str, run_names: list[str], has_untrained: bool) -> dict:
    """{row name: (array, is_embedding)} for one modality of one split."""
    rows = {n: (feats[n][m], True) for n in run_names}
    if has_untrained:
        rows["untrained"] = (feats["untrained"][m], True)
    s = feats["stats"][m]
    if m == "stars":
        rows["stats, no age"] = (s[:, [*range(N_STRUCT), *STAR_Z]], False)
        rows["stats: metallicity only"] = (s[:, STAR_Z], False)
        rows["stats: structure + kinematics"] = (s[:, :N_STRUCT], False)
        rows["stats with age"] = (s, False)
    else:
        rows["stats, no age"] = (s, False)          # dark matter and gas clouds carry no age column anyway
        rows["stats: structure + kinematics"] = (s[:, :N_STRUCT], False)
    return rows


# ---------------------------------------------------------------------------------------------------------- probes
def pipeline(kind: str, embedding: bool, seed: int = 0):
    if kind == "linear":
        return make_pipeline(StandardScaler(), Ridge())
    if kind == "knn":
        if embedding:                              # the encoders compare embeddings by cosine similarity
            return make_pipeline(KNeighborsRegressor(metric="cosine", algorithm="brute"))
        return make_pipeline(StandardScaler(), KNeighborsRegressor())
    return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128,), early_stopping=True,
                                                        n_iter_no_change=20, max_iter=2000, random_state=seed))


def probe(kind: str, embedding: bool, xtr, ytr, xva, seeds: int = 5) -> tuple[np.ndarray, float, dict]:
    """(validation predictions, cross-validated R² on the training galaxies, the chosen setting)."""
    search = GridSearchCV(pipeline(kind, embedding), GRIDS[kind], scoring="r2",
                          cv=KFold(3 if kind == "mlp" else 5, shuffle=True, random_state=0))
    search.fit(xtr, ytr)
    chosen = {k.split("__")[1]: float(v) for k, v in search.best_params_.items()}
    if kind == "mlp":                              # several seeds, averaged: one MLP fit is noisy
        pred = np.mean([pipeline(kind, embedding, s).set_params(**search.best_params_).fit(xtr, ytr).predict(xva)
                        for s in range(seeds)], axis=0)
    else:
        pred = search.predict(xva)
    return pred, float(search.best_score_), chosen


def r2(y, p) -> float:
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def scores(y: np.ndarray, p: np.ndarray, rng: np.random.Generator, n_boot: int = 2000) -> dict:
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    r2s = np.array([r2(y[i], p[i]) for i in idx])
    rms = np.sqrt(((y[idx] - p[idx]) ** 2).mean(axis=1))
    return {"r2": r2(y, p), "r2_ci": np.percentile(r2s, [2.5, 97.5]).tolist(),
            "rmse": float(np.sqrt(((y - p) ** 2).mean())), "rmse_ci": np.percentile(rms, [2.5, 97.5]).tolist(),
            "mae": float(np.abs(y - p).mean())}


# ---------------------------------------------------------------------------------------------------------- figures
def fig_scatter(out: Path, panels: list, prop_label: str, unit: str) -> None:
    """True against predicted values on validation, one panel per feature set. Landscape, two rows: each consecutive
    pair of panels is one column (first on top), so a run with age sits above the same run without it. Each column
    (technique) has its own colour, in the palette's fixed order."""
    cols = (len(panels) + 1) // 2
    size, left, right, bottom, top, wgap, hgap = 2.35, 0.56, 0.12, 0.46, 0.30, 0.16, 0.40      # inches
    width, height = left + cols * size + (cols - 1) * wgap + right, bottom + 2 * size + hgap + top
    fig, axes = plt.subplots(2, cols, figsize=(width, height), squeeze=False)
    fig.subplots_adjust(left=left / width, right=1 - right / width, bottom=bottom / height, top=1 - top / height,
                        wspace=wgap / size, hspace=hgap / size)
    allv = np.concatenate([np.concatenate([p["y"], p["pred"]]) for p in panels])
    lo, hi = np.percentile(allv, [0.5, 99.5])
    pad = 0.05 * (hi - lo)
    lim = (lo - pad, hi + pad)
    u = f" ({unit})" if unit else ""
    for i, p in enumerate(panels):
        r, c = i % 2, i // 2
        ax = axes[r, c]
        bottom_row = r == 1 or i + 1 == len(panels)                # no panel below it: it carries the x ticks
        ax.plot(lim, lim, color=NEUTRAL, lw=1.0, ls=(0, (3, 2)), zorder=1)
        colour = COLUMN_COLOUR[c] if c < len(COLUMN_COLOUR) else NEUTRAL
        ax.scatter(p["y"], p["pred"], s=6, color=colour, edgecolors="white", linewidths=0.2, zorder=2)
        s = p["score"]
        ax.text(0.97, 0.04, f"R² {s['r2']:.2f} [{s['r2_ci'][0]:.2f}, {s['r2_ci'][1]:.2f}] · {PROBE_SHORT[p['probe']]}\n"
                f"RMSE {s['rmse']:.2f}{' ' + unit if unit else ''} [{s['rmse_ci'][0]:.2f}, {s['rmse_ci'][1]:.2f}]",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=6.8, color=INK2, linespacing=1.35,
                zorder=3,                                     # the corner below the diagonal stays empty
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "none", "alpha": 0.85})
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        style(ax, grid="both")
        ax.tick_params(labelleft=c == 0, labelbottom=bottom_row)
        ax.set_title(p["title"], fontsize=8.5, color=INK, loc="left")
    for i in range(len(panels), 2 * cols):
        axes[i % 2, i // 2].set_visible(False)
    fig.supxlabel(f"true {prop_label}{u}", x=(left + (width - left - right) / 2) / width, y=0.0,
                  fontsize=8.5, color=INK2)
    fig.supylabel(f"predicted {prop_label}{u}", x=0.0, y=(bottom + (height - bottom - top) / 2) / height,
                  fontsize=8.5, color=INK2)
    save(fig, out, "age_scatter")


def fig_rows(out: Path, name: str, values: dict, row_names: list[str], labels: dict, row_colour: dict, xlabel: str,
             xlim: tuple, note: str, zero: bool = False, reference: dict | None = None) -> None:
    """One panel per modality, one row per feature set, one marker per probe with its 95% interval. Colour is the
    technique (the scatter's column colours, baselines in a dark neutral), the marker shape the probe; light bands group
    each row's probes and a rule separates the embeddings from the statistics. values[m][row][probe] = (value,
    (low, high)); reference[m] draws a dashed line (what guessing the mean reaches)."""
    n = len(row_names)
    fig, axes = plt.subplots(1, len(MODS), figsize=(7.8, 0.38 * n + 1.3), sharey=True, gridspec_kw={"wspace": 0.08})
    ypos = {r: i for i, r in enumerate(row_names)}
    offset = {"linear": -0.25, "knn": 0.0, "mlp": 0.25}
    split = next((i for i, r in enumerate(row_names) if r.startswith("stats")), None)
    for ax, m in zip(axes, MODS):
        for i in range(0, n, 2):                   # every other row on a light band
            ax.axhspan(i - 0.5, i + 0.5, color=BAND, lw=0, zorder=0)
        if split:
            ax.axhline(split - 0.5, color=AXIS, lw=0.8, zorder=1)
        for r in row_names:
            v = values[m].get(r)
            if not v:
                continue
            colour = row_colour.get(r, BASELINE)
            for k in (k for k in PROBES if k in v):
                point, (lo, hi) = v[k]
                y = ypos[r] + offset[k]
                ax.plot([lo, hi], [y, y], color=colour, lw=1.1, solid_capstyle="butt", zorder=2)
                ax.plot([point], [y], ls="", marker=PROBE_MARKER[k], ms=4.8, color=colour, mec="white", mew=0.5,
                        zorder=3)
        if zero:
            ax.axvline(0, color=AXIS, lw=0.8)
        if reference is not None and m in reference:
            ax.axvline(reference[m], color=MUTED, lw=0.9, ls=(0, (3, 2)), zorder=1)
        style(ax, grid="x")
        ax.set_xlim(*xlim)
        ax.set_ylim(n - 0.5, -0.5)                 # first row on top
        ax.set_title(MOD_NAME[m], fontsize=8.5, color=INK, loc="left")
        axis_labels(ax, xlabel)
    axes[0].set_yticks(range(n), [labels.get(r, r) for r in row_names], fontsize=7.4, color=INK2)
    axes[0].tick_params(axis="y", length=0)
    handles = [Line2D([], [], color=INK2, lw=1.1, marker=PROBE_MARKER[k], ms=4.8, mec="white", mew=0.5,
                      label=PROBE_NAME[k]) for k in PROBES]
    if reference is not None:
        handles.append(Line2D([], [], color=MUTED, lw=0.9, ls=(0, (3, 2)), label="guessing the mean"))
    leg = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.0), ncol=len(handles),
                     frameon=False, fontsize=7.5, handletextpad=0.3, columnspacing=1.4)
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.text(0.55, -0.045, note, ha="center", va="top", fontsize=7, color=MUTED)
    save(fig, out, name)


NOTE = "colour: technique, as in the age scatter (grey: untrained network, stellar mass) · line: 95% interval"


def fig_r2(out: Path, results: dict, row_names: list[str], labels: dict, row_colour: dict) -> None:
    """Validation R² with 95% intervals for every feature set, probe and modality."""
    values = {m: {r: {k: (results[m][r][k]["score"]["r2"], tuple(results[m][r][k]["score"]["r2_ci"]))
                      for k in PROBES if k in results[m][r]}
                  for r in row_names if isinstance(results[m].get(r), dict)} for m in MODS}
    fig_rows(out, "age_r2", values, row_names, labels, row_colour, "R² on validation", (-0.1, 1.04), NOTE, zero=True)


def fig_within(out: Path, preds: dict, ys: dict, row_names: list[str], labels: dict, row_colour: dict, tol: float,
               unit: str, n_boot: int = 2000) -> None:
    """The share of validation galaxies predicted within ±tol of the true value, with 95% bootstrap intervals (the
    same resamples for every row of a modality), next to what guessing the validation mean reaches. Figure and
    numbers: OUT/age_within_<tol><unit>.png/.pdf/.json."""
    rng = np.random.default_rng(0)
    values, reference, table = {}, {}, {}
    for m in MODS:
        y = ys[m]
        idx = rng.integers(0, len(y), size=(n_boot, len(y)))

        def share(pred):
            hit = np.abs(pred - y) < tol
            return 100 * hit.mean(), tuple(np.percentile(100 * hit[idx].mean(axis=1), [2.5, 97.5]))

        reference[m] = 100 * float((np.abs(y.mean() - y) < tol).mean())
        values[m] = {r: {k: share(preds[(m, r, k)]) for k in PROBES if (m, r, k) in preds} for r in row_names}
        table[m] = {"galaxies": int(len(y)), "guessing the mean": reference[m],
                    **{r: {k: {"share": v[0], "ci": list(v[1])} for k, v in d.items()} for r, d in values[m].items()
                       if d}}
    name = f"age_within_{tol:g}{unit.lower()}".replace(".", "p")
    u = f" {unit}" if unit else ""
    fig_rows(out, name, values, row_names, labels, row_colour, f"galaxies within ±{tol:g}{u} (%)", (-3, 103), NOTE,
             reference=reference)
    (out / f"{name}.json").write_text(json.dumps({"tolerance": tol, "unit": unit, "share_percent": table},
                                                 indent=1) + "\n")


def redraw(out: Path, tol: float = 0.5) -> None:
    """All three figures from OUT/results.json and OUT/predictions.npz, without fitting anything again."""
    saved = json.loads((out / "results.json").read_text())
    with np.load(out / "predictions.npz", allow_pickle=False) as z:
        preds = {tuple(t): z[f"p{i}"] for i, t in enumerate(json.loads(str(z["index"])))}
        ys = {m: z[f"y_{m}"] for m in MODS}
    y_stars = ys["stars"]
    results, labels, run_names = saved["results"], saved["labels"], list(saved["runs"])
    panels = []
    for n in [*run_names, "stats with age", "stats, no age"]:      # the stars: each run, then the statistics
        row = results["stars"][n]
        best = max((k for k in PROBES if k in row), key=lambda k: row[k]["cv_r2_train"])   # chosen on training only
        panels.append({"title": labels.get(n, n), "y": y_stars, "pred": preds[("stars", n, best)],
                       "score": row[best]["score"], "probe": best})
    unit, prop_label = ("Gyr", "mean stellar age") if saved["property"] == "age_mean_gyr" else ("", saved["property"])
    fig_scatter(out, panels, prop_label, unit)
    row_names = [*run_names, *(["untrained"] if "untrained" in results["stars"] else []), *STAT_ROWS, "stellar mass"]
    pick = lambda c: COLUMN_COLOUR[c] if c < len(COLUMN_COLOUR) else NEUTRAL               # noqa: E731
    row_colour = {name: pick(i // 2) for i, name in enumerate(run_names)}                   # the scatter's columns
    row_colour.update({name: pick((len(run_names) + 1) // 2) for name in STAT_ROWS})        # its statistics column
    fig_r2(out, results, row_names, labels, row_colour)
    fig_within(out, preds, ys, row_names, labels, row_colour, tol, unit)


# ------------------------------------------------------------------------------------------------------------- main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", type=Path, help="run folders (config.json + best.pt)")
    ap.add_argument("--labels", nargs="+", default=None, help="a short label per run for tables and figures")
    ap.add_argument("--untrained", type=Path, default=None, help="probe this run's architecture untrained too")
    ap.add_argument("--data", type=Path, help="the dataset's permanent folder")
    ap.add_argument("--targets", type=Path, help="dataset folder whose snap_099/targets.h5 holds the property")
    ap.add_argument("--property", default="age_mean_gyr")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="only N galaxies, spread over each split (code checks)")
    ap.add_argument("--redraw", action="store_true",
                    help="only draw the figures again, from OUT/results.json and OUT/predictions.npz")
    ap.add_argument("--tolerance", type=float, default=0.5,
                    help="accuracy figure: the share of validation galaxies predicted within ± this of the truth "
                         "(in the property's unit; default 0.5 Gyr)")
    args = ap.parse_args(argv)
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "axes.unicode_minus": True})
    if args.redraw:
        redraw(args.out, args.tolerance)
        print(f"redrew {args.out / 'age_scatter'}, age_r2 and the ±{args.tolerance:g} accuracy figure")
        return
    if args.runs is None or args.data is None or args.targets is None:
        ap.error("--runs, --data and --targets are needed (unless --redraw)")
    if args.labels is not None and len(args.labels) != len(args.runs):
        raise SystemExit("give one label per run")
    args.out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    runs = {}
    for run in args.runs:
        if run.name in runs:
            raise SystemExit(f"run folder names must differ: {run.name}")
        runs[run.name] = load_run(run, data=args.data, overrides=["snapshots=[99]"])
    untrained = None
    if args.untrained is not None:
        cfg = TrainConfig.from_file(str(args.untrained / "config.json"), [f"data={args.data}", "snapshots=[99]"])
        untrained = untrained_model(cfg)
    labels = dict(zip(runs, args.labels or list(runs)))
    labels["untrained"] = "untrained network"
    feats, items = features(args, runs, untrained)

    targets = load_targets(args.targets, 99)
    if args.property not in targets:
        raise SystemExit(f"{args.property} is not in targets.h5 ({sorted(targets)})")
    rng = np.random.default_rng(0)
    results: dict = {}
    yval: dict = {}
    for m in MODS:
        mi = MODALITIES.index(m)
        prop = {s: lookup(targets, items[s]["subhalo"]) for s in ("train", "val")}
        keep = {s: items[s]["mask"][:, mi].astype(bool) & np.isfinite(prop[s][args.property])
                & np.isfinite(prop[s]["log_mstar_total"]) for s in ("train", "val")}
        y = {s: prop[s][args.property][keep[s]] for s in ("train", "val")}
        mass = {s: prop[s]["log_mstar_total"][keep[s]][:, None] for s in ("train", "val")}
        sets = {s: feature_sets(feats[s], m, list(runs), untrained is not None) for s in ("train", "val")}
        sets = {s: {n: (x[keep[s]], e) for n, (x, e) in d.items()} for s, d in sets.items()}
        sets["train"]["stellar mass"], sets["val"]["stellar mass"] = (mass["train"], False), (mass["val"], False)
        # the stellar-mass trend, for "at fixed mass": nearest neighbours in log M* (k chosen on the training set)
        trend = GridSearchCV(pipeline("knn", False), GRIDS["knn"], scoring="r2",
                             cv=KFold(5, shuffle=True, random_state=0)).fit(mass["train"], y["train"])
        res_tr = y["train"] - cross_val_predict(trend.best_estimator_, mass["train"], y["train"],
                                                cv=KFold(5, shuffle=True, random_state=1))
        res_va = y["val"] - trend.predict(mass["val"])
        results[m] = {"galaxies": {"train": int(keep["train"].sum()), "val": int(keep["val"].sum())},
                      "spread_val": float(y["val"].std())}
        yval[m] = y["val"]
        for n, (xtr, emb) in sets["train"].items():
            xva = sets["val"][n][0]
            row = {}
            for k in PROBES:
                if k == "mlp" and n in FEW:
                    continue
                pred, cv, chosen = probe(k, emb, xtr, y["train"], xva)
                row[k] = {"score": scores(y["val"], pred, rng), "cv_r2_train": cv, "chosen": chosen,
                          "pred": pred}
            if n != "stellar mass":
                pred, cv, _ = probe("linear", emb, xtr, res_tr, xva)
                row["linear_at_fixed_mass"] = {"r2": r2(res_va, pred), "cv_r2_train": cv}
            results[m][n] = row
            print(f"{m:5s} {labels.get(n, n):34s} " + "  ".join(
                f"{k} R² {row[k]['score']['r2']:5.2f} RMSE {row[k]['score']['rmse']:.2f}" for k in PROBES if k in row)
                + (f"  | at fixed mass {row['linear_at_fixed_mass']['r2']:5.2f}" if n != "stellar mass" else ""),
                flush=True)

    index = [[m, n, k] for m in MODS for n, row in results[m].items()
             for k in PROBES if isinstance(row, dict) and isinstance(row.get(k), dict) and "pred" in row[k]]
    np.savez(args.out / "predictions.npz", index=json.dumps(index), **{f"y_{m}": yval[m] for m in MODS},
             **{f"p{i}": results[m][n][k]["pred"] for i, (m, n, k) in enumerate(index)})
    clean ={m: {n: ({k: {kk: vv for kk, vv in v.items() if kk != "pred"} if isinstance(v, dict) else v
                      for k, v in row.items()} if isinstance(row, dict) else row)
                 for n, row in res.items()} for m, res in results.items()}
    (args.out / "results.json").write_text(json.dumps(
        {"property": args.property, "labels": labels, "runs": {n: str(r) for n, r in zip(runs, args.runs)},
         "results": clean}, indent=1) + "\n")
    redraw(args.out, args.tolerance)                              # the figures, from what was just written
    print(f"wrote {args.out / 'results.json'}, predictions.npz, age_scatter and age_r2")


if __name__ == "__main__":
    main()
