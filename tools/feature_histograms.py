"""Histograms of every input the encoders get, before and after preprocessing (raw stores, Stage F).

For each modality and input feature, three columns from the same drawn particles:
  stored value    the snapshot's own field as the raw store holds it (e.g. Coordinates in ckpc/h, InternalEnergy);
                  positive fields that span decades are shown as log10 of the stored value
  physical value  after the loader's conversion (extract.convert): kpc from the galaxy's centre, km/s relative to the
                  galaxy, age in Gyr, log10 n_H, log10 T, ...
  encoder input   what the encoders get with the run's settings: fixed units, the run's rotation, and the physical
                  values standardized with the statistics the run computes at its start (dataset.feature_stats)

Clouds are drawn exactly as the loader draws them (pointclouds/sampling.py: draw_raw, orient, standardize), seeded per
galaxy, from training galaxies spread over the run's snapshots; gas clouds count only where the run uses them (enough
gas cells), HI clouds only where the galaxy's HI weights reach the dataset's effective number of cells (hi_min_eff).
HI is drawn from the gas cells by neutral-hydrogen mass, with replacement, so a cell can count more than once.
`--set` changes the run's settings as train_clip.py's does (e.g. modalities=["stars","dm","gas","hi"] to add HI to a
run without it). The stars, dark-matter and gas points stay the same, since HI is drawn after them, but the rotations
are drawn after every cloud, HI's included, so their encoder-input positions and velocities get other random rotations
(the loader does the same). Writes one PNG per modality, a PDF of all of them, and the percentiles behind every panel
(summary.json).

    PYTHONPATH=pylibs:. python -s tools/feature_histograms.py \\
        --config configs/clip_stage_f_f01.json --set 'modalities=["stars","dm","gas","hi"]' --galaxies 360 \\
        --out outputs/clip/stage_f/feature_histograms
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402
import numpy as np                                                       # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from galaxyclip3d.pointclouds.extract import READ, convert               # noqa: E402
from galaxyclip3d.pointclouds.layout import read_table, shard_path       # noqa: E402
from galaxyclip3d.pointclouds.sampling import (FEATURES, MODALITIES, SOURCE, draw_raw, orient,  # noqa: E402
                                               raw_weights, standardize, weighted_sample)
from galaxyclip3d.pointclouds.store import Shard                         # noqa: E402

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"                     # categorical slots 1-3 (x, y, z)
KEEP = 2048                                                              # points per cloud kept for the histograms
_W: dict = {}                                                            # per worker: the index and the settings


def _init(root: str, settings: dict) -> None:
    _W["index"] = read_table(Path(root) / "index.h5")
    _W["root"], _W["s"] = root, settings


def galaxy_values(j: int) -> dict:
    """Stored, physical and encoder-input values of one galaxy's drawn points, for every modality the run uses."""
    ix, s = _W["index"], _W["s"]
    snap, sub = int(ix["snapshot"][j]), int(ix["subhalo"][j])
    sh = Shard(shard_path(_W["root"], snap, int(ix["shard"][j])))
    row = int(ix["row"][j])
    parts = {t: sh.particles(row, t, list(READ[t])) for t in ("stars", "dm", "gas")}
    galaxy = {"centre": ix["centre"][j], "bulk_velocity": ix["bulk_velocity"][j]}
    key = [s["seed"], snap, sub, 7]
    rng = np.random.default_rng(key)                                     # the loader's steps, in its order
    clouds = draw_raw(parts, galaxy, sh.units, float(ix["vmax"][j]), s["budget"], rng, s["modalities"], None,
                      s["positions"], s["velocities"], None, False, s["position_unit_kpc"], s["velocity_unit_kms"])
    clouds = orient(clouds, rng, s["rotation"], s["mirror"])
    clouds = standardize(clouds, s["stats"], False)
    rng2, keep_rng = np.random.default_rng(key), np.random.default_rng([j, 1])     # the same draws again
    on = {"stars": True, "dm": True, "gas": ix["n_gas_full"][j] >= s["min_particles"],
          "hi": ix["hi_eff_full"][j] >= s["hi_min_eff"]}
    out = {}
    for mod in MODALITIES:
        if mod not in s["modalities"]:
            continue
        src = SOURCE[mod]
        p = parts[src]
        w = raw_weights(mod, p)
        if not len(w) or w.sum() <= 0:
            continue
        pick = weighted_sample(rng2, w, s["budget"], replace=(mod == "hi"))
        raw = {f: p[f][pick] for f in READ[src]}
        phys = convert(src, raw, galaxy, sh.units, np.ones(len(pick)))
        unit = s["position_unit_kpc"] if s["positions"] == "kpc" else None
        if unit and not np.allclose(np.linalg.norm(clouds[mod][:, :3], axis=1).astype(np.float64) * unit,
                                    np.linalg.norm(phys["pos"], axis=1), rtol=1e-4, atol=1e-3):
            raise RuntimeError(f"subhalo {sub} {mod}: the replayed draw differs from the loader's")
        if not on[mod]:
            continue
        k = keep_rng.choice(len(pick), min(KEEP, len(pick)), replace=False)
        out[mod] = {"raw": {f: v[k] for f, v in raw.items()}, "phys": {f: v[k] for f, v in phys.items()},
                    "input": clouds[mod][k], "snapshot": snap}
    sh.close()
    return out


def log10_shown(a: np.ndarray, floor: float) -> tuple[np.ndarray, float]:
    """log10 of a positive stored field for display, and the share of values at or below `floor` (shown at it)."""
    a = np.asarray(a, dtype=np.float64)
    low = a <= floor
    return np.log10(np.where(low, floor, a)), float(low.mean())


def style(ax, xlabel, ylog):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8, length=3)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, fontsize=8.5, color=INK2)
    if ylog:
        ax.set_yscale("log")


def panel(ax, series, xlabel, ylog=False, binary=False, note=""):
    """Step histograms (share of points per bin) of one or more series [(values, label, colour)] over the 0.1-99.9%
    range of their values; points outside it are left out of the plot and counted in the panel's title line, together
    with the median and the 1-99% range."""
    allv = np.concatenate([v for v, _, _ in series])
    if binary:
        edges = np.array([-0.5, 0.5, 1.5])
    else:
        lo, hi = np.percentile(allv, [0.1, 99.9])
        if hi <= lo:
            lo, hi = lo - 0.5, hi + 0.5
        edges = np.linspace(lo, hi, 101)
    for v, label, colour in series:
        h, _ = np.histogram(v, bins=edges)                      # values outside the edges are not counted
        ax.stairs(h / max(len(v), 1), edges, color=colour, linewidth=1.4, label=label)
    style(ax, xlabel, ylog)
    q = np.percentile(allv, [1, 50, 99])
    if binary:
        line = f"1: {np.mean(allv > 0.5):.1%} of points"
    else:
        outside = np.mean((allv < edges[0]) | (allv > edges[-1]))
        line = f"median {q[1]:.3g} | 1-99%: {q[0]:.3g} to {q[2]:.3g} | {outside:.1%} outside the axis"
    ax.set_title(line + (f"\n{note}" if note else ""), loc="right", fontsize=7.2, color=INK2, pad=4)
    if len(series) > 1:
        ax.legend(fontsize=7.5, frameon=False, loc="upper left", labelcolor=INK2, handlelength=1.4)
    if binary:
        ax.set_xticks([0, 1])
    return {"p1": float(q[0]), "median": float(q[1]), "p99": float(q[2])}


def rows_of(mod: str, d: dict, s: dict) -> list[dict]:
    """The panels of one modality: [{name, raw: (series, label, ylog, binary, note), phys: ..., input: ...}]."""
    raw, phys, inp = d["raw"], d["phys"], d["input"]
    cols = {f: i for i, f in enumerate(FEATURES[mod])}
    pu, vu = s["position_unit_kpc"], s["velocity_unit_kms"]
    xyz = lambda a, c: [(a[:, c[0]], "x", BLUE), (a[:, c[1]], "y", ORANGE), (a[:, c[2]], "z", AQUA)]
    out = [
        {"name": "position",
         "raw": (xyz(raw["Coordinates"], (0, 1, 2)), "Coordinates (ckpc/h, place in the 35,000 ckpc/h box)", False, False, ""),
         "phys": (xyz(phys["pos"], (0, 1, 2)), "kpc from the galaxy's centre", True, False, ""),
         "input": (xyz(inp, (0, 1, 2)), f"units of {pu:g} kpc, after the {s['rotation']} rotation", True, False, "")},
        {"name": "velocity",
         "raw": (xyz(raw["Velocities"], (0, 1, 2)), "Velocities (km sqrt(a)/s, includes the galaxy's motion)", False, False, ""),
         "phys": (xyz(phys["vel"], (0, 1, 2)), "km/s relative to the galaxy", True, False, ""),
         "input": (xyz(inp, (3, 4, 5)), f"units of {vu:g} km/s, after the {s['rotation']} rotation", True, False, "")},
    ]

    def std_note(f):
        st = s["stats"].get(mod, {}).get(f)
        if not st:
            return "not standardized"
        return f"standardized: (x {'-' if st['mean'] >= 0 else '+'} {abs(st['mean']):.3g}) / {st['std']:.3g}"

    if mod == "stars":
        out.append({"name": "age",
                    "raw": ([(raw["GFM_StellarFormationTime"], "", BLUE)], "GFM_StellarFormationTime (scale factor at birth)", False, False, ""),
                    "phys": ([(phys["age"], "", BLUE)], "age (Gyr)", False, False, ""),
                    "input": ([(inp[:, cols["age"]], "", BLUE)], "age, standardized", False, False, std_note("age"))})
        z, z0 = log10_shown(raw["GFM_Metallicity"], 1e-8)
        out.append({"name": "metallicity",
                    "raw": ([(z, "", BLUE)], "log10 GFM_Metallicity (metal mass fraction)", False, False, f"zero: {z0:.1%}" if z0 else ""),
                    "phys": ([(phys["log_z"], "", BLUE)], "log10 Z/Zsun (floor -4)", False, False, ""),
                    "input": ([(inp[:, cols["log_z"]], "", BLUE)], "log Z, standardized", False, False, std_note("log_z"))})
    if mod == "gas":
        rho, _ = log10_shown(raw["Density"], 1e-30)
        u, _ = log10_shown(raw["InternalEnergy"], 1e-30)
        z, z0 = log10_shown(raw["GFM_Metallicity"], 1e-8)
        b, b0 = log10_shown(np.linalg.norm(raw["MagneticField"].astype(np.float64), axis=1), 1e-30)
        sfr = raw["StarFormationRate"].astype(np.float64)
        pos_sfr = sfr[sfr > 0]
        out += [
            {"name": "hydrogen density",
             "raw": ([(rho, "", BLUE)], "log10 Density ((1e10 Msun/h) / (ckpc/h)^3)", False, False, ""),
             "phys": ([(phys["log_nh"], "", BLUE)], "log10 n_H (cm^-3)", False, False, ""),
             "input": ([(inp[:, cols["log_nh"]], "", BLUE)], "log n_H, standardized", False, False, std_note("log_nh"))},
            {"name": "temperature",
             "raw": ([(u, "", BLUE)], "log10 InternalEnergy ((km/s)^2; with ElectronAbundance)", False, False, ""),
             "phys": ([(phys["log_t"], "", BLUE)], "log10 T (K)", False, False, ""),
             "input": ([(inp[:, cols["log_t"]], "", BLUE)], "log T, standardized", False, False, std_note("log_t"))},
            {"name": "metallicity",
             "raw": ([(z, "", BLUE)], "log10 GFM_Metallicity (metal mass fraction)", False, False, f"zero: {z0:.1%}" if z0 else ""),
             "phys": ([(phys["log_z"], "", BLUE)], "log10 Z/Zsun (floor -4)", False, False, ""),
             "input": ([(inp[:, cols["log_z"]], "", BLUE)], "log Z, standardized", False, False, std_note("log_z"))},
            {"name": "magnetic field",
             "raw": ([(b, "", BLUE)], "log10 |MagneticField| (code units, length of the stored vector)", False, False, ""),
             "phys": ([(phys["log_b"], "", BLUE)], "log10 |B| (uG, floor -6)", False, False, ""),
             "input": ([(inp[:, cols["log_b"]], "", BLUE)], "log |B|, standardized", False, False, std_note("log_b"))},
            {"name": "neutral hydrogen fraction",
             "raw": ([(raw["NeutralHydrogenAbundance"].astype(np.float64), "", BLUE)], "NeutralHydrogenAbundance", True, False, ""),
             "phys": ([(phys["x_hi"], "", BLUE)], "x_HI (the same)", True, False, ""),
             "input": ([(inp[:, cols["x_hi"]], "", BLUE)], "x_HI, as is (0 to 1)", True, False, "not standardized")},
            {"name": "star-forming",
             "raw": ([(np.log10(pos_sfr) if len(pos_sfr) else np.zeros(1), "", BLUE)],
                     "log10 StarFormationRate (Msun/yr), cells with SFR > 0", False, False,
                     f"SFR = 0: {(sfr == 0).mean():.1%} (not shown)"),
             "phys": ([(phys["sf"].astype(np.float64), "", BLUE)], "flag: SFR > 0", False, True, ""),
             "input": ([(inp[:, cols["sf"]], "", BLUE)], "flag, as is (0 or 1)", False, True, "not standardized")},
        ]
    if mod == "hi":
        series, xlabel, ylog, binary, _ = out[0]["raw"]
        out[0]["raw"] = (series, xlabel, ylog, binary, "gas cells drawn by neutral-H mass, with replacement (repeats count)")
        out.append({"name": "neutral hydrogen fraction",
                    "raw": ([(raw["NeutralHydrogenAbundance"].astype(np.float64), "", BLUE)], "NeutralHydrogenAbundance", True, False, ""),
                    "phys": ([(phys["x_hi"], "", BLUE)], "x_HI (the same)", True, False, ""),
                    "input": ([(inp[:, cols["x_hi"]], "", BLUE)], "x_HI, as is (0 to 1)", True, False, "not standardized")})
    return out


def figure(mod: str, d: dict, s: dict, n_gal: int, snaps: list) -> tuple[plt.Figure, dict]:
    rows = rows_of(mod, d, s)
    fig, axes = plt.subplots(len(rows), 3, figsize=(14, 2.7 * len(rows) + 1.1), facecolor=SURFACE, squeeze=False)
    summary = {}
    for r, spec in enumerate(rows):
        summary[spec["name"]] = {}
        for c, stage in enumerate(("raw", "phys", "input")):
            series, xlabel, ylog, binary, note = spec[stage]
            summary[spec["name"]][stage] = panel(axes[r, c], series, xlabel, ylog, binary, note)
        axes[r, 0].set_ylabel(f"{spec['name']}\nshare of points per bin", fontsize=8.5, color=INK)
    height = 2.7 * len(rows) + 1.1
    fig.set_size_inches(14, height)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.95 / height), h_pad=1.6)
    for c, title in enumerate(("Stored value (the snapshot's own field)", "Physical value (after conversion)",
                               "Encoder input (after preprocessing)")):
        box = axes[0, c].get_position()
        fig.text(box.x0, box.y1 + 0.42 / height, title, fontsize=10.5, color=INK, ha="left", va="bottom",
                 fontweight="bold")
    n_pts = len(d["input"])
    rule = {"gas": f" with ≥ {s['min_particles']:,} gas cells",
            "hi": f" with ≥ {s['hi_min_eff']:,.0f} effective HI cells"}.get(mod, "")
    fig.suptitle(f"{mod}: {n_pts:,} drawn points from {n_gal} training galaxies{rule} (snapshots "
                 f"{', '.join(map(str, snaps))}); {s['budget']:,} points per cloud as in the run, {KEEP:,} kept here",
                 x=0.01, y=1 - 0.12 / height, ha="left", va="top", fontsize=10.5, color=INK)
    return fig, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True, help="training config of a run on a raw store")
    ap.add_argument("--galaxies", type=int, default=360, help="training galaxies, spread over the snapshots")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="change a setting of the run, as train_clip.py --set does (repeatable)")
    args = ap.parse_args()
    from galaxyclip3d.train_clip import TrainConfig, build_datasets
    cfg = TrainConfig.from_file(args.config, args.set)
    train, _ = build_datasets(cfg)                       # computes the run's statistics, as the run does at its start
    if not train.raw:
        sys.exit(f"{cfg.data} is not a raw store")
    s = {"seed": train.cfg.seed, "budget": train.budget, "modalities": train.modalities, "positions": train.positions,
         "velocities": train.velocities, "position_unit_kpc": train.position_unit_kpc,
         "velocity_unit_kms": train.velocity_unit_kms, "rotation": train.rotation, "mirror": train.mirror,
         "stats": train.stats, "min_particles": train.cfg.min_particles, "hi_min_eff": train.cfg.hi_min_eff}
    pick = train.rows[np.linspace(0, len(train.rows) - 1, min(args.galaxies, len(train.rows))).astype(int)]
    with Pool(args.workers, initializer=_init, initargs=(str(train.root), s)) as pool:
        per = pool.map(galaxy_values, [int(j) for j in pick], chunksize=4)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"config": args.config, "set": args.set, "galaxies": len(pick), "stats": train.stats, "modalities": {}}
    with PdfPages(args.out / "feature_histograms.pdf") as pp:
        for mod in s["modalities"]:
            got = [g[mod] for g in per if mod in g]
            if not got:
                continue
            d = {"raw": {f: np.concatenate([g["raw"][f] for g in got]) for f in got[0]["raw"]},
                 "phys": {f: np.concatenate([g["phys"][f] for g in got]) for f in got[0]["phys"]},
                 "input": np.concatenate([g["input"] for g in got])}
            snaps = sorted({g["snapshot"] for g in got}, reverse=True)
            fig, summ = figure(mod, d, s, len(got), snaps)
            fig.savefig(args.out / f"{mod}.png", dpi=130, facecolor=SURFACE)
            pp.savefig(fig, facecolor=SURFACE)
            plt.close(fig)
            summary["modalities"][mod] = {"galaxies": len(got), "points": int(len(d["input"])), "panels": summ}
            print(f"{mod}: {len(got)} galaxies, {len(d['input']):,} points -> {args.out / (mod + '.png')}", flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"wrote {args.out / 'feature_histograms.pdf'} and summary.json")


if __name__ == "__main__":
    main()
