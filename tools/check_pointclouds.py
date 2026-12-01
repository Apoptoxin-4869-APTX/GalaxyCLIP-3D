"""Quality checks of one snapshot of a point-cloud dataset, and a PDF of example clouds to look at before training.

    python tools/check_pointclouds.py --out DIR --snap 99 [--file DIR/snap_099/pilot.h5] [--pdf PATH] [--galaxies 12]

Checks every shard of the snapshot (or one --file): it says it holds this snapshot, stored counts against the
selection, no NaN or infinite values, plausible value ranges, gas and HI draws sharing no coordinates, and the splits:
every split unit (the z = 0 halo a galaxy ends in) in one split, the same one OUT/splits.h5 records for all snapshots.
Halos of this snapshot whose galaxies end in different z = 0 halos, and so may sit in different splits, are counted.
The PDF shows, for galaxies across stellar mass, one drawn cloud per modality projected on x-y; only it needs
matplotlib.

Whole galaxies (extract_radius null): stored counts against the whole galaxy's, every particle within its type's
farthest bound particle (rmax), each modality's extent r99 positive, finite and at most rmax where it has particles,
drawn clouds of the modalities in use (each scaled by its own r99; gas and HI only where they have as many cells as
training needs, since a galaxy with a handful of large gas cells spreads its few points over their volume) with at
least 95% of their points inside the unit sphere and log_size equal to log10(r99), and, for a dataset without a test
split, no galaxy in one.

Raw stores (config store "raw"): stored rows equal to the whole bound block up to the cap (min(bound, cap), wind cells
included), every snapshot field finite, every particle (stars without wind cells) within its type's farthest bound
particle, the physical values of a sample of galaxies within their usual ranges, and drawn clouds (positions in kpc,
nothing divided) whose points are stored particles' own positions, within rmax. Gas and HI points may share exact
positions there (no shift inside cells), so that check is left out. --compare-raw ROOT compares every stored value
bit for bit with the snapshot copy under ROOT (the rows the build kept: the whole block, or its seeded uniform subset
above the cap), with --workers processes.
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from galaxyclip3d.pointclouds.config import Config                          # noqa: E402
from galaxyclip3d.pointclouds import physics as ph                          # noqa: E402
from galaxyclip3d.pointclouds.extract import READ, TYPES, stored_fields     # noqa: E402
from galaxyclip3d.pointclouds.snapshot import Snapshot                      # noqa: E402
from galaxyclip3d.pointclouds.layout import read_table, snapshot_dir         # noqa: E402
from galaxyclip3d.pointclouds.lineage import load_splits, unit_keys         # noqa: E402
from galaxyclip3d.pointclouds.sampling import FEATURES, MODALITIES, draw, draw_raw  # noqa: E402
from galaxyclip3d.pointclouds.store import Shard                            # noqa: E402

RANGES = {"log_nh": (-9, 6), "log_t": (1, 10), "log_z": (-4.01, 2), "log_b": (-6.01, 4), "x_hi": (0, 1), "age": (0, 14),
          "r_cell": (0, 100), "mass": (0, 1e8), "m_hi": (0, 1e8), "mass_init": (0, 1e8)}
SURFACE, INK, INK2, BLUE = "#fcfcfb", "#0b0b0b", "#52514e", "#2a78d6"


def check_shard(sh: Shard, cfg: Config, problems: list[str]) -> dict:
    g = sh.galaxies()
    name = sh.path.name
    if int(sh.file.attrs.get("snapshot", -1)) != cfg.snap or not (g["snapshot"] == cfg.snap).all():
        problems.append(f"{name}: does not say it holds snapshot {cfg.snap}")
    if cfg.raw:
        check_raw_shard(sh, cfg, g, problems)
    for typ, fields in ({} if cfg.raw else stored_fields(cfg)).items():
        off = sh.file[typ]["offsets"][()]
        stored = np.diff(off)
        if not np.array_equal(stored, g[f"n_{typ}_stored"]):
            problems.append(f"{name}: {typ} stored counts differ from the galaxy table")
        if (stored > g[f"n_{typ}_full" if cfg.full else f"n_{typ}_r{cfg.extract_radius:g}"]).any():
            problems.append(f"{name}: more {typ} stored than " + ("bound" if cfg.full else "inside the sphere"))
        for f in fields:
            a = sh.file[typ][f][()]
            if a.dtype.kind == "f" and not np.isfinite(a).all():
                problems.append(f"{name}: {typ}/{f} has NaN or infinite values")
            if f in RANGES and len(a) and (a.min() < RANGES[f][0] or a.max() > RANGES[f][1]):
                problems.append(f"{name}: {typ}/{f} outside {RANGES[f]}: {a.min():.3g}..{a.max():.3g}")
            if f == "pos" and len(a):
                r = np.linalg.norm(a, axis=1)
                extent = g[f"rmax_{typ}_kpc"] if cfg.full else cfg.extract_radius * g["rhalf_star_kpc"]
                lim = np.repeat(extent, stored) * 1.0001
                if (r > lim).any():
                    problems.append(f"{name}: {typ} particles outside the " +
                                    ("farthest bound particle" if cfg.full else "extraction sphere"))
            if f == "wcorr" and len(a) and a.min() < 1 - 1e-6:
                problems.append(f"{name}: {typ}/wcorr below 1")
    if cfg.full:
        for mod, typ, has in (("stars", "stars", g["n_stars_full"] > 0), ("dm", "dm", g["n_dm_full"] > 0),
                              ("gas", "gas", g["n_gas_full"] > 0), ("hi", "gas", g["hi_eff_full"] > 0)):
            r99, rmax = g[f"r99_{mod}_kpc"][has], g[f"rmax_{typ}_kpc"][has]
            if not (np.isfinite(r99) & (r99 > 0) & (r99 <= rmax * 1.0001)).all():
                problems.append(f"{name}: r99 of {mod} not positive, finite and within the farthest particle")
    if not cfg.has_test and (g["split"] == 2).any():
        problems.append(f"{name}: test galaxies in a dataset without a test split")
    return g


def check_raw_shard(sh: Shard, cfg: Config, g: dict, problems: list[str]) -> None:
    """A raw shard: rows = min(bound, cap) per galaxy and type, the snapshot's own field types, finite values, every
    particle (stars without wind cells) within its type's farthest bound particle."""
    name, u = sh.path.name, sh.units
    for typ, fields in stored_fields(cfg).items():
        off = sh.file[typ]["offsets"][()]
        stored = np.diff(off)
        if not np.array_equal(stored, g[f"n_{typ}_stored"]):
            problems.append(f"{name}: {typ} stored counts differ from the galaxy table")
        if not np.array_equal(stored, np.minimum(g[f"n_{typ}_bound"], cfg.cap)):
            problems.append(f"{name}: {typ} stored rows are not the whole bound block up to the cap")
        for f in fields:
            a = sh.file[typ][f][()]
            if f == "Coordinates" and a.dtype != np.float64:
                problems.append(f"{name}: {typ}/Coordinates stored as {a.dtype}, not the snapshot's float64")
            if a.dtype.kind == "f" and not np.isfinite(a).all():
                problems.append(f"{name}: {typ}/{f} has NaN or infinite values")
        pos = sh.file[typ]["Coordinates"][()]
        if len(pos):
            centre = np.repeat(g["centre"], stored, axis=0)
            r = np.linalg.norm(u.kpc(ph.relative_positions(pos, centre, u.box)), axis=1)
            real = sh.file[typ]["GFM_StellarFormationTime"][()] > 0 if typ == "stars" else np.ones(len(r), bool)
            lim = np.repeat(g[f"rmax_{typ}_kpc"], stored) * 1.0001 + 1e-6
            if (r[real] > lim[real]).any():
                problems.append(f"{name}: {typ} particles beyond the farthest bound particle")
            n_real = np.bincount(np.repeat(np.arange(len(stored)), stored)[real], minlength=len(stored))
            capped = stored < g[f"n_{typ}_bound"]
            if typ == "stars" and not np.array_equal(n_real[~capped], g["n_stars_full"][~capped]):
                problems.append(f"{name}: stars stored without the cap differ from the galaxy's star count")


def raw_clouds(sh: Shard, g: dict, r: int, cfg: Config, problems: list[str]) -> None:
    """A raw store's drawn clouds (positions in kpc, nothing divided): finite, every point a stored particle's own
    position, within its type's farthest bound particle."""
    parts = {n: sh.particles(r, n, list(READ[n])) for n in ("stars", "dm", "gas")}
    galaxy = {"centre": g["centre"][r], "bulk_velocity": g["bulk_velocity"][r]}
    c = draw_raw(parts, galaxy, sh.units, g["vmax"][r], cfg.budget, np.random.default_rng(r))
    for m, typ in (("stars", "stars"), ("dm", "dm"), ("gas", "gas"), ("hi", "gas")):
        if not c[m].any():
            continue
        if not np.isfinite(c[m]).all():
            problems.append(f"{sh.path.name}: subhalo {g['subhalo'][r]} {m}: drawn values not finite")
        own = sh.physical(r, typ)["pos"]
        known = {tuple(x) for x in own}
        if not all(tuple(x) in known for x in c[m][:, :3]):
            problems.append(f"{sh.path.name}: subhalo {g['subhalo'][r]} {m}: drawn points away from the particles")
        if (np.linalg.norm(c[m][:, :3].astype(np.float64), axis=1) > g[f"rmax_{typ}_kpc"][r] * 1.0001 + 1e-4).any():
            problems.append(f"{sh.path.name}: subhalo {g['subhalo'][r]} {m}: drawn points beyond rmax")


def physical_ranges(sh: Shard, r: int, problems: list[str]) -> None:
    """The physical values of one galaxy of a raw shard (Shard.physical) within RANGES."""
    for typ in ("stars", "dm", "gas"):
        d = sh.physical(r, typ)
        for f, a in d.items():
            if f in RANGES and len(a) and (a.min() < RANGES[f][0] or a.max() > RANGES[f][1]):
                problems.append(f"{sh.path.name}: row {r} {typ}/{f} outside {RANGES[f]}: {a.min():.3g}..{a.max():.3g}")


def compare_raw(job: tuple) -> list[str]:
    """Worker: one shard's stored values against the snapshot copy at `root`, bit for bit."""
    path, root, snap, cfg_json = job
    cfg = Config.from_dict(json.loads(cfg_json))
    sh, s = Shard(path), Snapshot(root, snap)
    g, problems = sh.galaxies(), []
    for typ, t in TYPES.items():
        for r in range(len(g["subhalo"])):
            n = int(g[f"n_{typ}_bound"][r])
            rows = np.arange(n)
            if n > cfg.cap:
                rng = np.random.default_rng([cfg.seed, int(g["subhalo"][r]), t])
                rows = np.sort(rng.choice(n, cfg.cap, replace=False))
            got = sh.particles(r, typ, list(READ[typ]))
            want = {f: [] for f in READ[typ]}
            for row0, ch in s.blocks(t, int(g["offsets"][r][t]), n, READ[typ], cfg.chunk_rows):
                k = len(ch["Coordinates"])
                a, b = np.searchsorted(rows, [row0, row0 + k])
                for f in READ[typ]:
                    want[f].append(ch[f][rows[a:b] - row0])
            for f in READ[typ]:
                w = np.concatenate(want[f]) if want[f] else got[f][:0]
                if got[f].dtype != w.dtype or got[f].shape != w.shape or got[f].tobytes() != w.tobytes():
                    problems.append(f"{path.name}: subhalo {g['subhalo'][r]} {typ}/{f} differs from the snapshot")
    sh.close()
    return problems


def scales(cfg: Config, g: dict, r: int) -> tuple[float | None, dict | None]:
    """(sphere radius, per-modality scale) of galaxy r's clouds: the training sphere, or no cut and each modality's
    r99 for whole galaxies."""
    if cfg.full:
        return None, {m: float(g[f"r99_{m}_kpc"][r]) for m in MODALITIES}
    return cfg.train_radius * g["rhalf_star_kpc"][r], None


def full_clouds(sh: Shard, g: dict, r: int, cfg: Config, problems: list[str]) -> None:
    """Whole galaxies: the drawn clouds of the modalities in use lie mostly inside the unit sphere and end in
    log_size = log10(r99). Gas and HI count as in use with the cells training needs (dataset.galaxy_masks)."""
    parts = {n: sh.particles(r, n) for n in ("stars", "dm", "gas")}
    c = draw(parts, None, g["vmax"][r], cfg.budget, np.random.default_rng(r), rotate=False,
             scale_kpc={m: float(g[f"r99_{m}_kpc"][r]) for m in MODALITIES}, size_input=True)
    in_use = {"stars": True, "dm": True, "gas": g["n_gas_full"][r] >= cfg.min_particles,
              "hi": g["hi_eff_full"][r] >= cfg.hi_min_eff}
    for m in MODALITIES:
        if not c[m].any() or not in_use[m]:
            continue
        inside = (np.linalg.norm(c[m][:, :3], axis=1) <= 1.0).mean()
        if inside < 0.95:
            problems.append(f"{sh.path.name}: subhalo {g['subhalo'][r]} {m}: only {inside:.1%} of the points inside "
                            f"the unit sphere")
        if c[m].shape[1] != len(FEATURES[m]) + 1 or not np.allclose(c[m][:, -1], np.log10(g[f"r99_{m}_kpc"][r]),
                                                                       atol=1e-5):
            problems.append(f"{sh.path.name}: subhalo {g['subhalo'][r]} {m}: log_size differs from log10(r99)")


def shared_coordinates(sh: Shard, row: int, radius_kpc: float | None, vmax: float, budget: int,
                       scale_kpc: dict | None = None) -> int:
    parts = {n: sh.particles(row, n) for n in ("stars", "dm", "gas")}
    c = draw(parts, radius_kpc, vmax, budget, np.random.default_rng(row), rotate=False, scale_kpc=scale_kpc)
    if not c["gas"].any() or not c["hi"].any():          # a masked modality is all zeros
        return 0
    a = {tuple(x) for x in np.round(c["gas"][:, :3], 7)}
    return sum(tuple(x) in a for x in np.round(c["hi"][:, :3], 7))


def pdf(files: list[Path], cfg: Config, n: int, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    rows = []
    for f in files:
        sh = Shard(f)
        g = sh.galaxies()
        for r in range(len(g["subhalo"])):
            rows.append((np.log10(g["mstar"][r]), f, r))
    rows.sort()
    pick = [rows[int(round(i))] for i in np.linspace(0, len(rows) - 1, min(n, len(rows)))]
    with PdfPages(path) as pp:
        for k in range(0, len(pick), 3):
            fig, axes = plt.subplots(3, 4, figsize=(11, 8.6), facecolor=SURFACE)
            for ax_row, (lm, f, r) in zip(axes, pick[k:k + 3]):
                sh = Shard(f)
                g = sh.galaxies()
                radius, scale = scales(cfg, g, r)
                if cfg.raw:                     # positions in kpc: each panel spans its own cloud
                    parts = {t: sh.particles(r, t, list(READ[t])) for t in ("stars", "dm", "gas")}
                    c = draw_raw(parts, {"centre": g["centre"][r], "bulk_velocity": g["bulk_velocity"][r]}, sh.units,
                                 g["vmax"][r], cfg.budget, np.random.default_rng(r))
                else:
                    parts = {t: sh.particles(r, t) for t in ("stars", "dm", "gas")}
                    c = draw(parts, radius, g["vmax"][r], cfg.budget, np.random.default_rng(r), rotate=False,
                             scale_kpc=scale)
                kind = "central" if g["central"][r] else "satellite"
                for ax, m in zip(ax_row, MODALITIES):
                    pts = c[m]
                    empty = not np.any(pts)
                    if not empty:
                        ax.scatter(pts[:, 0], pts[:, 1], s=0.6, color=BLUE, linewidths=0, rasterized=True)
                    lim = (float(np.percentile(np.abs(pts[:, :2]), 99)) * 1.1 or 1.0) if cfg.raw and not empty else 1
                    ax.set_xlim(-lim, lim)
                    ax.set_ylim(-lim, lim)
                    ax.set_aspect("equal")
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for s in ax.spines.values():
                        s.set_color("#c3c2b7")
                    ax.set_facecolor(SURFACE)
                    extent = (f", r99 {scale[m]:.1f} kpc" if scale is not None and not empty else "")
                    extent += f", ±{lim:.0f} kpc" if cfg.raw and not empty else ""
                    ax.set_title(f"{m}" + (" (nothing to draw)" if empty else extent), fontsize=9, color=INK,
                                 loc="left")
                ax_row[0].set_ylabel(f"subhalo {g['subhalo'][r]}\n{kind}, log M* {lm:.2f}\n" +
                                     ("whole galaxy" if radius is None else f"sphere {radius:.1f} kpc"),
                                     fontsize=8, color=INK2)
            for ax_row in axes[len(pick[k:k + 3]):]:
                for ax in ax_row:
                    ax.axis("off")
            where = ("whole galaxies, positions in kpc" if cfg.raw else
                     "whole galaxies, each cloud scaled by its own r99" if cfg.full else
                     f"sphere of {cfg.train_radius:g} stellar half-mass radii")
            fig.suptitle(f"Snapshot {cfg.snap}: drawn clouds ({cfg.budget:,} points each), x-y projection, {where}",
                         x=0.01, ha="left", fontsize=11, color=INK)
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            pp.savefig(fig, facecolor=SURFACE)
            plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="dataset folder")
    ap.add_argument("--snap", type=int, required=True)
    ap.add_argument("--file", type=Path, help="check this one shard-format file instead of the snapshot's shards")
    ap.add_argument("--pdf", type=Path)
    ap.add_argument("--galaxies", type=int, default=12)
    ap.add_argument("--compare-raw", type=Path, metavar="ROOT",
                    help="raw stores: compare every stored value with the snapshot copy under ROOT, bit for bit")
    ap.add_argument("--workers", type=int, default=8, help="processes for --compare-raw")
    args = ap.parse_args()
    sdir = snapshot_dir(args.out, args.snap)
    cfg = Config.load(sdir / "config.json")
    files = [args.file] if args.file else sorted((sdir / "shards").glob("shard_*.h5"))
    problems: list[str] = []
    if not args.file:
        n_shards = int(read_table(sdir / "selection.h5")["shard"].max()) + 1
        if len(files) != n_shards:
            problems.append(f"{n_shards - len(files)} of {n_shards} shards missing")
    registry, _ = load_splits(args.out)
    units_split: dict[int, set] = {}
    groups_split: dict[int, set] = {}
    shared = 0
    n_gal = 0
    for f in files:
        sh = Shard(f)
        g = check_shard(sh, cfg, problems)
        n_gal += len(g["subhalo"])
        for grp, key, sp in zip(g["group"], unit_keys(g["unit_snap"], g["unit_group"]), g["split"]):
            groups_split.setdefault(int(grp), set()).add(int(sp))
            units_split.setdefault(int(key), set()).add(int(sp))
            if int(key) not in registry or registry[int(key)][0] != int(sp):
                problems.append(f"{f.name}: a galaxy's split differs from OUT/splits.h5 for its split unit")
        for r in range(0, len(g["subhalo"]), max(1, len(g["subhalo"]) // 4)):
            if cfg.raw:                     # no shift inside cells: gas and HI may share positions
                raw_clouds(sh, g, r, cfg, problems)
                physical_ranges(sh, r, problems)
                continue
            radius, scale = scales(cfg, g, r)
            shared += shared_coordinates(sh, r, radius, g["vmax"][r], cfg.budget, scale)
            if cfg.full:
                full_clouds(sh, g, r, cfg, problems)
    split_units = sum(len(v) > 1 for v in units_split.values())
    if split_units:
        problems.append(f"{split_units} split units have galaxies in more than one split")
    split_halos = sum(len(v) > 1 for v in groups_split.values())
    if shared:
        problems.append(f"{shared} HI points share exact coordinates with gas points")
    if args.compare_raw:
        if not cfg.raw:
            sys.exit("--compare-raw needs a raw store")
        jobs = [(f, args.compare_raw, args.snap, cfg.to_json()) for f in files]
        with Pool(max(1, args.workers)) as pool:
            for k, found in enumerate(pool.imap_unordered(compare_raw, jobs), 1):
                problems.extend(found)
                print(f"  compared {k}/{len(files)} shards with {args.compare_raw}" +
                      (f": {len(found)} differences" if found else ""), flush=True)
    print(f"snapshot {args.snap}: checked {len(files)} file(s), {n_gal:,} galaxies: " +
          ("no problems" if not problems else f"{len(problems)} problems"))
    print(f"  halos of this snapshot with galaxies in more than one split (their galaxies end in different z = 0 "
          f"halos): {split_halos}")
    for p in problems[:50]:
        print("  " + p)
    if args.pdf:
        pdf(files, cfg, args.galaxies, args.pdf)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
