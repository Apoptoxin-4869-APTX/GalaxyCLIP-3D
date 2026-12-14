"""PyTorch access to the point-cloud dataset built by tools/build_selection.py, build_pointclouds.py and
finalize_pointclouds.py.

Each item is one galaxy at one snapshot with four clouds of `budget` points (stars, dm, gas, hi; see
pointclouds/sampling.py), a mask of which modalities are present, and the galaxy's identity (snapshot, redshift, halo,
subhalo, its z = 0 descendant) for pairing with the 2D maps or across snapshots. Training clouds are drawn fresh every
time; validation and test clouds come from each snapshot's frozen file, so evaluation is the same every run. Splits are
shared across snapshots (pointclouds/lineage.py): a galaxy's versions at different snapshots are always in one split.
Except for satellites that later merge into another galaxy: their merger-tree branch is the other galaxy's, so they
got a split per snapshot. `split_file` reads the split from another file instead of index.h5, matched on (snapshot,
subhalo) and relative to the store: "splits_descendant.h5" (complete, tools/split_by_descendant.py) puts every entry
in the split of its final descendant's z = 0 halo, so no galaxy is in training at one snapshot and in validation at
another, with whole halos dealt so that both sets hold the same mix of galaxies (DATASET.md, Split by final
descendant). It is the default wherever the store has it: PointCloudDataset reads it unless split_file names another
file (split_file="index.h5" gives the store's own split), and every training run and evaluation asks for it by name
(train_clip.TrainConfig.split_file).

Orientation (`rotation`): by default every modality gets its own random rotation, and with `mirror` a reflection half
of the time, so the four clouds cannot be matched by which way the galaxy points (pointclouds/sampling.py, orient).
Training draws a new one every time; frozen clouds get a fixed one per galaxy and modality, seeded by (dataset seed,
snapshot, subhalo, 11), so evaluation stays identical. "shared" (one rotation for all four, the old behaviour) and
"none" (frozen clouds as stored, in the simulation's frame) exist for controls.

For ablations: `budget` draws another number of points per cloud than the dataset's (frozen clouds then come from
frozen/<split>_r<radius>_p<budget>.h5, written by finalize_pointclouds.py --budget), and `common_radii` keeps only the
galaxies usable at every one of those spheres, with a modality on only if it is on at all of them, so runs at
different spheres train and validate on the same galaxies.

For scoring after training (linear probes need features of the training galaxies that do not change between runs):
`draw_seed` makes every fresh draw reproducible, one fixed draw and orientation per galaxy, seeded by (draw_seed,
snapshot, subhalo, 7). Training leaves it unset, so it draws anew every time.

Dark-matter sphere (`dm_aperture`, a control): by default every cloud is cut at `radius` stellar half-mass radii and
scaled by that radius, so the dark-matter cloud's shape carries the stars' size. "vmax" cuts the dark matter at the
galaxy's R_vmax instead (the radius where its circular velocity peaks, a property of the halo's dynamics) and scales it
by R_vmax; stars, gas and HI keep the stellar sphere. It needs r_vmax_kpc and n_dm_rvmax in snap_NNN/targets.h5
(tools/build_targets.py) and keeps only galaxies whose R_vmax lies inside the stored particles (extract_radius) with
at least min_particles dark-matter particles inside it. Frozen files hold stellar-sphere clouds, so validation and test
clouds are then drawn fresh, seeded by (dataset seed, snapshot, subhalo, 7), the same every time. `rvmax_subset` keeps
those same galaxies with any dark-matter sphere: a stellar-sphere run on them is the matched control for a vmax run
(its validation and test clouds stay the frozen ones).

Whole galaxies (Stage F; datasets built with extract_radius null, e.g. tng50-1.pointclouds/complete after the
rebuild): radius="full" draws every cloud from all stored particles of its modality, scaled by that modality's own
r99 (pointclouds/sampling.py), and the counts that decide which galaxies and modalities are usable are those of the
whole galaxy (n_*_full, hi_eff_full). With `size_input` every cloud gets a last column, log_size = log10(r99 / kpc),
standardized like the physical values; frozen files hold it always and it is cut off without size_input. Such a
dataset has no test split: validation and test were merged into "val" (tools/merge_splits.py), and each galaxy's split
before is in the index as split_v3.

Raw stores (Stage F; tng50-1.pointclouds/complete, config store "raw"): the shards hold the snapshot's own values,
and every cloud of every split is drawn when it is loaded (pointclouds/sampling.py, draw_raw): there are no frozen
files. Validation draws exactly as training does, with each galaxy's draw and rotations seeded by (dataset seed,
snapshot, subhalo, 7), so every evaluation sees the same clouds; training draws anew every time. Positions stay the
particles' own, in kpc from the galaxy's centre (`positions` "kpc"; "r99" divides each cloud by its own r99, with
`size_input` for log_size), velocities in km/s relative to the galaxy (`velocities` "kms"; "vmax" divides them by its
v_max). `position_unit_kpc` and `velocity_unit_kms` set fixed units (e.g. 100 kpc, 200 km/s), the same for every
modality, galaxy and snapshot: a change of units that keeps the clouds' common centre, their relative sizes and every
galaxy's absolute size, with numbers near 1 for the encoders. Standardization (the physical values of STANDARDIZE) uses statistics from the training galaxies drawn with
these same settings: feature_stats() computes them (1,024 galaxies, seeded, so the same settings give the same
numbers), the training run saves its own (train_clip.py), and `stats` hands them to any other dataset, e.g. the
validation set or a later evaluation.

Stage E settings: `min_particles` raises the particle count a galaxy needs inside the sphere above the dataset's own
(4,096 stars and 4,096 dark-matter particles; the gas modality needs as many gas cells, else it is masked). Lower values
are refused, since galaxies with fewer particles were never extracted. The budget cannot exceed min_particles, except
with `repeat_points` (raw stores): then a galaxy with fewer particles of a modality than the budget gives every one of
them once and only the surplus is drawn again by weight (exact repeats), so galaxies between min_particles and the
budget stay in the dataset; larger galaxies are drawn as without it. Validation and test galaxies keep their frozen
clouds, so the remaining ones are scored on exactly the clouds as before. `modalities` draws and returns only those
modalities; the mask keeps all four columns, the others always False. Frozen clouds of the kept modalities, rotations
included, are exactly those of a dataset with all four (orient draws a matrix for every modality).

    ds = PointCloudDataset("/cluster/projects/ska/illustris/tng50-1.pointclouds/v3", "train")             # all snapshots
    ds = PointCloudDataset("/cluster/projects/ska/illustris/tng50-1.pointclouds/v3", "val", snapshots=[99])
    loader = DataLoader(ds, batch_size=64, sampler=MassBalancedSampler(ds), num_workers=8)
"""
from __future__ import annotations

import copy
import dataclasses
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from .pointclouds.config import FULL, Config, radius_name
from .pointclouds.layout import frozen_path, read_table, shard_path, snapshot_dir
from .pointclouds.extract import READ
from .pointclouds.sampling import (FEATURES, MODALITIES, POSITIONS, SIZE, SOURCE, STANDARDIZE, VELOCITIES, draw,
                                   draw_raw, orient, standardize)
from .pointclouds.select import SPLITS
from .pointclouds.store import Shard


def galaxy_masks(index: dict[str, np.ndarray], cfg: Config, radius) -> tuple[np.ndarray, np.ndarray]:
    """(usable, modality mask (galaxies, 4)) at a sphere of `radius` stellar half-mass radii, or of whole galaxies
    (radius "full")."""
    k = radius_name(radius)
    usable = (index[f"n_stars_{k}"] >= cfg.min_particles) & (index[f"n_dm_{k}"] >= cfg.min_particles)
    gas_on = index[f"n_gas_{k}"] >= cfg.min_particles
    hi_on = index[f"hi_eff_{k}"] >= cfg.hi_min_eff
    ones = np.ones(len(usable), dtype=bool)
    return usable, np.stack([ones, ones, gas_on, hi_on], axis=1)


DM_APERTURES = ("stellar", "vmax")
SPLIT_KEY = 10 ** 10                    # (snapshot, subhalo) -> snapshot * SPLIT_KEY + subhalo
DEFAULT_SPLIT_FILE = "splits_descendant.h5"     # read by default when the store has it (tools/split_by_descendant.py)
OWN_SPLIT = "index.h5"                          # split_file naming the store's own split column


def split_column(index: dict[str, np.ndarray], path: str | Path, has_test: bool = True) -> np.ndarray:
    """The split code of every index.h5 entry (index order) from a split file: a table "galaxies" with snapshot,
    subhalo and split, such as complete/splits_descendant.h5 (tools/split_by_descendant.py, Stage G). Matched on
    (snapshot, subhalo); every entry must be in the file, once."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"split file {path} does not exist: tools/split_by_descendant.py writes "
                                f'splits_descendant.h5, and split_file="index.h5" uses the store\'s own split')
    t = read_table(path)
    if not {"snapshot", "subhalo", "split"} <= set(t):
        raise ValueError(f"split file {path} needs the columns snapshot, subhalo and split, has {sorted(t)}")
    have = t["snapshot"].astype(np.int64) * SPLIT_KEY + t["subhalo"].astype(np.int64)
    want = index["snapshot"].astype(np.int64) * SPLIT_KEY + index["subhalo"].astype(np.int64)
    order = np.argsort(have, kind="stable")
    sk = have[order]
    if len(sk) > 1 and (sk[1:] == sk[:-1]).any():
        raise ValueError(f"split file {path} lists an entry twice")
    pos = np.minimum(np.searchsorted(sk, want), max(len(sk) - 1, 0))
    found = (sk[pos] == want) if len(sk) else np.zeros(len(want), bool)
    if not found.all():
        miss = np.flatnonzero(~found)
        raise ValueError(f"split file {path} lacks {len(miss):,} of the {len(want):,} entries of index.h5 (first: "
                         f"snapshot {int(index['snapshot'][miss[0]])}, subhalo {int(index['subhalo'][miss[0]])})")
    split = t["split"][order[pos]].astype(index["split"].dtype)
    codes = range(len(SPLITS)) if has_test else range(SPLITS.index("test"))
    if not np.isin(split, list(codes)).all():
        raise ValueError(f"split file {path} has split codes {sorted(set(split.tolist()) - set(codes))} beyond "
                         f"{[SPLITS[c] for c in codes]}")
    return split


def dm_vmax_radius(root: Path, index: dict[str, np.ndarray], cfg: Config) -> np.ndarray:
    """Per galaxy (index order): R_vmax in kpc where a dark-matter sphere of that radius can be drawn (inside the
    stored particles, with at least cfg.min_particles dark-matter particles), else NaN. From snap_NNN/targets.h5."""
    out = np.full(len(index["subhalo"]), np.nan)
    for snap in np.unique(index["snapshot"]):
        path = snapshot_dir(root, int(snap)) / "targets.h5"
        t = read_table(path) if path.exists() else {}
        if "r_vmax_kpc" not in t:
            raise FileNotFoundError(f"{path} has no r_vmax_kpc: run tools/build_targets.py --out {root} --snap {snap}")
        where = {int(s): i for i, s in enumerate(t["subhalo"])}
        rows = np.flatnonzero(index["snapshot"] == snap)
        k = np.array([where.get(int(index["subhalo"][j]), -1) for j in rows], dtype=np.int64)
        r = np.where(k >= 0, t["r_vmax_kpc"][np.maximum(k, 0)], np.nan)
        n = np.where(k >= 0, t["n_dm_rvmax"][np.maximum(k, 0)], np.nan)
        extent = np.inf if cfg.full else cfg.extract_radius * index["rhalf_star_kpc"][rows]
        ok = (r > 0) & (r <= extent) & (n >= cfg.min_particles)
        out[rows] = np.where(ok, r, np.nan)
    return out


class PointCloudDataset(torch.utils.data.Dataset):
    def __init__(self, root: str | Path, split: str = "train", radius: float | str | None = None, snapshots=None,
                 gas_required: bool = False, frozen: bool | None = None, rotation: str = "independent",
                 mirror: bool = True, standardized: bool = True, budget: int | None = None, common_radii=None,
                 draw_seed: int | None = None, dm_aperture: str = "stellar", rvmax_subset: bool = False,
                 min_particles: int | None = None, modalities=None, size_input: bool = False,
                 positions: str | None = None, velocities: str | None = None, stats: dict | None = None,
                 position_unit_kpc: float = 1.0, velocity_unit_kms: float = 1.0, repeat_points: bool = False,
                 split_file: str | Path | None = None):
        self.root = Path(root)
        self.cfg = Config.load(self.root / "config.json")
        if not split_file:                      # default: the store's split file when it has one, else index.h5's
            split_file = DEFAULT_SPLIT_FILE if (self.root / DEFAULT_SPLIT_FILE).exists() else OWN_SPLIT
        self._settings = dict(radius=radius, snapshots=snapshots, gas_required=gas_required, rotation=rotation,
                              mirror=mirror, budget=budget, common_radii=common_radii, dm_aperture=dm_aperture,
                              rvmax_subset=rvmax_subset, min_particles=min_particles, modalities=modalities,
                              size_input=size_input, positions=positions, velocities=velocities,
                              position_unit_kpc=position_unit_kpc, velocity_unit_kms=velocity_unit_kms,
                              repeat_points=repeat_points, split_file=split_file)
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        if split == "test" and not self.cfg.has_test:
            raise ValueError(f"{self.root} has no test split: its validation and test galaxies were merged into "
                             f"'val' (each galaxy's split before is the index column split_v3)")
        if min_particles is not None and int(min_particles) != self.cfg.min_particles:
            if int(min_particles) < self.cfg.min_particles:
                raise ValueError(f"min_particles must be at least the dataset's {self.cfg.min_particles} (galaxies with "
                                 f"fewer particles were never extracted), got {min_particles}")
            self.cfg = dataclasses.replace(self.cfg, min_particles=int(min_particles))
        given = list(MODALITIES) if modalities is None else list(modalities)
        if not given or set(given) - set(MODALITIES) or len(set(given)) != len(given):
            raise ValueError(f"modalities must be distinct names from {MODALITIES}, got {given}")
        self.modalities = tuple(m for m in MODALITIES if m in given)
        if dm_aperture not in DM_APERTURES:
            raise ValueError(f"dm_aperture must be one of {DM_APERTURES}, got {dm_aperture!r}")
        self.dm_aperture, self.rvmax_subset = dm_aperture, rvmax_subset
        self.radius = self.cfg.train_radius if radius is None else radius
        self.full = self.radius == FULL
        self.size_input = bool(size_input)
        self.raw = self.cfg.raw
        if not self.raw and (positions is not None or velocities is not None):
            raise ValueError(f"positions and velocities are choices of raw stores; {self.root} scales every cloud by "
                             f"its sphere (or its r99) and velocities by v_max")
        self.positions = (positions or "kpc") if self.raw else None
        self.velocities = (velocities or "kms") if self.raw else None
        if self.raw and self.positions not in POSITIONS:
            raise ValueError(f"positions must be one of {POSITIONS}, got {self.positions!r}")
        if self.raw and self.velocities not in VELOCITIES:
            raise ValueError(f"velocities must be one of {VELOCITIES}, got {self.velocities!r}")
        self.position_unit_kpc, self.velocity_unit_kms = float(position_unit_kpc), float(velocity_unit_kms)
        if not self.raw and (self.position_unit_kpc != 1.0 or self.velocity_unit_kms != 1.0):
            raise ValueError(f"position_unit_kpc and velocity_unit_kms are for raw stores; {self.root} scales its "
                             f"clouds itself")
        if min(self.position_unit_kpc, self.velocity_unit_kms) <= 0 or not np.isfinite(
                [self.position_unit_kpc, self.velocity_unit_kms]).all():
            raise ValueError("position_unit_kpc and velocity_unit_kms must be positive numbers")
        self.budget = self.cfg.budget if budget is None else int(budget)
        for r in [self.radius, *(common_radii or ())]:
            if r == FULL and not self.cfg.full:
                raise ValueError(f"radius 'full' needs a dataset of whole galaxies; {self.root} stores spheres of "
                                 f"{self.cfg.extract_radius:g} stellar half-mass radii")
            if r != FULL and r not in self.cfg.radii:
                raise ValueError(f"radius must be one of {self.cfg.radii}" + (" or 'full'" if self.cfg.full else "")
                                 + f", got {r}")
        if self.size_input and not self.full:
            raise ValueError("size_input needs radius 'full' (at a sphere every cloud has the sphere's scale)")
        if self.raw and self.positions == "r99" and not self.full:
            raise ValueError('positions="r99" needs radius "full" (r99 is the extent of the whole galaxy)')
        if self.raw and self.size_input and self.positions != "r99":
            raise ValueError('size_input needs positions="r99" (positions in kpc keep their size)')
        if self.full and dm_aperture != "stellar":
            raise ValueError("dm_aperture applies to spheres; with radius 'full' every cloud has its own scale")
        self.repeat_points = bool(repeat_points)
        if self.repeat_points and not self.raw:
            raise ValueError(f"repeat_points is for raw stores; {self.root} keeps clouds of its own budget")
        if self.budget < 1 or (self.budget > self.cfg.min_particles and not self.repeat_points):
            raise ValueError(f"budget must be between 1 and min_particles ({self.cfg.min_particles}), got {self.budget} "
                             f"(repeat_points allows more, repeating the particles of smaller galaxies)")
        if gas_required and "gas" not in self.modalities:
            raise ValueError("gas_required needs the gas modality")
        self.index = read_table(self.root / "index.h5")
        self.split_file = None
        if str(split_file) != OWN_SPLIT:                    # a split file (Stage G), relative paths in the store
            self.split_file = Path(split_file) if Path(split_file).is_absolute() else self.root / split_file
            self.index["split"] = split_column(self.index, self.split_file, self.cfg.has_test)
        self.snapshots = sorted({int(s) for s in self.index["snapshot"]}) if snapshots is None else \
            sorted(int(s) for s in snapshots)
        absent = set(self.snapshots) - {int(s) for s in self.index["snapshot"]}
        if absent:
            raise ValueError(f"snapshots {sorted(absent)} are not in {self.root}")
        usable, self.mask = galaxy_masks(self.index, self.cfg, self.radius)
        for r in common_radii or ():
            u, m = galaxy_masks(self.index, self.cfg, r)
            usable, self.mask = usable & u, self.mask & m
        self.mask[:, [k for k, m in enumerate(MODALITIES) if m not in self.modalities]] = False   # left out = absent
        if dm_aperture == "vmax" or rvmax_subset:
            self.r_dm = dm_vmax_radius(self.root, self.index, self.cfg)
            usable = usable & np.isfinite(self.r_dm)
        if dm_aperture == "vmax":
            if frozen:
                raise ValueError("frozen files hold stellar-sphere clouds; dm_aperture='vmax' draws its clouds")
            frozen = False
            if split != "train" and draw_seed is None:
                draw_seed = self.cfg.seed                   # fixed evaluation clouds, the same every run
        if self.raw:
            if frozen:
                raise ValueError(f"{self.root} is a raw store: it has no frozen clouds, every split is drawn when loaded")
            frozen = False
            if split != "train" and draw_seed is None:
                draw_seed = self.cfg.seed                   # the same clouds at every evaluation
        keep = usable & (self.index["split"] == SPLITS.index(split)) & np.isin(self.index["snapshot"], self.snapshots)
        if gas_required:
            keep &= self.mask[:, 2]
        self.rows = np.flatnonzero(keep)
        self.frozen = split != "train" if frozen is None else frozen
        self.rotation, self.mirror = rotation, mirror
        self.draw_seed = draw_seed
        self.split = split
        if not standardized:
            self.stats = None
        elif stats is not None:
            self.stats = stats
        elif self.raw:
            self.stats = None                               # computed below, once the dataset is ready
        else:
            self.stats = json.loads((self.root / "feature_stats.json").read_text())
        if self.stats is not None and self.size_input and any("log_size" not in self.stats[m] for m in self.modalities):
            raise ValueError(f"{self.root / 'feature_stats.json'} has no log_size: finalize the dataset in full mode")
        self._shards: dict[tuple[int, int], Shard] = {}
        self._frozen: dict[int, h5py.File] = {}
        if self.frozen:
            self._frozen_paths, where = {}, {}
            other = self.budget if self.budget != self.cfg.budget else None
            for snap in self.snapshots:
                path = frozen_path(self.root, snap, split, self.radius, other)
                if not path.exists():
                    raise FileNotFoundError(f"{path} missing: run tools/finalize_pointclouds.py --snap {snap} "
                                            f"--radius {FULL if self.full else format(self.radius, 'g')}" +
                                            (f" --budget {other}" if other else "") +
                                            " --frozen-only")
                self._frozen_paths[snap] = path
                with h5py.File(path, "r") as f:
                    if f["stars"].shape[1] != self.budget:
                        raise ValueError(f"{path} holds {f['stars'].shape[1]} points per cloud, not {self.budget}")
                    if self.full and f["stars"].shape[2] != len(FEATURES["stars"]) + 1:
                        raise ValueError(f"{path} holds no log_size column")
                    where.update({(snap, int(s)): i for i, s in enumerate(f["subhalo"][()])})
            self._frozen_row = np.array([where[(int(self.index["snapshot"][j]), int(self.index["subhalo"][j]))]
                                         for j in self.rows], dtype=np.int64)
        if standardized and stats is None and self.raw:
            self.stats = (feature_stats(self) if split == "train" else
                          PointCloudDataset(self.root, "train", **self._settings).stats)

    def __len__(self) -> int:
        return len(self.rows)

    def clouds(self, i: int) -> dict[str, np.ndarray]:
        j = self.rows[i]
        snap = int(self.index["snapshot"][j])
        if self.frozen:
            if snap not in self._frozen:                    # opened lazily, inside each worker
                self._frozen[snap] = h5py.File(self._frozen_paths[snap], "r")
            clouds = {m: self._frozen[snap][m][self._frozen_row[i]] for m in self.modalities}
            if self.full and not self.size_input:           # whole-galaxy frozen clouds end in log_size
                clouds = {m: c[:, :len(FEATURES[m])] for m, c in clouds.items()}
            rng = np.random.default_rng([self.cfg.seed, snap, int(self.index["subhalo"][j]), 11])
            return orient(clouds, rng, self.rotation, self.mirror)
        key = (snap, int(self.index["shard"][j]))
        if key not in self._shards:
            self._shards[key] = Shard(shard_path(self.root, *key))
        row = int(self.index["row"][j])
        if self.raw:                                        # the snapshot's own values, converted when drawn
            sh = self._shards[key]
            parts = {name: sh.particles(row, name, list(READ[name])) for name in ("stars", "dm", "gas")
                     if name in {SOURCE[m] for m in self.modalities}}
            galaxy = {"centre": self.index["centre"][j], "bulk_velocity": self.index["bulk_velocity"][j]}
            radius_kpc = None if self.full else self.radius * float(self.index["rhalf_star_kpc"][j])
            scale = ({m: float(self.index[f"r99_{m}_kpc"][j]) for m in MODALITIES} if self.positions == "r99"
                     else None)
            rng = (np.random.default_rng() if self.draw_seed is None else
                   np.random.default_rng([self.draw_seed, snap, int(self.index["subhalo"][j]), 7]))
            clouds = draw_raw(parts, galaxy, sh.units, float(self.index["vmax"][j]), self.budget, rng,
                              self.modalities, radius_kpc, self.positions, self.velocities, scale, self.size_input,
                              self.position_unit_kpc, self.velocity_unit_kms, fill=self.repeat_points)
            return orient(clouds, rng, self.rotation, self.mirror)
        parts = {name: self._shards[key].particles(row, name) for name in ("stars", "dm", "gas")
                 if name in {SOURCE[m] for m in self.modalities}}
        if self.full:                                       # no cut; each cloud scaled by its own extent
            radius_kpc, scale = None, {m: float(self.index[f"r99_{m}_kpc"][j]) for m in MODALITIES}
        else:
            radius_kpc, scale = self.radius * float(self.index["rhalf_star_kpc"][j]), None
        if self.dm_aperture == "vmax":
            radius_kpc = {**{m: radius_kpc for m in MODALITIES}, "dm": float(self.r_dm[j])}
        rng = (np.random.default_rng() if self.draw_seed is None else
               np.random.default_rng([self.draw_seed, snap, int(self.index["subhalo"][j]), 7]))
        clouds = draw(parts, radius_kpc, float(self.index["vmax"][j]), self.budget, rng, rotate=False,
                      modalities=self.modalities, scale_kpc=scale, size_input=self.size_input)
        return orient(clouds, rng, self.rotation, self.mirror)

    def __getitem__(self, i: int) -> dict:
        j = self.rows[i]
        clouds = self.clouds(i)
        if self.stats is not None:
            clouds = standardize(clouds, self.stats, self.size_input)
        item = {m: torch.from_numpy(np.ascontiguousarray(clouds[m])) for m in self.modalities}
        item["mask"] = torch.from_numpy(self.mask[j].copy())
        for k in ("snapshot", "redshift", "subhalo", "group", "halo_has_2d", "central", "z0_subhalo", "mstar"):
            item[k] = self.index[k][j].item()
        return item


STATS_GALAXIES = 1024
_STATS: dict[str, dict] = {}        # feature_stats results in this process, by dataset and settings


def feature_stats(dataset: PointCloudDataset, n: int = STATS_GALAXIES, workers: int | None = None) -> dict:
    """{modality: {feature: {"mean", "std"}}} of the standardized values (STANDARDIZE, and log_size with size_input)
    over every point of n training galaxies spread over `dataset` (its rows in index order), drawn with its
    preprocessing and seeded draws (dataset seed), so the same dataset and settings always give the same numbers.
    Modalities a galaxy lacks (mask off) are left out."""
    key = json.dumps([str(dataset.root.resolve()), dataset.split, dataset._settings, n], sort_keys=True, default=str)
    if key in _STATS:
        return _STATS[key]
    tmp = copy.copy(dataset)
    tmp.stats, tmp.draw_seed, tmp._shards, tmp._frozen = None, dataset.cfg.seed, {}, {}
    pick = sorted({int(i) for i in np.linspace(0, len(tmp) - 1, min(n, len(tmp)))}) if len(tmp) else []
    cols = {m: list(STANDARDIZE.get(m, ())) + ([SIZE] if dataset.size_input else []) for m in dataset.modalities}
    feats = {m: (FEATURES[m] + ((SIZE,) if dataset.size_input else ())) for m in dataset.modalities}
    acc = {m: {f: np.zeros(3) for f in cols[m]} for m in dataset.modalities}          # count, sum, sum of squares
    workers = min(8, os.cpu_count() or 1) if workers is None else workers
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(tmp, pick), batch_size=16, shuffle=False,
                                         num_workers=workers)
    for batch in loader:
        for k, m in enumerate(MODALITIES):
            if m not in dataset.modalities or not cols[m]:
                continue
            on = batch["mask"][:, k].numpy()
            x = batch[m].numpy()[on].astype(np.float64)                    # (galaxies, points, features)
            for f in cols[m]:
                v = x[..., feats[m].index(f)].ravel()
                acc[m][f] += [v.size, v.sum(), (v * v).sum()]
    out = {}
    for m in dataset.modalities:
        out[m] = {}
        for f, (c, s1, s2) in acc[m].items():
            if c == 0:
                raise ValueError(f"no {m} clouds among the {len(pick)} galaxies for the {f} statistics")
            mean = s1 / c
            out[m][f] = {"mean": float(mean), "std": float(max(np.sqrt(max(s2 / c - mean * mean, 0.0)), 1e-6))}
    _STATS[key] = out
    return out


class MassBalancedSampler(torch.utils.data.Sampler):
    """Indices drawn evenly across bins of log stellar mass (with replacement), len(dataset) per epoch."""

    def __init__(self, dataset: PointCloudDataset, bins: int = 6, seed: int = 0):
        lm = np.log10(np.maximum(dataset.index["mstar"][dataset.rows], 1.0))
        edges = np.linspace(lm.min(), lm.max(), bins + 1)[1:-1]
        which = np.digitize(lm, edges)
        self.members = [np.flatnonzero(which == b) for b in range(bins) if (which == b).any()]
        self.n, self.seed, self.epoch = len(lm), seed, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        b = rng.integers(len(self.members), size=self.n)
        return iter(int(rng.choice(self.members[k])) for k in b)
