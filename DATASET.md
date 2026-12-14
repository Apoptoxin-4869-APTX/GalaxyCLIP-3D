# GalaxyCLIP-3D point clouds v3 (TNG50-1, built one snapshot at a time)

`/cluster/projects/ska/illustris/tng50-1.pointclouds/v3/`, settings in `config.json` there (a copy of
`configs/pc_v3.json` without the snapshot). It holds snapshot 99 (z = 0), built 2026-11-09 from the complete copy
`/cluster/projects/ska/illustris/tng50-1.new` with the code in `galaxyclip3d/pointclouds/` and `tools/`; more
snapshots can be added later, each after the raw data of the previous one has been deleted.

**v3 and v2.** v3 is v2 rebuilt with code that records each galaxy's snapshot and can add snapshots: the snapshot-99
galaxies, splits, shard plan, index columns, frozen clouds, feature statistics and all 2,075 stored particle arrays
(46.2 GB) are identical to v2's, checked array by array before v2 was deleted (2026-11-09). What is new is the folder
layout below, the `snapshot`, `redshift` and merger-tree columns, and the split rule that keeps a galaxy's versions at
different snapshots in one split. v2 itself had replaced v1 the same day by doubling the storage cap.

Every selection step, from simulation subhalos to the points of a cloud, with counts, reasons and settings, is
described in **`SELECTION.md`**.

## What is in it

| File | Contents |
|---|---|
| `config.json` | settings shared by all snapshots (`snap` is null here) |
| `index.h5` | every galaxy of every snapshot, with its snapshot, split, shard, row and particle counts |
| `snapshots.json` | per snapshot: redshift, galaxies, usable galaxies, split sizes, build date, code commit, source |
| `splits.h5` | the split of every split unit, shared by all snapshots, and snapshot 99's `SubhaloGrNr` (see Splits) |
| `splits_descendant.h5`, `descendant_walks.json` | `complete` only: Stage G's split, by each entry's final SubLink descendant, whole halos dealt so both sets hold the same mix of galaxies (see Split by final descendant) |
| `feature_stats.json` | mean and spread of every feature over 1,000 training galaxies (used to standardize; fixed) |
| `snap_099/config.json` | the full settings of snapshot 99's build |
| `snap_099/selection.h5` | its 5,254 selected galaxies with split and shard (`tools/build_selection.py`) |
| `snap_099/lineage.h5` | each galaxy's SubLink main branch (snapshot, subhalo) from the TNG API |
| `snap_099/shards/shard_0000.h5` … `shard_0082.h5` | each galaxy's particles within 10 stellar half-mass radii, 46.6 GB |
| `snap_099/index.h5` | snapshot 99's part of `index.h5` |
| `snap_099/frozen/val_r5.h5`, `test_r5.h5` | fixed validation and test clouds (520 and 499 galaxies) |
| `snap_099/qa_clouds.pdf`, `qa.log` | quality checks and example clouds |
| `snap_099/targets.h5` | physical properties per galaxy for testing embeddings: halo mass, bound masses, SFR, metallicities, colour, mean stellar age, HI mass in the sphere; R_vmax and the dark-matter particles inside it, for `PointCloudDataset(..., dm_aperture="vmax")` (`tools/build_targets.py`) |

A snapshot added later gets its own `snap_NNN/` folder with the same files.

## Galaxies

Each object is one Subfind subhalo (galaxy) at one snapshot, centrals and satellites alike, with the particles bound
to it. The same filters apply at every snapshot:

| Filter | |
|---|---|
| `SubhaloFlag = 1` | real galaxies, not clumps formed inside another galaxy |
| ≥ 4,096 bound star and dark-matter particles | twice the 2,048-point budget, so every epoch can draw different points |
| stellar half-mass radius ≥ 0.576 kpc | two gravitational softening lengths at z ≤ 1 (snapshot ≥ 50); smaller galaxies have no resolved shape |

At snapshot 99 that selects **5,254 galaxies** (3,209 centrals, 2,045 satellites) in 3,218 halos. The loader also
requires 4,096 star and dark-matter particles **inside the sphere it uses**; at the default sphere (5 stellar
half-mass radii) **5,071 galaxies** qualify:

| Split | Galaxies | Centrals | Gas modality on | HI modality on | Halo has 2D maps |
|---|---|---|---|---|---|
| train | 4,052 | 2,464 | 2,756 | 3,215 | 3,671 |
| val | 520 | 337 | 394 | 472 | 469 |
| test | 499 | 319 | 347 | 422 | 457 |

The gas modality is on when the sphere holds ≥ 4,096 gas cells; the HI modality when the HI weights' effective number
of cells (Σw)²/Σw² reaches 512. Galaxies without enough gas stay in with those modalities masked;
`PointCloudDataset(..., gas_required=True)` drops them instead.

## Splits across snapshots

A galaxy at snapshot 91 and its descendant at snapshot 99 look alike. If they sat in different splits, the test set
would hold galaxies the model has in effect trained on. So splits are given to **split units** shared by all
snapshots: the FoF halo at snapshot 99 (z = 0) in which the galaxy's SubLink main descendant branch ends
(`galaxyclip3d/pointclouds/lineage.py`). Every version of a galaxy, and every galaxy that ends up in the same z = 0
halo, gets that halo's split.

- At snapshot 99 a galaxy is its own descendant, so its unit is its halo: exactly v2's rule (80/10/10 of the galaxies,
  whole halos, balanced over stellar mass, seed 4869). Snapshot 99's splits are v2's.
- For another snapshot, `tools/build_selection.py` fetches each galaxy's main branch from the TNG API
  (`sublink/simple.json`, about 0.8 kB each; 5,254 branches took 7.6 minutes with 8 parallel requests and none failed)
  and looks up the halo of its snapshot-99 descendant in `splits.h5`, so the raw data of snapshot 99 is not needed.
  The API's speed varies a lot: on 2026-11-19 the same requests took 37 minutes for snapshot 84 and later 30–90 s
  each.
- **Reused branches.** A galaxy that lies on a branch already cached for a *later* snapshot gets that branch without a
  request, if the branch reaches snapshot 99 and every such cached branch agrees. Every galaxy on one chain of main
  progenitors and descendants has the same main branch at the API, so the result is the same: all 9,983 galaxies this
  covers at snapshots 91 (from 99's branches) and 84 (from 99's and 91's) had identical API branches, about 95% of
  each snapshot. Branches that end before z = 0 are not reused, because there the API's branches differed (3 of 3).
  Before reusing, `build_selection.py` compares 100 of them, drawn at random, with the API; if one differs, every
  branch comes from the API. `--no-branch-reuse` turns this off.
- Units already in `splits.h5` keep their split. New ones, z = 0 halos without a selected galaxy so far, are dealt
  like the first snapshot's halos, with seed (4869, snapshot), and recorded.
- A galaxy whose branch does not reach snapshot 99 uses its own halo at its own snapshot as unit. That includes every
  satellite that later merges into another galaxy, because the API gives it that galaxy's branch; `complete` has a
  second split file without this gap (see Split by final descendant).
- Consequence: at an earlier snapshot, a halo can hold galaxies of different splits when they end in different z = 0
  halos (a satellite that later leaves its host, for example). `build_selection.py` and `check_pointclouds.py`
  report how many.

The branches also allow pairing a galaxy with its own progenitors or descendants in other snapshots: every galaxy
carries `z0_subhalo`, and `lineage.h5` lists its main branch back to the earliest snapshot (all 5,254 snapshot-99
galaxies have a progenitor at snapshot 91).

## Stored particles (shards)

Positions are relative to `SubhaloPos` with the periodic box wrapped, in physical kpc; velocities are relative to
`SubhaloVel`, in km/s; both use the snapshot's own scale factor. Stellar ages count from the snapshot's own time. Wind
cells (`GFM_StellarFormationTime ≤ 0`) are removed from the stars. Above about 262,144 particles per type a random
subset is stored, each particle with inclusion probability π ∝ its sampling weight (Poisson sampling: mass for stars,
uniform for dark matter, half mass and half HI mass for gas), and `wcorr = 1/π` restores unbiased mass- and
HI-weighted draws; the stored number varies by a few hundred around the cap. At snapshot 99 the cap applies to 697
galaxies for stars, 762 for dark matter and 321 for gas; 1.12 billion particles are stored (stars 359 million, dark
matter 481 million, gas 278 million).

| Type | Fields |
|---|---|
| `stars` | `pos`, `vel`, `mass`, `mass_init` [Msun], `age` [Gyr], `log_z` [log10 Z/Zsun, floored at −4], `wcorr` |
| `dm` | `pos`, `vel`, `wcorr` (all particles have the same mass, 4.5×10⁵ Msun) |
| `gas` | `pos`, `vel`, `mass`, `m_hi` = 0.76 · `NeutralHydrogenAbundance` · mass [Msun], `log_nh` [log10 cm⁻³], `log_t` [log10 K], `log_z`, `log_b` [log10 µG, floored at −6], `x_hi`, `sf` (1 if SFR > 0), `r_cell` [kpc, radius of the cell's volume], `wcorr` |

Each shard's file attributes record its `snapshot`, `redshift`, `source` folder, settings, code commit, host and
date. Snapshot 99's shards record `e21837a+dirty`: they were built with the multi-snapshot code before it was
committed (the same commit string v2 recorded for its own uncommitted cap change). Its `galaxies` table (and `index.h5`) holds per galaxy: `snapshot`, `redshift`, `subhalo`, `group` (FoF halo at
that snapshot), `central`, `halo_has_2d`, `split` (0 train, 1 val, 2 test), `unit_snap` and `unit_group` (its split
unit), `z0_subhalo` and `z0_group` (its snapshot-99 descendant and halo, −1 if none), `has_branch`, `centre`,
`bulk_velocity`, `vmax`, `rhalf_star_kpc`, `mstar`, `sfr`, bound counts, counts inside 2, 3, 5, 7.5 and 10 stellar
half-mass radii (`n_<type>_r<k>`), `hi_eff_r<k>`, and stored counts. A galaxy is identified by (`snapshot`,
`subhalo`); subhalo numbers repeat across snapshots.

## The four modalities (what the loader returns)

`galaxyclip3d/dataset.py` draws 2,048 points per modality from a galaxy's particles inside the sphere
(`galaxyclip3d/pointclouds/sampling.py`):

| Modality | Drawn from | Weighted by | Features per point |
|---|---|---|---|
| `stars` | star particles | mass (without replacement) | x y z vx vy vz age log_z |
| `dm` | dark-matter particles | uniform (without replacement) | x y z vx vy vz |
| `gas` | gas cells | mass (without replacement) | x y z vx vy vz log_nh log_t log_z log_b x_hi sf |
| `hi` | gas cells | neutral-H mass (with replacement) | x y z vx vy vz x_hi |

- Positions are divided by the sphere radius and velocities by the galaxy's `SubhaloVmax`; `age`, `log_z`,
  `log_nh`, `log_t` and `log_b` are standardized with `feature_stats.json`, computed once from snapshot 99's training
  galaxies and kept when snapshots are added (`finalize_pointclouds.py --recompute-stats` redoes it over all).
- Gas and HI points are moved to a random place inside their cell's sphere, so the two clouds share no coordinates
  (checked by `tools/check_pointclouds.py`).
- Orientation: every modality gets its own random rotation, and a mirror image half of the time, applied to
  positions and velocities together. A shared orientation would let a model match the four clouds by which way the
  galaxy points: matching only the direction of the stars' and the gas's angular momentum finds the right galaxy for
  35% of the 394 validation galaxies with gas (chance 0.25%), and for 0.3% after independent rotations
  (`tools/clip_baselines.py`). Training draws a new rotation every time; the frozen validation and test clouds,
  stored unrotated, get a fixed one per galaxy and modality, seeded by (4869, snapshot, subhalo, 11).
  `PointCloudDataset(..., rotation="shared")` (one rotation for all four, the earlier behaviour) and `"none"` are
  there for controls.
- Training draws are fresh every time; validation and test clouds come from each snapshot's `frozen/`.
- A masked modality is returned as zeros, with `mask` = [stars, dm, gas, hi] telling which are present.
- `PointCloudDataset(..., min_particles=8192)` keeps only galaxies with at least that many star and dark-matter
  particles inside the sphere; the gas modality then needs as many gas cells. Only values above the dataset's 4,096
  work, and validation and test galaxies keep their frozen clouds. `modalities=["stars", "dm", "gas"]` draws and
  returns only those clouds; the mask keeps four columns, with the left-out ones False. Stage E uses both
  (`configs/clip_stage_e.json`).
- `MassBalancedSampler` draws training galaxies evenly across six stellar-mass bins.
- Every item carries `snapshot`, `redshift`, `group` (= the 2D `gid` at that snapshot), `subhalo`, `central`,
  `halo_has_2d` and `z0_subhalo`, for pairing with the 2D maps or across snapshots; 2D↔3D experiments need one split
  common to both datasets.

```python
from torch.utils.data import DataLoader
from galaxyclip3d.dataset import MassBalancedSampler, PointCloudDataset
root = "/cluster/projects/ska/illustris/tng50-1.pointclouds/v3"
train = PointCloudDataset(root, "train")                      # every snapshot in the dataset
loader = DataLoader(train, batch_size=64, sampler=MassBalancedSampler(train), num_workers=8)
val = PointCloudDataset(root, "val", snapshots=[99])          # frozen clouds of chosen snapshots
```

Speed measured on honolulu (v2, same files): 94 ms per training galaxy in one process.

## Adding a snapshot

Each step reads only what it needs, so the raw snapshot can be deleted after step 3. Replace `S` by the snapshot
number (folder `snapshots/0SS` etc. in the copy).

```bash
env -u SLURM_JOB_ID sbatch slurm/download_snapshot.submit --snap S                                       # 2.93 TB, about 5 h
PYTHONPATH=pylibs python3 -s tools/build_selection.py --config configs/pc_v3.json --snap S                 # ~8 min (TNG API)
SNAP=S env -u SLURM_JOB_ID sbatch --export=ALL --array=0-41%16 slurm/build_pointclouds.submit               # ~25 min
PYTHONPATH=pylibs python3 -s tools/finalize_pointclouds.py --out /cluster/projects/ska/illustris/tng50-1.pointclouds/v3 --snap S
python tools/check_pointclouds.py --out /cluster/projects/ska/illustris/tng50-1.pointclouds/v3 --snap S --pdf .../v3/snap_0SS/qa_clouds.pdf
```

- **Space.** One full snapshot is 2.93 TB plus 7 GB of catalogs, and `/cluster/projects/ska` has a 10 TiB quota shared
  by the whole group (`df` does not show it; when it is full, nobody in the group can write there). With snapshot
  99's raw copy (2.92 TB) still
  there, about 0.85 TB was free on 2026-11-09, so the next snapshot fits only after that copy is deleted. Each
  snapshot adds about 47 GB of point clouds.
- **What must exist before deleting the raw data:** the snapshot's `snap_NNN/` with all shards, `index.h5` and
  `frozen/`, and a clean `check_pointclouds.py`. Linking later snapshots needs only `splits.h5` and the TNG API.
  Deleting `tng50-1.new/snapshots/0SS` frees the 2.93 TB; the group catalog (`groupcats/0SS`, 7 GB) and offsets
  (1 GB) are small enough to keep, and with them a selection can be recomputed later. Tools that read raw particles
  (`cap_study.py`, `compare_radii.py` beyond 10 radii, `audit_snapshot.py`) stop working for a deleted snapshot.
- **Settings.** `build_selection.py` refuses a snapshot whose settings differ from the dataset's (except `root`,
  `snap` and `chunk_rows`), so every snapshot is built the same way. It also refuses to replace an existing,
  different selection; delete `snap_NNN/` to rebuild one snapshot.
- **Order.** Snapshots can be added in any order. One at a time: `build_selection.py` locks `splits.h5`
  (`.splits.lock`).
- **API.** The key must be in `~/.tng_api_key` (mode 600). Failed requests are retried; branches already fetched are
  cached in `snap_NNN/lineage.h5`, so rerunning after an API outage fetches only the rest.

## Adding a snapshot by streaming (no raw snapshot stored)

`tools/stream_snapshot.py` does all the steps above for a snapshot without ever storing it. The dataset
`/cluster/projects/ska/illustris/tng50-1.pointclouds/complete` (settings `configs/pc_complete.json`, the same as v3)
is built this way.

```bash
env -u SLURM_JOB_ID sbatch slurm/stream_snapshots.submit          # snapshot 99 from the local copy, then 91 84 78 67 50
python3 tools/stream_snapshot.py status --out /cluster/projects/ska/illustris/tng50-1.pointclouds/complete --snap 91
```

- **How.** The builder reads each galaxy's bound particles, one contiguous block per particle type. TNG splits every
  type over the 680 files on its own, so a galaxy's gas, dark matter and stars usually lie about 500 files apart
  (snapshot 99), and 679 of the 680 files hold selected particles. The files therefore pass through the job's local
  `/scratch` in order. Each (galaxy, type) block is extracted as soon as all its files are there and saved in
  `snap_NNN/staging/`. Each file is deleted once every block that needs it is saved, which leaves at most a few dozen
  files on disk (the largest block, subhalo 0's stars, spans 49). The shards are then written from the staged blocks
  with the selection's shard plan, so they are the same as `build_pointclouds.py`'s.
- **Only the needed fields.** The TNG API serves a snapshot file with chosen fields
  (`files/snapshot-N.C.hdf5?gas=...&dm=...&stars=...`). The builder's 18 fields are 1.09 of the 2.92 TB (37%), about
  1.6 GB per file. TNG has no checksums for these reduced files, so each file is checked instead: particle counts per
  type against the offsets file, and every field present. `stream_snapshot.py probe` compares reduced files with a
  full local copy; for snapshot 99 the arrays were identical.
- **Kept:** the group catalog and offsets (`tng50-1.new/groupcats/NNN`, `offsets/`, 7.4 GB per snapshot), so a
  selection can be redone later.
- **Order.** Snapshot 99 goes first, so `splits.h5` is the same as v3's and Stage E's test galaxies stay test
  galaxies. The submit script stops before any download unless `compare_pointclouds.py` finds snapshot 99 identical to
  v3. Each snapshot also gets v3's extra frozen sets (spheres of 3 and 7.5 R1/2; 1,024 and 4,096 points at 5 R1/2).
- **Restarting.** Staged blocks, shards and the selection live in the dataset folder, so a rerun (or the requeue after
  the time limit) redoes only unfinished blocks and fetches again only the files they need.
- **Speed.** The server builds each reduced file on request: about 40 s pass before the first byte, then a file comes
  at about 12 MB/s. About 65% of attempts are refused (HTTP 403 after about 40 s, HTTP 504 after exactly 50 s) and
  retried. Snapshot 91 with 25 files in parallel: 3.8 h of streaming, 1,092 GB at 79 MB/s, 1,237 refused attempts.
  The server lets about 7 files download at once: 50 in parallel (snapshot 84, 30 min) gave the same 68–79 GB per
  15 minutes with 87% of attempts refused, so 25 stays. Full files wait in the same queue (HTTP 403 after 35 s,
  HTTP 504 after 50 s, first byte after 40 s, then 13–19 MB/s each), so they are no way around it.
- **Targets and checks (Stage F, 2026-11-25).** Streaming writes no `targets.h5`. `slurm/stage_f_targets.submit` (one
  CPU array task per snapshot, about 2 minutes each) runs `tools/build_targets.py --root tng50-1.new` (the kept group
  catalogs; the streamed snapshots' own build root was the job's deleted `/scratch`) and `tools/check_pointclouds.py`
  for all six snapshots of `complete`. Snapshot 99's `targets.h5` is identical to v3's (26 columns, 5,254 galaxies);
  all six snapshots pass the checks (QA PDFs and logs in `outputs/pointcloud_qa/qa_*complete_snapNNN*`). Medians from
  z = 0 to z = 1: mean stellar age 5.9 → 2.0 Gyr, log sSFR −10.0 → −9.4, gas fraction 0.76 → 0.87, log M* 9.1 → 9.0.
  Halos whose galaxies end in different z = 0 halos (so may sit in different splits): 0 at z = 0, 37, 72, 110, 143,
  160 at z = 0.1 … 1.
- **Changing download settings while a job runs.** `stream_overrides.json` in the dataset folder replaces the command
  line's download settings, e.g. `{"fetch_workers": 50, "max_backoff": 120, "retries": 90}` (files in parallel; the
  longest wait between attempts, in seconds; attempts per file; also `timeout`). It is read when a snapshot starts and
  every 30 s while one streams, so a change takes effect within a minute: more threads start at once, and threads
  above a lower number stop after their current file. A setting left out, or the file removed, means the command
  line's value again. The log reports every change and ignores invalid values.

## Raw store of whole galaxies (Stage F)

`/cluster/projects/ska/illustris/tng50-1.pointclouds/complete` (settings `configs/pc_full.json`, `store: "raw"`) was
rebuilt from scratch on 2026-11-26/27: whole galaxies, the snapshot's own values, one merged validation set, and
nothing frozen. The old 5 R½ dataset was deleted on 2026-11-26, after a yes from the user; its bookkeeping
(split units, merger-tree branches, selections, targets; 72 MB) is kept in `complete_r5_meta`, which the rebuild starts
from. v3 stays as it is, so Stage E's z = 0 numbers can still be reproduced.

```bash
env -u SLURM_JOB_ID sbatch slurm/full_rebuild.submit      # 99 from the local copy, then 91 84 78 67 50 from the TNG server
python3 tools/stream_snapshot.py status --out /cluster/projects/ska/illustris/tng50-1.pointclouds/complete \
    --snap 99 91 84 78 67 50 --log slurm/log/full_rebuild_<job>.out
PYTHONPATH=pylibs python3 -s tools/check_pointclouds.py --out /cluster/projects/ska/illustris/tng50-1.pointclouds/complete \
    --snap 99 --compare-raw /cluster/projects/ska/illustris/tng50-1.new --workers 8   # every stored value vs the snapshot
```

- **Raw values.** Each shard holds, per galaxy and type, the rows of the subhalo's bound block exactly as the snapshot
  has them: the same fields the builder reads (gas: `Coordinates`, `Velocities`, `Masses`, `Density`,
  `InternalEnergy`, `ElectronAbundance`, `NeutralHydrogenAbundance`, `StarFormationRate`, `GFM_Metallicity`,
  `MagneticField`; dark matter: `Coordinates`, `Velocities`; stars: `Coordinates`, `Velocities`, `Masses`,
  `GFM_InitialMass`, `GFM_Metallicity`, `GFM_StellarFormationTime`), with their types (float64 `Coordinates`) and the
  simulation's units, bit for bit. Wind cells stay among the star particles (`GFM_StellarFormationTime` <= 0); the
  loader leaves them out. Each shard records the snapshot's units (scale factor, h, box, cosmology) in its attributes.
- **The cap, uniform.** Above 262,144 rows of a type (13% of galaxies for stars and gas, 30% for dark matter) a uniform
  random 262,144 are kept, every row equally likely, seeded by (dataset seed, subhalo, type) and in snapshot order.
  There are no per-particle weights; `n_<type>_bound` and `n_<type>_stored` give the fraction.
- **Per-galaxy columns** come from all bound particles before the cap: whole-galaxy counts (`n_stars_full`, `n_dm_full`,
  `n_gas_full`, `hi_eff_full`), farthest particles (`rmax_<type>_kpc`), extents (`r99_<modality>_kpc`: 99% of the bound
  mass, dark matter by number, HI by neutral-hydrogen mass), the counts at 2–10 R½, and the raw centre (`centre`,
  SubhaloPos) and `bulk_velocity`.
- **Preprocessing happens when clouds are drawn** (`pointclouds/sampling.py`, `draw_raw`), for training and validation
  alike: points are drawn from the raw values (stars by mass, dark matter uniformly, gas by mass, HI by HI mass with
  replacement), and only the drawn points are converted (`extract.convert`). Positions are the particles' own, in kpc
  from the galaxy's centre with the periodic box wrapped, with no shift inside gas cells. Velocities are in km/s
  relative to the galaxy's bulk motion. Stage F runs give both **fixed units** (`position_unit_kpc=100`,
  `velocity_unit_kms=200`): one constant for every modality, galaxy and snapshot, so the clouds of a galaxy keep their
  common centre and their sizes relative to one another, and every galaxy keeps its absolute size and speed. This is
  needed because the encoders' first layer (Linear, then LayerNorm) cancels the size of its input: with raw hundreds of
  kpc and km/s it was blind to galaxy size (doubling positions and velocities changed its output by at most 0.0001,
  against 0.005–0.05 in fixed units) and to the standardized physical values (shuffling them: at most 0.0003, against
  0.01–0.44). In fixed units, 200 validation galaxies span positions 0.001–2.6 and velocities 0.06–1.9 (1st to 99th
  percentile), next to standardized physical values of about −3 to +2.5. Other switches, per run: `positions="r99"`
  (each cloud by its own r99, with `size_input` for `log_size`; this breaks the modalities' common scale),
  `velocities="vmax"`, and a sphere (`radius` in R½).
- **No frozen clouds.** Validation clouds are drawn exactly as training clouds, seeded by (dataset seed, snapshot,
  subhalo), so every evaluation sees the same ones; training draws anew every time. `finalize_pointclouds.py` writes only
  the indexes.
- **Statistics belong to the run.** The physical values (stars `age`, `log_z`; gas `log_nh`, `log_t`, `log_z`, `log_b`)
  are standardized with statistics from 1,024 training galaxies drawn with the run's own settings
  (`dataset.feature_stats`, seeded, so the same settings give the same numbers). A training run saves them as
  `feature_stats.json` in its folder and in its checkpoints, and `evaluation.load_run` makes `run_dataset` use them.
  Positions and velocities are not standardized.
- **One validation set.** `tools/merge_splits.py` starts the dataset from the old split units with test moved to val.
  The training galaxies stay exactly the old ones; every galaxy keeps its earlier split in `split_v3` (0 train, 1 val,
  2 test). `PointCloudDataset(..., "test")` raises an error.
- **Targets.** `targets.h5` as before, measured over the whole galaxy (stellar age, HI and gas masses), computed from
  the raw values (`Shard.physical`); the `r99` columns are copied in.
- **Built 2026-11-26 00:47 to 2026-11-27 00:18 (23.5 h)** by three parallel jobs: 173226 (honolulu: snapshot 99
  from the local copy in 29 min, then 84 until the node lost access to the ska folder at 05:07, "Permission denied"
  on files it had been writing for hours, so the job stopped after five passes), 173231 (hilo: 91, then 84 resumed
  from the staged blocks, then 50) and 173235 (hilo: 78, then 67). Downloads ran at 33–34 MB/s per snapshot while
  three ran at once (55 MB/s for 50, mostly alone). 30,973 galaxies (99: 5,254, 91: 5,291, 84: 5,284, 78: 5,263,
  67: 5,151, 50: 4,730), every snapshot's quality check "no problems", snapshot 99 also bit for bit against
  `tng50-1.new`. Usable at the Stage E threshold (8,192 particles): train 18,182, val 4,561 (808 at z = 0), gas on
  19,693; at 4,096: train 24,777, val 6,196.
- **Space.** 474 GB for six snapshots (77–81 GB each; the 5 R½ format took 406 GB). Positions in float64
  are the largest part; data loading reads about 25% more bytes than before.
- **Quality checks** (`check_pointclouds.py`, run per snapshot by the build): stored rows = min(bound, cap), finite
  values, every particle within its type's farthest bound particle, physical values in range, drawn points that are
  particles' own positions within rmax. `--compare-raw ROOT` compares every stored value with a snapshot copy bit for
  bit (a test changes one bit and is caught).
- **Progress.** `outputs/full_rebuild/STATUS.md` is rewritten every 5 seconds: a table (snapshot, z, phase, files,
  blocks, downloaded, speed, time left, last update), the overall time left, retried downloads, the free ska quota and
  the log's last problem line. Each snapshot records its step in `snap_NNN/stream_phase.json`.
- **Parallel jobs.** Several build jobs can work on the store at once, e.g. a second one with
  `SNAPS="91 84 78 67 50" ... --nodelist=hilo`. Each snapshot is built under a lock (`.locks/NNN.lock`, flock, checked
  to hold across nodes), and a run also leaves alone a snapshot whose phase file names another running job, so jobs
  given the same list share it out. The selection and finalize steps take turns (`.locks/dataset.lock`), since they
  write `splits.h5`, `index.h5` and `snapshots.json`. A test builds snapshots 99 and 91 at the same time and gets the
  sequential result. Downloads share the TNG server (it served about 7 files at once to one job in 2026-11 tests), so
  the status page estimates the time left from the bytes still to download over the combined speed.
- **Tools not adapted** to raw stores (they draw spheres of derived stores such as v3 and say so):
  `plot_clouds.py`, `clip_baselines.py`, `compare_radii.py`.
- **Before (2026-11-25):** a derived full-galaxy build (`complete_full`, each cloud scaled by its own r99, gas points
  shifted inside their cells, frozen validation clouds) was stopped at snapshot 84 and deleted. Its pilot's galaxy
  numbers still hold: 5,254 galaxies at z = 0; at the Stage E threshold (8,192 particles) train 3,168 and val 808;
  median r99 stars 16.8 kpc, dark matter 109 kpc, gas 113 kpc, HI 27 kpc; whole galaxies hold 4.6 times the dark matter
  and 3.8 times the gas of the 5 R½ sphere.

## Split by final descendant (Stage G)

`complete/splits_descendant.h5` holds a second split in which no galaxy is in training at one snapshot and in
validation at another, and both sets hold the same mix of galaxies. Since 2026-12-09 it is the default split of
every training run and evaluation
(`split_file` in the training config; `split_file="index.h5"` uses the store's own split instead).
`PointCloudDataset` reads it by default too, whenever the store has the file; `split_file="index.h5"` gives the
store's own split there as well. A relative path is read inside the store, so a job's `/scratch` copy uses its own
file. Entries are matched on (snapshot, subhalo); a
file that lacks an entry or lists one twice is refused.

- **The gap it closes.** For a satellite that later merges into another galaxy, `sublink/simple.json` returns as
  "Main" the main branch of the galaxy it merges into, cut off at the merger. The satellite itself is not on it:
  for subhalo 1 at snapshot 50 the API's "Main" runs from snapshot 0 to 79 and holds subhalo 0 at 50. Such galaxies
  have `has_branch` false and no z = 0 descendant, so their unit is their own halo at their own snapshot, drawn anew
  at every snapshot (Splits across snapshots).
  - In `complete` that is 1,844 of the 30,973 entries, 1,377 of the 22,743 with 8,192 star and dark-matter
    particles. Of those: 140 satellites sat in training at some snapshots and in validation at others, and 461
    entries were in a different split from the galaxy they merge into.
  - On f14 it made no visible difference. The 276 unlinked validation entries scored 80–88% R@1 whether or not they
    leaked, against 73.0% for the linked ones: they are easier, not helped by the leak.
- **Rule.** An entry's split unit is the z = 0 FoF halo of its *final descendant*, the z = 0 galaxy its SubLink
  descendants end in. It is found by the first of these that applies:
  - **linked:** its main branch reaches z = 0. Its descendant is `z0_subhalo`, and its unit stays unchanged (29,129
    entries).
  - **cache:** it lies on a main branch cached to z = 0, or its cached branch is a z = 0 galaxy's main branch cut off
    at the merger. Its descendant is that galaxy (1,724 entries). First, 100 of them, drawn at random, are walked on
    the API; if one ends elsewhere, every entry is walked instead. In `complete` all 100 ended in the same galaxy at
    the same merger point.
  - **walk:** otherwise, `desc_snap` / `desc_sfid` in the API's subhalo records are followed until a point on a main
    branch cached to z = 0, snapshot 99, or a subhalo without descendant (120 entries; all reached z = 0).
  - **none:** no descendant at all. The unit is the halo of the chain's last subhalo (no entry in `complete`).
- **Dealing.** Whole units are dealt afresh, without `splits.h5`'s split codes, so that training and validation hold
  the same mix of galaxies as well as no galaxy in common (`deal_balanced`).
  - Units go largest first, each to the split that keeps the units dealt so far closest to the 80/20 shares. Then
    single moves and pairwise swaps that bring the shares closer are made, until none does.
  - The shares are kept in every bin of: snapshot; the host halo's log M200c at the entry's snapshot (edges 11, 11.5,
    12, 12.5, 13, 13.5); log M\* (9, 9.5, 10, 10.5); central or satellite; quenched (sSFR below 10⁻¹¹ /yr, or no star
    formation); gas fraction (none, below 0.5, 0.5–0.8, above 0.8); stellar half-mass radius (1.3, 2, 3.2, 5 kpc);
    merging (no z = 0 link of its own); host mass × central; host mass × snapshot; stellar mass × central. The values
    come from `index.h5` and `snap_NNN/targets.h5`.
  - The objective sums (validation entries − 0.2 × entries)² / (0.16 × entries) over the bins. A block's bins share
    weight 1, so a random split of independent entries scores about 1 per block. Entries with 8,192 star and
    dark-matter particles count fully, the others with weight 0.25.
  - Why. The first version of the file (also 2026-12-09) kept `splits.h5`'s codes. It left 21 of the 24 z = 0 groups
    above 10¹³ Msun in training: 19.1% of the training entries sat in such hosts against 6.7% of validation's, and
    13.5% against 7.2% were quenched. A split that keeps halos whole can land there by chance (14% of random
    halo-level splits differ more), but validation was a different population. That version is kept in
    `outputs/clip/stage_g/split_versions/splits_descendant_v1_unbalanced.h5`.
- **Result** (2026-12-09; no API requests, since the walks are in `descendant_walks.json`; the dealing takes under a
  second: 23 rounds, 57 swaps, 5 single moves). Entries with 8,192 star and dark-matter particles:

  | | train | val |
  |---|---|---|
  | `index.h5` (Stage F) | 18,182 | 4,561 |
  | `splits_descendant.h5` (Stage G) | 18,195 | 4,548 |

  - Objective 1.7, against 311 for `index.h5`'s split, 328 for the first version, and 359 on average for random
    halo-level splits (5th–95th percentile 59–1,092).
  - All 24 properties compared by `tools/split_balance.py` differ by at most 0.025 standardized mean difference; the
    first version reached 0.38. Training / validation:

    | | first version | now |
    |---|---|---|
    | entries in a host above 10¹³ Msun | 19.1% / 6.7% | 16.6% / 16.6% |
    | quenched | 13.5% / 7.2% | 12.2% / 12.2% |
    | centrals | 63.4% / 67.9% | 64.3% / 64.3% |
    | median log M\* | 9.32 / 9.37 | 9.33 / 9.33 |
    | median log gas mass (gas > 0) | 9.94 / 10.01 | 9.95 / 9.96 |
    | median stellar age | 4.36 / 4.24 Gyr | 4.34 / 4.31 Gyr |

  - Of the 24 z = 0 groups above 10¹³ Msun, 20 are in training and 4 in validation; they hold 24.6% of training's
    entries and 23.6% of validation's. Validation's group above 10¹³·⁵ is the 10¹³·⁹⁷ one (612 entries); the 10¹⁴·³
    cluster (1,017) is in training.
  - 7,155 used entries are in a different split from `index.h5`'s (3,571 train → val, 3,584 val → train), so
    snapshot 99's validation galaxies are no longer v3's.
  - No z = 0 galaxy (3,576 in training, 893 in validation), no merger point and no unit is in both splits.
  - Train / val per snapshot: 50: 2,637 / 659, 67: 2,989 / 748, 78: 3,094 / 776, 84: 3,137 / 784, 91: 3,157 / 786,
    99: 3,181 / 795. All 30,973 entries: 24,779 / 6,194.
- **Files.**
  - `splits_descendant.h5`, table `galaxies`, one row per `index.h5` entry in its order: `snapshot`, `subhalo`,
    `split` (0 train, 1 val), `unit_snap`, `unit_group`, `z0_final`, `source` (0 linked, 1 cache, 2 walk, 3 none),
    and `merge_snap` / `merge_subhalo` (the first point on a z = 0 main branch, or a chain's last subhalo). Its
    attributes hold the check, the dealing's report, the counts and the code's commit.
  - `descendant_walks.json`: every point a walk passed and where it ends, so a rerun makes no requests.
  - `index.h5`, `splits.h5` and the selections are not changed, so runs that read `index.h5`'s split (all of
    Stage F) keep theirs.
- **Rebuild** (API key in `~/.tng_api_key`; with `descendant_walks.json` in place no request is made). It needs every
  snapshot's `targets.h5`. Nothing is written when a check fails, and a file that would change is refused without
  `--force`:

  ```bash
  PYTHONPATH=pylibs python3 -s tools/split_by_descendant.py --data /cluster/projects/ska/illustris/tng50-1.pointclouds/complete
  ```
- **Balance check.** `tools/split_balance.py` compares training and validation on 24 properties: medians, the
  standardized mean difference and the KS distance, each ranked against 1,000 random halo-level splits. It uses the
  split a training config reads, or another split file:

  ```bash
  PYTHONPATH=pylibs:. python3 -s tools/split_balance.py [--split outputs/clip/stage_g/split_versions/splits_descendant_v1_unbalanced.h5]
  ```
- **Twins unchanged.** The memory queue and the analysis still pair entries by `z0_subhalo`, so there a merging
  satellite stays a galaxy of its own.

## Caveats

- Only particles bound to the galaxy are used: other subhalos' particles and unbound gas inside the sphere are not
  in the clouds.
- Star-forming gas has the sub-grid model's effective temperature (about 10<sup>4.2</sup> K) and neutral fraction;
  the `sf` feature marks it. `NeutralHydrogenAbundance` in star-forming gas includes molecular hydrogen.
- In derived stores (v3) positions and velocities are scaled per galaxy, so absolute size and mass are not in the
  clouds; `rhalf_star_kpc`, `vmax`, `mstar` and `redshift` in the index can be added as galaxy-level inputs if needed.
  The raw store keeps positions in kpc and velocities in km/s.
- Frozen sets exist for spheres of 3, 5 and 7.5 radii with 2,048 points, and for 5 radii with 1,024 and 4,096 points
  (`<split>_r5_p1024.h5` and `<split>_r5_p4096.h5`, read by `PointCloudDataset(..., budget=1024)` or `budget=4096`). For another sphere or point count run
  `tools/finalize_pointclouds.py --out DIR --snap S --radius R [--budget N] --frozen-only` (radii available: 2, 3, 5,
  7.5, 10); `--frozen-only` leaves the indexes, feature statistics and `snapshots.json` alone.
- Frozen clouds are seeded by (4869, subhalo, 1), as in v2; the subhalo number repeats across snapshots, which only
  reuses a random stream for different particles.
- The size filter of 0.576 kpc equals two softening lengths only at z ≤ 1; at higher redshift it is stricter than that
  (`build_selection.py` prints a note).

## Rebuilding snapshot 99

```bash
PYTHONPATH=pylibs python3 -s tools/build_selection.py --config configs/pc_v3.json                          # 8 min
SNAP=99 env -u SLURM_JOB_ID sbatch --export=ALL --array=0-41%16 slurm/build_pointclouds.submit             # 25 min
PYTHONPATH=pylibs python3 -s tools/finalize_pointclouds.py --out /cluster/projects/ska/illustris/tng50-1.pointclouds/v3 --snap 99
python tools/check_pointclouds.py --out /cluster/projects/ska/illustris/tng50-1.pointclouds/v3 --snap 99 --pdf .../v3/snap_099/qa_clouds.pdf
```

`pylibs/` holds numpy and h5py for `/usr/bin/python3` (`pip install --target pylibs --python-version 3.12
--only-binary=:all: numpy h5py`), which works on both cpu nodes. Two builds with the same settings give identical
files. Tests on two synthetic snapshots, including adding the second to a dataset built from the first:
`PYTHONPATH=pylibs python3 -s tests/test_pointclouds.py` (the loader part needs torch).
