# GalaxyCLIP 3D

Contrastive alignment of **3D galaxy point clouds** from the IllustrisTNG TNG50-1 simulation,
continuing [GalaxyCLIP-2D](https://github.com/Apoptoxin-4869-APTX/GalaxyCLIP-2D) (2D projected maps,
7 physical domains). The long-term goal is to align 2D maps and 3D point clouds of the **same
galaxies** in one embedding space.

## Data (ZHAW cluster)

`/cluster/projects/ska/illustris/tng50-1.3D/`, snapshot 99 (z = 0). These are the 3D sets prepared before this
project, 1,000 central galaxies each; our own dataset, built from the raw snapshot, is the point-cloud dataset v3
below.

| Set | Points per particle type | Subhalos (train / val / test) |
|---|---|---|
| `domain_translation/` | 8,192 | 900 / 50 / 50 |
| `superresolution/` | 16,384 | 900 / 50 / 50 |

Each HDF5 group `Subhalo_<SubhaloID>` holds `PartType0` (gas), `PartType1` (dark matter) and
`PartType4` (stars) with coordinates and physical fields, plus ~50 subhalo catalog attributes
(`ParentHaloIndex`, `AssignedSplit`, masses, metallicities, ...). Masses are already rescaled
(`MassScaling`), coordinates are relative to the subhalo.

**Caveats found so far**
- The two sets contain 992 common subhalos but split them differently (802 in the same split).
- With 50 validation subhalos, one retrieval hit is 2 % R@1 — use repeated splits or
  cross-validation for stable numbers.

## Pairing with the 2D maps

All 1,000 subhalos of each 3D set are the **central galaxy** (`GroupFirstSub`) of one of the
~1,000 most massive halos at z = 0, and every one of those halos has 2D maps (4 views each) in
GalaxyCLIP-2D. The link is `ParentHaloIndex` (3D) = FoF group index `gid` (2D):

- `data/pairing_2d_3d.json` — per 3D subhalo: `sid`, `halo`, `central`, `split3d`, `split2d`
- `data/block_to_gid_2d.json` — 2D HDF5 sample order: block `b` (samples `4b..4b+3`) = halo
  `(snapshot, gid)`. Note: each 2D file holds the next 1,000 *existing* gids from its start, so
  `gid = chunk_start + position // 4` is wrong for ~47 % of samples — use this table.
- `galaxyclip3d/ids.py` — helpers to look these up.

**The 2D and 3D splits disagree:** of the 1,000 paired galaxies (domain_translation), only 4
are validation in both; 88 3D-training galaxies are 2D-validation and 46 3D-validation galaxies
are 2D-training. Any 2D↔3D experiment needs one common split (e.g. the 2D split restricted to
these 1,000 halos), otherwise one side has seen the "held-out" galaxies.

### Planned route to 2D↔3D alignment
Keep the trained 2D model frozen, export its embeddings keyed by `(snapshot, gid, view)`, and
train the 3D encoder to match them (anchor / ImageBind-style). The repos then only share an
embedding file. For that, every item of the point-cloud dataset v3 carries `snapshot`, `group` (= the 2D `gid` at
that snapshot) and `subhalo`, and the 3D embeddings should follow the 2D conventions: 512-d, L2-normalized, InfoNCE
with τ = 0.07.

## Raw snapshots — source for new point clouds

**Complete copy (the one to use):** `/cluster/projects/ska/illustris/tng50-1.new/` holds snapshot 99 complete, laid
out as `snapshots/099/` (680 files, 2.92 TB), `groupcats/099/` (680 files) and `offsets/offsets_099.hdf5`; the folder
can hold several snapshots side by side. It was downloaded on 2026-11-02 with our own `tools/download_snapshot.py`
(SLURM job 160622, 25 files in parallel, 5 h 44 min; 731 refused requests retried, none failed) and checked on
2026-11-09: all 1,361 files present with the server's sizes, 9 files re-hashed against TNG's checksums, and
`tools/audit_snapshot.py --root` finds no unreadable particle and all 2,991 halos with 2D maps complete.

```bash
env -u SLURM_JOB_ID sbatch slurm/download_snapshot.submit --snap N                       # download snapshot N
python3 tools/download_snapshot.py status --dest /cluster/projects/ska/illustris/tng50-1.new --snap N --watch 10
```

Downloading needs a personal TNG API key in `~/.tng_api_key` (mode 600). The TNG data server often refuses valid
requests for about a minute (HTTP 403 or 504); the downloader retries them.

**Storage limit.** `/cluster/projects/ska` has a **10 TiB quota shared by the whole ska group**. `df` shows the 175 TB
filesystem instead, and so does the downloader's free-space check, which therefore cannot see the quota. A full
snapshot is 2.93 TB. On 2026-11-09 a download of snapshot 91 filled the quota at 29% (850 GB), which blocked writes
for everyone in the group until it was deleted. Usage afterwards: 10.145 of 10.995 TB (851 GB free), of which
`tng50-1.new` 2.93 TB, the older copy 2.47 TB, `tng50-1.2D` 1.92 TB, `tng50-1.3D` 1.63 TB, the point clouds
0.05 TB and other ska data 1.15 TB. To see what is really free:

```bash
python3 -c "import os; d='/cluster/projects/ska'; q=int(os.getxattr(d,'ceph.quota.max_bytes')); u=int(os.getxattr(d,'ceph.dir.rbytes')); print(f'{(q-u)/1e9:,.0f} GB free')"
```

### The older copy (incomplete)

`/cluster/projects/ska/illustris/tng50-1/` (`snapshots/099/`, `groupcats/099/`, `offsets/offsets_099.hdf5`) is
another user's download, which this project leaves untouched. Audit from `tools/audit_snapshot.py`, 2026-10-27:

**The snapshot is incomplete.** 108 of its 680 files were never downloaded and
`snap_099.657.hdf5` is truncated, so 109 files (~16 % of every particle type) are unreadable.
Particles are stored in FoF-group order, so the gaps remove whole blocks of specific halos:

| Halos with 2D maps (snapshot 99) | Complete on disk |
|---|---|
| gid 0–99 | 55 / 100 |
| gid 100–499 | 289 / 400 |
| gid 500–999 | 210 / 499 |
| gid 1000–1999 | 176 / 992 |
| gid 2000–3014 | 0 / 1,000 |
| **All** | **730 / 2,991** |

Gas is complete for all of them; stars are incomplete for 1,975 halos, dark matter for 244 and
black holes for 504. Per-halo table: `data/snap099_halo_availability.csv` (FoF particle counts,
unreadable particles per type, 2D cube half-width, box-edge flag). The complete copy above replaced it as the source
of new point clouds, and the point-cloud build reads that one; `tools/audit_snapshot.py` and
`tools/check_2d_selection.py` still default to this older copy (both take `--root`).

### How the 2D maps select particles

The 2D maps were made with [skais-mapper](https://github.com/phdenzel/skais-mapper) (configs
`tng50-1-{snapshot}-2D-{gid range}`). Each map keeps the **FoF-group particles inside a cube
centred on the central subhalo's `SubhaloPos`, with half-width = the central's gas half-mass
radius** (`SubhaloHalfmassRadType[central, 0]`, the map's `extent` attribute), rotated by
`rotxy` for views 1–3. `tools/check_2d_selection.py` reproduces the stored `num_particles`
of the unrotated view:

| gid | gas | dark matter | stars |
|---|---|---|---|
| 100 | exact | −8 of 1.89 M | −1 of 1.40 M |
| 500 | exact | +1 | exact |
| 1031 | −2 | −4 | exact |
| 2913 | exact | +2 | not on disk |
| 765 | −1 | −2 | exact |

The differences are particles on a cube face that flip with floating-point rounding; the exact
arithmetic of the July 2025 run is not recoverable from the current skais-mapper code.

Worth knowing before matching 2D content in 3D:
- **No periodic wrapping.** 24 of the 2,991 cubes cross the box edge and lose whatever lies
  beyond it (gid 765: 96,454 gas cells in the 2D map, 126,175 with wrapping). Flagged in the CSV.
- **Star maps include wind-phase cells** (no `GFM_StellarFormationTime > 0` cut).
- `temp` and `bfield` are mass-weighted means along the line of sight; `hi-21cm` converts the
  HI column to a brightness temperature in mK.
- SPH smoothing radii use (0.75·π·V)^(1/3), ~2.1× the equal-volume radius (affects only the 2D blur).
- skais-mapper's `halo_index` is "the i-th halo with a central" for the subhalo and "FoF group i"
  for the particles; the two agree only while every halo up to i has a central (true for these gids).
- Halos whose central has < 10,000 gas cells were skipped and replaced by the next gid, hence
  "the next 1,000 existing gids" per 2D file.

### Reading the files

The official loader `illustris_python` expects `snapdir_099/`, `groups_099/` and
`../postprocessing/offsets/`, so with this layout it needs a directory of symlinks or patched
paths (skais-mapper reads it as is). `FileOffsets/SnapByType` is stored as (files, 6), not
[6, files] as the TNG documentation says. Coordinates are float64 and the largest halo has
415 M dark-matter particles, so read big halos in chunks (or `loadSubset(..., float32=True)`).

```bash
python tools/audit_snapshot.py --csv data/snap099_halo_availability.csv   # ~2 min, numpy + h5py
python tools/check_2d_selection.py 100 500 1031 2913 765                  # ~1.5 min
```

## Point-cloud dataset v3 (our own, 2026-11-09)

`/cluster/projects/ska/illustris/tng50-1.pointclouds/v3/`, built one snapshot at a time; it holds snapshot 99, built
from the complete snapshot copy: 5,254 galaxies (centrals and satellites) with four modalities, namely stars, dark
matter, gas and HI, 2,048 points each, drawn fresh every epoch by `galaxyclip3d/dataset.py`. At the default sphere of
5 stellar half-mass radii, 5,071 galaxies qualify (train 4,052 / val 520 / test 499). Up to about 262,144 (2¹⁸)
particles are stored per type and galaxy. Every galaxy records its snapshot and redshift, and further snapshots can be
added after the raw data of earlier ones is deleted. Splits follow galaxies through time: a galaxy's versions at
different snapshots share the split of the z = 0 halo they end in (SubLink merger trees from the TNG API). v3 is v2
(which replaced v1 the same day) rebuilt with this code; snapshot 99's content is unchanged, and v2 was deleted.
Fields, units, masks, adding a snapshot and caveats: **`DATASET.md`**. How galaxies, particles and points are
selected, step by step with counts: **`SELECTION.md`**.

| Step, per snapshot | Code |
|---|---|
| select galaxies, merger-tree branches, split units | `tools/build_selection.py` (`galaxyclip3d/pointclouds/select.py`, `lineage.py`, `tng_api.py`) |
| extract particles into shards | `slurm/build_pointclouds.submit` → `tools/build_pointclouds.py` (`extract.py`, `store.py`) |
| indexes, feature statistics, frozen val/test clouds | `tools/finalize_pointclouds.py` |
| quality checks and example clouds | `tools/check_pointclouds.py` |
| one validation set from val + test (Stage F, before the first snapshot) | `tools/merge_splits.py` |
| draw clouds, PyTorch loader | `galaxyclip3d/pointclouds/sampling.py`, `galaxyclip3d/dataset.py` |

Where every file lives: `galaxyclip3d/pointclouds/layout.py`. The build needs only numpy and h5py (`pylibs/`, see
`DATASET.md`); the loader needs torch. `tests/test_pointclouds.py` runs the whole pipeline on two synthetic snapshots,
adding the second to a dataset built from the first.

**Adding a snapshot.** For snapshot S: download it, run `tools/build_selection.py --snap S` (about 8 minutes, mostly
fetching merger-tree branches from the TNG API), the SLURM shard job with `SNAP=S` (10–25 minutes), then
`tools/finalize_pointclouds.py --snap S` and `tools/check_pointclouds.py --snap S`, and delete the raw snapshot;
the commands are in `DATASET.md`. Each snapshot adds about 47 GB of point clouds. A raw snapshot needs 2.93 TB, more
than the 851 GB free in ska, so the next one fits only after snapshot 99's raw copy is deleted.

**Masked modalities.** Gas and HI are switched off for a galaxy whose sphere holds too little gas: gas below 4,096
cells, HI below 512 effective cells. At 5 radii that is 1,574 of the 5,071 usable galaxies for gas (31%) and 962 for
HI (19%). 678 (13%) have no gas at all, 626 of them satellites whose gas their host stripped; small galaxies are hit
most (gas off for 44% below 10⁹ solar masses, 5% above 10¹¹). The loader returns a masked cloud as zeros with its
`mask` entry false, so the loss can skip it; `gas_required=True` drops these galaxies instead (3,497 left). The QA PDF
draws clouds without this rule, so it says "nothing to draw" only for galaxies with no gas at all.

**Storage cap.** 916 galaxies (17%) have more than 262,144 particles of one type inside the stored sphere (stars 697,
dark matter 762, gas 321). For them a random subset is stored: each particle is kept with a probability proportional
to its draw weight (mass for stars, equal for dark matter, half mass and half HI mass for gas), and `wcorr` = 1 / that
probability keeps the draws unbiased (`SELECTION.md`, step 2.5). The number kept varies by a few hundred around the
cap, and the thinning ignores position, so the centre is thinned as much as the outskirts. `tools/cap_study.py`
measured what this costs on 60 capped galaxies read in full: at 5 radii the median error is 0.04–0.10 of the spread
between two clouds of the same galaxy (at most about 1% extra noise), the 90th percentile at most 0.14; at 2 radii it
reaches 0.08–0.17 (90th percentile up to 0.32 for gas). A cap of 2¹⁹ would take 59.5 GB instead of 46.6 GB for
little gain.

| Analysis tool | Shows | Pictures (local, `outputs/` is not in git) |
|---|---|---|
| `tools/plot_clouds.py` | a galaxy's four clouds in 3D, coloured by age, speed, temperature and HI rotation | `outputs/pointcloud_examples/` |
| `tools/compare_radii.py` | clouds drawn at several sphere sizes (e.g. 5, 10, 15 radii; beyond 10 read from the raw snapshot) | `outputs/radius_comparison/` |
| `tools/cap_study.py` | particles per galaxy, and what each storage cap from 2¹² to 2²³ costs in size and accuracy | `outputs/cap_study/` |
| `tools/check_pointclouds.py --pdf` | one drawn cloud per modality for 12 galaxies across stellar mass | `snap_NNN/qa_clouds.pdf` in the dataset |

## Contrastive alignment of the four modalities (started 2026-11-13)

Goal: one encoder per modality (stars, dark matter, gas, HI) so that a galaxy's four clouds land close together in a
shared 512-d space, as GalaxyCLIP-2D did for its 7 maps. The metric is full-gallery recall R@1/5/10 per modality
pair over the 520 validation galaxies, each pair over the galaxies that have both modalities (galleries: 520 with
dark matter, 394 with gas, 472 with HI), reported as a mean over the 12 directions with and without gas↔HI (both are
drawn from the same gas cells, like 2D's hi/hi-21cm). The 499 test galaxies are kept for the final numbers.

**Orientation.** Every modality gets its own random rotation (and a mirror image half of the time); see `DATASET.md`.
With one shared orientation, matching only the direction of angular momentum, no learning, already finds the right
galaxy for 35% (stars→gas), 31% (stars→HI) and 10% (stars→dark matter) of the validation galaxies.

**Baselines without a network** (`tools/clip_baselines.py`, validation set, chance 0.23%):

| Baseline | R@1, mean over pairs | without gas↔HI |
|---|---|---|
| angular-momentum direction, clouds in a shared frame | 29.9% | 19.0% |
| angular-momentum direction, independent rotations | 0.3% | 0.2% |
| about 20 orientation-free statistics per cloud + CCA per pair, fitted on the training set | 15.2% | 4.0% |

| Piece | Code |
|---|---|
| masked all-pairs InfoNCE, optionally with queued negatives, and masked full-gallery recall (2D functions untouched) | `galaxyclip3d/multimodal.py` |
| encoders: PointNet (1.2 M parameters per modality), patch transformer à la Point-MAE (11.9 M), PointNet++ and PointNeXt (2.2 and 2.3 M at the Stage E settings) | `galaxyclip3d/models/` |
| training (one GPU or several of one node, bf16, AdamW + cosine, ZClip, optional EMA, optional memory queue, requeue, W&B optional) | `galaxyclip3d/train_clip.py`, `configs/clip_*.json` |
| job: copies the dataset (v3, or `SOURCE_DATA`) to the node's local disk, excludes trinity, fresko and irvine | `slurm/train_clip.submit` |
| properties for probes (halo mass, SFR, metallicities, colour, stellar age, HI mass) | `tools/build_targets.py` → `snap_099/targets.h5` |
| tests (orientation, masked loss and recall, encoders, ablation options, principal axes, Vector Neurons, a short synthetic training run, scoring and probe helpers, Stage E settings, the memory queue, the stop on a NaN loss) | `tests/test_clip.py` |

```bash
env -u SLURM_JOB_ID sbatch slurm/train_clip.submit configs/clip_pointnet.json                    # PointNet baseline
env -u SLURM_JOB_ID sbatch slurm/train_clip.submit configs/clip_patch.json --set lr=3e-4 batch_size=512
```

The trainer evaluates the untrained model first (epoch 0), then every `eval_every` epochs; `control=shuffle_pairs`
re-pairs galaxies at random as a leak test (validation must stay at chance) and `rotation=shared` measures the
orientation shortcut. A run stops with an error once an epoch's training loss is not finite (NaN weights never
recover), and recall counts NaN scores as misses, so a diverged model scores zero. Loader speed measured on honolulu:
454 ms per galaxy on a first read from shared storage, 27 ms from memory, 175 galaxies/s with 8 workers, hence the copy
to local disk.

Ablation settings for Phase C, all off by default:

| Setting | Effect |
|---|---|
| `points=1024` | points per cloud; validation needs frozen sets with that count (`finalize_pointclouds.py --budget 1024 --frozen-only`) |
| `common_radii=[3,5,7.5]` | trains and validates only on galaxies usable at every listed sphere, so sphere sizes compare on the same galaxies |
| `inputs=no_velocities` or `no_scalars` | the encoders see positions plus the physical values, or positions plus velocities |
| `point_invariants=true` | adds each point's distance from the centre, speed, radial velocity and tangential speed, which rotation and mirroring leave unchanged (the distance only when velocities are dropped) |
| `loss_pairs=stars_anchor` | trains only the three stars pairs; validation still covers all 12 directions |
| `shared_encoder=true` | one PointNet for all modalities, each with its own first layer and projection head |
| `patch_centres=radial` | patch centres picked in radially equalised positions, so they follow the density |
| `dm_aperture=vmax` | cuts the dark matter at the galaxy's R_vmax and scales it by R_vmax instead of the stellar sphere, so the dark-matter cloud no longer carries the stars' size (a control for the probes); needs `r_vmax_kpc` in `targets.h5`, keeps the ~80% of galaxies whose R_vmax lies inside the stored particles with at least 4,096 dark-matter particles, and draws seeded validation clouds instead of the frozen ones |

**Scoring finished runs (Phase D).** The test set is scored once, after the final setup is fixed; validation is used
for every choice before that.

| Piece | Code |
|---|---|
| reload a run, embed a split in one pass for several models, retrieval scores as during training | `galaxyclip3d/evaluation.py` |
| linear probes: ridge per property, strength chosen on validation; R² (AUC for central and quenched) | `galaxyclip3d/probes.py` |
| retrieval scores of runs on val or test, mean and spread over seeds, `--rotation` to override | `tools/eval_clip.py` |
| probes on each modality's embedding, next to hand-made statistics and the untrained network | `tools/probe_clip.py` |
| the no-network baselines on the test set | `tools/clip_baselines.py --split test` |
| thesis figures (PDF + PNG) and tables (LaTeX + Markdown) from the saved results, with bootstrap intervals over test galaxies | `tools/clip_report.py` → `outputs/clip/report/` |
| pictures of a run's latent space on the validation galaxies (t-SNE maps by modality, property and redshift; cross-modal similarity) | `tools/latent_space.py` → `<run>/latent/` |
| how well a property (default the mean stellar age) can be read off frozen embeddings: linear, nearest-neighbour and MLP probes trained on the training galaxies, scored on validation, next to hand-made statistics, an untrained network and the stellar mass; saves every prediction, so `--redraw --out OUT` redraws the figures (scatter in two rows of three; R²; share of galaxies within ±`--tolerance`, default 0.5 Gyr, against guessing the mean) without refitting | `tools/age_probe.py` |
| what going from 4,096 to 8,192 points per cloud changed for each architecture (e19/e27, e21/e28, e22/e29, e25/e30, e26/e31): best and last-100 R@1, R@1 per modality pair, GPU memory and epoch time from the histories, learning curves; with `--evaluate` (GPU) each best.pt is scored again in its own rotation mode and with independent rotations, with paired bootstrap intervals for each difference | `tools/compare_points.py` |
| Stage E slide figures: the leaderboard of independent-rotation runs (best and last-100 R@1, Phase D reference), the two levers (v3 vs complete × principal axes) and the orientation shortcut (shared vs independent scoring, from compare_points.py's evaluation); runs still training are marked | `tools/stage_e_figures.py` |
| pictures of the point clouds the encoders get (snapshot 99's frozen validation clouds through run_dataset): four example galaxies face-on (stars by age, dark matter by speed, gas by density), a disc face-on and edge-on by line-of-sight velocity, and the same disc with its frozen independent rotations; a property atlas of the disc (every input column, one panel each: clouds_properties), its velocity field (mean motion per grid cell as arrows over the velocity dispersion: clouds_velocity_field) and the atlas with those arrows in place of the velocity components (clouds_properties_arrows); `--3d` draws all four as 3-d views (clouds3d_*) | `tools/galaxy_clouds.py` |
| histograms of every input the encoders get on a raw store (Stage F), from the same drawn particles: the stored value, the physical value after conversion, and the value the encoder sees; one PNG per modality, a PDF and the percentiles behind every panel | `tools/feature_histograms.py` |
| probes and retrieval of several cached feature sets on the galaxies they share (e.g. a run with another dark-matter sphere against the final setup) | `tools/compare_probes.py` |

```bash
V3=/cluster/projects/ska/illustris/tng50-1.pointclouds/v3
PYTHONPATH=pylibs:. python -s tools/eval_clip.py --data $V3 --split test --runs outputs/clip/phase_c/c21_combined \
    outputs/clip/phase_c/c22_combined_seed2 outputs/clip/phase_c/c28_combined_seed3 --save outputs/clip/phase_d/test_final.json
PYTHONPATH=pylibs:. python -s tools/probe_clip.py --data $V3 --runs outputs/clip/phase_c/c21_combined \
    --untrained outputs/clip/phase_c/c21_combined --statistics --eval-split val \
    --cache outputs/clip/phase_d/embeddings --save outputs/clip/phase_d/probes_val.json
PYTHONPATH=pylibs:. python -s tools/clip_report.py          # reads outputs/clip, writes outputs/clip/report
```

Probe features of the training galaxies come from one fixed draw per galaxy (`PointCloudDataset(..., draw_seed=...)`,
seeded by draw seed, snapshot and subhalo); validation and test galaxies use their frozen clouds. Property floors from
`build_targets.py` (no gas, no black hole, no star formation) are left out of the fits; "quenched" (no star formation)
is probed as a yes/no property instead.

**Stage E settings (2026-11-18).** Stage E leaves out HI for now and uses larger clouds of larger galaxies.
`configs/clip_stage_e.json` is the final setup (C21) with three changes:

| Setting | Stage E | Effect |
|---|---|---|
| `modalities` | `["stars", "dm", "gas"]` | one encoder per listed modality; the loss uses their 3 pairs, and validation R@1 (which picks best.pt) is the mean over their 6 directions |
| `min_particles` | `8192` | at least 8,192 star and 8,192 dark-matter particles inside the sphere, and 8,192 gas cells for the gas modality (else masked): 3,036 / 406 / 367 galaxies instead of 4,052 / 520 / 499 (gas on for 2,056 / 306 / 262). Only values above the dataset's 4,096 work |
| `points` | `4096` | points per cloud; the frozen 4,096-point validation and test sets exist |

The frozen validation clouds of the remaining galaxies are the ones every earlier run was scored on. For a
like-for-like reference, `tools/eval_clip.py --min-particles 8192 --modalities stars dm gas` scores a four-modality
run on the same galaxies without HI: the final setup (trained with HI, scored at its own 2,048 points) reaches
**42.4 ± 0.4% R@1** over the 6 directions on the 406 validation galaxies (3 seeds; stars–DM 22.9%, stars–gas 86.9%,
DM–gas 17.4%; `outputs/clip/stage_e/val_reference_final_no_hi.json`).

`configs/clip_stage_e_pointnet2.json` is the same with PointNet++ encoders (`encoder=pointnet2`), to test whether
local structure helps: two set-abstraction levels of 512 and 128 centres, each grouped with its 32 nearest points,
then a PointNet over the 128 centres (`pointnet_widths`). Centres come from farthest-point sampling in radially
equalised positions (`sa_sampling=radial`): on real star clouds that puts 46% of 512 centres inside the radius holding
half the points, plain farthest-point sampling 1%. 7.4 M parameters in all, against 6.8 M for the Stage E PointNet.

`configs/clip_stage_e_pointnext.json` uses PointNeXt encoders (`encoder=pointnext`, Qian et al. 2022): a stem layer,
then four stages, each a set-abstraction block followed by residual InvResMLP blocks (PointNeXt-B's pattern 1, 2, 1, 1;
blocks widen 4x and back). The 4,096 points are reduced to 1,024, 512, 256 and 128 centres with 32 nearest points per
group; widths 64, 128, 256, 256 (capped so an encoder has 2.3 M parameters, 7.6 M in all). Adapted like the PointNet++:
radially equalised centres, nearest points with positions divided by the group radius and its logarithm kept,
LayerNorm after the max. On the CPU a forward and backward pass takes about 3 times as long as the PointNet's.

`configs/clip_stage_e_principal.json` is the Stage E PointNet with every cloud turned into its own principal axes
before its encoder (`principal_axes=true`): x along the longest axis of the positions' second moments, z along the
shortest (stars and gas are drawn by mass, so these are the mass-weighted axes). The sign of each axis is arbitrary, so
training draws one of the 8 sign choices per cloud and evaluation averages the embeddings over all 8. The encoders then
no longer have to learn from the random rotations that orientation does not matter: on 16 validation galaxies, turning
every modality on its own changed the embeddings by at most 2e-6, and `rotation=shared` and `independent` give the
same input. How well the axes are defined (300 training galaxies, two independent 4,096-point draws each, medians): the
short axis comes out 1.2° (stars), 0.9° (gas) and 6.1° (dark matter) apart between draws, the long axis 11.6°, 3.6° and
14.8°; half of the stellar clouds and most dark-matter clouds are nearly round in the plane of their two long axes
(b/a > 0.95), so their turn within that plane stays close to random. No extra parameters; evaluation runs each encoder
8 times.

`configs/clip_stage_e_vn.json` uses Vector Neurons PointNet encoders (`encoder=vn_pointnet`; Deng et al. 2021), which no
rotation or mirroring of a cloud can change, with no frame to estimate: round clouds, whose principal axes are loose,
are no special case. Each point's position and velocity are two 3D vectors and its other values, plus its distance,
speed, radial and tangential velocity, are scalars. Four layers of 32, 64, 128 and 256 vector channels (`vn_widths`) and
64, 128, 256 and 512 scalar channels (`vn_scalar_widths`): vectors are mixed with the same weights for x, y and z, their
lengths feed the scalars, the Vector Neurons LeakyReLU acts along learned directions, and a sigmoid of the scalars
scales the vectors. Pooling is a softmax-weighted mean along a learned direction (Vector Neurons' hard max gives that
direction no gradient) and the plain mean, read off as dot products with three vectors computed from them. 8.3 M
parameters in all (6.8 M for the PointNet). On 16 validation galaxies, turning every modality on its own changed the
embeddings by at most 1e-7 (float32), in training and in evaluation, with a single pass. The many vector-sized
intermediate results took 2.9 times the PointNet's memory, so `vn_checkpoint=true` recomputes each layer in the backward
pass: 1.07 times the PointNet's memory, and a CPU training step 2.7 times as long.

Runs from e08 on set `zclip_warmup=20`: ZClip only measures the gradient norm for its first `zclip_warmup` steps, and
the default 100 steps cover the first 9 epochs at Stage E's 11 steps per epoch, the whole learning-rate warmup.

```bash
env -u SLURM_JOB_ID sbatch slurm/train_clip.submit configs/clip_stage_e.json \
    --set run_name=e01_baseline out_dir=outputs/clip/stage_e/e01_baseline
PYTHONPATH=pylibs:. python -s tools/eval_clip.py --data $V3 --split val --runs outputs/clip/phase_c/c21_combined \
    --min-particles 8192 --modalities stars dm gas --save outputs/clip/stage_e/val_reference_c21.json
```

Stage E on all six snapshots of `tng50-1.pointclouds/complete` trains on 17,480 galaxies with at least 8,192
particles (5.8 times v3's 3,036) and, with `val_snapshots=[99]`, validates on the same 406 galaxies as the v3 runs.
The job copies 279 GB, and the training galaxies' particles take 204 GB, so it asks for more memory and CPUs:

```bash
SOURCE_DATA=/cluster/projects/ska/illustris/tng50-1.pointclouds/complete WORKERS=28 \
    env -u SLURM_JOB_ID sbatch --cpus-per-task=32 --mem=280G slurm/train_clip.submit configs/clip_stage_e.json \
    --set run_name=e18_complete_independent out_dir=outputs/clip/stage_e/e18_complete_independent \
    rotation=independent zclip_warmup=20 'val_snapshots=[99]'
```

The Stage E PointNet peaks at 58.7 GiB of GPU memory at batch 256, more than a 40 GB A100 holds.
`pointnet_checkpoint=true` recomputes each PointNet layer in the backward pass instead of storing its intermediate
results: the same losses and gradients (the tests compare them), 27.7 GiB at batch 256, and a training step about a
quarter longer (A100, batch 128: 0.284 s instead of 0.229 s; batch 256 with the option: 0.56 s). e19 runs this way on
one of sacramento's A100s: the copy takes about 10 minutes there, and an epoch 56 s (30% of it waiting for data), so
600 epochs take about 9.3 h:

```bash
SOURCE_DATA=/cluster/projects/ska/illustris/tng50-1.pointclouds/complete WORKERS=44 \
    env -u SLURM_JOB_ID sbatch --nodelist=sacramento --exclude=fresko,irvine --gres=gpu:a100sxm:1 \
    --cpus-per-task=48 --mem=300G --time=16:00:00 slurm/train_clip.submit configs/clip_stage_e.json \
    --set run_name=e19_complete_shared out_dir=outputs/clip/stage_e/e19_complete_shared \
    rotation=shared zclip_warmup=20 'val_snapshots=[99]' pointnet_checkpoint=true
```

e20 and e21 train the patch transformer on the same data with the architecture of C20, the best patch run of phase C:
128 patches of 32 points around centres that follow the density, width 192, depth 4, 3 heads (2.4 M parameters per
particle type), and the patch runs' learning rate of 5e-4. e20 rotates the particle types independently:

```bash
SOURCE_DATA=/cluster/projects/ska/illustris/tng50-1.pointclouds/complete WORKERS=28 \
    env -u SLURM_JOB_ID sbatch --job-name=e20_complete_patch_independent --nodelist=trinity \
    --exclude=fresko,irvine --gres=gpu:h200sxm:1 --cpus-per-task=32 --mem=280G --time=12:00:00 \
    slurm/train_clip.submit configs/clip_stage_e.json \
    --set run_name=e20_complete_patch_independent out_dir=outputs/clip/stage_e/e20_complete_patch_independent \
    rotation=independent encoder=patch width=192 depth=4 heads=3 patches=128 patch_size=32 patch_centres=radial \
    lr=5e-4 zclip_warmup=20 'val_snapshots=[99]'
```

e21 is the same command with `e21_complete_patch_shared` as job name, run name and folder, and `rotation=shared`.

e22 is e17 (Vector Neurons) on the complete dataset. It needs 62.5 GB of GPU memory, more than an A100 holds, and a
step takes 1.09 s on an H200, six times PointNet's 0.18 s, so 600 epochs take about 13.5 h there. It runs on sanjose's
H100 (94 GB) with 44 loader workers, because data loading on sanjose was about three times slower per worker (e12):

```bash
SOURCE_DATA=/cluster/projects/ska/illustris/tng50-1.pointclouds/complete WORKERS=44 \
    env -u SLURM_JOB_ID sbatch --job-name=e22_complete_vn --nodelist=sanjose --exclude=fresko,irvine \
    --gres=gpu:h100pcie:1 --cpus-per-task=48 --mem=300G --time=24:00:00 \
    slurm/train_clip.submit configs/clip_stage_e_vn.json \
    --set run_name=e22_complete_vn out_dir=outputs/clip/stage_e/e22_complete_vn rotation=independent zclip_warmup=20 \
    'val_snapshots=[99]'
```

e23 and e24 repeat e19 and e21 with the stars' age hidden from the stellar encoder, `drop_inputs=["stars.age"]`. Any
per-point physical value can be hidden this way ("modality.column"); positions and velocities cannot, and the data stay
as they are. Both run on sacramento's A100s; e24's patch network peaks at 34.7 GiB of the card's 39.5, so it runs with
expandable memory segments:

```bash
SOURCE_DATA=/cluster/projects/ska/illustris/tng50-1.pointclouds/complete WORKERS=44 \
    env -u SLURM_JOB_ID sbatch --job-name=e23_complete_shared_noage --nodelist=sacramento --exclude=fresko,irvine \
    --gres=gpu:a100sxm:1 --cpus-per-task=48 --mem=300G --time=16:00:00 \
    slurm/train_clip.submit configs/clip_stage_e.json \
    --set run_name=e23_complete_shared_noage out_dir=outputs/clip/stage_e/e23_complete_shared_noage rotation=shared \
    zclip_warmup=20 'val_snapshots=[99]' pointnet_checkpoint=true 'drop_inputs=["stars.age"]'
SOURCE_DATA=/cluster/projects/ska/illustris/tng50-1.pointclouds/complete WORKERS=44 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    env -u SLURM_JOB_ID sbatch --job-name=e24_complete_patch_shared_noage --nodelist=sacramento \
    --exclude=fresko,irvine --gres=gpu:a100sxm:1 --cpus-per-task=48 --mem=200G --time=16:00:00 \
    slurm/train_clip.submit configs/clip_stage_e.json \
    --set run_name=e24_complete_patch_shared_noage out_dir=outputs/clip/stage_e/e24_complete_patch_shared_noage \
    rotation=shared encoder=patch width=192 depth=4 heads=3 patches=128 patch_size=32 patch_centres=radial lr=5e-4 \
    zclip_warmup=20 'val_snapshots=[99]' 'drop_inputs=["stars.age"]'
```

e25 and e26 repeat e09 (PointNet++) and e11 (PointNeXt), both with shared rotations, on the complete dataset. They need
52.8 and 41.8 GiB of GPU memory, more than an A100 holds, so they run on trinity:

```bash
for run in "e25_complete_pointnet2_shared pointnet2 12" "e26_complete_pointnext_shared pointnext 16"; do
    set -- $run
    SOURCE_DATA=/cluster/projects/ska/illustris/tng50-1.pointclouds/complete WORKERS=28 \
        env -u SLURM_JOB_ID sbatch --job-name=$1 --nodelist=trinity --exclude=fresko,irvine --gres=gpu:h200sxm:1 \
        --cpus-per-task=32 --mem=280G --time=$3:00:00 slurm/train_clip.submit configs/clip_stage_e_$2.json \
        --set run_name=$1 out_dir=outputs/clip/stage_e/$1 rotation=shared zclip_warmup=20 'val_snapshots=[99]'
done
```

e27 to e31 repeat e19, e21, e22, e25 and e26 with 8,192 points per cloud (the selection threshold, so every galaxy
has enough particles); e28's patches grow from 32 to 64 points so that its 128 patches still cover every point. The
8,192-point frozen validation and test clouds come first, for each snapshot:

```bash
for s in 99 91 84 78 67 50; do
    PYTHONPATH=pylibs python3 -s tools/finalize_pointclouds.py --out /cluster/projects/ska/illustris/tng50-1.pointclouds/complete \
        --snap $s --radius 5 --budget 8192 --frozen-only
done
```

They need an H100 or H200 (the Vector Neurons run about 125 GiB, so an H200), 48 CPUs and 300 GB:

```bash
C=/cluster/projects/ska/illustris/tng50-1.pointclouds/complete
sub() {  # run name, config, placement, extra environment, overrides
    local name=$1 cfg=$2 place=$3 envx=$4; shift 4
    env SOURCE_DATA=$C WORKERS=44 $envx env -u SLURM_JOB_ID sbatch --job-name=$name $place --cpus-per-task=48 \
        --mem=300G --time=24:00:00 slurm/train_clip.submit $cfg --set run_name=$name \
        out_dir=outputs/clip/stage_e/$name zclip_warmup=20 'val_snapshots=[99]' points=8192 "$@"
}
ANY="--exclude=fresko,irvine,sacramento --gres=gpu:1"
H200="--nodelist=trinity --exclude=fresko,irvine --gres=gpu:h200sxm:1"
EXP="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
sub e27_complete_shared_p8192 configs/clip_stage_e.json "$ANY" "" rotation=shared pointnet_checkpoint=true
sub e28_complete_patch_shared_p8192 configs/clip_stage_e.json "$ANY" "$EXP" rotation=shared encoder=patch width=192 \
    depth=4 heads=3 patches=128 patch_size=64 patch_centres=radial lr=5e-4
sub e29_complete_vn_p8192 configs/clip_stage_e_vn.json "$H200" "$EXP" rotation=independent
sub e30_complete_pointnet2_shared_p8192 configs/clip_stage_e_pointnet2.json "$ANY" "" rotation=shared
sub e31_complete_pointnext_shared_p8192 configs/clip_stage_e_pointnext.json "$ANY" "" rotation=shared
```

e32 is e18 with principal axes (`configs/clip_stage_e_principal.json`, the setting of e14 to e16): the same
PointNet, data and independent rotations, so the difference to e18 measures the principal axes on 5.8 times more
training galaxies. With `pointnet_checkpoint=true` it fits any of the GPUs (checked on CPU: principal axes with and
without the option give the same loss and gradients). It was submitted with 24 h and lowered to 7 h right away, so
that it could start in a free A100 held for a later reservation; at the limit it saves `latest.pt`, requeues itself
and resumes there:

```bash
SOURCE_DATA=/cluster/projects/ska/illustris/tng50-1.pointclouds/complete WORKERS=44 \
    env -u SLURM_JOB_ID sbatch --job-name=e32_complete_principal --exclude=fresko,irvine --gres=gpu:1 \
    --cpus-per-task=48 --mem=300G --time=24:00:00 slurm/train_clip.submit configs/clip_stage_e_principal.json \
    --set run_name=e32_complete_principal out_dir=outputs/clip/stage_e/e32_complete_principal \
    rotation=independent zclip_warmup=20 'val_snapshots=[99]' pointnet_checkpoint=true
```

e33 gives PointNeXt the same principal axes, with independent rotations on the complete dataset. On v3 PointNeXt
overfitted (e05, e10), but on the complete dataset it no longer does (e26, shared rotations), and principal axes need
no change to the encoder. It needs 41.8 GiB of GPU memory, so it runs on trinity or sanjose:

```bash
SOURCE_DATA=/cluster/projects/ska/illustris/tng50-1.pointclouds/complete WORKERS=44 \
    env -u SLURM_JOB_ID sbatch --job-name=e33_complete_pointnext_principal --exclude=fresko,irvine,sacramento \
    --gres=gpu:1 --cpus-per-task=48 --mem=300G --time=18:00:00 slurm/train_clip.submit configs/clip_stage_e_pointnext.json \
    --set run_name=e33_complete_pointnext_principal out_dir=outputs/clip/stage_e/e33_complete_pointnext_principal \
    principal_axes=true rotation=independent zclip_warmup=20 'val_snapshots=[99]'
```

### Stage F: a raw store of whole galaxies

Stage F rebuilds `complete` as a raw store: for every galaxy, the whole bound block of each particle type with the
snapshot's own values, bit for bit (above 262,144 per type a uniform random subset). Everything else happens when clouds
are drawn, the same way for training and validation: units, centring, derived values, sampling. Positions stay the
particles' own, from the galaxy's centre, and velocities relative to the galaxy, both in fixed units (100 kpc, 200 km/s:
one constant for every modality and galaxy). Validation clouds are drawn on the fly with a
fixed seed per galaxy, so nothing is frozen. Each run computes its standardization statistics from its own training
galaxies and saves them with its checkpoints. Validation and test are merged into one validation set (`DATASET.md`,
"Raw store of whole galaxies"). Progress is in `outputs/full_rebuild/STATUS.md`:

```bash
env -u SLURM_JOB_ID sbatch slurm/full_rebuild.submit      # 99 from the local copy, then 91 84 78 67 50 from the TNG server
```

`configs/clip_stage_f.json` is e32's principal-axes PointNet on whole galaxies (`radius="full"`, `positions="kpc"`,
`velocities="kms"`, `position_unit_kpc=100`, `velocity_unit_kms=200`), and `configs/clip_stage_f_f01.json` is e27's
shared-rotation PointNet with 8,192 points on whole galaxies, validated on all six snapshots. `positions="r99"` with
`size_input=true` scales each cloud by its own extent and adds its size as a last input column instead, and
`velocities="vmax"` divides velocities by v_max.

The Stage F runs share f02's settings unless the table says otherwise: whole galaxies of at least 8,192 particles,
8,192 points per cloud, independent rotations, batch 256, 600 epochs, learning rate 1e-3, validated on all six
snapshots at once (4,561 galaxies). Each has its config in `configs/clip_stage_f_fNN.json`.

| run | encoder and change |
|---|---|
| f01 | PointNet, shared rotations (e27 on whole galaxies) |
| f02 | PointNet + principal axes |
| f03 | PointNet++ |
| f04 | Vector Neurons PointNet (widths 64 to 512, `vn_checkpoint`) |
| f05 | patch transformer (width 192, depth 4, 3 heads, radial patch centres, patches of 64 points, learning rate 5e-4) |
| f06 | PointNet++ + principal axes |
| f07, f08 | f02 and f03 for 1,200 epochs |
| f09 | f03 for 300 epochs |
| f10 | PointNeXt |
| f11 | f03 with 16,384 points (`repeat_points`) |
| f12 | f05 with 16,384 points and patches of 128 points (`repeat_points`) |
| f13 | PointNet + learned frame |
| f14 | f03 with 32,768 points (`repeat_points`) |
| f15 | f14 on four GPUs: batch 1,024 (256 per GPU), learning rate 2e-3 |
| f16 | f14 with a memory queue: 64 queued galaxies from epoch 11, 64 more every epoch, at most 4,864 |
| f17 | f16 with 64 more every 5 epochs |
| f18 | f14 + principal axes |
| f19 | f16 with the temperature fixed at 0.07 |
| f20 | f16 with 64 more every 10 epochs (GalaxyCLIP-2D's ramp) |
| f21 | f20 with the temperature fixed at 0.07 |
| f22 | f21 with 16 more every 10 epochs (cancelled before it started) |

Stage F closed on 2026-12-09. f18 and f21 were cancelled at epochs 315 and 270, before their 600 epochs.

`repeat_points=true` lets `points` exceed `min_particles` on a raw store: a galaxy with fewer particles of a type than
`points` uses each of them once and draws only the rest again by weight, so f11 and f12 keep the galaxies with 8,192 to
16,384 particles. A galaxy with enough particles is drawn exactly as without the option.

`learned_frame=true` (f13) is first-order learned canonicalization (Kaba et al. 2023). A small Vector Neurons network
in front of each modality's encoder turns the cloud's positions and velocities into two vectors, Gram–Schmidt makes them
a frame, and the cloud is turned into that frame before the encoder, so the embedding does not change when the galaxy
is rotated or mirrored. The network is trained with the rest of the model, by the same optimizer. `lf_widths` and
`lf_scalar_widths` set its size, `lf_points` how many of the cloud's points it looks at (0: all of them), and
`lf_checkpoint=true` recomputes its layers in the backward pass to save memory. It needs the velocities (positions
alone give ill-conditioned frames) and takes the place of `principal_axes`; `vn_pointnet` needs neither. Galaxies are
close to symmetric under x → −x, so such frames move far more between two draws of the same galaxy than the principal
axes do (untrained network: median 25 / 104 / 11 degrees for stars / dark matter / gas, against 3–8 / 3 / 2–3).

`gpus=N` (f15) shares one contrastive batch out over N GPUs of one node. `batch_size` stays the whole batch, each GPU
embeds its share, and the embeddings are gathered from every GPU with their gradients, so each GPU's loss sees the whole
batch's negatives. Rank 0 computes the feature statistics, validates, saves the checkpoints and logs. It needs
`sampler="uniform"` and `control="none"`; submit with `--gres=gpu:N`, and `WORKERS` then counts loader workers per
GPU. Against f14, f15 has four times the negatives per step but a quarter of the optimizer steps.

`queue_size` > 0 (f16) adds a memory queue, GalaxyCLIP-2D's way to more negatives without a bigger batch: the
embeddings of the most recent galaxies from earlier batches are kept, detached, and every query is also scored against
the queued galaxies of the other modality; the positive stays its in-batch partner. The queue holds `queue_size`
galaxies from epoch `queue_start_epoch` and grows by `queue_ramp_step` every `queue_ramp_every` epochs up to
`queue_max` (0: no cap), since in 2D switching a large queue on at once collapsed retrieval. A galaxy's own queued copy
is never its negative, and with `queue_mask_twins=true` neither are its other snapshots (same z = 0 descendant). The
queue is not saved in checkpoints, so a resumed run refills it, and it needs one GPU and `control="none"`. More
negatives raise the InfoNCE loss, so compare queue runs by validation recall, not by training loss.

With `queue_normalize_negatives=true` (g10), each galaxy's negatives count its batch negatives over all its valid
ones (batch and queued, its own copies left out), so together they weigh as much as the batch's own. A model that
guesses then scores ln 256 at any queue size, and a galaxy the model already matches counts as little as in a plain
batch, where with the plain sum and a long queue it would count almost as much as a hard one. The positive keeps its
weight, so unlike rescaling the whole loss this changes training, and the push still goes to the hardest negatives
of the whole pool.

`queue_momentum` > 0 (g11) fills the queue from a momentum copy of the model, as MoCo and ALBEF do: an exponential
moving average of the weights with that decay, updated after every step, embeds each batch again without gradients,
and those embeddings are queued instead of the live ones. Without it the queued negatives come from the encoder as it
was one or two steps before, which MoCo found fails to train. The copy is saved in checkpoints, and the epoch line
reports the mean cosine between a galaxy's live and momentum embeddings. `min_temperature` (g13) sets the temperature's
floor, 0.01 by default (CLIP's cap of 100 on the logit scale).

`sogclr=true` (g15) replaces the queue with SogCLR's running normalizers (Yuan et al. 2022). Each galaxy is
contrasted, in the loss's gradient, with all other training galaxies rather than with its batch: the denominator of
its InfoNCE uses a running average, kept per galaxy and loss direction, of the batch's estimate of its mean negative
term, mixed in with weight `sogclr_gamma` at each visit, and its positive counts 1/(N - 1) instead of 1/255. No old
embedding is used. The logged loss stays the batch's plain InfoNCE; with `sogclr_gamma=1` and the batch as the
whole set, the gradient is the plain one (the tests check it). One GPU, no queue.

Every Stage F job needs `SOURCE_DATA` set to the raw store; without it `slurm/train_clip.submit` stages v3 and the run
stops with an error. With `RUN_ONCE=<name>` and `--job-name=<name>`, one run can be submitted to several GPU types: a
job ends at once if another job of that name is already running.

```bash
export SOURCE_DATA=/cluster/projects/ska/illustris/tng50-1.pointclouds/complete
WORKERS=44 env -u SLURM_JOB_ID sbatch --job-name=f02 --cpus-per-task=48 --mem=250G --nodelist=sanjose \
    slurm/train_clip.submit configs/clip_stage_f_f02.json
WORKERS=18 env -u SLURM_JOB_ID sbatch --job-name=f15 --gres=gpu:4 --cpus-per-task=80 --mem=320G --nodelist=sanjose \
    slurm/train_clip.submit configs/clip_stage_f_f15.json      # four GPUs, 18 loader workers each
```

### Stage G: no galaxy in both training and validation, and the same mix in both

Since 2026-12-09 every run trains and is evaluated on the split in `splits_descendant.h5`: it is the default of
`split_file` (`DATASET.md`, "Split by final descendant").

- Every entry goes to the split of the z = 0 halo its SubLink descendants end in, so a satellite that later merges
  into another galaxy is in that galaxy's split at every snapshot. In Stage F's split (`index.h5`), such satellites
  got a split per snapshot, because the merger-tree branch the TNG API gives them is the other galaxy's.
- Whole halos are dealt so that validation holds 20% of every bin of host halo mass, stellar mass, central or
  satellite, star formation, gas fraction, size, merging and snapshot. All 24 properties compared differ by at most
  0.025 standardized mean difference. The first version kept the old halo splits and had 19.1% of training entries in
  groups above 10¹³ Msun against 6.7% of validation's.
- Training has 18,195 entries and validation 4,548 (8,192 star and dark-matter particles), against 18,182 and 4,561
  in Stage F; 7,155 entries changed split.
- `tools/split_by_descendant.py` builds the file and `tools/split_balance.py` checks the balance.
- The commands of earlier stages in this README ran on `index.h5`'s split: add `split_file="index.h5"` to rerun them
  as they were. Only that split validates on v3's 406 galaxies with `val_snapshots=[99]`.
- `split_file="index.h5"` uses the store's own split instead. Stores without the file (v3) need it, and a run that
  uses it on a store that has the file logs a warning. `PointCloudDataset` on its own reads the file whenever the
  store has one, so scripts that build datasets directly get the same split.
- Every run logs its split at the start and records it in its `config.json`. Evaluation (`evaluation.run_dataset`)
  reads the same split.
- The Stage G configs still name the file, and `tests/test_clip.py` checks that each one uses it.

| run | change |
|---|---|
| g01 | f01 (PointNet, shared rotation, 8,192 points) with a 1,024-dimensional embedding (f01: 512), on the Stage G split |
| g02 | g01 with independent rotations |
| g03 | g01 at 32,768 points, repeating the particles of smaller clouds (`repeat_points`), its batch of 256 shared out over two GPUs |
| g04 | g03 with independent rotations (as g02 is to g01) |
| g05 | g04 with PointNet++ (f14's encoder settings) on one GPU |
| g06 | g05 with PointNeXt (f10's encoder settings) on one GPU |
| g07 | g05 with the learned frame (f13's frame settings) on one GPU |
| g08 | g05 with the patch transformer, logged as `pointmae` (f12's settings, 128 patches of 256 points), its per-patch PointNet recomputed in the backward pass (`patch_checkpoint`), its batch shared out over two GPUs |
| g09 | g05 with Vector Neurons (f04's settings, layers recomputed), its batch shared out over four GPUs |
| g10 | g05 with f17's memory queue (64 galaxies from epoch 11, 64 more every 5 epochs, 4,864 from epoch 386) and normalized negatives, the temperature still learned |
| g11 | g10 with the queue filled by a momentum copy of the model (`queue_momentum=0.995`) |
| g12 | g10 with a galaxy's other snapshots kept out of its queued negatives (`queue_mask_twins`) |
| g13 | g10 with the temperature's floor raised from 0.01 to 0.02 (`min_temperature`) |
| g14 | g10 with the queue starting at epoch 300 (3,904 galaxies by epoch 600) |
| g15 | g05 with SogCLR's running normalizers instead of a queue (`sogclr`, `sogclr_gamma=0.9`) |

All four were submitted to trinity, in 6-hour pieces that each requeue themselves (f01 took 15.2 h on sanjose, so
about three pieces for g01 and g02); g01 and g02 then moved to sacramento (below). g02 was submitted like g01 with
its own name and config:

```bash
export SOURCE_DATA=/cluster/projects/ska/illustris/tng50-1.pointclouds/complete
WORKERS=44 env -u SLURM_JOB_ID sbatch --job-name=g01_full_shared_p8192_emb1024 --nodelist=trinity \
    --exclude=fresko,irvine --cpus-per-task=48 --mem=300G --time=06:00:00 \
    slurm/train_clip.submit configs/clip_stage_g_g01.json
```

g03 would need about 222 GiB on one GPU: PointNet's memory grows with the points (27.7 GiB at 4,096 points, 55.4 GiB at
8,192, batch 256, checkpointed). It shares each batch over two H200s instead, about 111 GiB each. The encoders use
LayerNorm, not BatchNorm, so the gradient is the one a single GPU would compute. It gets 30 loader workers per GPU:

```bash
WORKERS=30 env -u SLURM_JOB_ID sbatch --job-name=g03_full_shared_p32768_emb1024 --nodelist=trinity \
    --exclude=fresko,irvine --gres=gpu:2 --cpus-per-task=64 --mem=300G --time=06:00:00 \
    slurm/train_clip.submit configs/clip_stage_g_g03.json
```

g04 is submitted the same way, with its own name and config.

g05 fits on one H200: f14, the same encoder at 32,768 points, peaked at 53.5 GB on one. It keeps f14's 48 CPUs and
44 loader workers (`pointnet_checkpoint` is off: it is PointNet's only), and was submitted on 2026-12-11:

```bash
WORKERS=44 env -u SLURM_JOB_ID sbatch --job-name=g05_full_pointnet2_independent_p32768_emb1024 --nodelist=trinity \
    --exclude=fresko,irvine --gres=gpu:1 --cpus-per-task=48 --mem=300G --time=06:00:00 \
    slurm/train_clip.submit configs/clip_stage_g_g05.json
```

g06 is g05 with PointNeXt (f10's encoder settings, which g05's config already carries). Its first stage groups
1,024 centres from all 32,768 points, twice PointNet++'s 512, so it needs more memory: the tensors a CPU pass saves
for the backward pass, scaled to a batch of 256, plus the first stage's distance matrix (32 GiB) come to 70 GiB, and
the same estimate for g05 falls 9 GiB short of its measured 53.5 GB, so 70 to 90 GiB, at most about 102: one H200,
not one H100. It gets g05's resources and was submitted on 2026-12-12:

```bash
WORKERS=44 env -u SLURM_JOB_ID sbatch --job-name=g06_full_pointnext_independent_p32768_emb1024 --nodelist=trinity \
    --exclude=fresko,irvine --gres=gpu:1 --cpus-per-task=48 --mem=300G --time=06:00:00 \
    slurm/train_clip.submit configs/clip_stage_g_g06.json
```

g07 is g05 with the learned frame: a small Vector Neurons network per modality picks each cloud's frame, with
f13's settings (all points, 8/16/32 vector and 16/32/64 scalar channels, layers recomputed in the backward pass).
Against f02, which is f13 with principal axes instead, the frame networks cost f13 11.1 GB and 17 s of computing
per epoch at 8,192 points, so four times the points make about 98 GB: one H200. f13 scored 61.6 % against f02's 71.6 %; g07 tests
whether four times the points steady the learned frame. It gets g05's resources and was submitted on 2026-12-12:

```bash
WORKERS=44 env -u SLURM_JOB_ID sbatch --job-name=g07_full_pointnet2_independent_learnedframe_p32768_emb1024 \
    --nodelist=trinity --exclude=fresko,irvine --gres=gpu:1 --cpus-per-task=48 --mem=300G --time=06:00:00 \
    slurm/train_clip.submit configs/clip_stage_g_g07.json
```

g08's first job (190973) ran out of GPU memory at its first training step on 2026-12-14: 125.4 GiB allocated and
9.6 GiB reserved but unused, of an H200's 139.8 GiB. The patch transformer's per-patch PointNet keeps its intermediate
results for every grouped point: 1.02 GiB per galaxy over the three modalities, so about 131 GiB for a GPU's 128
galaxies. `patch_checkpoint=true` keeps only the grouped points and recomputes that PointNet in the backward pass, 32
galaxies at a time (`PatchTransformerEncoder.CHUNK_POINTS`, 2^20 grouped points); the losses and gradients are the same
(the tests compare them). Measured on a V100 with g08's model and input shapes, a training step then peaks at 15.9 GiB
for 128 galaxies and 17.9 GiB for 256, and takes about a sixth longer (batch 16: 1.37 s instead of 1.19 s). Validation
computes no gradients and is unchanged: 0.22 GiB per galaxy, 28.8 GiB for 128. One H200 would now hold the whole batch
(57.5 GiB at validation), but g08 keeps the two GPUs it was submitted with. It was resubmitted that way as job 191375:

```bash
WORKERS=30 env -u SLURM_JOB_ID sbatch --job-name=g08_full_pointmae_independent_p32768_emb1024 \
    --nodelist=trinity --exclude=fresko,irvine --gres=gpu:2 --cpus-per-task=64 --mem=300G --time=06:00:00 \
    slurm/train_clip.submit configs/clip_stage_g_g08.json
```

g10 collapsed like f17 (job 191371, cancelled on 2026-12-14 at epoch 147): validation R@1 17.6 % at epoch 30, then
6.3 % at 35 and 1.8 % at 40, right after its queue grew from 256 to 320 galaxies at epoch 31, the step where f17 and
f20 broke too; its temperature reached the 0.01 floor at epoch 37. The normalized negatives softened the drop but did
not prevent it. g11 to g14 each change one thing in g10, one fix to try each: a momentum encoder filling the queue,
masked twins, a higher temperature floor, a late start. g15 drops the queue for SogCLR. They take g05's resources.

They were submitted on 2026-12-14 to wait behind the three runs still training, so those keep their GPU slots (gpu_top
runs at most three of our jobs at once): g11 (job 191673) and then g14 (191674) after g08, g15 (191675) and then g13
(191676) after g06, and g12 (191677) after g07. `--dependency=afterany` waits through the requeues: on the cpu
partition, a job that requeued itself as `slurm/train_clip.submit` does left the job waiting for it pending, which
started only once the last piece had completed. g11, for example:

```bash
export SOURCE_DATA=/cluster/projects/ska/illustris/tng50-1.pointclouds/complete
WORKERS=44 env -u SLURM_JOB_ID sbatch --job-name=g11_full_pointnet2_independent_p32768_emb1024_q4864_every5_normneg_mom0995 \
    --nodelist=trinity --exclude=fresko,irvine --gres=gpu:1 --cpus-per-task=48 --mem=300G --time=06:00:00 \
    --dependency=afterany:191375 slurm/train_clip.submit configs/clip_stage_g_g11.json
```

g01 and g02 run on sacramento instead: on 2026-12-10 they got sacramento twins, and their trinity jobs were cancelled
while still queued. Sacramento's A100s hold 40 GB, too little for 55.4 GiB, so each run shares its batches over two of
them: 128 galaxies per GPU, about 28 GiB each, like e19's 27.7 GiB at 4,096 points. The config stays as it is; the job
passes `gpus=2` on the command line. It gets 22 loader workers per GPU (44 in all, as on trinity) and 271 GB of memory,
so both runs fit beside the node's other jobs. g02 is the same with its own name and config:

```bash
export SOURCE_DATA=/cluster/projects/ska/illustris/tng50-1.pointclouds/complete
WORKERS=22 RUN_ONCE=g01_full_shared_p8192_emb1024 env -u SLURM_JOB_ID sbatch \
    --job-name=g01_full_shared_p8192_emb1024 --nodelist=sacramento --gres=gpu:2 --cpus-per-task=48 --mem=271G \
    --time=06:00:00 slurm/train_clip.submit configs/clip_stage_g_g01.json gpus=2
```

A run submitted to two nodes at once (twins, as g01 and g02 were for a few hours) shares one `out_dir`, and every
piece resumes from `latest.pt`, so only one twin may train at a time:
- `RUN_ONCE` (in the submit script, before the data copy) ends a twin that starts while the other one runs.
- `train_clip.py` checks too, before training (`running_twin`): a job named after its run whose twin started earlier
  and still runs requeues itself instead of training. This covers twins submitted without `RUN_ONCE`, as the trinity
  jobs of g01 and g02 were. A finished run cancels its pending twins (`cancel_pending_twins`).
- SLURM's `--dependency=singleton` cannot do this (tested on SLURM 24.11): a satisfied singleton is dropped from the
  job, and a job waits behind an earlier pending job of the same name, so a twin submitted second would never start.

Pieces of one run can alternate between one H200 and two A100s: the checkpoint holds the plain model, and a step is 256
galaxies either way (71 steps per epoch, so the learning-rate schedule lines up). Validation embeds the whole
validation set, so its numbers do not depend on the GPU count.

## Code shared with GalaxyCLIP-2D

Copied from GalaxyCLIP-2D commit `12d8db8` (modality-agnostic, unchanged unless noted):

| Module | Contents |
|---|---|
| `galaxyclip3d/losses.py` | symmetric InfoNCE (pairwise, anchor, all-pairs with optional queue), in-batch retrieval accuracy |
| `galaxyclip3d/queue.py` | memory queue of extra negatives — the 2D model's queue, moved into a standalone class; `GalaxyQueue` (new) is the 3D trainer's, with per-modality masks and galaxy ids |
| `galaxyclip3d/training.py` | ZClip adaptive gradient clipping, full-gallery R@k, progress printer, queue ramp schedule, `ModelEMA` (new) |
| `galaxyclip3d/utils.py` | DDP helpers, SIGUSR1 requeue handling, atomic checkpoints, stable W&B run ids |
| `slurm/train.submit.template` | multi-GPU job with requeue and data staging (cluster rules in the header) |

Lessons from the 2D runs worth keeping: full-gallery R@1 (not batch-level accuracy) is the
metric; grow the memory queue gradually (a single large jump collapsed retrieval); averaging
the weights of two checkpoints added +0.9 R@1 (`ModelEMA` is the in-training version, not yet
tested on a full run); test-time augmentation must apply the same
transform to query and gallery.

`python tests/test_shared.py` checks the copied modules (needs torch; run on a GPU node's venv).

## License
AGPL-3.0, as GalaxyCLIP-2D (see `LICENSE`).
