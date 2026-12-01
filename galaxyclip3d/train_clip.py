"""Train the multi-modal contrastive model on the point-cloud dataset (one GPU).

    PYTHONPATH=pylibs:. python -s -m galaxyclip3d.train_clip --config configs/clip_pointnet.json [--set key=value ...]

Each training item is a galaxy's four clouds, drawn fresh with an independent random rotation per modality; the loss
is the 2D project's all-pairs symmetric InfoNCE, per pair over the galaxies that have both modalities
(multimodal.py). Validation uses the frozen clouds with fixed per-modality rotations and full-gallery recall over all
validation galaxies. Before the first epoch the untrained model is evaluated too (epoch 0).

Writes into out_dir: latest.pt (everything needed to resume; a SIGUSR1 from SLURM saves it and exits with code 3),
best.pt (weights at the best validation R@1, mean over pairs without gas-HI), history.json, config.json. Rerunning
with the same out_dir resumes from latest.pt.

`modalities` trains and scores only those modalities (one encoder each; e.g. Stage E leaves out HI, so its validation
R@1 is the mean over the 6 directions of stars, dark matter and gas), and `min_particles` raises the particles a galaxy
needs inside the sphere (dataset.py); `points` cannot exceed it, except with `repeat_points` (raw stores), which keeps
the galaxies in between by repeating their particles. configs/clip_stage_e.json holds the Stage E settings, and
configs/clip_stage_e_pointnet2.json the same with PointNet++ encoders (encoder=pointnet2, sa_* settings) and
configs/clip_stage_e_pointnext.json with PointNeXt encoders (encoder=pointnext, nx_* settings).
configs/clip_stage_e_principal.json is the Stage E PointNet with every cloud turned into its own principal axes
(principal_axes=true; models/clip.py), and configs/clip_stage_e_vn.json the Vector Neurons PointNet
(encoder=vn_pointnet, vn_* settings; models/encoders.py), unchanged by rotations and mirrors by construction.
learned_frame=true (lf_* settings) lets a small Vector Neurons network pick each cloud's frame instead of its principal
axes (learned canonicalization), trained with the encoder.

Whole galaxies (Stage F, configs/clip_stage_f.json): on the raw store tng50-1.pointclouds/complete, radius="full"
draws every cloud from all of the galaxy's stored particles of its modality, with validation drawn the same way
(seeded) instead of frozen clouds. positions="kpc" (default) keeps the particles' own positions in kpc from the
centre; "r99" divides each cloud by its own extent, and size_input=true then adds log10 of it as a last column
(drop_inputs=["stars.log_size", ...] hides it again). velocities="kms" (default) or "vmax". position_unit_kpc=100 and
velocity_unit_kms=200 (Stage F) give them fixed units, one constant for every modality and galaxy: the encoders'
first layer (Linear, then LayerNorm) is blind to galaxy size and to the standardized physical values when positions
and velocities come as hundreds of kpc and km/s, and fixed units fix that without losing anything. The
statistics that standardize the physical values come from the training galaxies drawn with the run's own settings:
computed at the start (dataset.feature_stats), saved as out_dir/feature_stats.json and in the checkpoints, and reused
on resume and by evaluation (feature_stats names such a file to reuse it).

`snapshots` picks the snapshots to train on (default: all in the dataset) and `val_snapshots` the ones to validate on
(default: the same). On tng50-1.pointclouds/complete (six snapshots), val_snapshots=[99] keeps validation on the
galaxies of the v3 runs, so their recall stays comparable.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .dataset import DM_APERTURES, MassBalancedSampler, PointCloudDataset
from .models import MultiModalCLIP
from .multimodal import MODALITIES, masked_all_pairs_loss, masked_recall, pairs, shuffle_partners
from .pointclouds.config import FULL
from .pointclouds.sampling import INPUTS, cloud_features, input_columns
from .training import ModelEMA, ZClipState
from .utils import install_requeue_handler, load_checkpoint, save_checkpoint, should_stop, stable_wandb_id


@dataclass
class TrainConfig:
    data: str = "/cluster/projects/ska/illustris/tng50-1.pointclouds/v3"
    out_dir: str = "outputs/clip/run"
    run_name: str = "clip"
    snapshots: list | None = None             # None = every snapshot in the dataset
    val_snapshots: list | None = None         # None = validate on the training snapshots
    radius: float | str = 5.0                 # sphere in stellar half-mass radii, or "full" (whole galaxies)
    size_input: bool = False                  # radius "full": each cloud's log10 extent (log_size) as a last column
    positions: str | None = None              # raw stores: kpc (default, divided by nothing) | r99 (own extent)
    velocities: str | None = None             # raw stores: kms (default) | vmax
    position_unit_kpc: float = 1.0            # raw stores: positions in units of this many kpc (one constant for all)
    velocity_unit_kms: float = 1.0            # raw stores: velocities in units of this many km/s (one constant)
    feature_stats: str = ""                   # file of standardization statistics to use instead of computing them
    rotation: str = "independent"            # independent | shared | none (controls)
    mirror: bool = True
    gas_required: bool = False
    points: int = 0                           # points per cloud; 0 = the dataset's budget (2,048)
    repeat_points: bool = False               # raw stores: points may exceed min_particles; a galaxy with fewer
                                              # particles gives every one once and repeats only the surplus
    common_radii: list | None = None          # keep only galaxies usable (modalities on) at every one of these spheres
    inputs: str = "all"                       # all | no_velocities | no_scalars (columns the encoders see)
    drop_inputs: list = field(default_factory=list)   # physical values hidden from the encoders as well, each
                                              # "modality.column" (e.g. ["stars.age"], or "dm.log_size" with
                                              # size_input); positions and velocities stay
    point_invariants: bool = False            # also feed each point's distance, speed, radial and tangential velocity
    learned_frame: bool = False               # learned canonicalization: a small Vector Neurons network per modality
                                              # picks each cloud's frame, trained with the encoder (models/clip.py)
    lf_widths: list = field(default_factory=lambda: [16, 32, 64])          # learned_frame: vector channels per layer
    lf_scalar_widths: list = field(default_factory=lambda: [32, 64, 128])  # learned_frame: scalar channels per layer
    lf_points: int = 1024                     # learned_frame: points of each cloud it reads (0 = all)
    lf_checkpoint: bool = False               # learned_frame: recompute its layers in the backward pass (less memory)
    principal_axes: bool = False              # turn each cloud into its own principal axes before its encoder (random
                                              # axis signs in training, all 8 sign choices averaged in evaluation)
    dm_aperture: str = "stellar"              # stellar | vmax (dark matter cut at and scaled by R_vmax; a control)
    rvmax_subset: bool = False                # only the galaxies dm_aperture=vmax keeps (its matched control)
    min_particles: int = 0                    # stars, dark matter (and gas cells for the gas modality) a galaxy needs
                                              # inside the sphere; 0 = the dataset's 4,096, only higher values work
    modalities: list = field(default_factory=lambda: list(MODALITIES))   # trained and scored (at least two)
    # model
    encoder: str = "patch"                   # patch | pointnet | pointnet2 | pointnext | vn_pointnet
    width: int = 384
    depth: int = 6
    heads: int = 6
    patches: int = 128
    patch_size: int = 32
    patch_centres: str = "fps"                # fps | radial (centres picked in radially equalised positions)
    pointnet_widths: list = field(default_factory=lambda: [64, 128, 256, 512])   # pointnet2: its final PointNet
    pointnet_checkpoint: bool = False         # pointnet: recompute layers in the backward pass (saves GPU memory)
    sa_centres: list = field(default_factory=lambda: [512, 128])      # pointnet2: centres per set-abstraction level
    sa_neighbours: list = field(default_factory=lambda: [32, 32])     # pointnet2: nearest points grouped per centre
    sa_widths: list = field(default_factory=lambda: [[64, 64, 128], [128, 128, 256]])   # pointnet2: group PointNets
    sa_sampling: str = "radial"               # pointnet2 and pointnext centres: radial (follow the density) | fps
    nx_width: int = 32                        # pointnext: stem width
    nx_centres: list = field(default_factory=lambda: [1024, 512, 256, 128])   # pointnext: centres per stage
    nx_neighbours: list = field(default_factory=lambda: [32, 32, 32, 32])     # pointnext: nearest points per group
    nx_widths: list = field(default_factory=lambda: [64, 128, 256, 256])      # pointnext: width per stage
    nx_blocks: list = field(default_factory=lambda: [1, 2, 1, 1])             # pointnext: InvResMLP blocks per stage
    nx_expansion: int = 4                     # pointnext: inverted-bottleneck expansion of the blocks
    vn_widths: list = field(default_factory=lambda: [32, 64, 128, 256])          # vn_pointnet: vector channels
    vn_scalar_widths: list = field(default_factory=lambda: [64, 128, 256, 512])  # vn_pointnet: scalar channels
    vn_checkpoint: bool = False               # vn_pointnet: recompute layers in the backward pass (saves GPU memory)
    shared_encoder: bool = False              # one PointNet for all modalities (own first layer and head each)
    dropout: float = 0.0
    encoder_dim: int = 512
    embed_dim: int = 512
    temperature: float = 0.07
    learn_temperature: bool = False
    loss_pairs: str = "all"                   # all | stars_anchor (train only the 3 stars-X pairs; val keeps all 12)
    # optimisation
    batch_size: int = 256
    epochs: int = 500
    lr: float = 5e-4
    min_lr_ratio: float = 0.0
    weight_decay: float = 0.05
    warmup_epochs: int = 10
    betas: list = field(default_factory=lambda: [0.9, 0.999])
    zclip: bool = True
    zclip_z: float = 2.5
    zclip_warmup: int = 100           # steps ZClip only measures before it clips (100 = 9 epochs at 11 steps)
    ema_decay: float = 0.0                    # 0 = off; else evaluate and save the EMA weights
    amp: str = "bf16"                         # bf16 | fp16 | none
    sampler: str = "uniform"                  # uniform | mass_balanced
    workers: int = 16
    seed: int = 4869
    control: str = "none"                     # none | shuffle_pairs (leak test: must stay at chance)
    # evaluation and logging
    eval_every: int = 5
    ks: list = field(default_factory=lambda: [1, 5, 10])
    mass_bin_dex: float = 0.5                 # bin width for mass-matched retrieval (0 = off)
    max_steps_per_epoch: int = 0              # > 0 only for smoke tests
    wandb: bool = False
    wandb_project: str = "galaxyclip3d"

    def __post_init__(self):
        for k, ok in (("inputs", INPUTS), ("loss_pairs", ("all", "stars_anchor")), ("patch_centres", ("fps", "radial")),
                      ("dm_aperture", DM_APERTURES),
                      ("encoder", ("patch", "pointnet", "pointnet2", "pointnext", "vn_pointnet")),
                      ("sa_sampling", ("radial", "fps"))):
            if getattr(self, k) not in ok:
                raise SystemExit(f"{k} must be one of {ok}, got {getattr(self, k)!r}")
        if isinstance(self.radius, str) and self.radius != FULL:
            raise SystemExit(f'radius must be a number of stellar half-mass radii or "full", got {self.radius!r}')
        if self.size_input and self.radius != FULL:
            raise SystemExit('size_input needs radius "full" (at a sphere every cloud has the sphere\'s scale)')
        if self.positions not in (None, "kpc", "r99") or self.velocities not in (None, "kms", "vmax"):
            raise SystemExit(f'positions must be "kpc" or "r99" and velocities "kms" or "vmax" (raw stores), got '
                             f'{self.positions!r} and {self.velocities!r}')
        if self.size_input and self.positions == "kpc":
            raise SystemExit('size_input needs positions="r99" (positions in kpc keep their size)')
        if not (self.position_unit_kpc > 0 and self.velocity_unit_kms > 0):
            raise SystemExit(f"position_unit_kpc and velocity_unit_kms must be positive, got {self.position_unit_kpc} "
                             f"and {self.velocity_unit_kms}")
        if self.radius == FULL and self.dm_aperture != "stellar":
            raise SystemExit('dm_aperture applies to spheres; radius "full" scales every cloud by its own extent')
        if self.shared_encoder and self.encoder != "pointnet":
            raise SystemExit("shared_encoder needs encoder=pointnet")
        if self.pointnet_checkpoint and self.encoder != "pointnet":
            raise SystemExit("pointnet_checkpoint needs encoder=pointnet")
        given = list(self.modalities)
        if len(given) < 2 or set(given) - set(MODALITIES) or len(set(given)) != len(given):
            raise SystemExit(f"modalities must be at least two distinct names from {MODALITIES}, got {given}")
        self.modalities = [m for m in MODALITIES if m in given]          # always in the order of MODALITIES
        for item in self.drop_inputs:
            mod, _, col = str(item).partition(".")
            if mod not in self.modalities or col not in cloud_features(mod, self.size_input)[6:]:
                raise SystemExit(f"drop_inputs entries are 'modality.column' with a trained modality and one of its "
                                 f"physical values (not a position or velocity; log_size only with size_input), "
                                 f"got {item!r}")
        if self.loss_pairs == "stars_anchor" and "stars" not in self.modalities:
            raise SystemExit("loss_pairs=stars_anchor needs the stars modality")
        if self.min_particles < 0 or (self.min_particles and self.points > self.min_particles
                                      and not self.repeat_points):
            raise SystemExit(f"min_particles must be 0 (the dataset's) or at least points, got {self.min_particles} "
                             f"(repeat_points allows fewer, repeating the particles of smaller galaxies)")
        c, k, w = self.sa_centres, self.sa_neighbours, self.sa_widths
        if self.encoder == "pointnet2" and (not c or not len(c) == len(k) == len(w) or min(c) < 1 or min(k) < 1
                                            or any(b >= a for a, b in zip(c[:-1], c[1:])) or not all(w)):
            raise SystemExit(f"pointnet2 needs one entry per level in sa_centres (falling), sa_neighbours and "
                             f"sa_widths, got {c}, {k}, {w}")
        c, k, w, nb = self.nx_centres, self.nx_neighbours, self.nx_widths, self.nx_blocks
        if self.encoder == "pointnext" and (not c or not len(c) == len(k) == len(w) == len(nb) or min(c) < 1
                                            or min(k) < 1 or min(w) < 1 or min(nb) < 0 or self.nx_width < 1
                                            or self.nx_expansion < 1 or any(b >= a for a, b in zip(c[:-1], c[1:]))):
            raise SystemExit(f"pointnext needs one entry per stage in nx_centres (falling), nx_neighbours, nx_widths "
                             f"and nx_blocks, got {c}, {k}, {w}, {nb}")
        v, s = self.vn_widths, self.vn_scalar_widths
        if self.encoder == "vn_pointnet" and (not v or len(v) != len(s) or min(v) < 1 or min(s) < 1):
            raise SystemExit(f"vn_pointnet needs the same number of positive entries in vn_widths and "
                             f"vn_scalar_widths, got {v}, {s}")
        if self.encoder == "vn_pointnet" and self.principal_axes:
            raise SystemExit("principal_axes does nothing for vn_pointnet, which is rotation-proof by construction")
        if self.learned_frame:
            if self.encoder == "vn_pointnet":
                raise SystemExit("learned_frame does nothing for vn_pointnet, which is rotation-proof by construction")
            if self.principal_axes:
                raise SystemExit("principal_axes and learned_frame are two ways to pick a frame: choose one")
            lw, ls = self.lf_widths, self.lf_scalar_widths
            if not lw or len(lw) != len(ls) or min(lw) < 1 or min(ls) < 1:
                raise SystemExit(f"learned_frame needs the same number of positive entries in lf_widths and "
                                 f"lf_scalar_widths, got {lw}, {ls}")
            if self.lf_points < 0 or 0 < self.lf_points < 3:
                raise SystemExit(f"lf_points must be 0 (all) or at least 3, got {self.lf_points}")
            if self.inputs == "no_velocities":
                raise SystemExit("learned_frame needs the velocities (with positions alone the frame is ill-defined)")
        elif self.lf_checkpoint:
            raise SystemExit("lf_checkpoint is for learned_frame")
        if self.val_snapshots is not None and not self.val_snapshots:
            raise SystemExit("val_snapshots must name at least one snapshot (or be null for the training ones)")

    @classmethod
    def from_file(cls, path: str | None, overrides: list[str]) -> "TrainConfig":
        d = json.loads(Path(path).read_text()) if path else {}
        known = {f.name: f for f in dataclasses.fields(cls)}
        for item in overrides:
            k, _, v = item.partition("=")
            if k not in known:
                raise SystemExit(f"unknown setting {k!r}")
            try:
                d[k] = json.loads(v)
            except json.JSONDecodeError:
                d[k] = v
        unknown = set(d) - set(known)
        if unknown:
            raise SystemExit(f"unknown settings {sorted(unknown)}")
        return cls(**d)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def encoder_columns(cfg: TrainConfig) -> dict[str, list[int]] | None:
    """The columns of each modality's cloud its encoder sees: those of `inputs` without `drop_inputs`; None when that
    is every column (the encoders then take the clouds as they are)."""
    drop: dict[str, set[int]] = {}
    for item in cfg.drop_inputs:
        mod, _, col = item.partition(".")
        drop.setdefault(mod, set()).add(cloud_features(mod, cfg.size_input).index(col))
    cols = {m: [i for i in input_columns(m, cfg.inputs, cfg.size_input) if i not in drop.get(m, set())]
            for m in cfg.modalities}
    return None if all(len(c) == len(cloud_features(m, cfg.size_input)) for m, c in cols.items()) else cols


def build_model(cfg: TrainConfig) -> MultiModalCLIP:
    dims = {m: len(cloud_features(m, cfg.size_input)) for m in cfg.modalities}
    columns = encoder_columns(cfg)
    return MultiModalCLIP(dims, cfg.encoder, cfg.embed_dim, cfg.encoder_dim, cfg.temperature, cfg.learn_temperature,
                          columns=columns, shared_encoder=cfg.shared_encoder, point_invariants=cfg.point_invariants,
                          principal_axes=cfg.principal_axes, learned_frame=cfg.learned_frame,
                          lf_widths=tuple(cfg.lf_widths), lf_scalar_widths=tuple(cfg.lf_scalar_widths),
                          lf_points=cfg.lf_points, lf_checkpoint=cfg.lf_checkpoint,
                          width=cfg.width, depth=cfg.depth, heads=cfg.heads, patches=cfg.patches,
                          patch_size=cfg.patch_size, pointnet_widths=tuple(cfg.pointnet_widths), dropout=cfg.dropout,
                          patch_centres=cfg.patch_centres, sa_centres=tuple(cfg.sa_centres),
                          sa_neighbours=tuple(cfg.sa_neighbours), sa_widths=tuple(tuple(x) for x in cfg.sa_widths),
                          sa_sampling=cfg.sa_sampling, nx_width=cfg.nx_width, nx_centres=tuple(cfg.nx_centres),
                          nx_neighbours=tuple(cfg.nx_neighbours), nx_widths=tuple(cfg.nx_widths),
                          nx_blocks=tuple(cfg.nx_blocks), nx_expansion=cfg.nx_expansion,
                          vn_widths=tuple(cfg.vn_widths), vn_scalar_widths=tuple(cfg.vn_scalar_widths),
                          vn_checkpoint=cfg.vn_checkpoint, pointnet_checkpoint=cfg.pointnet_checkpoint)


def build_datasets(cfg: TrainConfig, stats: dict | None = None):
    """(train, val) datasets of the run's settings. Validation is standardized with the training set's statistics:
    `stats` when given, else those the training set loads (a derived store's file) or computes (a raw store)."""
    kw = dict(radius=cfg.radius, snapshots=cfg.snapshots, gas_required=cfg.gas_required, rotation=cfg.rotation,
              mirror=cfg.mirror, budget=cfg.points or None, common_radii=cfg.common_radii, dm_aperture=cfg.dm_aperture,
              rvmax_subset=cfg.rvmax_subset, min_particles=cfg.min_particles or None, modalities=cfg.modalities,
              size_input=cfg.size_input, positions=cfg.positions, velocities=cfg.velocities,
              position_unit_kpc=cfg.position_unit_kpc, velocity_unit_kms=cfg.velocity_unit_kms,
              repeat_points=cfg.repeat_points)
    val_kw = kw if cfg.val_snapshots is None else {**kw, "snapshots": cfg.val_snapshots}
    train = PointCloudDataset(cfg.data, "train", stats=stats, **kw)
    return train, PointCloudDataset(cfg.data, "val", stats=getattr(train, "stats", None), **val_kw)


def param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.ndim >= 2 and "cls" not in name else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def lr_factor(step: int, warmup: int, total: int, floor: float) -> float:
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    t = (step - warmup) / max(total - warmup, 1)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))


def to_device(batch: dict, device, modalities=MODALITIES) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """The clouds of `modalities` and their mask columns, in that order (as multimodal.py expects them)."""
    clouds = {m: batch[m].to(device, non_blocking=True) for m in modalities}
    cols = [MODALITIES.index(m) for m in modalities]
    return clouds, batch["mask"][:, cols].to(device, non_blocking=True)


@torch.no_grad()
def evaluate(model, loader, device, cfg: TrainConfig, amp_dtype) -> dict[str, float]:
    model.eval()
    mods = tuple(cfg.modalities)
    embs = {m: [] for m in mods}
    masks, mstar = [], []
    for batch in loader:
        clouds, mask = to_device(batch, device, mods)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(clouds)
        for m in mods:
            embs[m].append(out[m].float())
        masks.append(mask)
        mstar.append(batch["mstar"])
    emb = {m: torch.cat(v) for m, v in embs.items()}
    mask = torch.cat(masks)
    res = masked_recall(emb, mask, tuple(cfg.ks), modalities=mods)
    if cfg.mass_bin_dex > 0:
        logm = torch.log10(torch.cat(mstar).double().clamp_min(1.0))
        bins = torch.floor(logm / cfg.mass_bin_dex).long().to(device)
        res.update({f"massbin_{k}": v for k, v in masked_recall(emb, mask, (1,), groups=bins, modalities=mods).items()
                    if k.startswith(("r1/", "chance/mean"))})
    res["galaxies"] = int(len(mask))
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    cfg = TrainConfig.from_file(args.config, args.set)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=1) + "\n")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed % 2**32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(cfg.amp) if device.type == "cuda" else None
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    stats_path = out / "feature_stats.json"         # the run's standardization statistics (kept on resume)
    if (out / "latest.pt").exists() and stats_path.exists():
        stats = json.loads(stats_path.read_text())
    else:
        stats = json.loads(Path(cfg.feature_stats).read_text()) if cfg.feature_stats else None
    train_ds, val_ds = build_datasets(cfg, stats)
    run_stats = getattr(train_ds, "stats", None)
    if run_stats is not None:
        stats_path.write_text(json.dumps(run_stats, indent=1) + "\n")
    loader_kw = dict(num_workers=cfg.workers, pin_memory=device.type == "cuda",
                     persistent_workers=cfg.workers > 0)
    if cfg.sampler == "mass_balanced":
        sampler = MassBalancedSampler(train_ds, seed=cfg.seed)
        train_loader = torch.utils.data.DataLoader(train_ds, cfg.batch_size, sampler=sampler, drop_last=True,
                                                   **loader_kw)
    else:
        sampler = None
        train_loader = torch.utils.data.DataLoader(train_ds, cfg.batch_size, shuffle=True, drop_last=True,
                                                   generator=torch.Generator().manual_seed(cfg.seed), **loader_kw)
    val_loader = torch.utils.data.DataLoader(val_ds, cfg.batch_size, shuffle=False, **loader_kw)
    steps_per_epoch = len(train_loader) if not cfg.max_steps_per_epoch else min(len(train_loader),
                                                                                cfg.max_steps_per_epoch)

    model = build_model(cfg).to(device)
    ema_model = build_model(cfg).to(device) if cfg.ema_decay > 0 else None
    ema = ModelEMA(model, ema_model, cfg.ema_decay) if ema_model is not None else None
    opt = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.lr, betas=tuple(cfg.betas))
    total = cfg.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_factor(s, cfg.warmup_epochs * steps_per_epoch, total, cfg.min_lr_ratio))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    zclip = ZClipState(z=cfg.zclip_z, warmup_steps=cfg.zclip_warmup) if cfg.zclip else None
    n_params = sum(p.numel() for p in model.parameters())

    history: dict = {"epoch": [], "train_loss": [], "pair_loss": [], "lr": [], "temperature": [], "epoch_s": [],
                     "data_wait_s": [], "val": []}
    start_epoch, step, best = 0, 0, -1.0
    latest = out / "latest.pt"
    if latest.exists():
        ck = load_checkpoint(latest)
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        sched.load_state_dict(ck["scheduler_state_dict"])
        if ck.get("scaler_state_dict"):
            scaler.load_state_dict(ck["scaler_state_dict"])
        if ema is not None and ck.get("ema"):
            ema.load_state_dict(ck["ema"])
        if zclip is not None and ck.get("zclip"):
            zclip.__dict__.update(ck["zclip"])
        start_epoch, step, history, best = ck["epoch"], ck["global_step"], ck["history"], ck.get("best", -1.0)
        log(f"resumed from {latest} at epoch {start_epoch}")

    wb = None
    if cfg.wandb:
        try:
            import wandb
            wb = wandb.init(project=cfg.wandb_project, name=cfg.run_name, id=stable_wandb_id(cfg.run_name, str(out)),
                            resume="allow", config=dataclasses.asdict(cfg), dir=str(out))
        except Exception as e:                                            # noqa: BLE001
            log(f"W&B unavailable ({e}); logging to history.json only")
    install_requeue_handler()
    defaults = {f.name: f.default_factory() if f.default is dataclasses.MISSING else f.default
                for f in dataclasses.fields(TrainConfig)}
    log(f"{cfg.encoder} encoders, {n_params / 1e6:.1f} M parameters, on {device}; train {len(train_ds):,} galaxies "
        f"({steps_per_epoch} steps of {cfg.batch_size}), val {len(val_ds):,}; rotation {cfg.rotation}"
        f"{' + mirror' if cfg.mirror else ''}; control {cfg.control}" +
        "".join(f"; {k} {getattr(cfg, k)}" for k in ("radius", "size_input", "positions", "velocities",
                                                     "position_unit_kpc", "velocity_unit_kms", "points", "repeat_points",
                                                     "min_particles", "modalities",
                                                     "common_radii", "inputs", "drop_inputs",
                                                     "point_invariants", "principal_axes", "learned_frame",
                                                     "lf_widths", "lf_scalar_widths", "lf_points", "lf_checkpoint",
                                                     "patch_centres",
                                                     "shared_encoder", "loss_pairs", "dm_aperture", "rvmax_subset",
                                                     "sa_centres", "sa_neighbours", "sa_widths", "sa_sampling",
                                                     "nx_width", "nx_centres", "nx_neighbours", "nx_widths",
                                                     "nx_blocks", "nx_expansion", "vn_widths", "vn_scalar_widths",
                                                     "vn_checkpoint", "pointnet_checkpoint", "snapshots",
                                                     "val_snapshots")
                if getattr(cfg, k) != defaults[k]))

    def eval_model():
        return evaluate(ema_model if ema_model is not None else model, val_loader, device, cfg, amp_dtype)

    def save_latest(epoch):
        save_checkpoint(latest, model_state=model.state_dict(), optimizer_state=opt.state_dict(),
                        scheduler_state=sched.state_dict(), scaler_state=scaler.state_dict(), epoch=epoch,
                        global_step=step, history=history, config=dataclasses.asdict(cfg),
                        extra={"best": best, "ema": ema.state_dict() if ema is not None else None,
                               "zclip": dict(zclip.__dict__) if zclip is not None else None,
                               "feature_stats": run_stats})

    def report(epoch, res):
        history["val"].append({"epoch": epoch, **res})
        (out / "history.json").write_text(json.dumps(history) + "\n")
        log(f"val epoch {epoch}: R@1 {res['r1/mean']:.1%} (without gas-HI {res['r1/mean_no_gas_hi']:.1%}), "
            f"R@5 {res['r5/mean']:.1%}, chance {res['chance/mean']:.2%}; mass-matched R@1 "
            f"{res.get('massbin_r1/mean_no_gas_hi', float('nan')):.1%} (chance "
            f"{res.get('massbin_chance/mean', float('nan')):.1%}); " +
            ", ".join(f"{k[3:]} {v:.0%}" for k, v in res.items() if k.startswith("r1/") and "->" in k))
        if wb is not None:
            wb.log({f"val/{k}": v for k, v in res.items()}, step=step)

    if start_epoch == 0 and not history["val"]:
        report(0, eval_model())

    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    mods = tuple(cfg.modalities)
    train_pairs = pairs(mods, anchor="stars" if cfg.loss_pairs == "stars_anchor" else None)
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        if sampler is not None:
            sampler.set_epoch(epoch)
        t0, wait, losses, pair_sum, n = time.time(), 0.0, 0.0, {}, 0
        tw = time.time()
        for i, batch in enumerate(train_loader):
            if i >= steps_per_epoch:
                break
            wait += time.time() - tw
            clouds, mask = to_device(batch, device, mods)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                emb = model(clouds)
            if cfg.control == "shuffle_pairs":
                emb, mask = shuffle_partners(emb, mask, gen, modalities=mods)
            loss, pair = masked_all_pairs_loss(emb, mask, model.temperature(), modalities=mods, pair_list=train_pairs)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")))
            if zclip is not None:
                thr = zclip.threshold()
                if zclip.update(norm, thr):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), thr)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update()
            step += 1
            losses += float(loss.detach())
            for k, v in pair.items():
                pair_sum[k] = pair_sum.get(k, 0.0) + v
            n += 1
            if should_stop():
                save_latest(epoch)
                log(f"stop signal: saved {latest} at epoch {epoch} (step {step}); exiting for requeue")
                sys.exit(3)
            tw = time.time()
        epoch_s = time.time() - t0
        history["epoch"].append(epoch + 1)
        history["train_loss"].append(losses / max(n, 1))
        history["pair_loss"].append({k: v / max(n, 1) for k, v in pair_sum.items()})
        history["lr"].append(sched.get_last_lr()[0])
        history["temperature"].append(float(model.temperature().detach()))
        history["epoch_s"].append(epoch_s)
        history["data_wait_s"].append(wait)
        gpu_gb = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else float("nan")
        history.setdefault("gpu_peak_gb", []).append(gpu_gb)       # peak since the start of this process
        log(f"epoch {epoch + 1}/{cfg.epochs}: loss {losses / max(n, 1):.3f}, lr {sched.get_last_lr()[0]:.2e}, "
            f"temperature {float(model.temperature().detach()):.3f}, {epoch_s:.1f} s ({wait / max(epoch_s, 1e-9):.0%} waiting "
            f"for data)" + (f", GPU memory peak {gpu_gb:.1f} GB" if device.type == "cuda" else "")
            + (f", {zclip.n_spikes} clipped steps" if zclip is not None else ""))
        if wb is not None:
            wb.log({"train/loss": losses / max(n, 1), "train/lr": sched.get_last_lr()[0], "train/epoch_s": epoch_s,
                    "train/temperature": float(model.temperature().detach()), "train/gpu_peak_gb": gpu_gb,
                    **{f"train/{k}": v / max(n, 1) for k, v in pair_sum.items()}}, step=step)
        if (epoch + 1) % cfg.eval_every == 0 or epoch + 1 == cfg.epochs:
            res = eval_model()
            report(epoch + 1, res)
            if res["r1/mean_no_gas_hi"] > best:
                best = res["r1/mean_no_gas_hi"]
                weights = (ema_model if ema_model is not None else model).state_dict()
                save_checkpoint(out / "best.pt", model_state=weights, epoch=epoch + 1, global_step=step,
                                config=dataclasses.asdict(cfg), extra={"val": res, "feature_stats": run_stats})
        save_latest(epoch + 1)
    (out / "history.json").write_text(json.dumps(history) + "\n")
    log(f"done: best val R@1 without gas-HI {best:.1%}")
    if wb is not None:
        wb.finish()


if __name__ == "__main__":
    main()
