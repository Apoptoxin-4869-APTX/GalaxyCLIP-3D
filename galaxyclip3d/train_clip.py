"""Train the multi-modal contrastive model on the point-cloud dataset (one GPU, or several of one node with `gpus`).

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
(default: the same). On tng50-1.pointclouds/complete (six snapshots), val_snapshots=[99] with split_file="index.h5"
validates on the galaxies of the v3 runs, so their recall stays comparable (the default split deals them afresh).

`split_file` names the file in the store that holds the training/validation split. The default, for every run since
2026-12-09, is "splits_descendant.h5" (tools/split_by_descendant.py): every entry in the split of its final
descendant's z = 0 halo, so no galaxy is in training at one snapshot and in validation at another, and whole halos
dealt so that both sets hold the same mix of host mass, stellar mass, star formation, gas, size and snapshot
(DATASET.md, Split by final descendant). split_file="index.h5" uses the store's own split column instead, for stores without that file
(v3); a run that does so on a store with the file logs a warning.

`gpus` > 1 trains data-parallel on that many GPUs of one node: one process per GPU, started here (run_distributed),
which also passes SLURM's SIGUSR1 on to them. `batch_size` stays the whole batch: each GPU draws batch_size / gpus
galaxies (a DistributedSampler shares out every epoch), the embeddings of all GPUs are gathered with their gradients,
and every GPU computes the loss over the whole batch, so each galaxy is contrasted with all batch_size and the
parameters get exactly the gradient one GPU would compute for the whole batch (up to floating point). `workers` is per
GPU. Validation, checkpoints, history and W&B are the first GPU's.

`queue_size` > 0 adds GalaxyCLIP-2D's memory queue (MoCo / XBM style, no momentum encoder; queue.GalaxyQueue): the
embeddings of the last K training galaxies, detached, join every pair's InfoNCE as extra negatives, so each galaxy is
contrasted with batch_size + K candidates while its positive stays its in-batch partner (training loss only). K is 0
before `queue_start_epoch` (as logged), then `queue_size`, plus `queue_ramp_step` every `queue_ramp_every` epochs, at
most `queue_max` (queue_rows). A galaxy's own earlier embedding is never its negative, and with `queue_mask_twins`
neither are those of its other snapshots. The queue is not checkpointed: after a resume it refills within K /
batch_size steps. In 2D, switching it on at full size collapsed retrieval (K >= 512 at once); growing it survived.
One GPU only for now. Summed over batch_size - 1 + K negatives, the loss grows like ln(batch_size + K) for a fixed
model, and once K is large every galaxy counts about as much, whether the model already matches it or not;
`queue_normalize_negatives` weights each galaxy's negatives by its batch negatives over all its valid ones, so they
weigh as much together as the batch's own (multimodal.queued_info_nce_loss; close to SogCLR's global contrastive
loss, Yuan et al. 2022). The positive keeps its weight and the hardest negatives of the whole pool still lead.

`queue_momentum` > 0 fills the queue from a momentum copy of the model instead (MoCo, He et al. 2020; ALBEF, Li et al.
2021): an exponential moving average of the weights with that decay (training.ModelEMA, updated after every optimizer
step) embeds each batch again, without gradients, and those embeddings are queued. The queued negatives then come from
a slowly changing encoder, not from the live one as it was a step or two before, which MoCo found fails to train
(momentum 0). Every queue run without it collapsed once the queue held more than one batch (f16, f17, f19, f20, g10).
The copy is checkpointed; the epoch line gives the mean cosine between the live and the momentum embedding of the
batch's galaxies (how far the copy lags).

`min_temperature` is the floor of the temperature (CLIP caps the logit scale at 100, i.e. 0.01, the default). With a
queue the learned temperature reached 0.01 by epoch ~37 (f17, g10), against ~300 without one (g05).

`sogclr` replaces the queue with SogCLR's per-galaxy running normalizers (Yuan et al. 2022; for CLIP, FastCLIP, Wei et
al. 2024). The loss becomes the global one, every galaxy contrasted with all |S| = N - 1 other training galaxies:
log(1 + |S| g_i), g_i the mean over them of exp((s_ij - s_ii) / temperature), with gradient grad g_i / (1/|S| + g_i).
The batch estimates g_i (its mean over the batch's negatives) and grad g_i; the denominator uses u_i, the galaxy's
moving average of the batch estimates, u_i <- (1 - sogclr_gamma) u_i + sogclr_gamma g^_i, one per galaxy and loss
direction (queue.SogCLRState, checkpointed; multimodal.sogclr_info_nce_loss). No old embedding is used, only these
scalars. Against the batch's own InfoNCE the positive weighs 1/|S| instead of 1/(batch_size - 1), so a galaxy the
batch already matches keeps its push; with sogclr_gamma = 1 and |S| = batch_size - 1 the gradient is exactly the plain
InfoNCE's. The logged loss stays the batch's plain InfoNCE, comparable with the other runs. One GPU, no queue.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .dataset import DM_APERTURES, MassBalancedSampler, PointCloudDataset
from .models import MultiModalCLIP
from .multimodal import MODALITIES, masked_all_pairs_loss, masked_recall, pairs, shuffle_partners
from .pointclouds.config import FULL
from .pointclouds.sampling import INPUTS, cloud_features, input_columns
from .queue import GalaxyQueue, SogCLRState
from .training import ModelEMA, ZClipState
from .utils import install_requeue_handler, load_checkpoint, save_checkpoint, should_stop, stable_wandb_id


LEAK_FREE_SPLIT = "splits_descendant.h5"         # the default split (tools/split_by_descendant.py, since Stage G)
INDEX_SPLIT = "index.h5"                         # the store's own split column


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
    split_file: str = LEAK_FREE_SPLIT         # the split: this file in the store (no galaxy in both training and
                                              # validation at any snapshot); "index.h5" = the store's own split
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
    encoder: str = "patch"                   # patch (= pointmae) | pointnet | pointnet2 | pointnext | vn_pointnet
    width: int = 384
    depth: int = 6
    heads: int = 6
    patches: int = 128
    patch_size: int = 32
    patch_centres: str = "fps"                # fps | radial (centres picked in radially equalised positions)
    patch_checkpoint: bool = False            # patch / pointmae: recompute the per-patch PointNet in the backward pass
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
    min_temperature: float = 0.01             # floor of the temperature (CLIP's logit-scale cap of 100 = 0.01)
    loss_pairs: str = "all"                  # all | stars_anchor (train only the 3 stars-X pairs; val keeps all 12)
    # optimisation
    batch_size: int = 256                     # the whole (contrastive) batch, shared out over the GPUs
    gpus: int = 1                             # > 1: data-parallel on that many GPUs of one node (see the docstring)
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
    # memory queue of extra negatives (see the docstring; queue_rows gives the size per epoch)
    queue_size: int = 0                       # galaxies queued in the first queue epoch (0 = no queue)
    queue_start_epoch: int = 1                # first epoch with the queue, as logged (1 = the first epoch)
    queue_ramp_step: int = 0                  # galaxies added every queue_ramp_every epochs after that
    queue_ramp_every: int = 1
    queue_max: int = 0                        # most galaxies queued (0 = no cap)
    queue_mask_twins: bool = False            # also keep a galaxy's other snapshots out of its queued negatives
    queue_normalize_negatives: bool = False   # negatives weigh as much together as the batch's own (see the docstring)
    queue_momentum: float = 0.0               # > 0: a momentum (EMA) copy of the model with this decay fills the queue
    # SogCLR: per-galaxy running normalizers instead of a queue (see the docstring)
    sogclr: bool = False
    sogclr_gamma: float = 0.9                 # weight of each new batch estimate in a galaxy's running average
    # evaluation and logging
    eval_every: int = 5
    ks: list = field(default_factory=lambda: [1, 5, 10])
    mass_bin_dex: float = 0.5                 # bin width for mass-matched retrieval (0 = off)
    max_steps_per_epoch: int = 0              # > 0 only for smoke tests
    max_val_galaxies: int = 0                 # > 0 only for smoke tests: validate on the first N galaxies
    wandb: bool = False
    wandb_project: str = "galaxyclip3d"

    def __post_init__(self):
        if not isinstance(self.split_file, str):
            raise SystemExit(f"split_file must be a file name in the store, got {self.split_file!r}")
        self.split_file = self.split_file or INDEX_SPLIT
        for k, ok in (("inputs", INPUTS), ("loss_pairs", ("all", "stars_anchor")), ("patch_centres", ("fps", "radial")),
                      ("dm_aperture", DM_APERTURES),
                      ("encoder", ("patch", "pointmae", "pointnet", "pointnet2", "pointnext", "vn_pointnet")),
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
        if self.patch_checkpoint and self.encoder not in ("patch", "pointmae"):
            raise SystemExit("patch_checkpoint needs encoder=patch (or pointmae)")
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
        if self.gpus < 1 or self.batch_size % self.gpus:
            raise SystemExit(f"gpus must be at least 1 and divide batch_size (the whole batch), got gpus {self.gpus}, "
                             f"batch_size {self.batch_size}")
        if self.gpus > 1 and (self.sampler != "uniform" or self.control != "none"):
            raise SystemExit("gpus > 1 needs sampler=uniform and control=none")
        if self.max_val_galaxies < 0:
            raise SystemExit(f"max_val_galaxies must be 0 (all) or positive, got {self.max_val_galaxies}")
        if min(self.queue_size, self.queue_ramp_step, self.queue_max) < 0 or self.queue_start_epoch < 1 \
                or self.queue_ramp_every < 1:
            raise SystemExit(f"queue_size, queue_ramp_step and queue_max must be >= 0, queue_start_epoch and "
                             f"queue_ramp_every >= 1, got {self.queue_size}, {self.queue_ramp_step}, {self.queue_max}, "
                             f"{self.queue_start_epoch}, {self.queue_ramp_every}")
        if self.queue_size and (self.gpus > 1 or self.control != "none"):
            raise SystemExit("the memory queue is for one GPU with control=none (not implemented with gpus > 1)")
        if self.queue_normalize_negatives and not self.queue_size:
            raise SystemExit("queue_normalize_negatives weights the memory queue's negatives: it needs queue_size > 0")
        if not 0.0 <= self.queue_momentum < 1.0:
            raise SystemExit(f"queue_momentum must be in [0, 1) (0 = off), got {self.queue_momentum}")
        if self.queue_momentum and not self.queue_size:
            raise SystemExit("queue_momentum fills the memory queue: it needs queue_size > 0")
        if not 0.0 < self.min_temperature <= self.temperature:
            raise SystemExit(f"min_temperature must be in (0, temperature], got {self.min_temperature} "
                             f"(temperature {self.temperature})")
        if self.sogclr and (self.queue_size or self.gpus > 1 or self.control != "none"):
            raise SystemExit("sogclr replaces the memory queue and is for one GPU with control=none")
        if not 0.0 < self.sogclr_gamma <= 1.0:
            raise SystemExit(f"sogclr_gamma must be in (0, 1], got {self.sogclr_gamma}")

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
                          vn_checkpoint=cfg.vn_checkpoint, pointnet_checkpoint=cfg.pointnet_checkpoint,
                          patch_checkpoint=cfg.patch_checkpoint, min_temperature=cfg.min_temperature)


def split_source(cfg: TrainConfig) -> str:
    """The split file the datasets read, always by name: "index.h5" is the store's own split column (a dataset given no
    name would read the store's splits_descendant.h5 whenever it has one)."""
    return cfg.split_file


def split_warning(cfg: TrainConfig) -> str | None:
    """A warning when the run uses index.h5's split although the store has LEAK_FREE_SPLIT, the default split, in
    which no galaxy is in training at one snapshot and in validation at another."""
    if cfg.split_file != INDEX_SPLIT or not (Path(cfg.data) / LEAK_FREE_SPLIT).exists():
        return None
    return (f"warning: this run uses index.h5's split, although {cfg.data} has {LEAK_FREE_SPLIT}, the default split "
            f"in which no galaxy is in training at one snapshot and in validation at another (DATASET.md)")


def build_datasets(cfg: TrainConfig, stats: dict | None = None):
    """(train, val) datasets of the run's settings. Validation is standardized with the training set's statistics:
    `stats` when given, else those the training set loads (a derived store's file) or computes (a raw store)."""
    kw = dict(radius=cfg.radius, snapshots=cfg.snapshots, gas_required=cfg.gas_required, rotation=cfg.rotation,
              mirror=cfg.mirror, budget=cfg.points or None, common_radii=cfg.common_radii, dm_aperture=cfg.dm_aperture,
              rvmax_subset=cfg.rvmax_subset, min_particles=cfg.min_particles or None, modalities=cfg.modalities,
              size_input=cfg.size_input, positions=cfg.positions, velocities=cfg.velocities,
              position_unit_kpc=cfg.position_unit_kpc, velocity_unit_kms=cfg.velocity_unit_kms,
              repeat_points=cfg.repeat_points, split_file=split_source(cfg))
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


def queue_rows(cfg: TrainConfig, epoch: int) -> int:
    """Galaxies the memory queue holds during `epoch` (as logged: 1 = the first epoch): none before queue_start_epoch,
    then queue_size, plus queue_ramp_step every queue_ramp_every epochs, at most queue_max (when > 0)."""
    if cfg.queue_size <= 0 or epoch < cfg.queue_start_epoch:
        return 0
    k = cfg.queue_size + (epoch - cfg.queue_start_epoch) // cfg.queue_ramp_every * cfg.queue_ramp_step
    return min(k, cfg.queue_max) if cfg.queue_max > 0 else k


def galaxy_ids(batch: dict, device) -> tuple[torch.Tensor, torch.Tensor]:
    """(galaxy ids, lineages) of a batch for the memory queue: (snapshot, subhalo) packed into one integer, and the
    z=0 descendant that a galaxy's snapshots share (-1 = unknown)."""
    if not all(k in batch for k in ("snapshot", "subhalo", "z0_subhalo")):
        raise SystemExit("the memory queue needs snapshot, subhalo and z0_subhalo in every batch")
    ids = batch["snapshot"].long() * 2**32 + batch["subhalo"].long()
    return ids.to(device, non_blocking=True), batch["z0_subhalo"].long().to(device, non_blocking=True)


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


class _GatherWithGrad(torch.autograd.Function):
    """All-gather equal-sized shards along dim 0, in rank order, keeping the gradient path. Every rank computes the
    same loss over the whole batch, so the backward sums the ranks' gradients for the whole batch (all_reduce) and
    hands each rank the rows of its own shard; with DDP's averaging of the parameter gradients this is exactly the
    gradient of one whole-batch loss, for the encoders and for the temperature alike."""

    @staticmethod
    def forward(ctx, x, group):
        world, rank = dist.get_world_size(group), dist.get_rank(group)
        parts = [torch.empty_like(x) for _ in range(world)]
        dist.all_gather(parts, x.contiguous(), group=group)
        ctx.group, ctx.rows = group, (rank * x.shape[0], (rank + 1) * x.shape[0])
        return torch.cat(parts)

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous().clone()
        dist.all_reduce(grad, group=ctx.group)
        return grad[ctx.rows[0]:ctx.rows[1]], None


def _gather_batch(emb: dict[str, torch.Tensor], mask: torch.Tensor, group) -> tuple[dict[str, torch.Tensor],
                                                                                     torch.Tensor]:
    """The whole batch from every GPU's share: the embeddings with their gradient path, the modality mask without."""
    parts = [torch.empty_like(mask, dtype=torch.uint8) for _ in range(dist.get_world_size(group))]
    dist.all_gather(parts, mask.to(torch.uint8).contiguous(), group=group)
    return {m: _GatherWithGrad.apply(e, group) for m, e in emb.items()}, torch.cat(parts).bool()


class _WithTemperature(torch.nn.Module):
    """The model's embeddings and its temperature from one forward call, so that DDP sees every parameter the loss
    uses. The temperature is computed outside autocast, as in the one-GPU loop."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, clouds):
        emb = self.model(clouds)
        with torch.autocast(self.model.logit_scale.device.type, enabled=False):
            return emb, self.model.temperature()


def _distributed_entry(rank: int, cfg_dict: dict, port: int) -> None:
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(cfg_dict["gpus"]))  # utils' rank checks
    train(TrainConfig(**cfg_dict), rank, cfg_dict["gpus"], port)


def run_distributed(cfg: TrainConfig) -> None:
    """Start one training process per GPU and pass SLURM's stop signal (SIGUSR1) on to them; exit with code 3 when
    they stopped for a requeue, as the one-process run does."""
    import importlib
    import signal
    import socket

    import torch.multiprocessing as mp
    if torch.cuda.is_available() and torch.cuda.device_count() < cfg.gpus:
        raise SystemExit(f"gpus={cfg.gpus}, but this job sees {torch.cuda.device_count()} GPU(s)")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    stopped, procs = [], []

    def pass_on(signum, frame):
        stopped.append(signum)
        log("SIGUSR1: passing it on to the training processes")
        for p in (procs[0].processes if procs else []):
            if p.is_alive():
                os.kill(p.pid, signum)

    signal.signal(signal.SIGUSR1, pass_on)
    entry = importlib.import_module("galaxyclip3d.train_clip")._distributed_entry     # importable in the children
    procs.append(mp.start_processes(entry, args=(dataclasses.asdict(cfg), port), nprocs=cfg.gpus, join=False,
                                    start_method="spawn"))
    while not procs[0].join():
        pass
    if stopped:
        sys.exit(3)


def _write_text_atomic(path: Path, text: str) -> None:
    """Replace a file that other training processes may be reading at that moment: they see the old or the new
    content, never the emptied file that Path.write_text leaves while it writes (which crashed f15's first start)."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def train(cfg: TrainConfig, rank: int = 0, world: int = 1, port: int = 0) -> None:
    """One training process: the whole run on one GPU (world 1), or one GPU's share of it (run_distributed)."""
    install_requeue_handler()
    main_rank = rank == 0
    say = log if main_rank else (lambda msg: None)
    gather_group = None
    if world > 1:
        from datetime import timedelta
        if torch.cuda.is_available():
            torch.cuda.set_device(rank)
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend, init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                                timeout=timedelta(minutes=60))
        gather_group = dist.new_group(backend=backend)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if main_rank:
        (out / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=1) + "\n")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed % 2**32)
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{rank}" if world > 1 else "cuda")
    else:
        device = torch.device("cpu")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(cfg.amp) if device.type == "cuda" else None
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    stats_path = out / "feature_stats.json"         # the run's standardization statistics (kept on resume)
    if (out / "latest.pt").exists() and stats_path.exists():
        stats = json.loads(stats_path.read_text())
    else:
        stats = json.loads(Path(cfg.feature_stats).read_text()) if cfg.feature_stats else None
    if world > 1 and stats is None:                 # the first GPU computes them, the others read its file
        if main_rank:
            train_ds, val_ds = build_datasets(cfg, None)
            _write_text_atomic(stats_path, json.dumps(getattr(train_ds, "stats", None), indent=1) + "\n")
        dist.barrier()
        if not main_rank:
            train_ds, val_ds = build_datasets(cfg, json.loads(stats_path.read_text()))
    else:
        train_ds, val_ds = build_datasets(cfg, stats)
    run_stats = getattr(train_ds, "stats", None)
    if run_stats is not None and main_rank:         # atomic: the other GPUs may still be reading the file
        _write_text_atomic(stats_path, json.dumps(run_stats, indent=1) + "\n")
    if cfg.max_val_galaxies:
        val_ds = torch.utils.data.Subset(val_ds, range(min(cfg.max_val_galaxies, len(val_ds))))
    per_gpu = cfg.batch_size // world
    loader_kw = dict(num_workers=cfg.workers, pin_memory=device.type == "cuda",
                     persistent_workers=cfg.workers > 0)
    if world > 1:
        sampler = torch.utils.data.distributed.DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True,
                                                                  seed=cfg.seed, drop_last=True)
        train_loader = torch.utils.data.DataLoader(train_ds, per_gpu, sampler=sampler, drop_last=True, **loader_kw)
    elif cfg.sampler == "mass_balanced":
        sampler = MassBalancedSampler(train_ds, seed=cfg.seed)
        train_loader = torch.utils.data.DataLoader(train_ds, cfg.batch_size, sampler=sampler, drop_last=True,
                                                   **loader_kw)
    else:
        sampler = None
        train_loader = torch.utils.data.DataLoader(train_ds, cfg.batch_size, shuffle=True, drop_last=True,
                                                   generator=torch.Generator().manual_seed(cfg.seed), **loader_kw)
    val_loader = torch.utils.data.DataLoader(val_ds, per_gpu, shuffle=False, **loader_kw) if main_rank else None
    steps_per_epoch = len(train_loader) if not cfg.max_steps_per_epoch else min(len(train_loader),
                                                                                cfg.max_steps_per_epoch)

    model = build_model(cfg).to(device)
    ema_model = build_model(cfg).to(device) if cfg.ema_decay > 0 else None
    ema = ModelEMA(model, ema_model, cfg.ema_decay) if ema_model is not None else None
    # queue_momentum: the queue's slowly moving copy of the model (MoCo / ALBEF); sogclr: per-galaxy normalizers
    mom_model = build_model(cfg).to(device) if cfg.queue_momentum > 0 else None
    mom = ModelEMA(model, mom_model, cfg.queue_momentum) if mom_model is not None else None
    sogclr = SogCLRState(cfg.sogclr_gamma, len(train_ds) - 1) if cfg.sogclr else None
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
        if mom is not None and ck.get("queue_momentum"):
            mom.load_state_dict(ck["queue_momentum"])
        if sogclr is not None and ck.get("sogclr"):
            sogclr.load_state_dict(ck["sogclr"], device)
        if zclip is not None and ck.get("zclip"):
            zclip.__dict__.update(ck["zclip"])
        start_epoch, step, history, best = ck["epoch"], ck["global_step"], ck["history"], ck.get("best", -1.0)
        say(f"resumed from {latest} at epoch {start_epoch}")
    net = None
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel
        net = DistributedDataParallel(_WithTemperature(model), device_ids=[rank] if device.type == "cuda" else None,
                                      broadcast_buffers=False)

    wb = None
    if cfg.wandb and main_rank:
        try:
            import wandb
            wb = wandb.init(project=cfg.wandb_project, name=cfg.run_name, id=stable_wandb_id(cfg.run_name, str(out)),
                            resume="allow", config=dataclasses.asdict(cfg), dir=str(out))
        except Exception as e:                                            # noqa: BLE001
            log(f"W&B unavailable ({e}); logging to history.json only")
    defaults = {f.name: f.default_factory() if f.default is dataclasses.MISSING else f.default
                for f in dataclasses.fields(TrainConfig)}
    say(f"{cfg.encoder} encoders, {n_params / 1e6:.1f} M parameters, on {device}"
        + (f" and {world - 1} more GPU(s) ({per_gpu} galaxies each per step)" if world > 1 else "")
        + f"; train {len(train_ds):,} galaxies ({steps_per_epoch} steps of {cfg.batch_size}), val {len(val_ds):,}; "
        f"rotation {cfg.rotation}{' + mirror' if cfg.mirror else ''}; control {cfg.control}" +
        "".join(f"; {k} {getattr(cfg, k)}" for k in ("radius", "size_input", "positions", "velocities",
                                                     "position_unit_kpc", "velocity_unit_kms", "points", "repeat_points",
                                                     "min_particles", "modalities",
                                                     "common_radii", "inputs", "drop_inputs",
                                                     "point_invariants", "principal_axes", "learned_frame",
                                                     "lf_widths", "lf_scalar_widths", "lf_points", "lf_checkpoint",
                                                     "patch_centres", "patch_checkpoint",
                                                     "shared_encoder", "loss_pairs", "dm_aperture", "rvmax_subset",
                                                     "sa_centres", "sa_neighbours", "sa_widths", "sa_sampling",
                                                     "nx_width", "nx_centres", "nx_neighbours", "nx_widths",
                                                     "nx_blocks", "nx_expansion", "vn_widths", "vn_scalar_widths",
                                                     "vn_checkpoint", "pointnet_checkpoint", "snapshots",
                                                     "val_snapshots", "gpus", "max_val_galaxies", "queue_size",
                                                     "queue_start_epoch", "queue_ramp_step", "queue_ramp_every",
                                                     "queue_max", "queue_mask_twins", "queue_normalize_negatives",
                                                     "queue_momentum", "min_temperature", "sogclr", "sogclr_gamma")
                if getattr(cfg, k) != defaults[k]))
    say(f"split: {cfg.split_file}")
    if split_warning(cfg):
        say(split_warning(cfg))

    def eval_model():
        return evaluate(ema_model if ema_model is not None else model, val_loader, device, cfg, amp_dtype)

    def save_latest(epoch):
        save_checkpoint(latest, model_state=model.state_dict(), optimizer_state=opt.state_dict(),
                        scheduler_state=sched.state_dict(), scaler_state=scaler.state_dict(), epoch=epoch,
                        global_step=step, history=history, config=dataclasses.asdict(cfg),
                        extra={"best": best, "ema": ema.state_dict() if ema is not None else None,
                               "queue_momentum": mom.state_dict() if mom is not None else None,
                               "sogclr": sogclr.state_dict() if sogclr is not None else None,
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
        if main_rank:
            report(0, eval_model())
        if world > 1:
            dist.barrier()

    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    mods = tuple(cfg.modalities)
    train_pairs = pairs(mods, anchor="stars" if cfg.loss_pairs == "stars_anchor" else None)
    queue = GalaxyQueue(mods) if cfg.queue_size > 0 else None
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        if sampler is not None:
            sampler.set_epoch(epoch)
        if queue is not None:
            queue.resize(queue_rows(cfg, epoch + 1))
        t0, wait, losses, pair_sum, n = time.time(), 0.0, 0.0, {}, 0
        mom_cos, mom_n = 0.0, 0                  # live vs momentum embeddings of the queued galaxies (queue_momentum)
        tw = time.time()
        for i, batch in enumerate(train_loader):
            if i >= steps_per_epoch:
                break
            wait += time.time() - tw
            clouds, mask = to_device(batch, device, mods)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                if net is not None:
                    emb, temp = net(clouds)
                else:
                    emb = model(clouds)
            if net is not None:
                emb, mask = _gather_batch(emb, mask, gather_group)
            else:
                temp = model.temperature()
            if cfg.control == "shuffle_pairs":
                emb, mask = shuffle_partners(emb, mask, gen, modalities=mods)
            if queue is not None and queue.size:
                ids, lineage = galaxy_ids(batch, device)
                loss, pair = masked_all_pairs_loss(emb, mask, temp, modalities=mods, pair_list=train_pairs,
                                                   queue=queue.negatives(), ids=ids, lineage=lineage,
                                                   mask_twins=cfg.queue_mask_twins,
                                                   normalize_negatives=cfg.queue_normalize_negatives)
                pushed = emb
                if mom is not None:                      # the momentum copy embeds the batch again for the queue
                    with torch.no_grad(), torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                        pushed = mom.model(clouds)
                    with torch.no_grad():
                        cos = [(emb[m][mask[:, j]].detach() * pushed[m][mask[:, j]]).sum(-1)
                               for j, m in enumerate(mods)]
                        mom_cos += float(torch.cat(cos).mean())
                        mom_n += 1
                queue.push(pushed, mask, ids, lineage)   # after reading it: a batch is never its own negative
            elif sogclr is not None:
                ids, _ = galaxy_ids(batch, device)
                loss, pair = masked_all_pairs_loss(emb, mask, temp, modalities=mods, pair_list=train_pairs, ids=ids,
                                                   sogclr=sogclr)
            else:
                loss, pair = masked_all_pairs_loss(emb, mask, temp, modalities=mods, pair_list=train_pairs)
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
            if mom is not None:
                mom.update()
            step += 1
            losses += float(loss.detach())
            for k, v in pair.items():
                pair_sum[k] = pair_sum.get(k, 0.0) + v
            n += 1
            stop = should_stop()
            if world > 1:                          # every GPU stops at the same step
                flag = torch.tensor([float(stop)], device=device)
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                stop = bool(flag.item())
            if stop:
                if main_rank:
                    save_latest(epoch)
                say(f"stop signal: saved {latest} at epoch {epoch} (step {step}); exiting for requeue")
                if world > 1:
                    dist.barrier()
                    dist.destroy_process_group()
                    return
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
        if world > 1 and device.type == "cuda":    # the largest peak of the GPUs
            peak = torch.tensor([gpu_gb], device=device)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            gpu_gb = float(peak.item())
        history.setdefault("gpu_peak_gb", []).append(gpu_gb)       # peak since the start of this process
        if queue is not None:
            history.setdefault("queue", []).append(queue.size)
        if mom is not None:
            history.setdefault("momentum_cosine", []).append(mom_cos / mom_n if mom_n else float("nan"))
        say(f"epoch {epoch + 1}/{cfg.epochs}: loss {losses / max(n, 1):.3f}, lr {sched.get_last_lr()[0]:.2e}, "
            f"temperature {float(model.temperature().detach()):.3f}, {epoch_s:.1f} s ({wait / max(epoch_s, 1e-9):.0%} waiting "
            f"for data)" + (f", GPU memory peak {gpu_gb:.1f} GB" if device.type == "cuda" else "")
            + (f", {zclip.n_spikes} clipped steps" if zclip is not None else "")
            + (f", queue {queue.size:,} (effective batch {cfg.batch_size + queue.size:,})" if queue is not None else "")
            + (f", live-momentum cosine {mom_cos / mom_n:.3f}" if mom_n else ""))
        if wb is not None:
            wb.log({"train/loss": losses / max(n, 1), "train/lr": sched.get_last_lr()[0], "train/epoch_s": epoch_s,
                    "train/temperature": float(model.temperature().detach()), "train/gpu_peak_gb": gpu_gb,
                    **({"train/queue": queue.size} if queue is not None else {}),
                    **({"train/momentum_cosine": mom_cos / mom_n} if mom_n else {}),
                    **{f"train/{k}": v / max(n, 1) for k, v in pair_sum.items()}}, step=step)
        diverged = not math.isfinite(losses / max(n, 1))      # NaN weights never recover: stop, don't burn the GPU
        if world > 1:                                          # all GPUs stop together (no one left at a barrier)
            flag = torch.tensor([float(diverged)], device=device)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            diverged = bool(flag.item())
        if diverged:
            if main_rank:
                (out / "history.json").write_text(json.dumps(history) + "\n")
            if world > 1:
                dist.destroy_process_group()
            raise SystemExit(f"epoch {epoch + 1}: training loss {losses / max(n, 1)}, the weights are no longer finite; "
                             f"stopped (latest.pt and best.pt keep earlier epochs)")
        if (epoch + 1) % cfg.eval_every == 0 or epoch + 1 == cfg.epochs:
            if main_rank:
                res = eval_model()
                report(epoch + 1, res)
                if res["r1/mean_no_gas_hi"] > best:
                    best = res["r1/mean_no_gas_hi"]
                    weights = (ema_model if ema_model is not None else model).state_dict()
                    save_checkpoint(out / "best.pt", model_state=weights, epoch=epoch + 1, global_step=step,
                                    config=dataclasses.asdict(cfg), extra={"val": res, "feature_stats": run_stats})
            if world > 1:
                dist.barrier()
        if main_rank:
            save_latest(epoch + 1)
    if main_rank:
        (out / "history.json").write_text(json.dumps(history) + "\n")
    say(f"done: best val R@1 without gas-HI {best:.1%}")
    if wb is not None:
        wb.finish()
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def _squeue(*args: str) -> str:
    return subprocess.run(["squeue", "-h", *args], capture_output=True, text=True, timeout=60, check=True).stdout


def _twin_job(cfg: TrainConfig) -> tuple[str, str] | None:
    """(job id, user) when this is a SLURM job named after the run: only such jobs have twins (jobs left at the submit
    script's default name, clip3d, never count as twins of each other)."""
    jid, name, user = (os.environ.get(k, "") for k in ("SLURM_JOB_ID", "SLURM_JOB_NAME", "USER"))
    return (jid, user) if jid and user and name == cfg.run_name else None


def running_twin(cfg: TrainConfig) -> str | None:
    """Twins are submissions of one run to different nodes under the run's name (g01 and g02 wait for a trinity H200
    and also run on two of sacramento's 40 GB A100s with gpus=2). They share out_dir, so only one may train at a time:
    the id of a RUNNING twin that started before this job (or in the same second with a lower id), else None. This is
    RUN_ONCE's rule (slurm/train_clip.submit), checked again here because jobs submitted without RUN_ONCE run this code
    too. None outside SLURM, for jobs not named after the run, and when squeue fails."""
    me = _twin_job(cfg)
    if me is None:
        return None
    jid, user = me
    try:
        mine = _squeue("-j", jid, "-o", "%S").strip()
        for line in _squeue("-u", user, "-n", cfg.run_name, "-t", "RUNNING", "-o", "%A %S").splitlines():
            other, start = line.split()
            if other != jid and (start < mine or (start == mine and int(other) < int(jid))):
                return other
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        log(f"[twin] could not look for a running twin ({e}); training")
    return None


def cancel_pending_twins(cfg: TrainConfig) -> list[str]:
    """After the run finished: cancel its pending twins, which would otherwise start later, copy the data and find
    nothing left to train. Returns the cancelled job ids."""
    me = _twin_job(cfg)
    if me is None:
        return []
    jid, user = me
    try:
        ids = [j for j in _squeue("-u", user, "-n", cfg.run_name, "-t", "PENDING", "-o", "%A").split() if j != jid]
        if ids:
            subprocess.run(["scancel", *ids], capture_output=True, text=True, timeout=60, check=True)
            log(f"[twin] run finished: cancelled its pending twin job(s) {' '.join(ids)}")
        return ids
    except (OSError, subprocess.SubprocessError) as e:
        log(f"[twin] could not cancel the run's pending twins ({e})")
        return []


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    cfg = TrainConfig.from_file(args.config, args.set)
    twin = running_twin(cfg)
    if twin:                                     # the twin goes on with the run; this job waits for its next turn
        jid = os.environ["SLURM_JOB_ID"]
        log(f"[twin] job {twin} already trains {cfg.run_name}: job {jid} goes back to the queue")
        r = subprocess.run(["scontrol", "requeue", jid], capture_output=True, text=True, timeout=60)
        if r.returncode:
            log(f"[twin] requeue failed ({(r.stderr or r.stdout).strip()}); this job ends here without training")
        raise SystemExit(3)
    if cfg.gpus > 1:
        run_distributed(cfg)
    else:
        train(cfg)
    cancel_pending_twins(cfg)                    # only reached when the run finished (a stop for requeue exits 3)


if __name__ == "__main__":
    main()
