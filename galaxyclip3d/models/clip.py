"""The multi-modal model: one encoder per modality, each followed by a linear projection into the shared space.

Embeddings are L2-normalized. The temperature is fixed (0.07, as in GalaxyCLIP-2D) unless `learn_temperature`, in
which case it is learned as a log-scale, as in CLIP, capped so the logits never exceed 100.

Ablation options: `columns` ({modality: column indices}) feeds the encoders only those columns of each cloud (e.g.
without velocities), and `shared_encoder` (PointNet only) uses one network for all modalities, each with its own first
layer (the modalities carry different values per point) and its own projection head. `point_invariants` appends to
every point the numbers that do not change when its cloud is rotated or mirrored (`invariant_features`): distance from
the centre, speed, radial velocity and tangential speed, or the distance only for an encoder that does not see
velocities. Positions stay the first three columns, where the patch encoder expects them.

`principal_axes` turns every cloud into its own principal axes before its encoder (`principal_frame`), so the encoders
no longer have to learn from the random rotations that orientation does not matter. The sign of each axis is
arbitrary: in training mode one of the 8 sign choices (`FLIPS`) is drawn per cloud, in eval mode the embeddings of all
8 are averaged, which makes them unchanged by any rotation or mirroring of the input whenever the cloud's three axis
lengths differ (where two are equal, the turn within their plane stays arbitrary). With it, `rotation=shared` and
`independent` give the encoders the same input. It adds no parameters, so checkpoints keep their layout.

`learned_frame` (learned canonicalization, Kaba et al., ICML 2023) instead lets a small Vector Neurons network pick
each cloud's frame (`LearnedFrame`): its three output vectors turn and mirror with the cloud, Gram-Schmidt makes them an
orthonormal frame (`gram_schmidt`, no cross product, so a mirrored cloud gets a mirrored frame), and positions and
velocities are expressed in it. The encoder then sees the same numbers however the cloud was turned or mirrored, with
no sign choices to average, and the frame network learns through the contrastive loss with the encoder, so it can use
velocities where the shape is round. One frame network per modality; it reads positions and velocities and their
invariant numbers only, not the physical values (and it needs the velocities: see LearnedFrame). Caveat measured on
the Stage F galaxies (two independent 8,192-point draws of 300 validation galaxies): galaxies are close to symmetric
under x -> -x, so such first-order frames move far more between draws than the principal axes do (untrained network,
median 25 / 104 / 11 degrees for stars / dark matter / gas against principal axes 3-8 / 3 / 2-3 degrees).

The `vn_pointnet` encoder (Vector Neurons) is unchanged by rotations and mirrors by construction, so it takes no
`principal_axes` or `learned_frame`; it is told per modality whether its input starts with one vector (positions) or
two (positions and velocities), from `columns`.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .encoders import PointNetEncoder, VNBlock, invariant_features, make_encoder, mlp


# the 8 ways to choose the signs of three axes: 4 rotations and their 4 mirror images
FLIPS = tuple((sx, sy, sz) for sx in (1.0, -1.0) for sy in (1.0, -1.0) for sz in (1.0, -1.0))


def principal_frame(cloud: torch.Tensor) -> torch.Tensor:
    """(..., N, F) the cloud with its positions (columns 0-2) and velocities (3-5) turned into the principal axes of
    its positions: the eigenvectors of their second-moment tensor about the centre, x along the longest axis and z
    along the shortest. Stars and gas are drawn by mass and dark-matter particles weigh the same, so these are the
    mass-weighted axes. The sign of each axis is arbitrary (see FLIPS); other columns are unchanged, and an all-zero
    (masked) cloud stays all zeros. Computed in float32 and without gradients, since it depends on the data only."""
    with torch.no_grad(), torch.autocast(device_type=cloud.device.type, enabled=False):
        pos = cloud[..., 0:3].float()
        _, axes = torch.linalg.eigh(pos.transpose(-1, -2) @ pos)       # ascending lengths; columns are the axes
        axes = axes.flip(-1)                                            # longest first
        turned = torch.cat([pos @ axes, cloud[..., 3:6].float() @ axes], dim=-1)
    return torch.cat([turned.to(cloud.dtype), cloud[..., 6:]], dim=-1)


def flip_axes(cloud: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """The cloud (..., N, F) with positions and velocities multiplied per axis by signs (..., 3) of +1 or -1."""
    s = torch.cat([signs, signs], dim=-1).to(cloud.dtype).unsqueeze(-2)
    return torch.cat([cloud[..., 0:6] * s, cloud[..., 6:]], dim=-1)


def gram_schmidt(u: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3) orthonormal columns made from the three columns of u in order (modified Gram-Schmidt). With no
    cross product, turning or mirroring the vectors (u -> Q u, Q orthogonal) turns or mirrors the frame the same way.
    Zero vectors give zero columns instead of NaN (a masked cloud)."""
    cols: list[torch.Tensor] = []
    for i in range(3):
        w = u[..., i]
        for e in cols:
            w = w - (w * e).sum(-1, keepdim=True) * e
        cols.append(w / torch.sqrt((w * w).sum(-1, keepdim=True) + 1e-12))
    return torch.stack(cols, dim=-1)


class LearnedFrame(nn.Module):
    """A cloud's frame from a small Vector Neurons network (learned canonicalization, Kaba et al., ICML 2023). The
    network reads each point's position and velocity as vector channels and their invariant numbers (distance,
    speed, radial and tangential velocity) as scalars, through VNBlock layers, a
    softmax-weighted and a plain mean over the points, and a linear map to three vectors, which turn and mirror with
    the cloud; gram_schmidt makes them the frame. forward() expresses positions (columns 0-2) and velocities (3-5) in
    it and leaves the other columns alone. `points` > 0 reads only that many points of each cloud: a random subset
    (shared by the batch) in training mode, evenly spaced ones in eval mode, so evaluation is deterministic and exactly
    as unchanged by turns as with all points. Computed in float32, outside autocast: the frame decides what the encoder
    sees, and its numbers are small. Limitation: every output vector is a weighted sum of the points' positions and
    velocities with weights that ignore orientation, so for a cloud that looks the same after x -> -x (and v -> -v)
    these sums cancel; the frame then follows the cloud's small asymmetries and the noise of the draw."""

    def __init__(self, vectors: int = 2, widths=(16, 32, 64), scalar_widths=(32, 64, 128), points: int = 1024,
                 checkpoint: bool = False):
        super().__init__()
        self.checkpoint = bool(checkpoint)      # recompute each layer in the backward pass instead of storing it
        if vectors != 2:
            raise ValueError(f"the learned frame needs positions and velocities (vectors=2), got {vectors}: with "
                             f"positions alone every output vector is a weighted mean position, so the three come "
                             f"out nearly parallel and the frame is ill-defined")
        if not widths or len(widths) != len(scalar_widths) or min(widths) < 1 or min(scalar_widths) < 1:
            raise ValueError(f"the frame network needs widths and scalar_widths of the same positive length, got "
                             f"{list(widths)}, {list(scalar_widths)}")
        if points < 0 or 0 < points < 3:
            raise ValueError(f"points must be 0 (all) or at least 3, got {points}")
        self.vectors, self.points = vectors, int(points)
        cv, cs = vectors, 4
        self.blocks = nn.ModuleList()
        for wv, ws in zip(widths, scalar_widths):
            self.blocks.append(VNBlock(cv, cs, wv, ws))
            cv, cs = wv, ws
        self.pool_direction = nn.Linear(cv, cv, bias=False)
        self.out = nn.Linear(2 * cv, 3, bias=False)

    def subset(self, cloud: torch.Tensor) -> torch.Tensor:
        n = cloud.shape[-2]
        if not self.points or self.points >= n:
            return cloud
        if self.training:
            idx = torch.randperm(n, device=cloud.device)[:self.points]
        else:
            idx = torch.linspace(0, n - 1, self.points, device=cloud.device).round().long()
        return cloud[..., idx, :]

    def frame(self, cloud: torch.Tensor) -> torch.Tensor:
        """(B, 3, 3) each cloud's frame, orthonormal columns (x, y, z), from clouds (B, N, F)."""
        with torch.autocast(device_type=cloud.device.type, enabled=False):
            x = self.subset(cloud).float()
            b, n, _ = x.shape
            k = 3 * self.vectors
            v = x[..., :k].reshape(b, n, self.vectors, 3).transpose(-1, -2)            # (B, N, 3, vectors)
            s = invariant_features(x, self.vectors == 2)
            for block in self.blocks:
                if self.checkpoint and torch.is_grad_enabled():
                    v, s = torch.utils.checkpoint.checkpoint(block, v, s, use_reentrant=False)
                else:
                    v, s = block(v, s)
            weight = torch.softmax((v * self.pool_direction(v)).sum(dim=-2), dim=1)    # (B, N, C)
            z = torch.cat([torch.einsum("bnc,bnic->bic", weight, v), v.mean(dim=1)], dim=-1)   # (B, 3, 2C)
            return gram_schmidt(self.out(z))

    def forward(self, cloud: torch.Tensor) -> torch.Tensor:
        r = self.frame(cloud)
        with torch.autocast(device_type=cloud.device.type, enabled=False):
            turned = torch.cat([cloud[..., 0:3].float() @ r, cloud[..., 3:6].float() @ r], dim=-1)
        return torch.cat([turned.to(cloud.dtype), cloud[..., 6:]], dim=-1)


class MultiModalCLIP(nn.Module):
    def __init__(self, feature_dims: dict[str, int], encoder: str = "patch", embed_dim: int = 512,
                 encoder_dim: int = 512, temperature: float = 0.07, learn_temperature: bool = False,
                 columns: dict[str, list[int]] | None = None, shared_encoder: bool = False,
                 point_invariants: bool = False, principal_axes: bool = False, learned_frame: bool = False,
                 lf_widths=(16, 32, 64), lf_scalar_widths=(32, 64, 128), lf_points: int = 1024,
                 lf_checkpoint: bool = False, min_temperature: float = 0.01, **encoder_kw):
        super().__init__()
        if not 0.0 < min_temperature <= temperature:
            raise ValueError(f"min_temperature must be in (0, temperature], got {min_temperature} "
                             f"(temperature {temperature})")
        # the temperature's floor, as a cap on the logit scale (CLIP's: 100, i.e. temperature 0.01, the default)
        self.max_logit_scale = math.log(1.0 / min_temperature)
        if encoder == "vn_pointnet" and (principal_axes or learned_frame):
            raise ValueError("principal_axes and learned_frame do nothing for vn_pointnet, which is rotation-proof by "
                             "construction")
        if principal_axes and learned_frame:
            raise ValueError("principal_axes and learned_frame are two ways to pick a frame: choose one")
        self.modalities = list(feature_dims)
        self.principal_axes = bool(principal_axes)
        self.columns = {m: list(columns[m]) for m in feature_dims} if columns is not None else None
        # the frame network reads velocities only where the encoder sees them
        self.frames = (nn.ModuleDict({m: LearnedFrame(1 + (self.columns is None or {3, 4, 5} <= set(self.columns[m])),
                                                      tuple(lf_widths), tuple(lf_scalar_widths), lf_points,
                                                      checkpoint=lf_checkpoint)
                                      for m in feature_dims}) if learned_frame else None)
        # {modality: whether its invariants include the velocity ones}; None = option off (the model is unchanged)
        self.invariants = ({m: self.columns is None or {3, 4, 5} <= set(self.columns[m]) for m in feature_dims}
                           if point_invariants else None)
        in_dims = {m: (len(self.columns[m]) if self.columns is not None else f)
                   + (0 if self.invariants is None else 4 if self.invariants[m] else 1)
                   for m, f in feature_dims.items()}
        if shared_encoder:
            if encoder != "pointnet":
                raise ValueError("shared_encoder is implemented for the pointnet encoder only")
            widths = tuple(encoder_kw.get("pointnet_widths", (64, 128, 256, 512)))
            trunk = PointNetEncoder(widths[0], widths[1:], encoder_dim, encoder_kw.get("dropout", 0.0),
                                    checkpoint=encoder_kw.get("pointnet_checkpoint", False))
            self.encoders = nn.ModuleDict({m: nn.Sequential(mlp([f, widths[0]]), trunk) for m, f in in_dims.items()})
        else:
            vectors = {m: 1 + (self.columns is None or {3, 4, 5} <= set(self.columns[m])) for m in feature_dims}
            if encoder == "vn_pointnet" and self.columns is not None and any(
                    self.columns[m][:3 * vectors[m]] != list(range(3 * vectors[m])) for m in feature_dims):
                raise ValueError("vn_pointnet needs the positions (and velocities) as the first columns")
            self.encoders = nn.ModuleDict({m: make_encoder(encoder, f, encoder_dim, vectors=vectors[m], **encoder_kw)
                                           for m, f in in_dims.items()})
        self.heads = nn.ModuleDict({m: nn.Linear(encoder_dim, embed_dim) for m in feature_dims})
        scale = torch.tensor(math.log(1.0 / temperature))
        if learn_temperature:
            self.logit_scale = nn.Parameter(scale)
        else:
            self.register_buffer("logit_scale", scale)

    def temperature(self) -> torch.Tensor:
        return 1.0 / self.logit_scale.clamp(max=self.max_logit_scale).exp()

    def embed(self, modality: str, cloud: torch.Tensor) -> torch.Tensor:
        if self.frames is not None:
            return self.embed_as_given(modality, self.frames[modality](cloud))
        if not self.principal_axes:
            return self.embed_as_given(modality, cloud)
        cloud = principal_frame(cloud)
        flips = torch.tensor(FLIPS, device=cloud.device)
        if self.training:                                               # one random sign choice per cloud
            pick = torch.randint(len(FLIPS), cloud.shape[:-2], device=cloud.device)
            return self.embed_as_given(modality, flip_axes(cloud, flips[pick]))
        total = sum(self.embed_as_given(modality, flip_axes(cloud, f.expand(*cloud.shape[:-2], 3))) for f in flips)
        return F.normalize(total, dim=-1)                               # the mean over all 8, normalized again

    def embed_as_given(self, modality: str, cloud: torch.Tensor) -> torch.Tensor:
        """The embedding of the cloud in the orientation it comes in."""
        extra = (invariant_features(cloud, velocities=self.invariants[modality])
                 if self.invariants is not None else None)
        if self.columns is not None:
            cloud = cloud[..., self.columns[modality]]
        if extra is not None:
            cloud = torch.cat([cloud, extra.to(cloud.dtype)], dim=-1)
        return F.normalize(self.heads[modality](self.encoders[modality](cloud)).float(), dim=-1)

    def forward(self, clouds: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {m: self.embed(m, clouds[m]) for m in self.modalities if m in clouds}
