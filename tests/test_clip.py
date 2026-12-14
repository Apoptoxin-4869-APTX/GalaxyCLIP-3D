"""Tests of the contrastive training code: orientation, masked loss and recall, encoders, a short training run on a
small synthetic dataset (CPU, a few seconds), and the helpers that score finished runs and fit linear probes. Needs
torch and h5py.

Run: PYTHONPATH=pylibs:. python -s tests/test_clip.py
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from galaxyclip3d import train_clip                                                    # noqa: E402
from galaxyclip3d.losses import info_nce_loss                                          # noqa: E402
from galaxyclip3d.models import MultiModalCLIP, farthest_point_sample                  # noqa: E402
from galaxyclip3d.models.clip import FLIPS, flip_axes, invariant_features, principal_frame  # noqa: E402
from galaxyclip3d.models.encoders import radial_equalise                               # noqa: E402
from galaxyclip3d.multimodal import MODALITIES, masked_all_pairs_loss, masked_recall, pairs, shuffle_partners  # noqa
from galaxyclip3d.pointclouds.sampling import FEATURES, input_columns, orient          # noqa: E402
from galaxyclip3d.utils import load_checkpoint                                         # noqa: E402

torch.manual_seed(0)
RNG = np.random.default_rng(0)
DIMS = {m: len(FEATURES[m]) for m in MODALITIES}

# ---------------------------------------------------------------- orientation
clouds = {m: RNG.normal(size=(300, d)).astype(np.float32) for m, d in DIMS.items()}
clouds["gas"][:] = 0                                                   # a masked modality stays all zeros
turned = orient(clouds, np.random.default_rng(1), "independent", mirror=True)
for m in MODALITIES:
    a, b = clouds[m], turned[m]
    assert np.allclose(np.linalg.norm(a[:, :3], axis=1), np.linalg.norm(b[:, :3], axis=1), atol=1e-5)
    assert np.allclose((a[:, :3] * a[:, 3:6]).sum(1), (b[:, :3] * b[:, 3:6]).sum(1), atol=1e-4), "r.v kept"
    assert np.array_equal(a[:, 6:], b[:, 6:]), "scalar features untouched"
assert not turned["gas"].any()
fit = {m: np.linalg.lstsq(clouds[m][:, :3], turned[m][:, :3], rcond=None)[0] for m in ("stars", "dm", "hi")}
assert not np.allclose(fit["stars"], fit["dm"], atol=1e-3), "independent: each modality its own matrix"
shared = orient(clouds, np.random.default_rng(1), "shared")
fit = {m: np.linalg.lstsq(clouds[m][:, :3], shared[m][:, :3], rcond=None)[0] for m in ("stars", "dm", "hi")}
assert np.allclose(fit["stars"], fit["dm"], atol=1e-4) and np.allclose(fit["stars"], fit["hi"], atol=1e-4)
assert all(np.array_equal(orient(clouds, None, "none")[m], clouds[m]) for m in MODALITIES)
again = orient(clouds, np.random.default_rng(1), "independent", mirror=True)
assert all(np.array_equal(again[m], turned[m]) for m in MODALITIES), "seeded orientation is reproducible"
dets = [np.linalg.det(np.linalg.lstsq(clouds["stars"][:, :3], orient(clouds, np.random.default_rng(s))["stars"][:, :3],
                                      rcond=None)[0]) for s in range(40)]
assert min(dets) < -0.99 and max(dets) > 0.99, "mirror gives reflections half of the time"
part = orient({m: clouds[m] for m in ("dm", "hi")}, np.random.default_rng(1), "independent", mirror=True)
assert set(part) == {"dm", "hi"} and all(np.array_equal(part[m], turned[m]) for m in part), \
    "a modality gets the same matrix with or without the others (frozen clouds turn alike in every run)"
print("PASS orientation: lengths and r.v kept, scalars untouched, one matrix per modality (or one shared), "
      "reproducible with a seed, reflections with mirror, empty clouds stay empty, a modality turns the same "
      "whichever others are there")

# ---------------------------------------------------------------- masked loss
B, D = 12, 16
emb = {m: torch.nn.functional.normalize(torch.randn(B, D), dim=1) for m in MODALITIES}
full = torch.ones(B, 4, dtype=torch.bool)
loss, per = masked_all_pairs_loss(emb, full, 0.07)
want = sum(info_nce_loss(emb[a], emb[b], 0.07) for a, b in pairs()) / 6
assert torch.allclose(loss, want) and len(per) == 6, "all present: the 2D all-pairs mean"
mask = full.clone()
mask[:5, 2] = False                                                    # five galaxies without gas
loss1, per1 = masked_all_pairs_loss(emb, mask, 0.07)
emb2 = dict(emb)
emb2["gas"] = emb["gas"].clone()
emb2["gas"][:5] = torch.nn.functional.normalize(torch.randn(5, D), dim=1)
loss2, _ = masked_all_pairs_loss(emb2, mask, 0.07)
assert torch.allclose(loss1, loss2), "masked galaxies do not affect the loss"
rows = ~torch.zeros(B, dtype=torch.bool)
rows[:5] = False
assert abs(per1["stars-gas"] - float(info_nce_loss(emb["stars"][rows], emb["gas"][rows], 0.07))) < 1e-6
mask[:, 3] = False
mask[0, 3] = True                                                      # HI in one galaxy only: its pairs skipped
_, per3 = masked_all_pairs_loss(emb, mask, 0.07)
assert set(per3) == {"stars-dm", "stars-gas", "dm-gas"}
anchor = pairs(anchor="stars")
assert anchor == [("stars", "dm"), ("stars", "gas"), ("stars", "hi")]
la, pa = masked_all_pairs_loss(emb, full, 0.07, pair_list=anchor)
assert set(pa) == {"stars-dm", "stars-gas", "stars-hi"}
assert torch.allclose(la, sum(info_nce_loss(emb[a], emb[b], 0.07) for a, b in anchor) / 3), "stars anchor: 3 pairs"
x = {m: torch.randn(B, D, requires_grad=True) for m in MODALITIES}
l, _ = masked_all_pairs_loss({m: torch.nn.functional.normalize(v, dim=1) for m, v in x.items()}, full, 0.07)
l.backward()
assert all(x[m].grad is not None and x[m].grad.abs().sum() > 0 for m in MODALITIES)
sh, shm = shuffle_partners(emb, full, torch.Generator().manual_seed(0))
assert torch.equal(sh["stars"], emb["stars"]) and not torch.equal(sh["dm"], emb["dm"])
print("PASS masked loss: equals the 2D all-pairs loss when nothing is missing, ignores masked galaxies, skips pairs "
      "without enough galaxies, gradients reach every modality; the shuffle control re-pairs galaxies; a stars anchor "
      "trains only the three stars pairs")

# ---------------------------------------------------------------- masked recall
N = 200
base = torch.nn.functional.normalize(torch.randn(N, 32), dim=1)
perfect = {m: base for m in MODALITIES}
m2 = torch.ones(N, 4, dtype=torch.bool)
m2[:50, 2] = False
r = masked_recall(perfect, m2)
assert r["r1/mean"] == 1.0 and r["gallery/stars->gas"] == 150 and r["gallery/stars->dm"] == 200
assert abs(r["chance/stars->gas"] - 1 / 150) < 1e-9
rand = {m: torch.nn.functional.normalize(torch.randn(N, 32), dim=1) for m in MODALITIES}
r = masked_recall(rand, m2)
assert r["r1/mean"] < 0.05 and r["r10/mean"] < 0.15, r["r1/mean"]
same = {m: torch.ones(N, 8) / 8 ** 0.5 for m in MODALITIES}
assert masked_recall(same, m2)["r1/mean"] == 0.0, "ties count against: a collapsed model scores zero"
nan_emb = {m: torch.full((N, 8), float("nan")) for m in MODALITIES}
assert masked_recall(nan_emb, m2)["r1/mean"] == 0.0, "NaN embeddings score zero (f16's NaN model scored 100%)"
assert masked_recall(nan_emb, m2, groups=torch.arange(N) % 4)["r1/mean"] == 0.0, "also among mass-matched galaxies"
groups = torch.arange(N) % 4
r = masked_recall(rand, m2, groups=groups)
assert abs(r["gallery/stars->dm"] - 50) < 1e-9 and abs(r["chance/stars->dm"] - 0.02) < 1e-9
gh = masked_recall(perfect, m2)
assert "r1/gas->hi" in gh and gh["r1/mean_no_gas_hi"] == 1.0
print("PASS masked recall: perfect embeddings 100%, random near chance, ties and NaN count against, galleries follow "
      "the masks, mass groups shrink the gallery, gas-HI kept out of the second mean")

# ---------------------------------------------------------------- encoders
for kind, extra in (("pointnet", {}), ("patch", {}), ("patch", {"patch_centres": "radial"}),
                    ("pointnet", {"point_invariants": True}), ("patch", {"point_invariants": True}),
                    ("pointnet2", {"sa_centres": (16, 4), "sa_neighbours": (8, 4), "sa_widths": ((16, 16), (16, 32))}),
                    ("pointnet2", {"sa_centres": (16, 4), "sa_neighbours": (8, 4), "sa_widths": ((16, 16), (16, 32)), "sa_sampling": "fps", "point_invariants": True}),
                    ("pointnext", {"nx_width": 8, "nx_centres": (32, 16, 8, 4), "nx_neighbours": (8, 8, 4, 4), "nx_widths": (16, 16, 32, 32), "nx_blocks": (1, 2, 0, 1)}),
                    ("pointnext", {"nx_width": 8, "nx_centres": (32, 16, 8, 4), "nx_neighbours": (8, 8, 4, 4), "nx_widths": (16, 16, 32, 32), "nx_blocks": (1, 2, 0, 1), "sa_sampling": "fps", "point_invariants": True}),
                    ("vn_pointnet", {"vn_widths": (8, 16), "vn_scalar_widths": (16, 32)}),
                    ("vn_pointnet", {"vn_widths": (8, 16), "vn_scalar_widths": (16, 32), "point_invariants": True})):
    model = MultiModalCLIP(DIMS, kind, embed_dim=64, encoder_dim=64, width=64, depth=2, heads=4, patches=16,
                           patch_size=8, pointnet_widths=(16, 32), **extra)
    xb = {m: torch.randn(3, 128, d) for m, d in DIMS.items()}
    xb["gas"][1] = 0
    out = model(xb)
    perm = torch.randperm(128)
    out2 = model({m: v[:, perm] for m, v in xb.items()})
    assert all(out[m].shape == (3, 64) and torch.allclose(out[m].norm(dim=1), torch.ones(3)) for m in MODALITIES)
    assert all(torch.allclose(out[m], out2[m], atol=1e-5) for m in MODALITIES), f"{kind}: point order matters"
    assert torch.isfinite(out["gas"]).all(), "an all-zero (masked) cloud must not give NaN"
# "pointmae" is a second name for the patch encoder (the Point-MAE backbone), so runs can be logged under it
pm_kw = dict(embed_dim=32, encoder_dim=32, width=32, depth=1, heads=2, patches=8, patch_size=8)
torch.manual_seed(0)
pm_patch = MultiModalCLIP(DIMS, "patch", **pm_kw)
torch.manual_seed(0)
pm_mae = MultiModalCLIP(DIMS, "pointmae", **pm_kw)
x_pm = {m: torch.randn(2, 64, d) for m, d in DIMS.items()}
assert type(pm_mae.encoders["stars"]).__name__ == "PatchTransformerEncoder"
assert all(torch.equal(pm_patch(x_pm)[m], pm_mae(x_pm)[m]) for m in MODALITIES), "pointmae = patch, same network"
assert train_clip.TrainConfig(encoder="pointmae").encoder == "pointmae", "the config accepts the name"
idx = farthest_point_sample(torch.randn(2, 100, 3), 10)
assert idx.shape == (2, 10) and all(len(set(i.tolist())) == 10 for i in idx)
from galaxyclip3d.models.encoders import PointNet2Encoder                             # noqa: E402
pn2 = PointNet2Encoder(DIMS["gas"], 32, centres=(16, 4), neighbours=(8, 4), widths=((16,), (16, 32)), global_widths=(32,))
assert pn2(torch.randn(2, 64, DIMS["gas"])).shape == (2, 32)
assert pn2(torch.randn(2, 6, DIMS["gas"])).shape == (2, 32), "fewer points than centres or neighbours still works"
assert pn2.levels[0][0].in_features == 3 + 2 * DIMS["gas"] and pn2.levels[1][0].in_features == 3 + 2 * (2 * 16 + 4)
for bad in (dict(sampling="random"), dict(centres=(16, 32)), dict(centres=(16,)), dict(neighbours=(0, 4))):
    try:
        PointNet2Encoder(8, 32, **{"centres": (16, 4), "neighbours": (8, 4), "widths": ((16,), (16,)), **bad})
        raise AssertionError(f"{bad} should be refused")
    except ValueError:
        pass
from galaxyclip3d.models.encoders import InvResMLP, PointNeXtEncoder, SetAbstraction  # noqa: E402
nx = PointNeXtEncoder(DIMS["gas"], 32, width=8, centres=(32, 16, 8), neighbours=(8, 8, 4), widths=(16, 16, 32),
                      blocks=(1, 0, 2))
assert nx(torch.randn(2, 64, DIMS["gas"])).shape == (2, 32) and nx(torch.randn(2, 5, DIMS["gas"])).shape == (2, 32)
kinds = [[type(b).__name__ for b in st] for st in nx.stages]
assert kinds == [["SetAbstraction", "InvResMLP"], ["SetAbstraction"], ["SetAbstraction", "InvResMLP", "InvResMLP"]]
assert isinstance(nx.stages[0][0].mlp, torch.nn.Linear) and isinstance(nx.stages[1][0].mlp, torch.nn.Sequential), \
    "one layer per point in a set abstraction followed by blocks, two without (as in PointNeXt)"
assert nx.stages[2][1].pointwise[0].out_features == 4 * 32, "blocks widen 4x"
blk, xyz0, f0 = InvResMLP(16, 4), torch.randn(2, 10, 3), torch.randn(2, 10, 16)
torch.nn.init.zeros_(blk.pointwise[3].weight), torch.nn.init.zeros_(blk.pointwise[3].bias)
torch.nn.init.zeros_(blk.pointwise[4].weight), torch.nn.init.zeros_(blk.pointwise[4].bias)
assert torch.allclose(blk(xyz0, f0), torch.nn.functional.gelu(f0)), "a block whose last layer is zero passes its input on"
for bad in (dict(sampling="random"), dict(centres=(16, 32, 8)), dict(blocks=(1, 1)), dict(blocks=(1, -1, 1)),
            dict(expansion=0)):
    try:
        PointNeXtEncoder(8, 32, **{"width": 8, "centres": (16, 8, 4), "neighbours": (4, 4, 4), "widths": (8, 8, 8),
                                   "blocks": (1, 1, 1), **bad})
        raise AssertionError(f"{bad} should be refused")
    except ValueError:
        pass
lt = MultiModalCLIP(DIMS, "pointnet", embed_dim=8, encoder_dim=8, learn_temperature=True, pointnet_widths=(8,))
assert isinstance(lt.logit_scale, torch.nn.Parameter) and abs(float(lt.temperature().detach()) - 0.07) < 1e-6
print("PASS encoders (PointNet, patch transformer, PointNet++, PointNeXt, Vector Neurons): shapes, unit-length "
      "embeddings, same "
      "output for shuffled points, masked clouds finite, PointNet++ levels sized as designed and bad levels refused, "
      "PointNeXt stages as designed (one or two layers per set abstraction, blocks widened 4x and residual), bad "
      "stages refused, "
      "farthest-point sampling picks distinct points, learnable temperature")

# ---------------------------------------------------------------- ablation options of the model
xb = {m: torch.randn(2, 64, d) for m, d in DIMS.items()}
for inputs, cols in (("no_velocities", slice(3, 6)), ("no_scalars", slice(6, None))):
    mdl = MultiModalCLIP(DIMS, "pointnet", embed_dim=16, encoder_dim=16, pointnet_widths=(16,),
                         columns={m: input_columns(m, inputs) for m in MODALITIES})
    changed = {m: v.clone() for m, v in xb.items()}
    for v in changed.values():
        v[..., cols] += 5.0
    a, b = mdl(xb), mdl(changed)
    assert all(torch.allclose(a[m], b[m]) for m in MODALITIES), f"{inputs}: dropped columns must not matter"
    assert mdl.encoders["dm"].point_mlp[0].in_features == len(input_columns("dm", inputs))
plain = MultiModalCLIP(DIMS, "pointnet", embed_dim=16, encoder_dim=16, pointnet_widths=(16,))
changed = {m: v.clone() for m, v in xb.items()}
changed["stars"][..., 3:6] += 5.0
assert not torch.allclose(plain(xb)["stars"], plain(changed)["stars"]), "with all columns, velocities matter"
assert input_columns("dm", "no_velocities") == [0, 1, 2] and input_columns("gas", "no_scalars") == list(range(6))
no_age = train_clip.TrainConfig(modalities=["stars", "dm", "gas"], drop_inputs=["stars.age"], encoder="pointnet",
                                 pointnet_widths=[16], embed_dim=16, encoder_dim=16)
cols = train_clip.encoder_columns(no_age)
assert cols["stars"] == [0, 1, 2, 3, 4, 5, 7] and cols["dm"] == list(range(6)) and cols["gas"] == list(range(12))
assert train_clip.encoder_columns(train_clip.TrainConfig()) is None, "nothing hidden: clouds go in as they are"
age = FEATURES["stars"].index("age")
for kind in ("pointnet", "patch"):
    cfg_k = train_clip.TrainConfig(modalities=["stars", "dm", "gas"], drop_inputs=["stars.age"], encoder=kind,
                                   pointnet_widths=[16], embed_dim=16, encoder_dim=16, width=16, depth=1, heads=2,
                                   patches=8, patch_size=8)
    mdl = train_clip.build_model(cfg_k).eval()
    first = mdl.encoders["stars"].point_mlp[0] if kind == "pointnet" else mdl.encoders["stars"].local1[0]
    assert first.in_features == len(FEATURES["stars"]) - 1, f"{kind}: one stellar input fewer"
    sub = {m: xb[m][..., :len(FEATURES[m])] for m in cfg_k.modalities}
    older = {m: v.clone() for m, v in sub.items()}
    older["stars"][..., age] += 5.0
    richer = {m: v.clone() for m, v in sub.items()}
    richer["stars"][..., FEATURES["stars"].index("log_z")] += 5.0
    with torch.no_grad():
        a, b, c = mdl(sub), mdl(older), mdl(richer)
    assert torch.allclose(a["stars"], b["stars"]), f"{kind}: the hidden age must not matter"
    assert not torch.allclose(a["stars"], c["stars"]), f"{kind}: metallicity still matters"
sh = MultiModalCLIP(DIMS, "pointnet", embed_dim=16, encoder_dim=16, pointnet_widths=(16, 32), shared_encoder=True)
sep = MultiModalCLIP(DIMS, "pointnet", embed_dim=16, encoder_dim=16, pointnet_widths=(16, 32))
assert sh.encoders["stars"][1] is sh.encoders["dm"][1] is sh.encoders["hi"][1], "one trunk for all modalities"
assert sh.encoders["stars"][0][0].in_features == DIMS["stars"] and sh.encoders["gas"][0][0].in_features == DIMS["gas"]
assert sum(p.numel() for p in sh.parameters()) < sum(p.numel() for p in sep.parameters())
perm = torch.randperm(64)
o1, o2 = sh(xb), sh({m: v[:, perm] for m, v in xb.items()})
assert all(o1[m].shape == (2, 16) and torch.allclose(o1[m], o2[m], atol=1e-5) for m in MODALITIES)
sh2 = MultiModalCLIP(DIMS, "pointnet", embed_dim=16, encoder_dim=16, pointnet_widths=(16, 32), shared_encoder=True)
sh2.load_state_dict(sh.state_dict())
assert sh2.encoders["stars"][1] is sh2.encoders["gas"][1] and all(torch.allclose(sh2(xb)[m], o1[m]) for m in MODALITIES)
try:
    MultiModalCLIP(DIMS, "patch", shared_encoder=True)
    raise AssertionError("a shared patch encoder should be refused")
except ValueError:
    pass
dirs = torch.nn.functional.normalize(torch.randn(2, 2048, 3), dim=-1)
rad = torch.distributions.Exponential(torch.tensor(8.0)).sample((2, 2048)).clamp(max=1.0)   # dense core, thin halo
cloud = dirs * rad[..., None]
half = rad.median(dim=1, keepdim=True).values
inner = {name: float((torch.gather(rad, 1, farthest_point_sample(pts, 128)) < half).float().mean())
         for name, pts in (("fps", cloud), ("radial", radial_equalise(cloud)))}
assert inner["radial"] > 0.3 and inner["fps"] < 0.15, inner
assert torch.allclose(torch.nn.functional.normalize(radial_equalise(cloud), dim=-1), dirs, atol=1e-5)
pts = torch.randn(2, 50, 8)
rot = torch.linalg.qr(torch.randn(3, 3))[0]
rot = rot * torch.det(rot).sign()                                      # a proper rotation
for mat in (rot, -rot):                                                # -rot also mirrors
    moved = pts.clone()
    moved[..., 0:3], moved[..., 3:6] = pts[..., 0:3] @ mat.T, pts[..., 3:6] @ mat.T
    assert torch.allclose(invariant_features(pts), invariant_features(moved), atol=1e-5), "rotation or mirror changed it"
one = torch.tensor([[[2.0, 0.0, 0.0, 1.0, 1.0, 0.0]]])                 # r 2, speed sqrt 2, radial 1, tangential 1
assert torch.allclose(invariant_features(one), torch.tensor([[[2.0, 2 ** 0.5, 1.0, 1.0]]]))
assert torch.allclose(invariant_features(one, velocities=False), torch.tensor([[[2.0]]]))
zero = invariant_features(torch.zeros(1, 5, 6))
assert torch.isfinite(zero).all() and not zero.any(), "a masked cloud gives zeros"
inv = MultiModalCLIP(DIMS, "pointnet", embed_dim=16, encoder_dim=16, pointnet_widths=(16,), point_invariants=True)
assert all(inv.encoders[m].point_mlp[0].in_features == DIMS[m] + 4 for m in MODALITIES)
for inputs, added in (("no_velocities", 1), ("no_scalars", 4)):
    mdl = MultiModalCLIP(DIMS, "pointnet", embed_dim=16, encoder_dim=16, pointnet_widths=(16,), point_invariants=True,
                         columns={m: input_columns(m, inputs) for m in MODALITIES})
    assert all(mdl.encoders[m].point_mlp[0].in_features == len(input_columns(m, inputs)) + added for m in MODALITIES)
nv = MultiModalCLIP(DIMS, "pointnet", embed_dim=16, encoder_dim=16, pointnet_widths=(16,), point_invariants=True,
                    columns={m: input_columns(m, "no_velocities") for m in MODALITIES})
changed = {m: v.clone() for m, v in xb.items()}
for v in changed.values():
    v[..., 3:6] += 5.0
assert all(torch.allclose(nv(xb)[m], nv(changed)[m]) for m in MODALITIES), "velocities leaked in through the invariants"
assert not torch.allclose(inv(xb)["stars"], inv(changed)["stars"]), "with velocities, the invariants use them"
print(f"PASS ablation options: dropped input columns are ignored (a hidden stellar age too, PointNet and patch), "
      f"one shared PointNet trunk with its own first layer "
      f"per modality (fewer parameters, checkpoint round trip), radial patch centres put {inner['radial']:.0%} of "
      f"centres in the inner half of a concentrated cloud against {inner['fps']:.0%} for plain farthest-point sampling; "
      f"point invariants are unchanged by rotation and mirroring, exact on a known point, zero for masked clouds, and "
      f"carry no velocities when velocities are dropped")


# ---------------------------------------------------------------- principal axes
gen = torch.Generator().manual_seed(3)
LENGTHS = torch.tensor([3.0, 2.0, 1.0])                                # distinct axis lengths: a well-defined frame


def o3(g):
    """A random 3 x 3 orthogonal matrix: a rotation, or a rotation and a mirror."""
    return torch.linalg.qr(torch.randn(3, 3, generator=g))[0]


def turn(cloud, mat):
    out = cloud.clone()
    out[..., 0:3], out[..., 3:6] = cloud[..., 0:3] @ mat.T, cloud[..., 3:6] @ mat.T
    return out


base = torch.randn(4, 500, 8, generator=gen)
base[..., 0:3] *= LENGTHS
pf = principal_frame(base)
mom = pf[..., 0:3].transpose(-1, -2) @ pf[..., 0:3]
diag = torch.diagonal(mom, dim1=-2, dim2=-1)
assert (mom - torch.diag_embed(diag)).abs().max() < 1e-4 * diag.max(), "second moments are diagonal in the frame"
assert (diag[:, 0] > diag[:, 1]).all() and (diag[:, 1] > diag[:, 2]).all(), "x along the longest axis, z the shortest"
assert torch.equal(pf[..., 6:], base[..., 6:]), "scalar columns untouched"
assert torch.allclose(invariant_features(pf), invariant_features(base), atol=1e-4), "a rotation, not a distortion"
mirrored = 0
for mat in [o3(gen) for _ in range(3)]:
    for m3 in (mat, -mat):                                             # opposite determinants: one of them mirrors
        mirrored += int(torch.det(m3) < 0)
        moved = principal_frame(turn(base, m3))
        signs = torch.sign((moved[..., 0:3] * pf[..., 0:3]).sum(-2))  # (clouds, 3): how each axis came out
        assert torch.allclose(moved, flip_axes(pf, signs), atol=1e-4), "same frame up to the sign of each axis"
assert mirrored == 3
zero = principal_frame(torch.zeros(2, 10, 7))
assert torch.isfinite(zero).all() and not zero.any(), "a masked cloud stays all zeros"
assert len(set(FLIPS)) == 8 and sum(int(np.prod(f) < 0) for f in FLIPS) == 4, "4 rotations, 4 mirror images"

pa = MultiModalCLIP(DIMS, "pointnet", embed_dim=16, encoder_dim=16, pointnet_widths=(16, 32), principal_axes=True)
asis = MultiModalCLIP(DIMS, "pointnet", embed_dim=16, encoder_dim=16, pointnet_widths=(16, 32))
asis.load_state_dict(pa.state_dict())                                 # no extra parameters: same layout
xb = {m: torch.randn(3, 200, d, generator=gen) for m, d in DIMS.items()}
for v in xb.values():
    v[..., 0:3] *= LENGTHS
xb["gas"][1] = 0                                                       # a masked cloud
pa.eval(), asis.eval()
with torch.no_grad():
    e0, a0 = pa(xb), asis(xb)
    for _ in range(3):                                                 # every modality turned on its own
        moved = {m: turn(v, o3(gen)) for m, v in xb.items()}
        e1, a1 = pa(moved), asis(moved)
        assert all(torch.allclose(e0[m], e1[m], atol=1e-5) for m in MODALITIES), "eval: rotation or mirror changed it"
        assert not torch.allclose(a0["stars"], a1["stars"], atol=1e-3), "without the frame, orientation matters"
    assert all(torch.isfinite(e0[m]).all() and torch.allclose(e0[m].norm(dim=1), torch.ones(3)) for m in MODALITIES)
    pa.train()
    torch.manual_seed(5)
    picks = []
    for _ in range(4):
        et = pa.embed("stars", xb["stars"])
        frame = principal_frame(xb["stars"])
        each = torch.stack([pa.embed_as_given("stars", flip_axes(frame, torch.tensor(f).expand(3, 3))) for f in FLIPS])
        hit = (each - et[None]).abs().amax(-1) < 1e-5                  # (8 sign choices, 3 clouds)
        assert (hit.sum(0) >= 1).all(), "training: each cloud gets one of the 8 sign choices"
        picks += hit.float().argmax(0).tolist()
    assert len(set(picks)) > 2, "training: the sign choices vary"
print(f"PASS principal axes: the frame diagonalises the second moments (longest axis first), leaves scalars alone, is "
      f"a pure rotation, and comes out the same up to axis signs after 6 random rotations or mirrorings ({mirrored} "
      f"mirrored); masked clouds stay zeros; in eval mode the model's embeddings are unchanged when every modality is "
      f"turned on its own (the plain model's are not), with no extra parameters; in training mode each cloud gets one "
      f"of the 8 sign choices, {len(set(picks))} different ones over 12 draws")

# ---------------------------------------------------------------- learned frame (learned canonicalization)
from galaxyclip3d.models.clip import LearnedFrame, gram_schmidt  # noqa: E402
gen = torch.Generator().manual_seed(6)
u = torch.randn(5, 3, 3, generator=gen)
gs = gram_schmidt(u)
assert torch.allclose(gs.transpose(-1, -2) @ gs, torch.eye(3).expand(5, 3, 3), atol=1e-5), "orthonormal columns"
assert torch.allclose(gs[..., 0], u[..., 0] / u[..., 0].norm(dim=-1, keepdim=True), atol=1e-6), "x along the first"
mirrored = 0
for mat in [o3(gen) for _ in range(3)]:
    for m3 in (mat, -mat):
        mirrored += int(torch.det(m3) < 0)
        assert torch.allclose(gram_schmidt(m3 @ u), m3 @ gs, atol=1e-5), "the frame turns and mirrors with the vectors"
assert mirrored == 3
assert torch.isfinite(gram_schmidt(torch.zeros(2, 3, 3))).all() and not gram_schmidt(torch.zeros(2, 3, 3)).any()

cl = torch.randn(3, 200, 8, generator=gen)
cl[..., 0:3] *= LENGTHS
cl[..., 0:3] += torch.tensor([1.5, -0.5, 0.8])     # lopsided: a point-symmetric cloud has no first-order direction
cl[..., 3:6] += torch.tensor([-0.4, 0.9, 0.3])
for pts in (64, 0):                                                    # a subset of points, and all of them
    lf = LearnedFrame(2, (8, 16), (16, 32), points=pts).eval()
    with torch.no_grad():
        r0, c0 = lf.frame(cl), lf(cl)
        assert torch.allclose(r0.transpose(-1, -2) @ r0, torch.eye(3).expand(3, 3, 3), atol=1e-5)
        for mat in [o3(gen) for _ in range(2)]:
            for m3 in (mat, -mat):
                moved = turn(cl, m3)
                assert torch.allclose(lf.frame(moved), m3 @ r0, atol=1e-4), "the frame turns with the cloud"
                assert torch.allclose(lf(moved), c0, atol=1e-4), "in its frame the cloud is the same however it came"
        assert torch.equal(c0[..., 6:], cl[..., 6:]), "the physical values are untouched"
        assert torch.allclose(invariant_features(c0), invariant_features(cl), atol=1e-4), "a pure rotation or mirror"
        zero = lf(torch.zeros(2, 50, 8))
        assert torch.isfinite(zero).all() and not zero.any(), "a masked cloud stays all zeros"
lf.points = 64
lf.train()
with torch.no_grad():
    rt = [lf.frame(cl) for _ in range(3)]
assert all(torch.allclose(r.transpose(-1, -2) @ r, torch.eye(3).expand(3, 3, 3), atol=1e-5) for r in rt)
assert not torch.allclose(rt[0], rt[1]), "training mode: a new random subset of points each time"

lf_kinds = (("pointnet", {}), ("pointnet2", {"sa_centres": (16, 4), "sa_neighbours": (8, 4),
                                             "sa_widths": ((16, 16), (16, 32))}),
            ("pointnext", {"nx_width": 8, "nx_centres": (32, 16, 8, 4), "nx_neighbours": (8, 8, 4, 4),
                           "nx_widths": (16, 16, 32, 32), "nx_blocks": (1, 1, 0, 1)}),
            ("patch", {"patch_centres": "radial"}))
xb = {m: torch.randn(3, 200, d, generator=gen) for m, d in DIMS.items()}
for v in xb.values():
    v[..., 0:3] *= LENGTHS
xb["gas"][1] = 0                                                       # a masked cloud
for kind, extra in lf_kinds:
    torch.manual_seed(0)
    lm = MultiModalCLIP(DIMS, kind, embed_dim=16, encoder_dim=16, width=32, depth=1, heads=2, patches=16,
                        patch_size=8, pointnet_widths=(16, 32), learned_frame=True, lf_widths=(8, 16),
                        lf_scalar_widths=(16, 32), lf_points=64, **extra)
    lm.eval()
    with torch.no_grad():
        e0 = lm(xb)
        for _ in range(2):                                             # every modality turned on its own
            e1 = lm({m: turn(v, o3(gen)) for m, v in xb.items()})
            assert all(torch.allclose(e0[m], e1[m], atol=1e-4) for m in MODALITIES), f"{kind}: orientation leaked"
    assert all(torch.isfinite(e0[m]).all() and torch.allclose(e0[m].norm(dim=1), torch.ones(3)) for m in MODALITIES)
    lm.train()
    loss, _ = masked_all_pairs_loss(lm(xb), torch.ones(3, 4, dtype=torch.bool), lm.temperature())
    loss.backward()
    grads = [p.grad for p in lm.frames.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads) and sum(g.abs().sum() for g in grads) > 0, \
        f"{kind}: the loss trains the frame networks"
lf_plain = LearnedFrame(2, (8, 16), (16, 32), points=0)
lf_ckpt = LearnedFrame(2, (8, 16), (16, 32), points=0, checkpoint=True)
lf_ckpt.load_state_dict(lf_plain.state_dict())
direction = torch.tensor([1.0, -2.0, 0.5])
outs = []
for net in (lf_plain, lf_ckpt):
    o = net(cl)
    (o[..., 0:3] @ direction).square().mean().backward()
    outs.append(o.detach())
assert torch.allclose(outs[0], outs[1], atol=1e-6), "checkpointing gives the same frame"
assert all(torch.allclose(a.grad, b.grad, atol=1e-6) for a, b in zip(lf_plain.parameters(), lf_ckpt.parameters())), \
    "checkpointing gives the same gradients"
for bad in (lambda: MultiModalCLIP(DIMS, "vn_pointnet", learned_frame=True),
            lambda: MultiModalCLIP(DIMS, "pointnet", learned_frame=True, principal_axes=True),
            lambda: MultiModalCLIP(DIMS, "pointnet", columns={m: [0, 1, 2] + list(range(6, d)) for m, d in DIMS.items()},
                                   learned_frame=True),
            lambda: LearnedFrame(1), lambda: LearnedFrame(3), lambda: LearnedFrame(2, (8,), (16, 32)),
            lambda: LearnedFrame(2, points=2)):
    try:
        bad()
        raise AssertionError("should be refused")
    except ValueError:
        pass
print(f"PASS learned frame: Gram-Schmidt gives orthonormal frames that turn and mirror with their vectors ({mirrored} "
      f"mirrored); the frame network's frame turns with the cloud, so the cloud in it is unchanged by turns and mirrors "
      f"(with a subset of points and with all), physical values untouched, masked clouds stay zeros, training draws "
      f"new subsets; with PointNet, PointNet++, PointNeXt and the patch transformer the model's eval embeddings are "
      f"unchanged when every modality is turned on its own, and the loss reaches the frame networks; checkpointing "
      f"gives the same frames and gradients; Vector Neurons, principal axes together, a frame without velocities and "
      f"bad settings are refused")

# ---------------------------------------------------------------- Vector Neurons
from galaxyclip3d.models.encoders import VNBlock, VNPointNetEncoder, vn_leaky_relu, vn_rms  # noqa: E402
gen = torch.Generator().manual_seed(4)
v0, s0, d0 = (torch.randn(2, 50, 3, 4, generator=gen), torch.randn(2, 50, 5, generator=gen),
              torch.randn(2, 50, 3, 4, generator=gen))
blk = VNBlock(4, 5, 6, 7)
mirrored = 0
for mat in [o3(gen) for _ in range(3)]:
    for m3 in (mat, -mat):                                             # opposite determinants: one of them mirrors
        mirrored += int(torch.det(m3) < 0)

        def rot(v, m3=m3):
            return torch.einsum("ij,bnjc->bnic", m3, v)
        vb, sb = blk(v0, s0)
        vr, sr = blk(rot(v0), s0)
        assert torch.allclose(vr, rot(vb), atol=1e-5) and torch.allclose(sr, sb, atol=1e-5), \
            "a block commutes with turns"
        assert torch.allclose(vn_rms(rot(v0)), vn_rms(v0), atol=1e-5), "the root-mean-square length is invariant"
        assert torch.allclose(vn_leaky_relu(rot(v0), rot(d0)), rot(vn_leaky_relu(v0, d0)), atol=1e-5)
assert mirrored == 3
along, d1 = torch.tensor([[2.0], [1.0], [0.0]]), torch.tensor([[1.0], [0.0], [0.0]])     # (3, 1): one channel
assert torch.equal(vn_leaky_relu(along, d1), along), "a vector on its direction's side passes unchanged"
assert torch.allclose(vn_leaky_relu(-along * torch.tensor([[1.0], [-1.0], [1.0]]), d1, 0.2),
                      torch.tensor([[-0.4], [1.0], [0.0]]), atol=0.02), \
    "the opposite side keeps 20% of its part along d"
assert torch.allclose(vn_leaky_relu(2.5 * v0, d0), 2.5 * vn_leaky_relu(v0, d0), atol=1e-5), \
    "positive factors pass through the LeakyReLU (so the block divides by the RMS length after it)"
vz, sz = blk(torch.zeros(1, 2, 3, 4), torch.zeros(1, 2, 5))
assert torch.equal(vz, torch.zeros(1, 2, 3, 6)) and torch.isfinite(sz).all(), "a masked cloud's vectors stay zeros"

vn = MultiModalCLIP(DIMS, "vn_pointnet", embed_dim=16, encoder_dim=16, vn_widths=(8, 16, 16),
                    vn_scalar_widths=(16, 32, 32))
xb = {m: torch.randn(3, 200, d, generator=gen) for m, d in DIMS.items()}
xb["gas"][1] = 0                                                       # a masked cloud
for mode in ("train", "eval"):                                         # no frame, no averaging: the same in both modes
    getattr(vn, mode)()
    with torch.no_grad():
        e0 = vn(xb)
        for _ in range(2):
            for sign in (1, -1):                                       # every modality turned on its own
                e1 = vn({m: turn(v, sign * o3(gen)) for m, v in xb.items()})
                assert all(torch.allclose(e0[m], e1[m], atol=1e-5) for m in MODALITIES), f"{mode}: a turn changed it"
    assert all(torch.isfinite(e0[m]).all() and torch.allclose(e0[m].norm(dim=1), torch.ones(3)) for m in MODALITIES)
with torch.no_grad():
    for col, what in ((slice(6, None), "scalars"), (slice(3, 6), "velocities")):
        changed = {m: v.clone() for m, v in xb.items()}
        changed["stars"][..., col] += 0.5
        assert not torch.allclose(vn(changed)["stars"], e0["stars"], atol=1e-3), f"the stars' {what} are used"
for inputs, n_vec in (("no_velocities", 1), ("no_scalars", 2)):
    cols = {m: input_columns(m, inputs) for m in MODALITIES}
    sub = MultiModalCLIP(DIMS, "vn_pointnet", embed_dim=16, encoder_dim=16, vn_widths=(8, 16),
                         vn_scalar_widths=(16, 32), columns=cols).eval()
    assert all(sub.encoders[m].blocks[0].mix.in_features == n_vec for m in MODALITIES), inputs
    with torch.no_grad():
        e0s, e1s = sub(xb), sub({m: turn(v, -o3(gen)) for m, v in xb.items()})
    assert all(torch.allclose(e0s[m], e1s[m], atol=1e-5) for m in MODALITIES), f"{inputs}: a turn changed it"
vn.train()
mk = torch.ones(3, len(MODALITIES), dtype=torch.bool)
mk[1, MODALITIES.index("gas")] = False
loss, _ = masked_all_pairs_loss(vn(xb), mk, vn.temperature())
loss.backward()
assert all(torch.isfinite(q.grad).all() for q in vn.parameters() if q.grad is not None), "finite gradients"
assert float(vn.encoders["dm"].pool_direction.weight.grad.abs().max()) > 0, "the pooling direction is trained"
ckpt = MultiModalCLIP(DIMS, "vn_pointnet", embed_dim=16, encoder_dim=16, vn_widths=(8, 16, 16),
                      vn_scalar_widths=(16, 32, 32), vn_checkpoint=True).train()
ckpt.load_state_dict(vn.state_dict())
assert all(e.checkpoint for e in ckpt.encoders.values()) and not any(e.checkpoint for e in vn.encoders.values())
loss_c, _ = masked_all_pairs_loss(ckpt(xb), mk, ckpt.temperature())
loss_c.backward()
same_grads = all(torch.allclose(a.grad, b.grad, atol=1e-6)
                 for a, b in zip(ckpt.parameters(), vn.parameters()) if a.grad is not None)
assert torch.allclose(loss_c, loss, atol=1e-6) and same_grads, \
    "recomputing the layers in the backward pass gives the same loss and gradients"
for bad in (lambda: MultiModalCLIP(DIMS, "vn_pointnet", principal_axes=True),
            lambda: MultiModalCLIP(DIMS, "vn_pointnet", columns={m: [3, 4, 5, 0, 1, 2] for m in MODALITIES}),
            lambda: VNPointNetEncoder(8, widths=(8,), scalar_widths=(8, 16)), lambda: VNPointNetEncoder(8, vectors=3),
            lambda: VNPointNetEncoder(4, vectors=2)):
    try:
        bad()
        raise AssertionError("should be refused")
    except ValueError:
        pass
print(f"PASS Vector Neurons: a block and the LeakyReLU commute with 6 random turns ({mirrored} mirrored) and the "
      f"RMS length is invariant; the LeakyReLU passes vectors on its direction's side, keeps 20% of the rest and lets "
      f"positive factors through; masked clouds stay zeros; the model's embeddings are unchanged when every "
      f"modality is turned on its own, in training and eval mode and without velocities or scalars; scalars and "
      f"velocities are used; gradients are finite and reach the pooling direction; checkpointing gives the same loss "
      f"and gradients; principal axes, misplaced vector columns and bad widths are refused")

for shared in (False, True):                       # pointnet_checkpoint: layers recomputed in the backward pass
    torch.manual_seed(5)
    plain = MultiModalCLIP(DIMS, "pointnet", embed_dim=16, encoder_dim=16, pointnet_widths=(8, 16, 32),
                           shared_encoder=shared).train()
    redo = MultiModalCLIP(DIMS, "pointnet", embed_dim=16, encoder_dim=16, pointnet_widths=(8, 16, 32),
                          shared_encoder=shared, pointnet_checkpoint=True).train()
    redo.load_state_dict(plain.state_dict())                            # the option changes no weights
    assert all((e[1] if shared else e).checkpoint for e in redo.encoders.values()), "it reaches every PointNet"
    assert not any((e[1] if shared else e).checkpoint for e in plain.encoders.values())
    pn_losses = []
    for model in (plain, redo):
        loss_m, _ = masked_all_pairs_loss(model(xb), mk, model.temperature())
        loss_m.backward()
        pn_losses.append(loss_m.detach())
    assert torch.equal(pn_losses[0], pn_losses[1]), f"shared={shared}: the same loss"
    assert all(torch.allclose(a.grad, b.grad, rtol=0, atol=1e-7) for a, b in zip(plain.parameters(), redo.parameters())
               if a.grad is not None), f"shared={shared}: the same gradients"
    with torch.no_grad():
        e_plain, e_redo = plain.eval()(xb), redo.eval()(xb)
    assert all(torch.equal(e_plain[m], e_redo[m]) for m in MODALITIES), f"shared={shared}: the same embeddings"
print("PASS PointNet checkpointing: recomputing the layers in the backward pass gives the same loss, gradients and "
      "embeddings and the same weights, with one encoder per modality and with a shared one")

# patch_checkpoint: the patch encoder's per-patch PointNet recomputed in the backward pass, a chunk of galaxies at a time
PATCH_KW = dict(embed_dim=16, encoder_dim=16, width=16, depth=1, heads=2, patches=16, patch_size=16)


def saved_bytes(model):
    """The loss, and the bytes autograd keeps for the backward pass (a checkpoint keeps only its inputs)."""
    kept = [0]

    def pack(t):
        kept[0] += t.numel() * t.element_size()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss_p, _ = masked_all_pairs_loss(model(xb), mk, model.temperature())
    return loss_p, kept[0]


torch.manual_seed(6)
plain = MultiModalCLIP(DIMS, "pointmae", **PATCH_KW).train()
plain_loss, plain_kept = saved_bytes(plain)
plain_loss.backward()
for chunk in (2 ** 20, 256):                     # one chunk, or one galaxy per chunk (16 patches x 16 points)
    redo = MultiModalCLIP(DIMS, "pointmae", **PATCH_KW, patch_checkpoint=True).train()
    redo.load_state_dict(plain.state_dict())                            # the option changes no weights
    for enc in redo.encoders.values():
        enc.CHUNK_POINTS = chunk
    assert all(e.checkpoint for e in redo.encoders.values()) and not any(e.checkpoint for e in plain.encoders.values())
    redo_loss, redo_kept = saved_bytes(redo)
    redo_loss.backward()
    assert torch.allclose(plain_loss, redo_loss, rtol=1e-6, atol=0), f"chunk {chunk}: the same loss"
    assert all(torch.allclose(a.grad, b.grad, rtol=1e-5, atol=1e-7) for a, b in zip(plain.parameters(),
                                                                                  redo.parameters())
               if a.grad is not None), f"chunk {chunk}: the same gradients"
    assert redo_kept < 0.1 * plain_kept, f"chunk {chunk}: keeps {redo_kept:,} bytes, without recomputing {plain_kept:,}"
with torch.no_grad():
    e_plain, e_redo = plain.eval()(xb), redo.eval()(xb)
assert all(torch.equal(e_plain[m], e_redo[m]) for m in MODALITIES), "the same embeddings"
assert train_clip.TrainConfig.from_file(None, ['encoder="pointmae"', "patch_checkpoint=true"]).patch_checkpoint
for bad_enc in ("pointnet", "pointnet2"):
    try:
        train_clip.TrainConfig.from_file(None, [f'encoder="{bad_enc}"', "patch_checkpoint=true"])
        raise AssertionError(f"patch_checkpoint with {bad_enc} should be refused")
    except SystemExit:
        pass
print(f"PASS patch checkpointing: recomputing the per-patch PointNet in the backward pass, in one chunk or one "
      f"galaxy at a time, gives the same loss, gradients and embeddings and keeps {redo_kept / plain_kept:.1%} of "
      f"the bytes for the backward pass; it is refused for other encoders")


# ---------------------------------------------------------------- a short training run on synthetic galaxies
class Synthetic(torch.utils.data.Dataset):
    """Galaxies whose four clouds share a hidden shape (axis lengths) and scalar values; each cloud is rotated on
    its own, so only intrinsic properties can match them."""

    def __init__(self, n, seed, frozen):
        g = np.random.default_rng(seed)
        self.axes = g.uniform(0.2, 1.0, size=(n, 3))
        self.level = g.normal(size=(n, 1))
        self.frozen, self.n = frozen, n
        self.mask = np.ones((n, 4), dtype=bool)
        self.mask[: n // 4, 2] = False

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        g = np.random.default_rng(i if self.frozen else None)
        c = {}
        for m, d in DIMS.items():
            pts = g.normal(size=(64, d)).astype(np.float32)
            pts[:, :3] *= self.axes[i]
            pts[:, 6:] += self.level[i]
            c[m] = pts if self.mask[i, MODALITIES.index(m)] else np.zeros_like(pts)
        c = orient(c, g, "independent")
        item = {m: torch.from_numpy(v) for m, v in c.items()}
        item.update(mask=torch.from_numpy(self.mask[i].copy()), mstar=float(1e9 * (1 + i % 3)))
        return item


# ---------------------------------------------------------------- training and validation snapshots
seen = []
real_dataset = train_clip.PointCloudDataset
train_clip.PointCloudDataset = lambda root, split, **kw: seen.append((split, kw["snapshots"]))
for over, want in (([], [None, None]), (["snapshots=[91,99]"], [[91, 99], [91, 99]]),
                   (["val_snapshots=[99]"], [None, [99]]),
                   (["snapshots=[50,99]", "val_snapshots=[99]"], [[50, 99], [99]])):
    seen.clear()
    train_clip.build_datasets(train_clip.TrainConfig.from_file(None, over))
    assert seen == [("train", want[0]), ("val", want[1])], (over, seen)
train_clip.PointCloudDataset = real_dataset
try:
    train_clip.TrainConfig.from_file(None, ["val_snapshots=[]"])
    raise AssertionError("an empty val_snapshots should be refused")
except SystemExit:
    pass
print("PASS snapshots: training uses `snapshots` and validation `val_snapshots` (by default the same); an empty "
      "val_snapshots is refused")

real_build = train_clip.build_datasets
tmp = Path(tempfile.mkdtemp(prefix="clip_test_"))
train_clip.build_datasets = lambda cfg, stats=None: (Synthetic(96, 1, False), Synthetic(40, 2, True))
common = ["encoder=\"pointnet\"", "pointnet_widths=[32,64]", "encoder_dim=64", "embed_dim=32", "batch_size=16",
          "workers=0", "eval_every=1", "warmup_epochs=1", "lr=3e-3", f"out_dir=\"{tmp / 'run'}\"", "amp=\"none\""]
train_clip.main(["--set", *common, "epochs=3"])
hist = json.loads((tmp / "run" / "history.json").read_text())
assert [v["epoch"] for v in hist["val"]] == [0, 1, 2, 3] and len(hist["train_loss"]) == 3
assert (tmp / "run" / "best.pt").exists() and (tmp / "run" / "latest.pt").exists()
assert all(np.isfinite(hist["train_loss"])) and hist["train_loss"][-1] < hist["train_loss"][0]
train_clip.main(["--set", *common, "epochs=4"])
hist = json.loads((tmp / "run" / "history.json").read_text())
assert [v["epoch"] for v in hist["val"]] == [0, 1, 2, 3, 4] and len(hist["train_loss"]) == 4, "resumed at epoch 3"
train_clip.main(["--set", *common, "epochs=2", "control=\"shuffle_pairs\"", f"out_dir=\"{tmp / 'shuffled'}\""])
train_clip.main(["--set", *common, "epochs=1", "inputs=\"no_velocities\"", "loss_pairs=\"stars_anchor\"",
                 "shared_encoder=true", "ema_decay=0.9", "point_invariants=true", 'drop_inputs=["stars.age"]',
                 f"out_dir=\"{tmp / 'ablation'}\""])
ab = json.loads((tmp / "ablation" / "history.json").read_text())
assert set(ab["pair_loss"][0]) == {"stars-dm", "stars-gas", "stars-hi"}, "the anchor trains only the stars pairs"
assert "r1/dm->gas" in ab["val"][-1] and len(ab["val"]) == 2, "validation keeps every direction"
train_clip.main(["--set", *common, "epochs=1", 'encoder="pointnet2"', "sa_centres=[16,4]", "sa_neighbours=[8,4]",
                 "sa_widths=[[16,16],[16,32]]", f"out_dir=\"{tmp / 'pn2'}\""])
pn = json.loads((tmp / "pn2" / "history.json").read_text())
assert len(pn["val"]) == 2 and all(np.isfinite(pn["train_loss"])), "a PointNet++ run trains and validates"
pn_cfg = train_clip.TrainConfig(**json.loads((tmp / "pn2" / "config.json").read_text()))
pn_model = train_clip.build_model(pn_cfg)
pn_model.load_state_dict(load_checkpoint(tmp / "pn2" / "best.pt")["model_state_dict"])
assert type(pn_model.encoders["stars"]).__name__ == "PointNet2Encoder" and len(pn_model.encoders["stars"].levels) == 2
train_clip.main(["--set", *common, "epochs=1", 'encoder="pointnext"', "nx_width=8", "nx_centres=[32,16,8,4]",
                 "nx_neighbours=[8,8,4,4]", "nx_widths=[16,16,32,32]", "nx_blocks=[1,1,0,1]",
                 f"out_dir=\"{tmp / 'pnx'}\""])
px = json.loads((tmp / "pnx" / "history.json").read_text())
assert len(px["val"]) == 2 and all(np.isfinite(px["train_loss"])), "a PointNeXt run trains and validates"
px_cfg = train_clip.TrainConfig(**json.loads((tmp / "pnx" / "config.json").read_text()))
px_model = train_clip.build_model(px_cfg)
px_model.load_state_dict(load_checkpoint(tmp / "pnx" / "best.pt")["model_state_dict"])
assert type(px_model.encoders["gas"]).__name__ == "PointNeXtEncoder" and len(px_model.encoders["gas"].stages) == 4
for bad in (['encoder="pointnet3"'], ['sa_sampling="random"'], ['encoder="pointnet2"', "sa_centres=[16,32]"],
            ['encoder="pointnet2"', "sa_neighbours=[8]"], ['encoder="pointnext"', "nx_blocks=[1,1]"],
            ['encoder="pointnext"', "nx_centres=[8,16,4,2]"], ['encoder="pointnext"', "nx_expansion=0"],
            ['encoder="vn_pointnet"', "vn_widths=[8]"], ['encoder="vn_pointnet"', "vn_widths=[0,8,8,8]"],
            ['encoder="vn_pointnet"', "principal_axes=true"], ['encoder="vn_pointnet"', "pointnet_checkpoint=true"],
            ['encoder="vn_pointnet"', "learned_frame=true"], ["learned_frame=true", "principal_axes=true"],
            ["learned_frame=true", "lf_widths=[8,8]"], ["learned_frame=true", "lf_points=2"],
            ["learned_frame=true", 'inputs="no_velocities"'], ["lf_checkpoint=true"]):
    try:
        train_clip.TrainConfig.from_file(None, bad)
        raise AssertionError(f"{bad} should be refused")
    except SystemExit:
        pass
train_clip.main(["--set", *common, "epochs=1", "learned_frame=true", "lf_widths=[8]", "lf_scalar_widths=[16]",
                 "lf_points=32", f"out_dir=\"{tmp / 'learned'}\""])
lh = json.loads((tmp / "learned" / "history.json").read_text())
assert len(lh["val"]) == 2 and all(np.isfinite(lh["train_loss"])), "a learned-frame run trains and validates"
lf_dict = json.loads((tmp / "learned" / "config.json").read_text())
lf_model = train_clip.build_model(train_clip.TrainConfig(**lf_dict))
lf_model.load_state_dict(load_checkpoint(tmp / "learned" / "best.pt")["model_state_dict"])
assert lf_dict["learned_frame"] is True and lf_model.frames is not None and lf_model.frames["dm"].points == 32
older_lf = train_clip.TrainConfig(**{k: v for k, v in lf_dict.items() if not k.startswith(("learned_frame", "lf_"))})
assert train_clip.build_model(older_lf).frames is None, "configs written before the option: no frame network"
train_clip.main(["--set", *common, "epochs=1", "principal_axes=true", f"out_dir=\"{tmp / 'principal'}\""])
pr = json.loads((tmp / "principal" / "history.json").read_text())
assert len(pr["val"]) == 2 and all(np.isfinite(pr["train_loss"])), "a principal-axes run trains and validates"
pr_dict = json.loads((tmp / "principal" / "config.json").read_text())
pr_model = train_clip.build_model(train_clip.TrainConfig(**pr_dict))
pr_model.load_state_dict(load_checkpoint(tmp / "principal" / "best.pt")["model_state_dict"])
assert pr_dict["principal_axes"] is True and pr_model.principal_axes
older = train_clip.TrainConfig(**{k: v for k, v in pr_dict.items() if k != "principal_axes"})
assert older.principal_axes is False and not train_clip.build_model(older).principal_axes, "older runs: off"
keep = train_clip.build_datasets
train_clip.build_datasets = lambda cfg, stats=None: (Synthetic(96, 1, True), Synthetic(40, 2, True))   # the same clouds each run
train_clip.main(["--set", *common, "epochs=1", f"out_dir=\"{tmp / 'pn_plain'}\""])
train_clip.main(["--set", *common, "epochs=1", "pointnet_checkpoint=true", f"out_dir=\"{tmp / 'pn_redo'}\""])
train_clip.build_datasets = keep
h_plain, h_redo = (json.loads((tmp / d / "history.json").read_text()) for d in ("pn_plain", "pn_redo"))
assert h_plain["train_loss"] == h_redo["train_loss"], "pointnet_checkpoint: the same training losses"
assert [v["r1/mean"] for v in h_plain["val"]] == [v["r1/mean"] for v in h_redo["val"]], "and the same val R@1"
rd_dict = json.loads((tmp / "pn_redo" / "config.json").read_text())
rd_model = train_clip.build_model(train_clip.TrainConfig(**rd_dict))
rd_model.load_state_dict(load_checkpoint(tmp / "pn_redo" / "best.pt")["model_state_dict"])
assert rd_dict["pointnet_checkpoint"] is True and all(e.checkpoint for e in rd_model.encoders.values())
no_option = {k: v for k, v in rd_dict.items() if k != "pointnet_checkpoint"}
assert not train_clip.TrainConfig(**no_option).pointnet_checkpoint, "configs written before the option: off"
train_clip.main(["--set", *common, "epochs=1", 'encoder="vn_pointnet"', "vn_widths=[8,16]", "vn_scalar_widths=[16,32]",
                 f"out_dir=\"{tmp / 'vn'}\""])
vh = json.loads((tmp / "vn" / "history.json").read_text())
assert len(vh["val"]) == 2 and all(np.isfinite(vh["train_loss"])), "a Vector Neurons run trains and validates"
vn_model = train_clip.build_model(train_clip.TrainConfig(**json.loads((tmp / "vn" / "config.json").read_text())))
vn_model.load_state_dict(load_checkpoint(tmp / "vn" / "best.pt")["model_state_dict"])
assert type(vn_model.encoders["dm"]).__name__ == "VNPointNetEncoder" and len(vn_model.encoders["dm"].blocks) == 2
assert train_clip.TrainConfig(**{k: v for k, v in pr_dict.items() if not k.startswith("vn_")}).vn_widths == \
    [32, 64, 128, 256], "older configs get the default widths"
ab_cfg = train_clip.TrainConfig(**json.loads((tmp / "ablation" / "config.json").read_text()))
rebuilt = train_clip.build_model(ab_cfg)
rebuilt.load_state_dict(load_checkpoint(tmp / "ablation" / "best.pt")["model_state_dict"])
assert ab_cfg.point_invariants and rebuilt.encoders["dm"][0][0].in_features == 3 + 1, "DM: positions + distance"
assert ab_cfg.drop_inputs == ["stars.age"] and rebuilt.encoders["stars"][0][0].in_features == 3 + 1 + 1, \
    "stars: positions + metallicity (age hidden) + distance"
assert train_clip.TrainConfig(**{k: v for k, v in json.loads((tmp / "ablation" / "config.json").read_text()).items()
                                 if k != "drop_inputs"}).drop_inputs == [], "older configs hide nothing"
for bad in ('inputs="no_positions"', 'loss_pairs="dm_anchor"', 'patch_centres="random"', "shared_encoder=true",
            'dm_aperture="r200c"', 'drop_inputs=["stars.x"]', 'drop_inputs=["stars.mass"]', 'drop_inputs=["age"]'):
    try:
        train_clip.TrainConfig.from_file(None, [bad])
        raise AssertionError(f"{bad} should be refused")
    except SystemExit:
        pass
try:
    train_clip.TrainConfig.from_file(None, ['modalities=["stars","dm"]', 'drop_inputs=["gas.sf"]'])
    raise AssertionError("hiding a column of a modality that is not trained should be refused")
except SystemExit:
    pass
print(f"PASS training run: loss {hist['train_loss'][0]:.2f} -> {hist['train_loss'][-1]:.2f}, val R@1 "
      f"{hist['val'][0]['r1/mean']:.0%} -> {hist['val'][-1]['r1/mean']:.0%} (chance {hist['val'][0]['chance/mean']:.0%})"
      "; resume continues the history; the shuffle control runs; a run without velocities, with a stars anchor, a "
      "shared encoder, EMA, point invariants and the stars' age hidden runs and its checkpoint reloads; PointNet++ "
      "and PointNeXt runs train "
      "and their checkpoints reload; a principal-axes run trains and reloads, and configs written before the option "
      "leave it off; a run with pointnet_checkpoint gives the plain run's losses and R@1 and reloads; a Vector "
      "Neurons run trains and reloads; unknown option values, bad PointNet++ levels, PointNeXt stages or Vector "
      "Neurons widths, principal axes with Vector Neurons and pointnet_checkpoint without PointNet are refused")

# ---------------------------------------------------------------- scoring finished runs, linear probes (Phase D)
import h5py                                                                            # noqa: E402
from galaxyclip3d.evaluation import embed, load_run, retrieval_scores, untrained_model  # noqa: E402
from galaxyclip3d.probes import PROPERTIES, auc, load_targets, lookup, r2, ridge_probe  # noqa: E402

cfg_run, model_run, ck_run = load_run(tmp / "run")
val_ds = Synthetic(40, 2, True)
ref = train_clip.evaluate(model_run, torch.utils.data.DataLoader(val_ds, 16), torch.device("cpu"), cfg_run, None)
got = embed({"run": model_run, "untrained": untrained_model(cfg_run)}, val_ds, batch_size=16, workers=0,
            per_cloud=lambda c: c[:, :3].std(0))
res = retrieval_scores(got["run"], got["mask"], got["mstar"], ks=tuple(cfg_run.ks), mass_bin_dex=cfg_run.mass_bin_dex)
assert set(ref) == set(res) and all(abs(res[k] - ref[k]) < 1e-6 for k in ref), "same numbers as the trainer's evaluate"
assert got["run"]["stars"].shape == (40, 32) and got["per_cloud"]["gas"].shape == (40, 3) and got["mask"].shape == (40, 4)
assert not np.allclose(got["run"]["stars"], got["untrained"]["stars"]), "the untrained model differs from the trained"
again = embed({"u": untrained_model(cfg_run)}, val_ds, batch_size=16, workers=0)
assert np.allclose(again["u"]["stars"], got["untrained"]["stars"]), "the untrained weights are seeded"
g = np.random.default_rng(5)
x = g.normal(size=(600, 20))
y = x @ g.normal(size=20) + 0.1 * g.normal(size=600)
fit = ridge_probe(x[:400], y[:400], x[400:500], y[400:500], x[500:], y[500:])
assert fit["val"] > 0.95 and fit["test"] > 0.95 and fit["n_test"] == 100, fit
noise = ridge_probe(x[:400], g.normal(size=400), x[400:500], g.normal(size=100), x[500:], g.normal(size=100))
assert noise["test"] < 0.1, noise
lab = (x[:, 0] > 0).astype(float)
cls = ridge_probe(x[:400], lab[:400], x[400:500], lab[400:500], x[500:], lab[500:], score="auc")
assert cls["test"] > 0.95, cls
assert auc(np.array([0, 0, 1, 1]), np.array([.1, .2, .8, .9])) == 1.0
assert auc(np.array([0, 0, 1, 1]), np.array([.9, .8, .2, .1])) == 0.0
assert auc(np.array([0, 1, 0, 1]), np.array([.5, .5, .5, .5])) == 0.5
assert abs(r2(y, y) - 1.0) < 1e-12 and abs(r2(y, np.full_like(y, y.mean()))) < 1e-12
troot = tmp / "targets"
(troot / "snap_099").mkdir(parents=True)
with h5py.File(troot / "snap_099" / "targets.h5", "w") as f:
    grp = f.create_group("galaxies")
    grp["subhalo"] = np.array([3, 1, 2])
    for column in {c for c, _, _ in PROPERTIES.values()}:
        grp[column] = np.array([-15.0, -10.0, -15.0]) if column == "log_ssfr" else np.array([10.0, 0.0, -1.0])
tg = load_targets(troot, 99)
assert np.isclose(tg["vmax"][0], 1.0) and np.isnan(tg["vmax"][1:]).all(), "log10 of positive values, else NaN"
assert tg["log_mstar_total"][2] == -1.0, "properties stored as logs stay as they are"
assert tg["log_mgas_total"][0] == 10.0 and np.isnan(tg["log_mgas_total"][1:]).all(), "no gas (mass floor) is left out"
assert np.array_equal(tg["log_sfr"], [10.0, 0.0, -1.0]), "star-formation rates above the floor are kept"
assert np.isnan(tg["log_ssfr"][[0, 2]]).all() and tg["log_ssfr"][1] == -10.0 and \
    np.array_equal(tg["quenched"], [1.0, 0.0, 1.0]), "the sSFR floor becomes the yes/no property quenched"
lk = lookup(tg, [2, 3, 8])
assert lk["log_mstar_total"][0] == -1.0 and lk["log_mstar_total"][1] == 10.0 and np.isnan(lk["log_mstar_total"][2])
print("PASS Phase D helpers: a reloaded run scores exactly as the trainer's evaluation, one pass embeds several models "
      "and per-cloud statistics, the untrained model is seeded; ridge probes recover a linear signal (R^2 "
      f"{fit['test']:.3f}), not noise ({noise['test']:.3f}), and a class (AUC {cls['test']:.3f}); AUC, R^2, targets "
      "and lookup by subhalo behave")
# ---------------------------------------------------------------- Stage E: fewer modalities (no HI)
class Without(torch.utils.data.Dataset):
    """A dataset whose items lack one modality, as PointCloudDataset(modalities=...) returns them."""

    def __init__(self, ds, drop):
        self.ds, self.drop = ds, drop

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        item = {k: v for k, v in self.ds[i].items() if k != self.drop}
        item["mask"] = item["mask"].clone()
        item["mask"][MODALITIES.index(self.drop)] = False
        return item


train_clip.build_datasets = lambda cfg, stats=None: (Without(Synthetic(96, 1, False), "hi"), Without(Synthetic(40, 2, True), "hi"))
train_clip.main(["--set", *common, "epochs=2", 'modalities=["gas","stars","dm"]', f"out_dir=\"{tmp / 'stage_e'}\""])
se = json.loads((tmp / "stage_e" / "history.json").read_text())
assert set(se["pair_loss"][0]) == {"stars-dm", "stars-gas", "dm-gas"}, "only the pairs of the kept modalities"
directions = {k.split("/", 1)[1] for k in se["val"][-1] if "->" in k}
assert directions == {f"{a}->{b}" for a in ("stars", "dm", "gas") for b in ("stars", "dm", "gas") if a != b}, \
    "only the 6 directions of stars, dark matter and gas are scored"
assert se["val"][-1]["r1/mean_no_gas_hi"] == se["val"][-1]["r1/mean"], "without HI both means are the same"
se_cfg, se_model, _ = load_run(tmp / "stage_e")
assert se_cfg.modalities == ["stars", "dm", "gas"], "kept in the order of MODALITIES"
assert set(se_model.encoders) == {"stars", "dm", "gas"}, "one encoder per kept modality; the checkpoint reloads"
val3 = Without(Synthetic(40, 2, True), "hi")
ref3 = train_clip.evaluate(se_model, torch.utils.data.DataLoader(val3, 16), torch.device("cpu"), se_cfg, None)
got3 = embed({"e": se_model}, val3, batch_size=16, workers=0)
res3 = retrieval_scores(got3["e"], got3["mask"], got3["mstar"], ks=tuple(se_cfg.ks), mass_bin_dex=se_cfg.mass_bin_dex)
assert set(got3["e"]) == {"stars", "dm", "gas"} and set(ref3) == set(res3)
assert all(abs(res3[k] - ref3[k]) < 1e-6 for k in ref3), "scoring helpers match the trainer without HI too"
old = embed({"run": model_run}, val3, batch_size=16, workers=0)                     # a four-modality run without HI
r_old = retrieval_scores(old["run"], old["mask"], old["mstar"])
r_all = retrieval_scores(got["run"], got["mask"], got["mstar"])
kept = [k for k in r_all if k.startswith("r1/") and "->" in k and "hi" not in k]
assert set(old["run"]) == {"stars", "dm", "gas"} and all(r_old[k] == r_all[k] for k in kept), \
    "a four-modality run scored without HI keeps its numbers for the other directions"
assert abs(r_old["r1/mean"] - np.mean([r_all[k] for k in kept])) < 1e-9, "its mean is over the 6 directions"
for bad in (['modalities=["stars"]'], ['modalities=["stars","xray"]'], ['modalities=["dm","dm"]'],
            ["min_particles=-1"], ["points=4096", "min_particles=2048"],
            ['modalities=["dm","gas"]', 'loss_pairs="stars_anchor"']):
    try:
        train_clip.TrainConfig.from_file(None, bad)
        raise AssertionError(f"{bad} should be refused")
    except SystemExit:
        pass
print("PASS Stage E: a run without HI trains and scores only stars, dark matter and gas (3 pair losses, 6 "
      "directions), reloads with three encoders and scores the same with the Phase D helpers; a four-modality run "
      "scored without HI keeps its numbers for the other directions; too few, unknown or repeated modalities, a "
      "threshold below the points and a stars anchor without stars are refused")
# ---------------------------------------------------------------- Stage F: whole galaxies with a size input
class WithSize(torch.utils.data.Dataset):
    """Items with a last log_size column per cloud (the same for every point, zero for an empty cloud), as
    PointCloudDataset(radius="full", size_input=True) returns them."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        item = dict(self.ds[i])
        for m in MODALITIES:
            c = item[m]
            size = torch.full((c.shape[0], 1), float(np.log10(2 + i % 5))) if c.any() else torch.zeros(c.shape[0], 1)
            item[m] = torch.cat([c, size], dim=1)
        return item


from galaxyclip3d.pointclouds.sampling import cloud_features                           # noqa: E402
seen.clear()
train_clip.PointCloudDataset = lambda root, split, **kw: seen.append((split, kw["radius"], kw["size_input"]))
real_build(train_clip.TrainConfig.from_file(None, ['radius="full"', "size_input=true"]))
real_build(train_clip.TrainConfig.from_file(None, []))
train_clip.PointCloudDataset = real_dataset
assert seen == [("train", "full", True), ("val", "full", True), ("train", 5.0, False), ("val", 5.0, False)], seen
train_clip.build_datasets = lambda cfg, stats=None: (WithSize(Synthetic(96, 1, False)), WithSize(Synthetic(40, 2, True)))
sized = ['radius="full"', "size_input=true"]
train_clip.main(["--set", *common, *sized, "epochs=2", f"out_dir=\"{tmp / 'stage_f'}\""])
sf_cfg, sf_model, _ = load_run(tmp / "stage_f")
assert sf_cfg.radius == "full" and sf_cfg.size_input
assert all(sf_model.encoders[m].point_mlp[0].in_features == len(FEATURES[m]) + 1 for m in MODALITIES), \
    "every encoder one input wider"
hide = 'drop_inputs=["stars.log_size","dm.log_size","gas.log_size","hi.log_size"]'
train_clip.main(["--set", *common, *sized, hide, "epochs=1", f"out_dir=\"{tmp / 'stage_f_nosize'}\""])
_, ns_model, _ = load_run(tmp / "stage_f_nosize")
assert all(ns_model.encoders[m].point_mlp[0].in_features == len(FEATURES[m]) for m in MODALITIES), \
    "log_size hidden again: the encoders see the columns of a run without it"
xb = next(iter(torch.utils.data.DataLoader(WithSize(Synthetic(8, 3, True)), 8)))
a = ns_model({m: xb[m] for m in MODALITIES})
xb2 = {m: xb[m].clone() for m in MODALITIES}
for m in MODALITIES:
    xb2[m][..., -1] += 3.0
b = ns_model(xb2)
assert all(torch.allclose(a[m], b[m]) for m in MODALITIES), "a hidden log_size changes nothing"
b2 = sf_model(xb2)
assert any(not torch.allclose(sf_model({m: xb[m] for m in MODALITIES})[m], b2[m]) for m in MODALITIES), \
    "a seen log_size matters"
train_clip.main(["--set", *common, *sized, "epochs=1", "principal_axes=true", f"out_dir=\"{tmp / 'stage_f_pa'}\""])
x = WithSize(Synthetic(4, 5, True))[0]["stars"].unsqueeze(0)
assert torch.equal(principal_frame(x)[..., -1], x[..., -1]), "principal axes leave log_size alone"
assert cloud_features("dm", True) == FEATURES["dm"] + ("log_size",) and input_columns("dm", "no_scalars", True) == \
    list(range(6)) and input_columns("dm", "all", True) == list(range(7))
assert train_clip.TrainConfig.from_file(None, []).size_input is False, "older configs: no size input"
for bad in (["size_input=true"], ['drop_inputs=["stars.log_size"]'], ['radius="half"'],
            ['radius="full"', 'dm_aperture="vmax"'], [*sized, 'drop_inputs=["stars.size"]']):
    try:
        train_clip.TrainConfig.from_file(None, bad)
        raise AssertionError(f"{bad} should be refused")
    except SystemExit:
        pass
# raw stores: positions and velocities reach the datasets, validation gets the training statistics, the run saves
# them (file and checkpoints), reuses them on resume, and evaluation standardizes with them
seen.clear()


class FakeSet:
    def __init__(self, split, kw):
        self.stats = kw["stats"] if kw["stats"] is not None else {"stars": {"age": {"mean": 1.0, "std": 2.0}}}
        seen.append((split, kw["positions"], kw["velocities"], kw["stats"], kw["position_unit_kpc"],
                     kw["velocity_unit_kms"]))


train_clip.PointCloudDataset = lambda root, split, **kw: FakeSet(split, kw)
tr_, va_ = real_build(train_clip.TrainConfig.from_file(None, ['radius="full"', 'positions="kpc"', 'velocities="kms"',
                                                              "position_unit_kpc=100", "velocity_unit_kms=200"]))
assert seen == [("train", "kpc", "kms", None, 100, 200), ("val", "kpc", "kms", tr_.stats, 100, 200)], \
    "val gets the training statistics, and both the fixed units"
train_clip.PointCloudDataset = real_dataset


class StatsSet(torch.utils.data.Dataset):
    """Synthetic galaxies carrying statistics, as PointCloudDataset does."""

    def __init__(self, ds, stats):
        self.ds, self.stats = ds, stats

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[i]


given = []
stats_a = {"stars": {"age": {"mean": 3.0, "std": 1.5}}}
train_clip.build_datasets = lambda cfg, stats=None: (given.append(stats) or StatsSet(Synthetic(96, 1, False),
                                                                                       stats or stats_a),
                                                     StatsSet(Synthetic(40, 2, True), stats or stats_a))
train_clip.main(["--set", *common, "epochs=1", 'positions="kpc"', f"out_dir=\"{tmp / 'stage_f_raw'}\""])
assert json.loads((tmp / "stage_f_raw" / "feature_stats.json").read_text()) == stats_a and given == [None]
assert load_checkpoint(tmp / "stage_f_raw" / "best.pt")["feature_stats"] == stats_a
assert load_checkpoint(tmp / "stage_f_raw" / "latest.pt")["feature_stats"] == stats_a
train_clip.main(["--set", *common, "epochs=2", 'positions="kpc"', f"out_dir=\"{tmp / 'stage_f_raw'}\""])
assert given == [None, stats_a], "a resumed run standardizes with its saved statistics"
rcfg, _, _ = load_run(tmp / "stage_f_raw")
assert rcfg.feature_stats == str(tmp / "stage_f_raw" / "feature_stats.json") and rcfg.positions == "kpc"
import galaxyclip3d.evaluation as evaluation_mod                                        # noqa: E402
got = []
real_eval_ds = evaluation_mod.PointCloudDataset
evaluation_mod.PointCloudDataset = lambda root, split, **kw: got.append(kw)
evaluation_mod.run_dataset(rcfg, "val")
evaluation_mod.PointCloudDataset = real_eval_ds
assert got[0]["stats"] == stats_a and got[0]["positions"] == "kpc", "evaluation standardizes as the run did"
assert got[0]["position_unit_kpc"] == 1.0 and got[0]["velocity_unit_kms"] == 1.0, "evaluation uses the run's units"
for bad in (['positions="unit"'], ['velocities="c"'], ['radius="full"', "size_input=true", 'positions="kpc"'],
            ["position_unit_kpc=0"], ["velocity_unit_kms=-200"]):
    try:
        train_clip.TrainConfig.from_file(None, bad)
        raise AssertionError(f"{bad} should be refused")
    except SystemExit:
        pass
print("PASS Stage F, raw stores: positions and velocities reach the datasets and validation gets the training "
      "statistics; the run saves them (feature_stats.json, best.pt, latest.pt), reuses them on resume, and "
      "load_run + run_dataset standardize with them; unknown positions or velocities and size_input with kpc are "
      "refused")
print("PASS Stage F: radius full and size_input reach the datasets; a run with the size input trains, reloads with "
      "every encoder one input wider, and hiding log_size (drop_inputs) restores the plain widths and makes it "
      "irrelevant; principal axes leave it alone; size_input at a sphere, log_size without it, an unknown radius "
      "and a dark-matter aperture with whole galaxies are refused")

# memory queue: GalaxyCLIP-2D's queue of extra negatives in the 3D trainer (queue.GalaxyQueue, queue_rows)
from galaxyclip3d.multimodal import queued_info_nce_loss                               # noqa: E402
from galaxyclip3d.queue import GalaxyQueue                                             # noqa: E402

f16 = train_clip.TrainConfig.from_file(str(REPO / "configs/clip_stage_f_f16.json"), [])
assert [train_clip.queue_rows(f16, e) for e in (1, 10, 11, 12, 85, 86, 87, 600)] == \
    [0, 0, 64, 128, 4800, 4864, 4864, 4864], "f16: 64 more per epoch from epoch 11, at most 20 batches in all"
f17 = train_clip.TrainConfig.from_file(str(REPO / "configs/clip_stage_f_f17.json"), [])
assert [train_clip.queue_rows(f17, e) for e in (10, 11, 15, 16, 20, 21, 385, 386, 600)] == \
    [0, 64, 64, 128, 128, 192, 4800, 4864, 4864], "f17: 64 more every 5 epochs from epoch 11 (each step held 4 epochs)"
f20 = train_clip.TrainConfig.from_file(str(REPO / "configs/clip_stage_f_f20.json"), [])
assert [train_clip.queue_rows(f20, e) for e in (10, 11, 20, 21, 30, 31, 591, 600, 761)] == \
    [0, 64, 64, 128, 128, 192, 3776, 3776, 4864], "f20: 64 more every 10 epochs from epoch 11 (3,776 by epoch 600)"
f21 = train_clip.TrainConfig.from_file(str(REPO / "configs/clip_stage_f_f21.json"), [])
assert [train_clip.queue_rows(f21, e) for e in (10, 11, 41, 51, 600)] == [0, 64, 256, 320, 3776] and \
    not f21.learn_temperature and f21.temperature == 0.07, "f21: f20's schedule with the temperature fixed at 0.07"
f22 = train_clip.TrainConfig.from_file(str(REPO / "configs/clip_stage_f_f22.json"), [])
assert [train_clip.queue_rows(f22, e) for e in (10, 11, 20, 21, 31, 131, 171, 600)] == \
    [0, 64, 64, 80, 96, 256, 320, 992] and not f22.learn_temperature and f22.temperature == 0.07, \
    "f22: f21 with 16 more every 10 epochs instead of 64 (992 by epoch 600)"
assert train_clip.queue_rows(train_clip.TrainConfig(), 50) == 0, "no queue by default"
every3 = train_clip.TrainConfig(queue_size=8, queue_start_epoch=2, queue_ramp_step=8, queue_ramp_every=3)
assert [train_clip.queue_rows(every3, e) for e in range(1, 9)] == [0, 8, 8, 8, 16, 16, 16, 24]

qm, qd = ("stars", "dm", "gas"), 4


def qbatch(start, b=4, gas=True):
    """b galaxies numbered start.. whose embeddings hold their number; lineage = number // 2."""
    e = {m: torch.zeros(b, qd) + torch.arange(start, start + b, dtype=torch.float32)[:, None] for m in qm}
    msk = torch.ones(b, 3, dtype=torch.bool)
    msk[:, 2] = gas
    num = torch.arange(start, start + b)
    return e, msk, num, num // 2


q = GalaxyQueue(qm)
q.resize(6)
for s in (0, 4, 8):
    q.push(*qbatch(s))
assert q.filled == 6 and sorted(q.negatives()["stars"][1].tolist()) == [6, 7, 8, 9, 10, 11], "full: the newest 6"
q.resize(10)
assert q.filled == 6 and q.ids[:6].tolist() == [6, 7, 8, 9, 10, 11], "growing keeps every row, oldest first"
q.push(*qbatch(12, gas=False))
neg = q.negatives()
assert sorted(neg["dm"][1].tolist()) == list(range(6, 16)) and sorted(neg["gas"][1].tolist()) == list(range(6, 12)), \
    "galaxies without gas are no gas negatives"
assert torch.equal(neg["stars"][0][:, 0], neg["stars"][1].float()) and torch.equal(neg["stars"][2], neg["stars"][1] // 2)
q.resize(3)
assert q.filled == 3 and q.ids.tolist() == [13, 14, 15], "shrinking keeps the newest rows"
q.push(*qbatch(16, b=2))
assert sorted(q.negatives()["stars"][1].tolist()) == [15, 16, 17], "the oldest rows are overwritten first"
q.resize(0)
assert q.negatives() == {} and q.emb is None

torch.manual_seed(1)
nb, lab = 8, torch.arange(8)
zq = {m: torch.nn.functional.normalize(torch.randn(nb, qd), dim=1) for m in qm}
m3, gid = torch.ones(nb, 3, dtype=torch.bool), torch.arange(nb)
plain, _ = masked_all_pairs_loss(zq, m3, 0.1, modalities=qm)
empty, _ = masked_all_pairs_loss(zq, m3, 0.1, modalities=qm, queue={}, ids=gid, lineage=gid)
assert torch.equal(plain, empty), "an empty queue leaves the 2D loss"
other = {m: torch.nn.functional.normalize(torch.randn(5, qd), dim=1) for m in qm}
got = queued_info_nce_loss(zq["stars"], zq["dm"], 0.1, (other["stars"], gid[:5] + 100, gid[:5] + 100),
                           (other["dm"], gid[:5] + 100, gid[:5] + 100), gid, gid)
ce = torch.nn.functional.cross_entropy
want = 0.5 * (ce(torch.cat([zq["stars"] @ zq["dm"].t(), zq["stars"] @ other["dm"].t()], 1) / 0.1, lab)
              + ce(torch.cat([zq["dm"] @ zq["stars"].t(), zq["dm"] @ other["stars"].t()], 1) / 0.1, lab))
assert torch.allclose(got, want, atol=1e-6) and got > info_nce_loss(zq["stars"], zq["dm"], 0.1), \
    "queued rows are extra columns of the logits"
za = torch.nn.functional.normalize(torch.randn(nb, qd), dim=1)          # a well-trained pair: partners nearly equal
zb = torch.nn.functional.normalize(za + 0.05 * torch.randn(nb, qd), dim=1)
sim, eye = za @ zb.t() / 0.1, torch.eye(nb, dtype=torch.bool)
own_masked = 0.5 * (ce(torch.cat([sim, sim.masked_fill(eye, float("-inf"))], 1), lab)
                    + ce(torch.cat([sim.t(), sim.t().masked_fill(eye, float("-inf"))], 1), lab))
got = queued_info_nce_loss(za, zb, 0.1, (za, gid, gid), (zb, gid, gid), gid, gid)
assert torch.allclose(got, own_masked, atol=1e-6), "a galaxy's own queued copy is never its negative"
unmasked = queued_info_nce_loss(za, zb, 0.1, (za, gid + 100, gid), (zb, gid + 100, gid), gid, gid)
assert unmasked > got + 0.5, "as a negative, its own copy would count its partner against it (about log 2)"
twins = queued_info_nce_loss(za, zb, 0.1, (za, gid + 100, gid), (zb, gid + 100, gid), gid, gid, mask_twins=True)
assert torch.allclose(twins, own_masked, atol=1e-6), "mask_twins drops queued rows of the same lineage"
nolin = torch.full_like(gid, -1)
unknown = queued_info_nce_loss(za, zb, 0.1, (za, gid + 100, nolin), (zb, gid + 100, nolin), gid, nolin,
                               mask_twins=True)
assert torch.allclose(unknown, unmasked, atol=1e-6), "an unknown lineage (-1) makes no twins"
log_t = torch.tensor(0.1).log().requires_grad_(True)                # a learned temperature, as f14-f16 use
learned = queued_info_nce_loss(za, zb, log_t.exp(), (za, gid, gid), (zb, gid, gid), gid, gid, mask_twins=True)
learned.backward()
assert torch.allclose(learned, own_masked, atol=1e-6) and torch.isfinite(log_t.grad), \
    "with its own copy queued and a learned temperature, the temperature's gradient stays finite (f16's NaN)"
# normalized negatives (queue_normalize_negatives, g10): every negative of a row counts n_batch / n_valid of that row
plain_b = info_nce_loss(za, zb, 0.1)
copies = queued_info_nce_loss(za, zb, 0.1, (za, gid, gid), (zb, gid, gid), gid, gid, normalize=True)
assert torch.allclose(copies, plain_b, atol=1e-5) and own_masked > copies + 1e-3, \
    "normalized, a queue repeating the batch's other partners scores exactly the batch's own loss (summed: more)"
none_q = (torch.zeros(0, qd), torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long))
assert torch.equal(queued_info_nce_loss(za, zb, 0.1, none_q, none_q, gid, gid, normalize=True),
                   queued_info_nce_loss(za, zb, 0.1, none_q, none_q, gid, gid)), "without queued rows nothing changes"
flat, kq = torch.nn.functional.normalize(torch.ones(nb, qd), dim=1), 13      # a model that cannot tell galaxies apart
flat_q = (flat[:1].expand(kq, qd), torch.cat([gid[:1], torch.arange(100, 99 + kq)]), torch.full((kq,), -1))
guess = queued_info_nce_loss(flat, flat, 0.1, flat_q, flat_q, gid, gid, normalize=True)
summed = queued_info_nce_loss(flat, flat, 0.1, flat_q, flat_q, gid, gid)
assert abs(float(guess) - np.log(nb)) < 1e-5 and \
    abs(float(summed) - (np.log(nb + kq - 1) + (nb - 1) * np.log(nb + kq)) / nb) < 1e-5, \
    "guessing scores ln(batch) normalized at any queue size, ln(batch + valid queued) summed (galaxy 0's copy masked)"
oq = {m: torch.nn.functional.normalize(torch.randn(6, qd), dim=1) for m in ("a", "b")}
oq_ids, oq_lin = torch.tensor([0, 1, 100, 101, 102, 103]), torch.tensor([0, 1, 2, 50, 51, -1])
blocked = (gid[:, None] == oq_ids[None, :]) | ((gid[:, None] == oq_lin[None, :]) & (gid[:, None] >= 0))
log_w = float(np.log(nb - 1)) - ((nb - 1) + (~blocked).sum(1, keepdim=True)).float().log()   # 12 or 13 negatives


def weighted(z, partners, qz):
    """The definition: ln w added to every negative logit, batch and queued, the positive's left alone."""
    batch = z @ partners.t() / 0.1 + log_w * (1 - torch.eye(nb))
    return ce(torch.cat([batch, (z @ qz.t() / 0.1 + log_w).masked_fill(blocked, float("-inf"))], 1), lab)


got = queued_info_nce_loss(za, zb, 0.1, (oq["a"], oq_ids, oq_lin), (oq["b"], oq_ids, oq_lin), gid, gid,
                           mask_twins=True, normalize=True)
assert torch.allclose(got, 0.5 * (weighted(za, zb, oq["b"]) + weighted(zb, za, oq["a"])), atol=1e-5), \
    "each row's weight counts its own valid negatives (own copies and, with mask_twins, twins left out)"
log_t = torch.tensor(0.1).log().requires_grad_(True)
learned = queued_info_nce_loss(za, zb, log_t.exp(), (za, gid, gid), (zb, gid, gid), gid, gid, mask_twins=True,
                               normalize=True)
learned.backward()
assert torch.allclose(learned, plain_b, atol=1e-5) and torch.isfinite(log_t.grad), \
    "normalized, a learned temperature keeps finite gradients with own copies queued"


class SyntheticIds(Synthetic):
    """Synthetic galaxies with the ids the queue needs: two snapshots per lineage."""

    def __getitem__(self, i):
        item = super().__getitem__(i)
        item.update(snapshot=99 - 8 * (i % 2), subhalo=i, z0_subhalo=i // 2)
        return item


build_before = train_clip.build_datasets
train_clip.build_datasets = lambda cfg, stats=None: (SyntheticIds(96, 1, False), SyntheticIds(40, 2, True))
qrun = ["queue_size=16", "queue_start_epoch=2", "queue_ramp_step=16", "queue_max=32", "learn_temperature=true"]
train_clip.main(["--set", *common, "epochs=4", *qrun, f"out_dir=\"{tmp / 'queue'}\""])
qh = json.loads((tmp / "queue" / "history.json").read_text())
assert qh["queue"] == [0, 16, 32, 32] and all(np.isfinite(qh["train_loss"])), qh.get("queue")
train_clip.main(["--set", *common, "epochs=5", *qrun, f"out_dir=\"{tmp / 'queue'}\""])
qh = json.loads((tmp / "queue" / "history.json").read_text())
assert qh["queue"] == [0, 16, 32, 32, 32] and len(qh["train_loss"]) == 5, "a resumed run refills the queue"
train_clip.build_datasets = lambda cfg, stats=None: (SyntheticIds(96, 1, True), SyntheticIds(40, 2, True))
train_clip.main(["--set", *common, "epochs=2", f"out_dir=\"{tmp / 'noq'}\""])
train_clip.main(["--set", *common, "epochs=2", "queue_size=16", "queue_start_epoch=3", f"out_dir=\"{tmp / 'lateq'}\""])
assert json.loads((tmp / "noq" / "history.json").read_text())["train_loss"] == \
    json.loads((tmp / "lateq" / "history.json").read_text())["train_loss"], "before its first epoch the queue is idle"
for name, extra in (("qsum", []), ("qnorm", ["queue_normalize_negatives=true"])):    # frozen data: repeatable runs
    train_clip.main(["--set", *common, "epochs=3", *qrun, *extra, f"out_dir=\"{tmp / name}\""])
qs, qn = (json.loads((tmp / name / "history.json").read_text()) for name in ("qsum", "qnorm"))
assert qs["queue"] == qn["queue"] == [0, 16, 32] and all(np.isfinite(qn["train_loss"])) and \
    qn["train_loss"][0] == qs["train_loss"][0] and qn["train_loss"][1] < qs["train_loss"][1] - 0.1, \
    "a normalized run ramps the queue like the summed one, equals it before the queue starts and scores less after " \
    f"(summed {qs['train_loss']}, normalized {qn['train_loss']})"
loss_before = train_clip.masked_all_pairs_loss
calls = [0]


def diverging_loss(*args, **kwargs):            # finite for the first epoch (6 steps), NaN from the second
    calls[0] += 1
    loss, parts = loss_before(*args, **kwargs)
    return (loss * float("nan") if calls[0] > 6 else loss), parts


train_clip.masked_all_pairs_loss = diverging_loss
try:
    train_clip.main(["--set", *common, "epochs=4", f"out_dir=\"{tmp / 'nan'}\""])
    raise AssertionError("a run whose loss turns NaN should stop")
except SystemExit as stop:
    assert "no longer finite" in str(stop), stop
finally:
    train_clip.masked_all_pairs_loss = loss_before
nh = json.loads((tmp / "nan" / "history.json").read_text())
assert len(nh["train_loss"]) == 2 and np.isfinite(nh["train_loss"][0]) and not np.isfinite(nh["train_loss"][1])
assert load_checkpoint(tmp / "nan" / "best.pt")["epoch"] == 1, "best.pt keeps the last finite epoch"
train_clip.build_datasets = build_before
for bad in (["queue_size=16", "gpus=2"], ["queue_size=16", 'control="shuffle_pairs"'], ["queue_start_epoch=0"],
            ["queue_size=-1"], ["queue_ramp_every=0"], ["queue_normalize_negatives=true"]):
    try:
        train_clip.TrainConfig.from_file(None, bad)
        raise AssertionError(f"{bad} should be refused")
    except SystemExit:
        pass
print("PASS memory queue: f16's schedule (64 more per epoch from epoch 11 to 20 batches), f17's (64 more every "
      "5 epochs), f20's (64 more every 10 epochs; f21 the same with tau fixed at 0.07, f22 with 16 more), the queue keeps the "
      "newest galaxies with their modalities and ids through growing and shrinking, queued rows are extra logit "
      "columns, a galaxy's own copy (and with mask_twins its twins) is never its negative, runs ramp the queue and "
      "refill it on resume, it is idle before its first epoch, a learned temperature keeps finite gradients with own "
      "copies queued, a run whose loss turns NaN stops, and it is refused with several GPUs or a control; normalized "
      "negatives (queue_normalize_negatives) score exactly the batch's own loss with a queue of its partners' copies, "
      "ln(batch) for a model that guesses at any queue size, weigh each row by its own valid negatives, keep a learned "
      "temperature finite, train like the summed queue until it starts, and are refused without a queue")
# momentum queue (queue_momentum, g11), temperature floor (min_temperature, g13) and SogCLR (sogclr, g15)
import math                                                                              # noqa: E402
from galaxyclip3d.multimodal import sogclr_info_nce_loss                                 # noqa: E402
from galaxyclip3d.queue import SogCLRState                                              # noqa: E402

floor = MultiModalCLIP(DIMS, "pointnet", embed_dim=8, encoder_dim=8, learn_temperature=True, pointnet_widths=(8,),
                       min_temperature=0.02)
usual = MultiModalCLIP(DIMS, "pointnet", embed_dim=8, encoder_dim=8, learn_temperature=True, pointnet_widths=(8,))
with torch.no_grad():
    floor.logit_scale.fill_(math.log(1000.0))
    usual.logit_scale.fill_(math.log(1000.0))
assert abs(float(floor.temperature().detach()) - 0.02) < 1e-7 and abs(float(usual.temperature().detach()) - 0.01) < 1e-7, \
    "min_temperature floors the learned temperature; the default floor stays CLIP's 0.01"
assert train_clip.build_model(train_clip.TrainConfig.from_file(None, ["min_temperature=0.06", *common[:3]])) \
    .max_logit_scale == math.log(1 / 0.06), "the config's floor reaches the model"
train_clip.build_datasets = lambda cfg, stats=None: (SyntheticIds(96, 1, True), SyntheticIds(40, 2, True))
pushes, live = [], []
push_before, loss_before2 = train_clip.GalaxyQueue.push, train_clip.masked_all_pairs_loss


def recording_push(self, emb, mask, ids, lineage):
    pushes.append({m: v.detach().clone() for m, v in emb.items()})
    return push_before(self, emb, mask, ids, lineage)


def recording_loss(emb, *args, **kwargs):
    if "lineage" in kwargs:                      # the queue's loss call: the live embeddings of the step
        live.append({m: v.detach().clone() for m, v in emb.items()})
    return loss_before2(emb, *args, **kwargs)


train_clip.GalaxyQueue.push, train_clip.masked_all_pairs_loss = recording_push, recording_loss
try:
    gaps = {}
    for name, extra in (("qplain", []), ("qmom", ["queue_momentum=0.5"])):
        pushes.clear()
        live.clear()
        train_clip.main(["--set", *common, "epochs=3", *qrun, *extra, f"out_dir=\"{tmp / name}\""])
        assert len(pushes) == len(live) == 12, (len(pushes), len(live))      # 6 steps in each of epochs 2 and 3
        gaps[name] = [max(float((p[m] - q[m]).abs().max()) for m in p) for p, q in zip(pushes, live)]
finally:
    train_clip.GalaxyQueue.push, train_clip.masked_all_pairs_loss = push_before, loss_before2
mh = json.loads((tmp / "qmom" / "history.json").read_text())
assert max(gaps["qplain"]) == 0.0 and min(gaps["qmom"]) > 1e-4 and np.isnan(mh["momentum_cosine"][0]) and \
    all(0.0 < c <= 1.0 + 1e-6 for c in mh["momentum_cosine"][1:]) and all(np.isfinite(mh["train_loss"])), \
    f"the queue holds the live embeddings, or with queue_momentum the copy's ({gaps}, {mh['momentum_cosine']})"
ck = load_checkpoint(tmp / "qmom" / "latest.pt")
loaded = []
ema_load_before = train_clip.ModelEMA.load_state_dict
train_clip.ModelEMA.load_state_dict = lambda self, sd: loaded.append(sd) or ema_load_before(self, sd)
try:
    train_clip.main(["--set", *common, "epochs=4", *qrun, "queue_momentum=0.5", f"out_dir=\"{tmp / 'qmom'}\""])
finally:
    train_clip.ModelEMA.load_state_dict = ema_load_before
assert ck.get("queue_momentum") is not None and len(loaded) == 1 and \
    all(torch.equal(loaded[0][k], ck["queue_momentum"][k]) for k in ck["queue_momentum"]), \
    "the momentum copy is checkpointed and restored on resume"
# SogCLR: the batch's InfoNCE value, the global loss's gradient through per-galaxy running averages
torch.manual_seed(5)
n_s = 12
za_s = torch.nn.functional.normalize(torch.randn(n_s, 8), dim=-1)
zb_s = torch.nn.functional.normalize(torch.randn(n_s, 8), dim=-1)
ids_s = torch.arange(100, 100 + n_s)


def sog_grads(fn, za, zb, t):
    za, zb, t = za.clone().requires_grad_(), zb.clone().requires_grad_(), torch.tensor(t).requires_grad_()
    v = fn(za, zb, t)
    v.backward()
    return float(v.detach()), za.grad, zb.grad, t.grad


st = SogCLRState(1.0, n_s - 1)
same = sog_grads(lambda a, b, t: sogclr_info_nce_loss(a, b, t, st, st.rows(ids_s), ("stars", "dm")), za_s, zb_s, 0.05)
ref = sog_grads(lambda a, b, t: info_nce_loss(a, b, t), za_s, zb_s, 0.05)
assert abs(same[0] - ref[0]) < 1e-5 and all(torch.allclose(x, y, rtol=1e-4, atol=1e-5) for x, y in zip(same[1:], ref[1:])), \
    "with gamma 1 and |S| = batch - 1, SogCLR's value and gradient are the plain InfoNCE's"


def log_ghat(a, b, t):
    lg = a @ b.T / t
    off = (lg - lg.diagonal()[:, None]).masked_fill(torch.eye(len(a), dtype=torch.bool), float("-inf"))
    return torch.logsumexp(off, 1) - math.log(len(a) - 1)


st = SogCLRState(0.5, 1000)
rows_s = st.rows(ids_s)
sogclr_info_nce_loss(za_s, zb_s, 0.05, st, rows_s, ("stars", "dm"))
u_first = st.get("stars->dm", rows_s).clone()
za_2 = torch.nn.functional.normalize(za_s + 0.3 * torch.randn(n_s, 8), dim=-1)
got = sog_grads(lambda a, b, t: sogclr_info_nce_loss(a, b, t, st, rows_s, ("stars", "dm")), za_2, zb_s, 0.05)
assert torch.allclose(u_first, log_ghat(za_s, zb_s, 0.05), atol=1e-6) and torch.allclose(
    st.get("stars->dm", rows_s), torch.logaddexp(u_first + math.log(0.5), log_ghat(za_2, zb_s, 0.05) + math.log(0.5)),
    atol=1e-6), "a first visit is taken whole, later ones mix in with weight gamma"
u_ab, u_ba = st.get("stars->dm", rows_s).exp(), st.get("dm->stars", rows_s).exp()
want = sog_grads(lambda a, b, t: 0.5 * ((log_ghat(a, b, t).exp() / (1e-3 + u_ab)).mean()
                                        + (log_ghat(b, a, t).exp() / (1e-3 + u_ba)).mean()), za_2, zb_s, 0.05)
assert all(torch.allclose(x, y, rtol=1e-4, atol=1e-6) for x, y in zip(got[1:], want[1:])), \
    "the gradient is grad g^ / (1/|S| + u), u updated with this batch first"
st = SogCLRState(0.9, 18000)
hot = sog_grads(lambda a, b, t: sogclr_info_nce_loss(a, b, t, st, st.rows(ids_s), ("stars", "dm")), za_s, zb_s, 0.01)
assert np.isfinite(hot[0]) and all(bool(torch.isfinite(g).all()) for g in hot[1:]), "finite at the 0.01 floor"
emb_s = {m: torch.nn.functional.normalize(torch.randn(10, 8), dim=-1) for m in MODALITIES}
mask_s = torch.ones(10, len(MODALITIES), dtype=torch.bool)
mask_s[:3, MODALITIES.index("gas")] = False
st = SogCLRState(0.9, 50)
v_sog, parts_sog = masked_all_pairs_loss(emb_s, mask_s, 0.1, ids=ids_s[:10], sogclr=st)
v_plain, parts_plain = masked_all_pairs_loss(emb_s, mask_s, 0.1)
assert abs(float(v_sog) - float(v_plain)) < 1e-5 and parts_sog.keys() == parts_plain.keys() and \
    set(st.log_u) == {f"{x}->{y}" for a, b in pairs(MODALITIES) for x, y in ((a, b), (b, a))} and \
    st.row_of == {100 + i: i for i in range(10)} and torch.equal(st.rows(ids_s[:10].flip(0)), torch.arange(9, -1, -1)), \
    "every pair and direction keeps its own averages, galaxies keep their rows by id, the value is the plain loss"
try:
    masked_all_pairs_loss(emb_s, mask_s, 0.1, ids=ids_s[:10], sogclr=st,
                          queue={m: (emb_s[m][:2], ids_s[:2], ids_s[:2]) for m in MODALITIES})
    raise AssertionError("sogclr with a queue should be refused")
except ValueError:
    pass
train_clip.main(["--set", *common, "epochs=2", "sogclr=true", "learn_temperature=true", f"out_dir=\"{tmp / 'sog'}\""])
sog_h = json.loads((tmp / "sog" / "history.json").read_text())
sog_ck = load_checkpoint(tmp / "sog" / "latest.pt")["sogclr"]
want_ids = sorted((99 - 8 * (i % 2)) * 2**32 + i for i in range(96))
assert all(np.isfinite(sog_h["train_loss"])) and sorted(sog_ck["ids"].tolist()) == want_ids and \
    bool(torch.isfinite(sog_ck["log_u"]["stars->dm"]).all()) and sog_ck["n_negatives"] == 95, \
    "a SogCLR run trains, gives each training galaxy a row and checkpoints its averages (|S| = 96 - 1)"
sog_loaded = []
sog_load_before = SogCLRState.load_state_dict
SogCLRState.load_state_dict = lambda self, sd, device=None: sog_loaded.append(sd) or sog_load_before(self, sd, device)
try:
    train_clip.main(["--set", *common, "epochs=3", "sogclr=true", "learn_temperature=true",
                     f"out_dir=\"{tmp / 'sog'}\""])
finally:
    SogCLRState.load_state_dict = sog_load_before
assert len(sog_loaded) == 1 and torch.equal(sog_loaded[0]["ids"], sog_ck["ids"]) and \
    len(load_checkpoint(tmp / "sog" / "latest.pt")["sogclr"]["ids"]) == 96, "resumed with its averages, no new rows"
train_clip.build_datasets = build_before
for bad in (["queue_momentum=0.5"], ["queue_size=16", "queue_momentum=1.0"], ["queue_size=16", "queue_momentum=-0.1"],
            ["min_temperature=0"], ["min_temperature=0.1"], ["sogclr=true", "queue_size=16"],
            ["sogclr=true", "gpus=2"], ["sogclr=true", "sogclr_gamma=0"], ["sogclr=true", "sogclr_gamma=1.5"]):
    try:
        train_clip.TrainConfig.from_file(None, bad)
        raise AssertionError(f"{bad} should be refused")
    except SystemExit:
        pass
print("PASS queue fixes: min_temperature floors the learned temperature (default 0.01 unchanged); queue_momentum "
      "queues a momentum copy's embeddings instead of the live ones, logs their cosine, checkpoints and restores the "
      "copy; SogCLR's loss has the plain InfoNCE's value, its gradient with gamma 1 and |S| = batch - 1, mixes each "
      "galaxy's running average with weight gamma, gives the gradient grad g^ / (1/|S| + u), stays finite at "
      "temperature 0.01, keeps rows by galaxy id per pair and direction, trains, checkpoints and resumes; all three are "
      "refused out of range, without a queue (momentum) or with one (SogCLR)")
# Stage G split: splits_descendant.h5 is every run's default split (training and evaluation); index.h5's on request
captured = []
train_clip.PointCloudDataset = lambda root, split, **kw: captured.append((split, kw)) or FakeSet(split, kw)
real_build(train_clip.TrainConfig.from_file(None, ['radius="full"', "val_snapshots=[99]"]))
assert [(sp, kw["split_file"]) for sp, kw in captured] == [("train", "splits_descendant.h5"),
                                                            ("val", "splits_descendant.h5")], captured
assert captured[1][1]["snapshots"] == [99], "val_snapshots still apply"
captured.clear()
real_build(train_clip.TrainConfig.from_file(None, ['radius="full"', 'split_file="index.h5"']))
assert [kw["split_file"] for _, kw in captured] == ["index.h5"] * 2, "index.h5, by name: the store's own split"
train_clip.PointCloudDataset = real_dataset
assert train_clip.TrainConfig.from_file(None, []).split_file == train_clip.LEAK_FREE_SPLIT, "the default split"
assert train_clip.TrainConfig.from_file(None, ['split_file=""']).split_file == train_clip.INDEX_SPLIT
try:
    train_clip.TrainConfig.from_file(None, ["split_file=3"])
    raise AssertionError("split_file must be a file name")
except SystemExit:
    pass
got = []
evaluation_mod.PointCloudDataset = lambda root, split, **kw: got.append(kw)
evaluation_mod.run_dataset(train_clip.TrainConfig.from_file(None, []), "val")
evaluation_mod.run_dataset(train_clip.TrainConfig.from_file(None, ['split_file="index.h5"']), "val")
evaluation_mod.PointCloudDataset = real_eval_ds
assert [g["split_file"] for g in got] == ["splits_descendant.h5", "index.h5"], "evaluation reads the same split"
assert json.loads((tmp / "stage_f_raw" / "config.json").read_text())["split_file"] == train_clip.LEAK_FREE_SPLIT, \
    "a run records its split in config.json"
store = tmp / "store_g"
store.mkdir()
own = train_clip.TrainConfig.from_file(None, [f'data="{store}"', 'split_file="index.h5"'])
assert train_clip.split_warning(own) is None, "no split file in the store: nothing to warn about"
(store / train_clip.LEAK_FREE_SPLIT).write_bytes(b"")
assert "index.h5's split" in train_clip.split_warning(own), "the store has the file and the run does not use it"
assert train_clip.split_warning(train_clip.TrainConfig.from_file(None, [f'data="{store}"'])) is None
stage_g = sorted((REPO / "configs").glob("clip_stage_g_*.json"))
assert stage_g, "Stage G has configs"
for path in stage_g:
    gc = train_clip.TrainConfig.from_file(str(path), [])
    assert gc.split_file == train_clip.LEAK_FREE_SPLIT, f"{path.name} must use {train_clip.LEAK_FREE_SPLIT}"
    assert gc.out_dir.startswith("outputs/clip/stage_g/") and gc.run_name in gc.out_dir, path.name
f01_cfg = json.loads((REPO / "configs" / "clip_stage_f_f01.json").read_text())
g01_cfg = json.loads((REPO / "configs" / "clip_stage_g_g01.json").read_text())
assert {k for k in f01_cfg.keys() | g01_cfg.keys() if f01_cfg.get(k) != g01_cfg.get(k)} == \
    {"run_name", "out_dir", "embed_dim", "split_file"} and g01_cfg["embed_dim"] == 1024, \
    "g01 = f01 with a 1,024-d embedding on the Stage G split"
g02_cfg = json.loads((REPO / "configs" / "clip_stage_g_g02.json").read_text())
assert {k for k in g01_cfg.keys() | g02_cfg.keys() if g01_cfg.get(k) != g02_cfg.get(k)} == \
    {"run_name", "out_dir", "rotation"} and g02_cfg["rotation"] == "independent", "g02 = g01 with independent rotations"
g03_cfg = json.loads((REPO / "configs" / "clip_stage_g_g03.json").read_text())
assert {k for k in g01_cfg.keys() | g03_cfg.keys() if g01_cfg.get(k) != g03_cfg.get(k)} == \
    {"run_name", "out_dir", "points", "repeat_points", "gpus"} and g03_cfg["points"] == 32768 and \
    g03_cfg["repeat_points"] is True and g03_cfg["gpus"] == 2, \
    "g03 = g01 at 32,768 points with repeated particles, its batch of 256 shared out over 2 GPUs (222 GiB on one)"
g04_cfg = json.loads((REPO / "configs" / "clip_stage_g_g04.json").read_text())
assert {k for k in g03_cfg.keys() | g04_cfg.keys() if g03_cfg.get(k) != g04_cfg.get(k)} == \
    {"run_name", "out_dir", "rotation"} and g04_cfg["rotation"] == "independent", \
    "g04 = g03 with independent rotations (as g02 is to g01)"
g05_cfg = json.loads((REPO / "configs" / "clip_stage_g_g05.json").read_text())
assert {k for k in g04_cfg.keys() | g05_cfg.keys() if g04_cfg.get(k) != g05_cfg.get(k)} == \
    {"run_name", "out_dir", "encoder", "pointnet_checkpoint", "gpus"} and g05_cfg["encoder"] == "pointnet2" and \
    g05_cfg["pointnet_checkpoint"] is False and g05_cfg["gpus"] == 1, \
    "g05 = g04 with PointNet++ (f14's encoder settings; pointnet_checkpoint is PointNet's only) on one GPU " \
    "(f14, the same encoder at 32,768 points, peaked at 53.5 GB on one H200)"
g06_cfg = json.loads((REPO / "configs" / "clip_stage_g_g06.json").read_text())
f10_cfg = json.loads((REPO / "configs" / "clip_stage_f_f10.json").read_text())
assert {k for k in g05_cfg.keys() | g06_cfg.keys() if g05_cfg.get(k) != g06_cfg.get(k)} == \
    {"run_name", "out_dir", "encoder"} and g06_cfg["encoder"] == "pointnext" and g06_cfg["gpus"] == 1 and \
    all(g06_cfg[k] == f10_cfg[k] for k in ("nx_width", "nx_centres", "nx_neighbours", "nx_widths", "nx_blocks",
                                          "nx_expansion", "sa_sampling")), \
    "g06 = g05 with PointNeXt (f10's encoder settings, which g05's config already carries) on one GPU " \
    "(estimated 70-90 GiB at 32,768 points: one H200)"
g07_cfg = json.loads((REPO / "configs" / "clip_stage_g_g07.json").read_text())
f13_cfg = json.loads((REPO / "configs" / "clip_stage_f_f13.json").read_text())
LF_KEYS = ("learned_frame", "lf_widths", "lf_scalar_widths", "lf_points", "lf_checkpoint")
assert {k for k in g05_cfg.keys() | g07_cfg.keys() if g05_cfg.get(k) != g07_cfg.get(k)} == \
    {"run_name", "out_dir", *LF_KEYS} and all(g07_cfg[k] == f13_cfg[k] for k in LF_KEYS) and \
    g07_cfg["learned_frame"] is True and g07_cfg["principal_axes"] is False and g07_cfg["gpus"] == 1, \
    "g07 = g05 with the learned frame (f13's frame settings: all points, half widths, recomputed layers) on " \
    "one GPU (estimated about 98 GB at 32,768 points: one H200)"
g08_cfg = json.loads((REPO / "configs" / "clip_stage_g_g08.json").read_text())
f12_cfg = json.loads((REPO / "configs" / "clip_stage_f_f12.json").read_text())
assert {k for k in g05_cfg.keys() | g08_cfg.keys() if g05_cfg.get(k) != g08_cfg.get(k)} == \
    {"run_name", "out_dir", "encoder", "width", "depth", "heads", "patch_size", "patch_centres", "patch_checkpoint",
     "lr", "gpus"} and g08_cfg["encoder"] == "pointmae" and g08_cfg["patch_checkpoint"] is True and \
    all(g08_cfg[k] == f12_cfg[k] for k in ("width", "depth", "heads", "patches", "patch_centres", "lr")) and \
    g08_cfg["patches"] * g08_cfg["patch_size"] == g08_cfg["points"] and g08_cfg["gpus"] == 2, \
    "g08 = g05 with the patch encoder under its Point-MAE name (f12's settings; patches x patch_size = points, as " \
    "in f05 and f12) on 2 GPUs, its per-patch PointNet recomputed in the backward pass: without that, job 190973 " \
    "ran out of memory at its first step (125.4 GiB allocated and 9.6 GiB fragmented of an H200's 139.8)"
g09_cfg = json.loads((REPO / "configs" / "clip_stage_g_g09.json").read_text())
f04_cfg = json.loads((REPO / "configs" / "clip_stage_f_f04.json").read_text())
assert {k for k in g05_cfg.keys() | g09_cfg.keys() if g05_cfg.get(k) != g09_cfg.get(k)} == \
    {"run_name", "out_dir", "encoder", "vn_checkpoint", "gpus"} and g09_cfg["encoder"] == "vn_pointnet" and \
    all(g09_cfg[k] == f04_cfg[k] for k in ("vn_widths", "vn_scalar_widths", "vn_checkpoint", "lr")) and \
    g09_cfg["gpus"] == 4, \
    "g09 = g05 with Vector Neurons (f04's settings, layers recomputed) on 4 GPUs (about 499 GiB on one; f04 " \
    "peaked at 124.8 GiB doing one GPU's share)"
g10_cfg = json.loads((REPO / "configs" / "clip_stage_g_g10.json").read_text())
f17_cfg = json.loads((REPO / "configs" / "clip_stage_f_f17.json").read_text())
Q_KEYS = ("queue_size", "queue_start_epoch", "queue_ramp_step", "queue_ramp_every", "queue_max", "queue_mask_twins")
g10 = train_clip.TrainConfig.from_file(str(REPO / "configs" / "clip_stage_g_g10.json"), [])
assert {k for k in g05_cfg.keys() | g10_cfg.keys() if g05_cfg.get(k) != g10_cfg.get(k)} == \
    {"run_name", "out_dir", *Q_KEYS, "queue_normalize_negatives"} and all(g10_cfg[k] == f17_cfg[k] for k in Q_KEYS) and \
    g10.queue_normalize_negatives and g10.learn_temperature and g10.gpus == 1 and \
    [train_clip.queue_rows(g10, e) for e in (10, 11, 15, 16, 31, 385, 386, 600)] == \
    [0, 64, 64, 128, 320, 4800, 4864, 4864], \
    "g10 = g05 with f17's queue (64 galaxies from epoch 11, 64 more every 5 epochs, 4,864 from epoch 386) and " \
    "normalized negatives, the temperature learned as in g05 (f17, with the summed queue, collapsed at epochs " \
    "31-35 as it neared the 0.01 floor), on one GPU (the queue is one-GPU only)"
for name, changed in {"g11": {"queue_momentum": 0.995}, "g12": {"queue_mask_twins": True},
                      "g13": {"min_temperature": 0.02}, "g14": {"queue_start_epoch": 300}}.items():
    fix_cfg = json.loads((REPO / "configs" / f"clip_stage_g_{name}.json").read_text())
    assert {k for k in g10_cfg.keys() | fix_cfg.keys() if g10_cfg.get(k) != fix_cfg.get(k)} == \
        {"run_name", "out_dir", *changed} and all(fix_cfg[k] == v for k, v in changed.items()) and \
        fix_cfg["run_name"].startswith(name + "_") and fix_cfg["out_dir"].endswith("/" + fix_cfg["run_name"]), \
        f"{name} = g10 with one change: {changed}"
g14 = train_clip.TrainConfig.from_file(str(REPO / "configs" / "clip_stage_g_g14.json"), [])
assert [train_clip.queue_rows(g14, e) for e in (299, 300, 304, 305, 600)] == [0, 64, 64, 128, 3904], \
    "g14 starts g10's queue at epoch 300 and grows it to 3,904 by epoch 600"
g15_cfg = json.loads((REPO / "configs" / "clip_stage_g_g15.json").read_text())
g15 = train_clip.TrainConfig.from_file(str(REPO / "configs" / "clip_stage_g_g15.json"), [])
assert {k for k in g05_cfg.keys() | g15_cfg.keys() if g05_cfg.get(k) != g15_cfg.get(k)} == \
    {"run_name", "out_dir", "sogclr", "sogclr_gamma"} and g15.sogclr and g15.sogclr_gamma == 0.9 and \
    not g15.queue_size and g15.learn_temperature, "g15 = g05 with SogCLR (gamma 0.9), no queue"
print(f"PASS Stage G split: {train_clip.LEAK_FREE_SPLIT} is the default for training and evaluation (both "
      f"datasets, val_snapshots kept, recorded in config.json), split_file=\"index.h5\" (or empty) gives the store's "
      f"own split, a run that does so on a store with the file gets a warning, all {len(stage_g)} Stage G "
      f"configs use it and write to outputs/clip/stage_g, g01 is f01 with a 1,024-d embedding, g02 is g01 with "
      f"independent rotations, g03 is g01 at 32,768 points on 2 GPUs, g04 is g03 with independent rotations, "
      f"g05 is g04 with PointNet++ on one GPU, g06 is g05 with PointNeXt, g07 is g05 with the learned "
      f"frame, g08 is g05 with the patch encoder (pointmae) on 2 GPUs, g09 is g05 with Vector Neurons "
      f"on 4 GPUs, g10 is g05 with f17's queue and normalized negatives, g11-g14 are g10 with a momentum "
      f"encoder, twin masking, a 0.02 temperature floor or the queue from epoch 300, and g15 is g05 with SogCLR")

# Twins: one run submitted to two nodes under its name (g01/g02 on trinity and sacramento); only one may train at once
import os                                                                                # noqa: E402
import subprocess                                                                        # noqa: E402
twin_cfg = train_clip.TrainConfig.from_file(None, ['run_name="g01_twin_test"'])
calls, ran, fake = [], [], {}
saved = (train_clip._squeue, train_clip.subprocess.run,
         {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_JOB_NAME", "USER")})


def fake_squeue(*args):
    calls.append(args)
    return fake["mine"] if "-j" in args else fake["RUNNING" if "RUNNING" in args else "PENDING"]


def broken_squeue(*args):
    raise subprocess.CalledProcessError(1, "squeue")


try:
    train_clip._squeue = fake_squeue
    train_clip.subprocess.run = lambda cmd, **kw: ran.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", "")
    for k in ("SLURM_JOB_ID", "SLURM_JOB_NAME"):
        os.environ.pop(k, None)
    assert train_clip.running_twin(twin_cfg) is None and not calls, "outside SLURM: no squeue call, no twin"
    os.environ.update(SLURM_JOB_ID="200", SLURM_JOB_NAME="clip3d", USER="someone")
    assert train_clip.running_twin(twin_cfg) is None and train_clip.cancel_pending_twins(twin_cfg) == [] \
        and not calls, "a job not named after its run has no twins"
    os.environ["SLURM_JOB_NAME"] = "g01_twin_test"
    fake.update(mine="2026-12-10T04:00:00\n", PENDING="300\n")
    for running, expect, why in [
            ("200 2026-12-10T04:00:00\n100 2026-12-10T03:55:00\n", "100", "a twin that started earlier keeps the run"),
            ("200 2026-12-10T04:00:00\n300 2026-12-10T04:05:00\n", None, "a twin that started later yields"),
            ("200 2026-12-10T04:00:00\n150 2026-12-10T04:00:00\n", "150", "same second: the lower job id keeps it"),
            ("200 2026-12-10T04:00:00\n250 2026-12-10T04:00:00\n", None, "same second, higher job id: it yields"),
            ("200 2026-12-10T04:00:00\n", None, "only this job runs")]:
        fake["RUNNING"] = running
        assert train_clip.running_twin(twin_cfg) == expect, why
    fake["RUNNING"] = "200 2026-12-10T04:00:00\n100 2026-12-10T03:55:00\n"
    try:
        train_clip.main(["--set", 'run_name="g01_twin_test"'])
        raise AssertionError("main() must not train while a twin trains")
    except SystemExit as e:
        assert e.code == 3 and ran == [["scontrol", "requeue", "200"]], (e.code, ran)
    ran.clear()
    assert train_clip.cancel_pending_twins(twin_cfg) == ["300"] and ran == [["scancel", "300"]], ran
    train_clip._squeue = broken_squeue
    assert train_clip.running_twin(twin_cfg) is None and train_clip.cancel_pending_twins(twin_cfg) == [], \
        "squeue failing: train, cancel nothing"
finally:
    train_clip._squeue, train_clip.subprocess.run = saved[0], saved[1]
    for k, v in saved[2].items():
        os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
print("PASS twins: a job named after its run trains only when no twin started before it (else it requeues itself), "
      "cancels pending twins once the run finished, and leaves jobs not named after the run, or a failing squeue, alone")
shutil.rmtree(tmp, ignore_errors=True)
print("ALL TESTS PASSED")
