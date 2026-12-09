"""Stage F analysis of a finished run: where its retrieval misses go, how it scores by redshift and by stellar mass,
and what linear probes read off its embeddings (numbers for tools/stage_f_figures.py).

    # 1. embeddings: a GPU job (slurm/stage_f_analysis.submit), once per run
    PYTHONPATH=pylibs:. python -s tools/stage_f_analysis.py embed \
        --run outputs/clip/stage_f/f14_full_pointnet2_independent_p32768 \
        --data /cluster/projects/ska/illustris/tng50-1.pointclouds/complete --out outputs/clip/stage_f/analysis/f14
    # 2. numbers: CPU, a few minutes
    PYTHONPATH=pylibs:. python -s tools/stage_f_analysis.py analyse \
        --data /cluster/projects/ska/illustris/tng50-1.pointclouds/complete --out outputs/clip/stage_f/analysis/f14

embed: the validation galaxies with the run's own seeded draws and rotations (the clouds its validation during
training saw) and the training galaxies with one fixed draw each (draw_seed = the dataset seed, as in
tools/probe_clip.py), under the run's best.pt and under the same architecture untrained (its seed's initial
weights), plus the ~20 orientation-free statistics per cloud of tools/clip_baselines.py, computed in the loader
workers. Saves OUT/embeddings_val.npz, OUT/embeddings_train.npz and OUT/latent/embeddings.npz (the cache of
tools/latent_space.py, so its maps need no second pass). Embeddings are float32 (training validated in bf16), so R@1
can differ from the training log by a few tenths.

analyse -> OUT/analysis.json:
  misses     per retrieval direction, over the validation galaxies that have both modalities: R@1 as in training
             (the full gallery, ties count against the query); what the wrong top-1 was: the same galaxy at another
             snapshot (a "twin": the same SubLink z = 0 descendant, index.h5) or another galaxy; R@1 with the query's
             twins taken out of the gallery ("twin-free"); and lineage R@1 (the top-1 is the galaxy at any snapshot)
  snapshots  R@1 and twin-free R@1 by the query's snapshot
  mass       R@1 and twin-free R@1 by the query's stellar mass (0.25 dex bins), with the share of galaxies whose
             clouds repeat particles (a modality with fewer than `points` particles); and R@1 of galaxies that repeat
             against those that do not
  probes     ridge probes (galaxyclip3d/probes.py) of the physical properties in each snapshot's targets.h5 plus
             redshift, from each modality's trained embedding, untrained embedding and statistics: fitted on 80% of
             the training lineages, strength chosen on the other 20%, scored once on the validation galaxies
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from clip_baselines import statistics                                                       # noqa: E402
from galaxyclip3d.evaluation import load_run, run_dataset, spread, untrained_model          # noqa: E402
from galaxyclip3d.multimodal import MODALITIES                                              # noqa: E402
from galaxyclip3d.pointclouds.config import Config                                          # noqa: E402
from galaxyclip3d.probes import PROPERTIES, auc, load_targets, lookup, ridge_probe          # noqa: E402

FEATURES = ("trained", "untrained", "statistics")
ITEMS = ("mask", "subhalo", "snapshot", "mstar")
MASS_BIN_DEX = 0.25


# ----------------------------------------------------------------------------------------------------------- embed
class WithStatistics(torch.utils.data.Dataset):
    """The dataset's items plus statistics(cloud) of every modality, computed where the item is (the loader workers)."""

    def __init__(self, dataset, mods):
        self.dataset, self.mods = dataset, mods

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        item = self.dataset[i]
        for m in self.mods:
            with np.errstate(all="ignore"):
                s = statistics(np.asarray(item[m], dtype=np.float32))
            item[f"stats_{m}"] = torch.as_tensor(np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0),
                                                 dtype=torch.float32)
        return item


@torch.no_grad()
def embed_split(cfg, models: dict, split: str, draw_seed, args) -> dict:
    ds = run_dataset(cfg, split, draw_seed=draw_seed)
    mods = [m for m in MODALITIES if m in cfg.modalities]
    data = WithStatistics(ds, mods)
    if args.limit:
        data = torch.utils.data.Subset(data, spread(len(data), args.limit))
    dev = torch.device(args.device)
    loader = torch.utils.data.DataLoader(data, args.batch, shuffle=False, num_workers=args.workers,
                                         pin_memory=dev.type == "cuda")
    out: dict[str, list] = {}
    t0, done, step = time.time(), 0, max(1, len(loader) // 10)
    for i, b in enumerate(loader):
        clouds = {m: b[m].to(dev, non_blocking=True) for m in mods}
        for name, model in models.items():
            for m, v in model(clouds).items():
                out.setdefault(f"{name}/{m}", []).append(v.float().cpu().numpy())
        for m in mods:
            out.setdefault(f"statistics/{m}", []).append(b[f"stats_{m}"].numpy())
        for k in ITEMS:
            out.setdefault(k, []).append(np.asarray(b[k]))
        done += len(b["mask"])
        if (i + 1) % step == 0 or i + 1 == len(loader):
            print(f"[{split}] {done}/{len(data)} galaxies, {time.time() - t0:.0f} s", flush=True)
    return {k: np.concatenate(v) for k, v in out.items()}


def cmd_embed(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    cfg, model, ck = load_run(args.run, data=args.data)
    models = {"trained": model.to(args.device), "untrained": untrained_model(cfg).to(args.device)}
    seed = Config.load(Path(args.data) / "config.json").seed           # the dataset seed (validation draws use it)
    meta = {"run": str(args.run), "epoch": np.array(ck.get("epoch", -1)), "rotation": np.array(cfg.rotation),
            "points": np.array(cfg.points), "draw_seed": np.array(seed)}
    print(f"{args.run.name}: checkpoint of epoch {ck.get('epoch')}, {cfg.points} points, {cfg.rotation} rotations, "
          f"on {args.device}", flush=True)
    for split in args.splits:
        res = embed_split(cfg, models, split, seed if split == "train" else None, args)
        np.savez(args.out / f"embeddings_{split}.npz", **meta, **res)
        print(f"wrote {args.out / f'embeddings_{split}.npz'} ({len(res['mask'])} galaxies)", flush=True)
        if split == "val":                                               # tools/latent_space.py's cache format
            (args.out / "latent").mkdir(exist_ok=True)
            mods = [m for m in MODALITIES if f"trained/{m}" in res]
            np.savez(args.out / "latent" / "embeddings.npz", rotation=np.array(cfg.rotation),
                     epoch=np.array(ck.get("epoch", -1)), **{m: res[f"trained/{m}"] for m in mods},
                     **{k: res[k] for k in ITEMS})


# --------------------------------------------------------------------------------------------------------- analyse
def galaxy_table(data: Path, snap: np.ndarray, sub: np.ndarray) -> dict[str, np.ndarray]:
    """index.h5 values for each (snapshot, subhalo): its lineage (the SubLink z = 0 descendant, or a unique negative id
    when the branch does not reach z = 0) and its particle counts."""
    with h5py.File(data / "index.h5") as f:
        g = {k: f["galaxies"][k][()] for k in ("snapshot", "subhalo", "z0_subhalo", "has_branch", "n_stars_full",
                                                "n_dm_full", "n_gas_full")}
    row = {(int(s), int(h)): i for i, (s, h) in enumerate(zip(g["snapshot"], g["subhalo"]))}
    j = np.array([row[(int(s), int(h))] for s, h in zip(snap, sub)])
    linked = g["has_branch"] & (g["z0_subhalo"] >= 0)
    lineage = np.where(linked, g["z0_subhalo"], -1 - np.arange(len(linked)))
    return {"lineage": lineage[j], **{k: g[k][j] for k in ("n_stars_full", "n_dm_full", "n_gas_full")}}


def directions(mods) -> list[tuple[str, str]]:
    return [(a, b) for i, a in enumerate(mods) for b in mods[i + 1:]] + \
           [(b, a) for i, a in enumerate(mods) for b in mods[i + 1:]]


def retrieval(E: dict, has: dict, lineage: np.ndarray, snap: np.ndarray, a: str, b: str) -> dict:
    """Per query (galaxies with both modalities): hit, twin-free hit, lineage hit, wrong top-1 a twin, the retrieved
    twin's snapshot; rank as in multimodal.masked_recall (entries not scoring lower count against the query)."""
    idx = np.flatnonzero(has[a] & has[b])
    q, g = torch.as_tensor(E[a][idx]).float(), torch.as_tensor(E[b][idx]).float()
    sim = q @ g.t()
    true = sim.diagonal().clone()
    n = len(idx)
    rank = (~(sim < true[:, None])).sum(1) - 1
    top = sim.argmax(1).numpy()
    lin = torch.as_tensor(lineage[idx])
    twin = (lin[:, None] == lin[None, :]) & ~torch.eye(n, dtype=torch.bool)
    rank_free = (~(sim.masked_fill(twin, float("-inf")) < true[:, None])).sum(1) - 1
    hit = (rank == 0).numpy()
    top_twin = twin[torch.arange(n), torch.as_tensor(top)].numpy()
    return {"idx": idx, "hit": hit, "hit_free": (rank_free == 0).numpy(), "twin_miss": ~hit & top_twin,
            "other_miss": ~hit & ~top_twin, "lineage_hit": hit | (~hit & top_twin),
            "top_snap": snap[idx][top], "has_twin": twin.any(1).numpy(), "gallery": n}


def mean_over(per_dir: dict, key: str) -> float:
    return float(np.mean([float(np.mean(r[key])) for r in per_dir.values()]))


def by_group(per_dir: dict, group: np.ndarray, values, key: str) -> list:
    """For each value of `group` (indexed by galaxy), the mean over directions of each direction's rate of `key` among
    its queries in that group (None where a direction has no such query)."""
    out = []
    for v in values:
        rates = [float(np.mean(r[key][group[r["idx"]] == v])) for r in per_dir.values() if
                 np.any(group[r["idx"]] == v)]
        out.append(float(np.mean(rates)) if rates else None)
    return out


def snapshot_order(snaps) -> dict[int, int]:
    return {s: i for i, s in enumerate(sorted(int(x) for x in snaps))}


def analyse_retrieval(V: dict, data: Path, points: int) -> dict:
    mods = [m for m in MODALITIES if f"trained/{m}" in V]
    E = {m: V[f"trained/{m}"] for m in mods}
    has = {m: V["mask"][:, MODALITIES.index(m)].astype(bool) for m in mods}
    snap, sub = V["snapshot"].astype(int), V["subhalo"].astype(np.int64)
    tab = galaxy_table(data, snap, sub)
    per_dir = {f"{a}->{b}": retrieval(E, has, tab["lineage"], snap, a, b) for a, b in directions(mods)}
    order = snapshot_order(np.unique(snap))
    misses = {}
    for name, r in per_dir.items():
        q = snap[r["idx"]]
        twin_rows = r["twin_miss"]
        offsets = np.abs(np.vectorize(order.get)(r["top_snap"][twin_rows]) - np.vectorize(order.get)(q[twin_rows])) \
            if twin_rows.any() else np.array([], dtype=int)
        misses[name] = {"queries": int(len(r["idx"])), "r1": float(r["hit"].mean()),
                        "twin_miss": float(r["twin_miss"].mean()), "other_miss": float(r["other_miss"].mean()),
                        "r1_twin_free": float(r["hit_free"].mean()), "r1_lineage": float(r["lineage_hit"].mean()),
                        "with_twin": float(r["has_twin"].mean()),
                        "twin_offset_share": {str(k): float(np.mean(offsets == k)) for k in range(1, len(order))}
                        if len(offsets) else {}}
    keys = ("r1", "twin_miss", "other_miss", "r1_twin_free", "r1_lineage", "with_twin")
    mean = {k: float(np.mean([misses[d][k] for d in misses])) for k in keys}
    pairs = {f"{a}-{b}": {k: (misses[f"{a}->{b}"][k] + misses[f"{b}->{a}"][k]) / 2 for k in keys}
             for i, a in enumerate(mods) for b in mods[i + 1:]}
    snaps = sorted(order)
    meta = json.loads((data / "snapshots.json").read_text())
    by_snap = {"snapshot": snaps, "redshift": [float(meta[str(s)]["redshift"]) for s in snaps],
               "galaxies": [int((snap == s).sum()) for s in snaps],
               "r1": by_group(per_dir, snap, snaps, "hit"), "r1_twin_free": by_group(per_dir, snap, snaps, "hit_free"),
               "pairs": {p: {"r1": [float(np.mean([np.mean(per_dir[d]["hit"][snap[per_dir[d]["idx"]] == s])
                                                  for d in (f"{a}->{b}", f"{b}->{a}")])) for s in snaps]}
                         for p, (a, b) in ((f"{a}-{b}", (a, b)) for i, a in enumerate(mods) for b in mods[i + 1:])}}
    logm = np.log10(np.maximum(V["mstar"].astype(np.float64), 1.0))
    lo, hi = np.floor(logm.min() / MASS_BIN_DEX), np.ceil(logm.max() / MASS_BIN_DEX)
    bins = np.floor(logm / MASS_BIN_DEX).astype(int)
    edges = list(range(int(lo), int(hi)))
    repeated = (tab["n_stars_full"] < points) | (tab["n_dm_full"] < points) | \
        (has.get("gas", np.zeros(len(snap), bool)) & (tab["n_gas_full"] < points))
    by_mass = {"bin_dex": MASS_BIN_DEX, "log_mstar_lo": [e * MASS_BIN_DEX for e in edges],
               "galaxies": [int((bins == e).sum()) for e in edges],
               "repeated_share": [float(repeated[bins == e].mean()) if (bins == e).any() else None for e in edges],
               "r1": by_group(per_dir, bins, edges, "hit"), "r1_twin_free": by_group(per_dir, bins, edges, "hit_free")}
    rep = {"galaxies_repeated": int(repeated.sum()), "galaxies_not": int((~repeated).sum()),
           "r1_repeated": by_group(per_dir, repeated.astype(int), [1], "hit")[0],
           "r1_not": by_group(per_dir, repeated.astype(int), [0], "hit")[0],
           "r1_twin_free_repeated": by_group(per_dir, repeated.astype(int), [1], "hit_free")[0],
           "r1_twin_free_not": by_group(per_dir, repeated.astype(int), [0], "hit_free")[0]}
    return {"galaxies": int(len(snap)), "chance": float(np.mean([1 / r["gallery"] for r in per_dir.values()])),
            "misses": {"mean": mean, "pairs": pairs, "directions": misses}, "snapshots": by_snap, "mass": by_mass,
            "repeated": rep}


def properties(data: Path, snap: np.ndarray, sub: np.ndarray) -> dict[str, np.ndarray]:
    """Every probe property (galaxyclip3d.probes.PROPERTIES) for each (snapshot, subhalo), plus redshift."""
    meta = json.loads((data / "snapshots.json").read_text())
    out = {p: np.full(len(snap), np.nan) for p in PROPERTIES}
    for s in np.unique(snap):
        rows = np.flatnonzero(snap == s)
        t = lookup(load_targets(data, int(s)), sub[rows])
        for p in PROPERTIES:
            out[p][rows] = t[p]
    out["redshift"] = np.array([float(meta[str(int(s))]["redshift"]) for s in snap])
    return out


def demean(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """x with each group's mean removed (rows grouped by snapshot)."""
    x = np.array(x, np.float64)
    for g in np.unique(groups):
        rows = groups == g
        x[rows] -= x[rows].mean(0)
    return x


def probe_within(xtr, ytr, gtr, fit, sel, xva, yva, gva, kind: str) -> float | None:
    """The probe with snapshot fixed effects: features and targets have each snapshot's mean removed (in training
    and validation separately), so it measures how well the embedding orders galaxies within one snapshot, not
    whether it can tell the snapshots apart. R², or the mean per-snapshot AUC for yes/no properties; None for a
    property that is constant within snapshots (redshift)."""
    yt, yv = demean(ytr, gtr), demean(yva, gva)
    if float((yv ** 2).sum()) <= 1e-12 * max(1.0, float((np.asarray(yva, np.float64) ** 2).sum())):
        return None
    xt, xv = demean(xtr, gtr), demean(xva, gva)
    r = ridge_probe(xt[fit], yt[fit], xt[sel], yt[sel], xv, yv, score="r2", return_pred=True)
    if kind != "auc":
        return float(r["test"])
    vals = [auc(yva[gva == g], r["pred_test"][gva == g]) for g in np.unique(gva) if len(np.unique(yva[gva == g])) == 2]
    return float(np.mean(vals)) if vals else None


def analyse_probes(V: dict, T: dict, data: Path, seed: int = 0) -> dict:
    mods = [m for m in MODALITIES if f"trained/{m}" in V]
    snap = {k: d["snapshot"].astype(int) for k, d in (("val", V), ("train", T))}
    y = {k: properties(data, snap[k], d["subhalo"].astype(np.int64)) for k, d in (("val", V), ("train", T))}
    lin_tr = galaxy_table(data, snap["train"], T["subhalo"].astype(np.int64))["lineage"]
    units = np.unique(lin_tr)
    hold_units = np.random.default_rng(seed).choice(units, size=len(units) // 5, replace=False)
    hold = np.isin(lin_tr, hold_units)                         # 20% of the training lineages choose the strength
    scores = {p: PROPERTIES[p][2] if p in PROPERTIES else "r2" for p in list(PROPERTIES) + ["redshift"]}
    out = {"score": scores, "fit": int((~hold).sum()), "select": int(hold.sum()), "val": int(len(snap["val"])),
           "results": {}}
    for m in mods:
        has_tr, has_va = T["mask"][:, MODALITIES.index(m)].astype(bool), V["mask"][:, MODALITIES.index(m)].astype(bool)
        for feat in FEATURES:
            xtr, xva = T[f"{feat}/{m}"], V[f"{feat}/{m}"]
            for p, kind in scores.items():
                ytr, yva = y["train"][p], y["val"][p]
                ok_tr, ok_va = has_tr & np.isfinite(ytr), has_va & np.isfinite(yva)
                fit, sel = ok_tr & ~hold, ok_tr & hold
                if fit.sum() < 50 or sel.sum() < 20 or ok_va.sum() < 20 or (
                        kind == "auc" and len(np.unique(yva[ok_va])) < 2):
                    continue
                r = ridge_probe(xtr[fit], ytr[fit], xtr[sel], ytr[sel], xva[ok_va], yva[ok_va], score=kind)
                within = probe_within(xtr[ok_tr], ytr[ok_tr], snap["train"][ok_tr], fit[ok_tr], sel[ok_tr],
                                      xva[ok_va], yva[ok_va], snap["val"][ok_va], kind)
                out["results"].setdefault(p, {}).setdefault(m, {})[feat] = {
                    "score": float(r["test"]), "score_within": within, "alpha": r["alpha"],
                    "selection": float(r["val"]), "n_fit": int(fit.sum()), "n_val": int(ok_va.sum())}
    return out


def cmd_analyse(args) -> None:
    V = dict(np.load(args.out / "embeddings_val.npz"))
    res = {"run": str(V["run"]), "epoch": int(V["epoch"]), "points": int(V["points"])}
    res.update(analyse_retrieval(V, args.data, int(V["points"])))
    m = res["misses"]["mean"]
    print(f"R@1 {m['r1']:.1%} (twin-free {m['r1_twin_free']:.1%}, lineage {m['r1_lineage']:.1%}); misses: twin "
          f"{m['twin_miss']:.1%}, other galaxy {m['other_miss']:.1%}; queries with a twin in the gallery "
          f"{m['with_twin']:.1%}", flush=True)
    train = args.out / "embeddings_train.npz"
    if train.exists():
        res["probes"] = analyse_probes(V, dict(np.load(train)), args.data)
        for p, per in res["probes"]["results"].items():
            print(f"  {p:16s} " + "  ".join(f"{mm}: " + "/".join(f"{per[mm][f]['score']:.2f}" for f in FEATURES
                                                                    if f in per[mm]) for mm in per), flush=True)
    (args.out / "analysis.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {args.out / 'analysis.json'}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("embed")
    e.add_argument("--run", type=Path, required=True, help="run folder (config.json + best.pt)")
    e.add_argument("--splits", nargs="+", choices=("val", "train"), default=["val", "train"])
    e.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    e.add_argument("--workers", type=int, default=8)
    e.add_argument("--batch", type=int, default=32)
    e.add_argument("--limit", type=int, default=None, help="only N galaxies per split, spread over it (checks)")
    a = sp.add_parser("analyse")
    for p in (e, a):
        p.add_argument("--data", type=Path, required=True, help="the dataset's permanent folder")
        p.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    cmd_embed(args) if args.cmd == "embed" else cmd_analyse(args)


if __name__ == "__main__":
    main()
