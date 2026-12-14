"""Stage G's split: every galaxy, at all six snapshots, goes to the split of the z = 0 halo its SubLink descendants end
in, together with the galaxy it merges into, so that no galaxy sits in training at one snapshot and in validation at
another.

    PYTHONPATH=pylibs python3 -s tools/split_by_descendant.py \\
        --data /cluster/projects/ska/illustris/tng50-1.pointclouds/complete [--check 100] [--workers 6] [--force]

Why. A galaxy's split comes from its split unit, the z = 0 halo its main branch ends in (galaxyclip3d/pointclouds/
lineage.py). The branches come from TNG's sublink/simple.json, whose "Main" is, for a satellite that later merges into
another galaxy, that galaxy's main branch cut off at the merger. The satellite is not on it (has_branch false), so it
had no z = 0 descendant and fell back to its own halo at its own snapshot, a unit drawn separately at every snapshot:
one satellite could sit in training at one snapshot and in validation at another. In the complete store that is 1,844
of 30,973 entries (1,377 of the 22,743 with 8,192 star and dark-matter particles).

Rule. An entry's final descendant is the z = 0 galaxy its descendants end in, found by the first that applies:
  linked  its main branch reaches z = 0: index.h5's z0_subhalo (its unit stays as it is)
  cache   it lies on a main branch cached to z = 0, or its cached branch is a z = 0 galaxy's main branch cut off at
          the merger: that z = 0 galaxy. Checked first: --check of these entries, drawn at random, are walked on the
          API, and if one ends elsewhere every entry is walked
  walk    otherwise: follow desc_snap / desc_sfid of each subhalo's API record until a point on a main branch cached
          to z = 0, snapshot 99, or a subhalo without descendant
  none    no descendant: the unit is the halo of the chain's last subhalo
The split unit is the z = 0 halo of the final descendant (snapshot 99's SubhaloGrNr, kept in splits.h5).

Dealing. Whole units are dealt afresh (splits.h5's split codes are not used), so that training and validation hold
the same mix of galaxies as well as no galaxy in common: the largest unit first, each to the split that keeps the
units dealt so far closest to the store's shares, then single moves and pairwise swaps that bring the shares closer,
until none does (deal_balanced; the objective is in Objective). The shares are kept in every bin of these blocks:
snapshot; the host halo's log M200c at the entry's snapshot (HOST_EDGES); log M* (MASS_EDGES); central or satellite;
quenched (sSFR below 1e-11 / yr, or none); gas fraction (none, then GAS_EDGES); stellar half-mass radius
(SIZE_EDGES); merging (no z = 0 link of its own: it merges into another galaxy); host mass x central; host mass x
snapshot; stellar mass x central. Entries with MIN_PARTICLES star and dark-matter particles count fully, the others
with UNUSED_WEIGHT. The values come from index.h5 and snap_NNN/targets.h5. Keeping splits.h5's codes, as this tool
first did, left 21 of the 24 z = 0 groups above 1e13 Msun in training, and with them most cluster satellites
(DATASET.md, Split by final descendant).

Writes DATA/splits_descendant.h5 (table "galaxies", one row per entry of index.h5, in its order: snapshot, subhalo,
split, unit_snap, unit_group, z0_final, source = 0 linked / 1 cache / 2 walk / 3 none, merge_snap and merge_subhalo =
the first point on a z = 0 main branch, or the last subhalo of a chain without descendant) and
DATA/descendant_walks.json (every point a walk passed and where it ends, so a second run makes no requests).
index.h5, splits.h5 and selection.h5 are not changed: training uses the file through split_file="splits_descendant.h5".
Nothing is written when a check fails, and a file that would differ from an existing one is refused without --force.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_pointclouds import git_commit                                       # noqa: E402
from galaxyclip3d.pointclouds import lineage                                   # noqa: E402
from galaxyclip3d.pointclouds.config import Config                             # noqa: E402
from galaxyclip3d.pointclouds.layout import read_table, write_table            # noqa: E402

OUT_NAME = "splits_descendant.h5"
WALKS_NAME = "descendant_walks.json"
SOURCES = ("linked", "cache", "walk", "none")
NAMES = ("train", "val")
MIN_PARTICLES = 8192                    # Stage F and G's training threshold (stars and dark matter)
HOST_EDGES = (11.0, 11.5, 12.0, 12.5, 13.0, 13.5)   # log10 M200c / Msun of the entry's host halo at its snapshot
MASS_EDGES = (9.0, 9.5, 10.0, 10.5)                  # log10 M* / Msun
GAS_EDGES = (0.5, 0.8)                                # gas fraction, after a bin of its own for no gas
SIZE_EDGES = (0.1, 0.3, 0.5, 0.7)                     # log10 stellar half-mass radius / kpc
QUENCHED = -11.0                        # log10 sSFR / yr^-1 below which (or without star formation) a galaxy is quenched
UNUSED_WEIGHT = 0.25                    # weight in the dealing of the entries below MIN_PARTICLES
RANDOM_SPLITS = 100                     # random halo-level splits the dealt split is compared with
CANDIDATES = 64                         # single moves and swaps tried per round of deal_balanced
MAX_ROUNDS = 2000
BLOCK_LABELS = {"host_mass": ("<11", "11-11.5", "11.5-12", "12-12.5", "12.5-13", "13-13.5", ">=13.5"),
                "stellar_mass": ("<9", "9-9.5", "9.5-10", "10-10.5", ">=10.5"), "central": ("satellite", "central"),
                "quenched": ("star-forming", "quenched"), "gas": ("none", "<0.5", "0.5-0.8", ">=0.8"),
                "size": ("<1.3 kpc", "1.3-2.0", "2.0-3.2", "3.2-5.0", ">=5.0"),
                "merging": ("own z = 0 link", "merges into another")}


def z0_points(caches: dict[int, dict[int, np.ndarray]]) -> dict[tuple[int, int], int]:
    """(snapshot, subhalo) -> z = 0 subhalo, for every point on a cached main branch that reaches snapshot 99. A point
    on branches with different z = 0 ends is left out: walks go past it."""
    found: dict[tuple[int, int], int] = {}
    clash: set[tuple[int, int]] = set()
    for cache in caches.values():
        for b in cache.values():
            end = b[b[:, 0] == lineage.Z0_SNAP, 1]
            if not len(end):
                continue
            z = int(end[0])
            for p in zip(b[:, 0].tolist(), b[:, 1].tolist()):
                if p in clash:
                    continue
                if found.setdefault(p, z) != z:
                    clash.add(p)
                    del found[p]
    return found


class Walker:
    """Follows SubLink descendants through the TNG API: each subhalo's record names its descendant (desc_snap,
    desc_sfid). A walk stops at a point on a main branch cached to z = 0, at snapshot 99, or at a subhalo without
    descendant; every point it requested is remembered with the outcome, and kept in a JSON cache."""

    def __init__(self, client, points: dict[tuple[int, int], int], cache: Path | None = None):
        self.client, self.points, self.cache = client, points, cache
        self.known: dict[str, list[int]] = {}
        if cache is not None and Path(cache).exists():
            self.known = json.loads(Path(cache).read_text())["points"]
        self.requests = 0
        self.lock = threading.Lock()

    def walk(self, snap: int, sub: int) -> dict[str, int]:
        """{'z0': the z = 0 subhalo or -1, 'merge_snap', 'merge_subhalo': the first point on a z = 0 main branch (or at
        z = 0), or the last subhalo of a chain without descendant, 'end_group': that subhalo's halo, else -1}."""
        trail, p = [], (int(snap), int(sub))
        for _ in range(lineage.Z0_SNAP + 2):
            key = f"{p[0]}:{p[1]}"
            if key in self.known:
                z0, ms, mh, eg = self.known[key]
                break
            if p in self.points:
                z0, ms, mh, eg = self.points[p], p[0], p[1], -1
                break
            if p[0] == lineage.Z0_SNAP:
                z0, ms, mh, eg = p[1], p[0], p[1], -1
                break
            rec = self.client.get_json(f"snapshots/{p[0]}/subhalos/{p[1]}/")
            with self.lock:
                self.requests += 1
            trail.append(key)
            ds, dh = int(rec.get("desc_snap", -1)), int(rec.get("desc_sfid", -1))
            if ds < 0 or dh < 0:
                z0, ms, mh, eg = -1, p[0], p[1], int(rec["grnr"])
                break
            if ds <= p[0]:
                raise RuntimeError(f"the descendant of {p} is at snapshot {ds}")
            p = (ds, dh)
        else:
            raise RuntimeError(f"the walk from {(snap, sub)} did not end")
        with self.lock:
            for k in trail:
                self.known[k] = [int(z0), int(ms), int(mh), int(eg)]
        return {"z0": int(z0), "merge_snap": int(ms), "merge_subhalo": int(mh), "end_group": int(eg)}

    def walk_many(self, starts: list[tuple[int, int]], workers: int = 6, log=print) -> list[dict[str, int]]:
        """Walks in parallel, later snapshots first (an earlier entry's walk then stops where a later one's started)."""
        out: list = [None] * len(starts)
        order = sorted(range(len(starts)), key=lambda k: -starts[k][0])
        t0 = time.time()
        try:
            with ThreadPoolExecutor(max(1, workers)) as pool:
                futures = {pool.submit(self.walk, *starts[k]): k for k in order}
                for n, fut in enumerate(as_completed(futures), 1):
                    out[futures[fut]] = fut.result()
                    if n % 100 == 0 or n == len(starts):
                        self.save()
                        log(f"  {n:,}/{len(starts):,} walks, {self.requests:,} requests so far, {time.time() - t0:.0f} s")
        finally:
            self.save()
        return out

    def save(self) -> None:
        if self.cache is None:
            return
        with self.lock:
            text = json.dumps({"about": "SubLink descendant walks on the TNG API: 'snapshot:subhalo' -> [z = 0 "
                                        "subhalo or -1, merge_snap, merge_subhalo, end_group] (tools/"
                                        "split_by_descendant.py)", "points": self.known}, sort_keys=True)
        tmp = Path(self.cache).with_name(Path(self.cache).name + ".part")
        tmp.write_text(text)
        os.replace(tmp, self.cache)


def final_descendants(index: dict, caches: dict, points: dict, walker: Walker, check: int, seed: int, workers: int = 6,
                      log=print) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Per entry z0_final, source, merge_snap, merge_subhalo and end_group (the halo of a chain's last subhalo when it
    has no descendant), and how the cache compared with the API."""
    n = len(index["snapshot"])
    snap, sub = index["snapshot"].astype(np.int64), index["subhalo"].astype(np.int64)
    out = {"z0_final": np.full(n, -1, np.int64), "source": np.zeros(n, np.int8),
           "merge_snap": np.full(n, -1, np.int16), "merge_subhalo": np.full(n, -1, np.int64),
           "end_group": np.full(n, -1, np.int64)}
    linked = index["has_branch"].astype(bool) & (index["z0_subhalo"] >= 0)
    out["z0_final"][linked] = index["z0_subhalo"][linked]
    cached, rest, on_branch = [], [], 0
    for i in np.flatnonzero(~linked):
        me = (int(snap[i]), int(sub[i]))
        if me in points:                                 # on a z = 0 galaxy's main branch itself
            cached.append((int(i), me, points[me]))
            on_branch += 1
            continue
        b = caches.get(me[0], {}).get(me[1])
        if b is not None and len(b) and not index["has_branch"][i]:
            end = (int(b[-1, 0]), int(b[-1, 1]))
            if end[0] > me[0] and end in points:         # a z = 0 galaxy's branch, cut off where this one merges in
                cached.append((int(i), end, points[end]))
                continue
        rest.append(int(i))
    report = {"cache": len(cached), "cache_on_branch_itself": on_branch, "to_walk": len(rest)}
    pick = []
    if cached and check > 0:
        pick = sorted(np.random.default_rng(seed).choice(len(cached), size=min(check, len(cached)),
                                                         replace=False).tolist())
        log(f"checking {len(pick)} of the {len(cached):,} entries resolved from the cache with walks on the TNG API")
    got = walker.walk_many([(int(snap[cached[k][0]]), int(sub[cached[k][0]])) for k in pick], workers, log)
    report.update(checked=len(pick), same_z0=sum(r["z0"] == cached[k][2] for k, r in zip(pick, got)),
                  same_merge_point=sum((r["merge_snap"], r["merge_subhalo"]) == cached[k][1]
                                       for k, r in zip(pick, got)))
    if report["same_z0"] < len(pick):
        log(f"  {len(pick) - report['same_z0']} of {len(pick)} end elsewhere on the API: every entry is walked")
        rest += [c[0] for c in cached]
        cached = []
    for i, end, z in cached:
        out["z0_final"][i], out["source"][i] = z, 1
        out["merge_snap"][i], out["merge_subhalo"][i] = end
    if rest:
        log(f"walking {len(rest):,} entries on the TNG API")
    got = walker.walk_many([(int(snap[i]), int(sub[i])) for i in rest], workers, log)
    for i, r in zip(rest, got):
        out["z0_final"][i] = r["z0"]
        out["source"][i] = 2 if r["z0"] >= 0 else 3
        out["merge_snap"][i], out["merge_subhalo"][i], out["end_group"][i] = \
            r["merge_snap"], r["merge_subhalo"], r["end_group"]
    return out, report


def units(index: dict, desc: dict, z0_grnr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(unit_snap, unit_group) per entry: the z = 0 halo of the final descendant, or the halo of the last subhalo of a
    chain without descendant."""
    n = len(index["snapshot"])
    unit_snap = np.full(n, lineage.Z0_SNAP, np.int16)
    unit_group = np.full(n, -1, np.int64)
    has = desc["z0_final"] >= 0
    unit_group[has] = np.asarray(z0_grnr)[desc["z0_final"][has]]
    unit_snap[~has] = desc["merge_snap"][~has]
    unit_group[~has] = desc["end_group"][~has]
    if (unit_group < 0).any():
        raise RuntimeError(f"{int((unit_group < 0).sum())} entries got no halo")
    return unit_snap, unit_group


def new_units(keys: np.ndarray, registry: dict) -> int:
    """How many units splits.h5 does not know (their entries had no z = 0 descendant before), for the report."""
    return int(sum(int(k) not in registry for k in np.unique(keys)))


def used_mask(index: dict) -> np.ndarray:
    """The entries with MIN_PARTICLES star and dark-matter particles: Stage F and G's training set."""
    return (index["n_stars_full"] >= MIN_PARTICLES) & (index["n_dm_full"] >= MIN_PARTICLES)


def read_covariates(data: Path, index: dict) -> dict[str, np.ndarray]:
    """Per entry: snapshot, log_mstar, central and log_rhalf from index.h5; the host's log_m200c, log_ssfr and
    gas_fraction from snap_NNN/targets.h5, matched on subhalo. ("merging" comes from the final descendants.)"""
    n = len(index["snapshot"])
    cov = {"snapshot": index["snapshot"].astype(np.int64), "log_mstar": np.log10(np.maximum(index["mstar"], 1.0)),
           "central": index["central"].astype(bool),
           "log_rhalf": np.log10(np.maximum(index["rhalf_star_kpc"].astype(np.float64), 1e-3))}
    names = ("log_m200c", "log_ssfr", "gas_fraction")
    cov.update({k: np.full(n, np.nan) for k in names})
    for s in sorted(set(cov["snapshot"].tolist())):
        path = data / f"snap_{s:03d}" / "targets.h5"
        if not path.exists():
            raise SystemExit(f"{path} is needed: the split is dealt to balance host mass, star formation and gas")
        t = read_table(path)
        m = np.flatnonzero(cov["snapshot"] == s)
        order = np.argsort(t["subhalo"])
        rows = order[np.minimum(np.searchsorted(t["subhalo"], index["subhalo"][m], sorter=order), len(order) - 1)]
        if not np.array_equal(t["subhalo"][rows], index["subhalo"][m]):
            raise SystemExit(f"{path} lacks galaxies of index.h5")
        for k in names:
            cov[k][m] = t[k][rows]
    return cov


def strata(cov: dict) -> dict[str, np.ndarray]:
    """The bin of every entry in each block the dealing balances (BLOCK_LABELS, snapshots in order, three joint
    blocks)."""
    snaps = np.unique(cov["snapshot"])
    snap = np.searchsorted(snaps, cov["snapshot"])
    host = np.digitize(np.nan_to_num(np.asarray(cov["log_m200c"], np.float64), nan=-np.inf), HOST_EDGES)
    mass = np.digitize(cov["log_mstar"], MASS_EDGES)
    central = np.asarray(cov["central"]).astype(np.int64)
    quenched = (~(np.nan_to_num(np.asarray(cov["log_ssfr"], np.float64), nan=-np.inf) >= QUENCHED)).astype(np.int64)
    gas_fraction = np.nan_to_num(np.asarray(cov["gas_fraction"], np.float64), nan=0.0)
    gas = np.where(gas_fraction > 0, np.digitize(gas_fraction, GAS_EDGES) + 1, 0)
    size = np.digitize(cov["log_rhalf"], SIZE_EDGES)
    merging = np.asarray(cov["merging"]).astype(np.int64)
    return {"snapshot": snap, "host_mass": host, "stellar_mass": mass, "central": central, "quenched": quenched,
            "gas": gas, "size": size, "merging": merging, "host_mass x central": host * 2 + central, "host_mass x snapshot": host * len(snaps) + snap,
            "stellar_mass x central": mass * 2 + central}


class Objective:
    """How far a split is from the validation share f in every bin:
        J = sum over bins b of w_b (V_b - f T_b)^2 / (f (1 - f) T_b),
    V_b the validation entries in bin b, T_b all its entries. The bins: all entries (one bin) and the bins of every
    block, separately for the used entries (weight 1) and the others (UNUSED_WEIGHT); a block's bins share its weight.
    A random split of independent entries scores about 1 per block (and per tier). Units are the rows of C (entries
    per bin), so a whole-unit split is scored from the validation units alone."""

    def __init__(self, keys: np.ndarray, blocks: dict, used: np.ndarray, share: float,
                 unused_weight: float = UNUSED_WEIGHT):
        n = len(keys)
        self.share = float(share)
        sizes = [1] + [int(b.max()) + 1 if len(b) else 1 for b in blocks.values()]
        offsets = np.cumsum([0] + sizes)
        per_tier = int(offsets[-1])
        self.E = np.zeros((n, len(sizes)), np.int64)                 # the bin of every entry in every block
        for j, b in enumerate(blocks.values(), 1):
            self.E[:, j] = offsets[j] + b
        self.E += ((~np.asarray(used, bool)).astype(np.int64) * per_tier)[:, None]
        self.B = 2 * per_tier
        self.T = np.bincount(self.E.ravel(), minlength=self.B).astype(np.float64)
        w = np.zeros(self.B)
        for tier, tier_weight in ((0, 1.0), (1, unused_weight)):
            for j in range(len(sizes)):
                cols = tier * per_tier + np.arange(offsets[j], offsets[j + 1])
                present = cols[self.T[cols] > 0]
                w[present] = tier_weight / max(len(present), 1)
        self.a = np.divide(w, self.share * (1 - self.share) * self.T, out=np.zeros(self.B), where=self.T > 0)
        self.uniq, self.inv = np.unique(keys, return_inverse=True)
        self.inv = self.inv.ravel()
        self.C = np.zeros((len(self.uniq), self.B))
        np.add.at(self.C, (np.repeat(self.inv, self.E.shape[1]), self.E.ravel()), 1.0)
        self.size_used = np.bincount(self.inv[np.asarray(used, bool)], minlength=len(self.uniq))
        self.size_all = np.bincount(self.inv, minlength=len(self.uniq))

    def j(self, V: np.ndarray) -> float:
        D = V - self.share * self.T
        return float((self.a * D * D).sum())

    def of_entries(self, split: np.ndarray) -> float:
        """J of any split, given per entry (1 = validation)."""
        return self.j(np.bincount(self.E[np.asarray(split) == 1].ravel(), minlength=self.B).astype(np.float64))

    def of_units(self, val: np.ndarray) -> float:
        """J of a whole-unit split, given per unit (True = validation)."""
        return self.j(self.C[val].sum(0))


def deal_balanced(obj: Objective, seed: int, log=print) -> tuple[np.ndarray, dict]:
    """Split code per entry (0 training, 1 validation), whole units, lowering obj's J: units largest first (entries
    used, then all, ties at random), each to the split that keeps the units dealt so far closest to the shares; then
    rounds of single moves and pairwise swaps (between units with used entries), the most promising first, each kept
    only if it still lowers J, until a round finds none. Gains are rounded to 1e-9 before they are ranked, so a rerun
    gives the same split whatever the threads of the matrix products."""
    rng = np.random.default_rng(seed)
    C, a, T, f = obj.C, obj.a, obj.T, obj.share
    n = len(obj.uniq)
    order = np.lexsort((rng.random(n), -obj.size_all, -obj.size_used))
    V, P, val = np.zeros(obj.B), np.zeros(obj.B), np.zeros(n, bool)
    for u in order:
        c = C[u]
        P += c
        if (a * c * (2 * (V - f * P) + c)).sum() < 0:
            V += c
            val[u] = True
    greedy = obj.j(V)
    Q = (C * C) @ a
    swappable = obj.size_used > 0
    singles = swaps = rounds = 0
    t0 = time.time()
    for rounds in range(1, MAX_ROUNDS + 1):
        G = C @ (a * (V - f * T))
        gain1 = np.round(np.where(val, Q - 2 * G, Q + 2 * G), 9)          # J change of moving a unit across
        cand = [(gain1[u], (int(u),)) for u in np.argsort(gain1, kind="stable")[:CANDIDATES] if gain1[u] < 0]
        vi, ti = np.flatnonzero(val & swappable), np.flatnonzero(~val & swappable)
        if len(vi) and len(ti):
            gain2 = np.round((Q[ti] + 2 * G[ti])[:, None] + (Q[vi] - 2 * G[vi])[None, :]
                             - 2 * ((C[ti] * a) @ C[vi].T), 9)               # moving t to validation and v back
            flat = gain2.ravel()
            k = min(CANDIDATES, flat.size)
            best = np.argpartition(flat, k - 1)[:k] if k < flat.size else np.arange(flat.size)
            for q in best[np.lexsort((best, flat[best]))]:
                if flat[q] < 0:
                    t, v = divmod(int(q), len(vi))
                    cand.append((flat[q], (int(ti[t]), int(vi[v]))))
        cand.sort(key=lambda x: (x[0], x[1]))
        moved: set[int] = set()
        applied = 0
        for _, us in cand:
            if moved.intersection(us):
                continue
            dV = sum(-C[u] if val[u] else C[u] for u in us)
            if (a * dV * (2 * (V - f * T) + dV)).sum() < -1e-12:
                V += dV
                val[list(us)] = ~val[list(us)]
                moved.update(us)
                applied += 1
                singles += len(us) == 1
                swaps += len(us) == 2
        if not applied:
            break
    else:
        log(f"deal_balanced stopped after {MAX_ROUNDS} rounds")
    report = {"seed": int(seed), "units": int(n), "units_used": int(swappable.sum()), "greedy": round(greedy, 3),
              "final": round(obj.j(V), 3), "single_moves": int(singles), "swaps": int(swaps), "rounds": int(rounds),
              "seconds": round(time.time() - t0, 1)}
    return val[obj.inv].astype(np.int8), report


def random_objective(obj: Objective, n: int, seed: int) -> np.ndarray:
    """J of n random halo-level splits: units in a random order, validation filled with them up to its share of the
    used entries."""
    rng = np.random.default_rng([seed, 7])
    out = []
    for _ in range(n):
        order = rng.permutation(len(obj.uniq))
        val = np.zeros(len(obj.uniq), bool)
        val[order[np.cumsum(obj.size_used[order]) <= obj.share * obj.size_used.sum()]] = True
        out.append(obj.of_units(val))
    return np.asarray(out)


def balance(blocks: dict, used: np.ndarray, split: np.ndarray, snaps) -> dict:
    """Validation share of the used entries in every bin of the single blocks: {block: {bin: [entries, share]}}."""
    out = {}
    for name in ("snapshot", "host_mass", "stellar_mass", "central", "quenched", "gas", "size", "merging"):
        lab, s = blocks[name][used], split[used]
        names = [str(v) for v in snaps] if name == "snapshot" else BLOCK_LABELS[name]
        out[name] = {names[b]: [int((lab == b).sum()), round(float(s[lab == b].mean()), 4)] for b in np.unique(lab)}
    return out


def mixed(label: np.ndarray, split: np.ndarray) -> int:
    """How many values of `label` occur in more than one split."""
    seen: dict = defaultdict(set)
    for v, s in zip(label.tolist(), split.tolist()):
        seen[v].add(s)
    return sum(len(s) > 1 for s in seen.values())


def checks(index: dict, table: dict) -> dict[str, int]:
    """Must all be 0: linked entries keep their unit; no z = 0 galaxy, merge point or unit spans both splits."""
    linked = table["source"] == 0
    split = table["split"]
    merged = table["merge_snap"] >= 0
    return {
        "linked_unit_changed": int(((index["unit_snap"][linked] != table["unit_snap"][linked]) |
                                    (index["unit_group"][linked] != table["unit_group"][linked])).sum()),
        "z0_galaxies_in_both_splits": mixed(table["z0_final"][table["z0_final"] >= 0],
                                            split[table["z0_final"] >= 0]),
        "merge_points_in_both_splits": mixed(table["merge_snap"][merged].astype(np.int64) * lineage.KEY_SCALE +
                                             table["merge_subhalo"][merged], split[merged]),
        "units_in_both_splits": mixed(lineage.unit_keys(table["unit_snap"], table["unit_group"]), split),
    }


def summary(index: dict, table: dict) -> dict:
    """Counts for the report and the file's attributes: entries by source, moves between splits, entries per split
    and snapshot (all, and those with MIN_PARTICLES stars and dark-matter particles)."""
    used = used_mask(index)
    out: dict = {"sources": {SOURCES[k]: int(v) for k, v in sorted(Counter(table["source"].tolist()).items())}}
    for name, m in (("all", np.ones(len(used), bool)), (f"used_{MIN_PARTICLES}", used)):
        old, new = index["split"][m], table["split"][m]
        out[name] = {
            "moves": {f"{NAMES[a]} -> {NAMES[b]}": int(((old == a) & (new == b)).sum()) for a in (0, 1) for b in (0, 1)},
            "per_snapshot": {int(s): {NAMES[k]: int(((index["snapshot"][m] == s) & (new == k)).sum()) for k in (0, 1)}
                             for s in sorted(set(index["snapshot"].tolist()))},
            "total": {NAMES[k]: int((new == k).sum()) for k in (0, 1)},
            "total_before": {NAMES[k]: int((old == k).sum()) for k in (0, 1)},
        }
    return out


def main(argv=None, client=None) -> None:
    """`client`: the TNG API client (tests pass a fake one)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, required=True, help="the point-cloud store (index.h5, splits.h5, snap_NNN)")
    ap.add_argument("--check", type=int, default=100, help="entries resolved from the cache that are walked first")
    ap.add_argument("--workers", type=int, default=6, help="parallel API walks")
    ap.add_argument("--force", action="store_true", help="replace an existing file that differs")
    args = ap.parse_args(argv)
    data = args.data
    cfg = Config.load(data / "config.json")
    if len(cfg.split) != 2:
        raise SystemExit(f"{data} has {len(cfg.split)} split shares; this split is for train/val stores")
    index = read_table(data / "index.h5")
    registry, z0_grnr = lineage.load_splits(data)
    if not registry or z0_grnr is None:
        raise SystemExit(f"{data / 'splits.h5'} with its units and z0/SubhaloGrNr is needed")
    if not {c for c, _ in registry.values()} <= {0, 1}:
        raise SystemExit(f"{data / 'splits.h5'} has split codes beyond train/val")
    snaps = sorted({int(s) for s in index["snapshot"]})
    t0 = time.time()
    caches = {s: lineage.read_branches(data / f"snap_{s:03d}" / "lineage.h5") for s in snaps}
    points = z0_points(caches)
    print(f"{len(index['snapshot']):,} entries at snapshots {snaps}; {len(points):,} points on main branches cached "
          f"to z = 0 ({time.time() - t0:.0f} s)", flush=True)
    if client is None:
        from galaxyclip3d.pointclouds.tng_api import Client
        client = Client()
    walker = Walker(client, points, data / WALKS_NAME)
    desc, report = final_descendants(index, caches, points, walker, args.check, cfg.seed, args.workers)
    unit_snap, unit_group = units(index, desc, z0_grnr)
    keys = lineage.unit_keys(unit_snap, unit_group)
    cov = read_covariates(data, index)
    cov["merging"] = desc["source"] != 0
    blocks = strata(cov)
    used = used_mask(index)
    obj = Objective(keys, blocks, used, float(cfg.split[1]))
    split, dealing = deal_balanced(obj, cfg.seed)
    rand = random_objective(obj, RANDOM_SPLITS, cfg.seed)
    dealing["random_halo_splits"] = {"mean": round(float(rand.mean()), 3), "p5": round(float(np.quantile(rand, 0.05)), 3),
                                     "p95": round(float(np.quantile(rand, 0.95)), 3)}
    dealing["index_h5_split"] = round(obj.of_entries(index["split"]), 3)
    out = data / OUT_NAME
    old = read_table(out) if out.exists() else None
    if old is not None and len(old["split"]) == len(split):
        dealing["file_it_replaces"] = round(obj.of_entries(old["split"]), 3)
    table = {"snapshot": index["snapshot"].astype(np.int16), "subhalo": index["subhalo"].astype(np.int64),
             "split": split, "unit_snap": unit_snap, "unit_group": unit_group, "z0_final": desc["z0_final"],
             "source": desc["source"], "merge_snap": desc["merge_snap"], "merge_subhalo": desc["merge_subhalo"]}
    found = checks(index, table)
    counts = summary(index, table)
    counts["balance"] = balance(blocks, used, split, sorted(set(cov["snapshot"].tolist())))
    n_new = new_units(keys, registry)
    print(json.dumps({"descendants": report, "api_requests": walker.requests, "new_units": n_new, "dealing": dealing,
                      "checks": found, **counts}, indent=1), flush=True)
    failed = [k for k, v in found.items() if v]
    if failed:
        raise SystemExit(f"checks failed ({', '.join(failed)}): nothing written")
    if old is not None:
        if set(old) == set(table) and all(np.array_equal(old[k], table[k]) for k in table):
            print(f"{out} is unchanged")
            return
        if not args.force:
            raise SystemExit(f"{out} exists and would change; --force replaces it")
    write_table(out, table, {
        "about": "Stage G split: each entry in the split of the z = 0 halo its SubLink descendants end in, whole "
                 "halos dealt to balance snapshot, host mass, stellar mass, centrals, star formation and gas "
                 "(tools/split_by_descendant.py); source 0 linked, 1 cache, 2 walk, 3 none",
        "splits": ",".join(NAMES), "created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": git_commit(),
        "check": json.dumps(report), "new_units": int(n_new), "dealing": json.dumps(dealing),
        "summary": json.dumps(counts)})
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
