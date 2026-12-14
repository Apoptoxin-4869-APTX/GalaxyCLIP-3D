"""Tests of the point-cloud build on two small synthetic snapshots (99 at z = 0, 91 at a = 0.9) with TNG's file layout:
a dataset built from snapshot 99, then snapshot 91 added to it, with merger-tree branches given offline.
Run: PYTHONPATH=pylibs python3 -s tests/test_pointclouds.py   (numpy, h5py; the PDF check also needs matplotlib, the
loader part torch)
"""
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from galaxyclip3d.pointclouds import lineage                                          # noqa: E402
from galaxyclip3d.pointclouds import physics as ph                                     # noqa: E402
from galaxyclip3d.pointclouds.config import Config                                    # noqa: E402
from galaxyclip3d.pointclouds.extract import extract, inclusion_probabilities         # noqa: E402
from galaxyclip3d.pointclouds.sampling import FEATURES, MODALITIES, draw, random_rotation  # noqa: E402
from galaxyclip3d.pointclouds.layout import read_table, shard_path, snapshot_dir      # noqa: E402
from galaxyclip3d.pointclouds.select import assign_splits, select, shard_plan         # noqa: E402
from galaxyclip3d.pointclouds.snapshot import Snapshot, read_catalog                  # noqa: E402
from galaxyclip3d.pointclouds.store import Shard, units_attr, write_shard             # noqa: E402

H, BOX = 0.6774, 1000.0
TMP = Path(tempfile.mkdtemp(prefix="pc_test_"))
RNG = np.random.default_rng(1)
# subhalo: group, central position (ckpc/h), (gas, dm, stars) bound counts, R1/2,* (ckpc/h), SubhaloFlag
SUBHALOS = [
    (0, (995.0, 500.0, 500.0), (7000, 9000, 6000), 5.0, 1),    # central at the box edge, capped (cap 3000)
    (0, (930.0, 500.0, 500.0), (0, 5000, 5000), 3.0, 1),       # its satellite, without gas
    (1, (300.0, 300.0, 300.0), (2500, 4500, 4400), 4.0, 1),    # central whose gas stays below the cap
    (2, (600.0, 100.0, 800.0), (100, 5000, 1000), 4.0, 1),     # too few stars
    (3, (100.0, 900.0, 100.0), (5000, 5000, 5000), 4.0, 0),    # SubhaloFlag = 0
    (4, (500.0, 500.0, 100.0), (5000, 5000, 5000), 0.2, 1),    # too small (0.3 kpc)
]
SUBHALOS_91 = [list(s) for s in SUBHALOS]
SUBHALOS_91[3][2] = (100, 5000, 4500)                          # at snapshot 91 subhalo 3 has enough stars (no gas)
SUBHALOS_91 = [tuple(s) for s in SUBHALOS_91]
A_91 = 0.9                                                     # scale factor of the synthetic snapshot 91
N_WIND = 200                                                   # wind cells among subhalo 0's star particles
GROUP_FIRST = [0, 2, 3, 4, 5]
# merger-tree main branches (snapshot, subhalo) as the TNG API's sublink/simple.json would give them
BRANCHES_99 = {0: [[91, 0], [99, 0]], 1: [[91, 1], [99, 1]], 2: [[99, 2]]}
BRANCHES_91 = {0: [[90, 3], [91, 0], [95, 0], [99, 0]],       # ends in subhalo 0 of halo 0 at z = 0
               1: [[91, 1], [99, 1]],                         # a satellite ending in halo 0 too
               2: [[91, 2], [99, 5]],                         # ends in subhalo 5, halo 4: no selected galaxy at z = 0
               3: [[90, 7], [91, 3]]}                         # branch ends before z = 0: its own halo (91, 2) decides


def blob(n, centre, sigma):
    return (np.asarray(centre) + RNG.normal(scale=sigma, size=(n, 3))) % BOX


def make_snapshot(root: Path, snap: int = 99, time_a: float = 1.0, subhalos=SUBHALOS) -> dict:
    """Two snapshot files (the split falls inside subhalo 0's blocks), one catalog file, the offsets file."""
    parts = {0: [], 1: [], 4: []}
    for s, (grp, c, (ng, nd, ns), rh, flag) in enumerate(subhalos):
        g = {"Coordinates": blob(ng, c, 15.0), "Velocities": RNG.normal(100, 50, (ng, 3)).astype(np.float32),
             "Masses": RNG.uniform(0.6, 1.6, ng).astype(np.float32) * 5.76e-6,
             "Density": RNG.lognormal(-14, 2, ng).astype(np.float32),
             "InternalEnergy": RNG.lognormal(np.log(300), 1.5, ng).astype(np.float32),     # about 1e4 K
             "ElectronAbundance": RNG.uniform(0, 1.2, ng).astype(np.float32),
             "NeutralHydrogenAbundance": (RNG.uniform(0, 1, ng) ** 4).astype(np.float32),
             "StarFormationRate": np.where(RNG.random(ng) < 0.2, 0.01, 0.0).astype(np.float32),
             "GFM_Metallicity": RNG.uniform(1e-5, 0.03, ng).astype(np.float32),
             "MagneticField": RNG.normal(0, 1e-4, (ng, 3)).astype(np.float32)}
        d = {"Coordinates": blob(nd, c, 12.0), "Velocities": RNG.normal(0, 80, (nd, 3)).astype(np.float32)}
        sft = RNG.uniform(0.1, 1.0, ns).astype(np.float32)
        if s == 0:
            sft[:N_WIND] = -RNG.uniform(0.1, 1.0, N_WIND)
        st = {"Coordinates": blob(ns, c, 8.0), "Velocities": RNG.normal(0, 60, (ns, 3)).astype(np.float32),
              "Masses": RNG.uniform(3.0, 5.76, ns).astype(np.float32) * 1e-6,
              "GFM_InitialMass": np.full(ns, 5.76e-6, np.float32), "GFM_Metallicity": RNG.uniform(0, 0.04, ns).astype(np.float32),
              "GFM_StellarFormationTime": sft}
        for t, dd in ((0, g), (1, d), (4, st)):
            parts[t].append(dd)
    full = {t: {k: np.concatenate([p[k] for p in parts[t]]) for k in parts[t][0]} for t in parts}
    total = {t: len(full[t]["Coordinates"]) for t in full}
    split = {0: 3000, 1: 5000, 4: 2500}                       # rows of each type in file 0
    sdir = root / "snapshots" / f"{snap:03d}"
    sdir.mkdir(parents=True)
    for i in range(2):
        with h5py.File(sdir / f"snap_{snap:03d}.{i}.hdf5", "w") as f:
            npart = np.zeros(6, np.int64)
            for t in full:
                lo, hi = (0, split[t]) if i == 0 else (split[t], total[t])
                npart[t] = hi - lo
                g = f.create_group(f"PartType{t}")
                for k, v in full[t].items():
                    g.create_dataset(k, data=v[lo:hi])
            tot = np.zeros(6, np.int64)
            for t in full:
                tot[t] = total[t]
            f.create_group("Header").attrs.update(dict(
                HubbleParam=H, Time=time_a, Redshift=1 / time_a - 1, BoxSize=BOX, Omega0=0.3089, OmegaLambda=0.6911,
                NumPart_ThisFile=npart,
                NumPart_Total=tot, NumPart_Total_HighWord=np.zeros(6, np.int64), NumFilesPerSnapshot=2,
                MassTable=np.array([0, 3.07e-5, 0, 0, 0, 0])))
    lens = np.array([[ng, nd, 0, 0, ns, 0] for _, _, (ng, nd, ns), _, _ in subhalos], dtype=np.int64)
    gdir = root / "groupcats" / f"{snap:03d}"
    gdir.mkdir(parents=True)
    with h5py.File(gdir / f"fof_subhalo_tab_{snap:03d}.0.hdf5", "w") as f:
        f.create_group("Header").attrs.update(dict(Ngroups_ThisFile=len(GROUP_FIRST), Nsubgroups_ThisFile=len(subhalos),
                                                   Redshift=1 / time_a - 1, Time=time_a, HubbleParam=H))
        gg = f.create_group("Group")
        gg.create_dataset("GroupFirstSub", data=np.array(GROUP_FIRST, np.int32))
        gg.create_dataset("Group_M_Crit200", data=np.array([100.0, 10.0, 20.0, 5.0, 5.0], np.float32))  # for targets
        gg.create_dataset("Group_R_Crit200", data=np.array([200.0, 80.0, 100.0, 60.0, 60.0], np.float32))
        sg = f.create_group("Subhalo")
        rh = np.zeros((len(subhalos), 6), np.float32)
        rh[:, 4] = [s[3] for s in subhalos]
        mir = np.zeros((len(subhalos), 6), np.float32)
        mir[:, 4] = [0.01, 0.003, 0.02, 0.001, 0.01, 0.01]
        sg.create_dataset("SubhaloLenType", data=lens.astype(np.int32))
        sg.create_dataset("SubhaloFlag", data=np.array([s[4] for s in subhalos], np.uint8))
        sg.create_dataset("SubhaloHalfmassRadType", data=rh)
        sg.create_dataset("SubhaloMassInRadType", data=mir)
        sg.create_dataset("SubhaloSFRinRad", data=np.array([0.5, 0.0, 1.0, 0.0, 0.1, 0.1], np.float32))
        sg.create_dataset("SubhaloGrNr", data=np.array([s[0] for s in subhalos], np.int32))
        sg.create_dataset("SubhaloPos", data=np.array([s[1] for s in subhalos], np.float32))
        sg.create_dataset("SubhaloVel", data=np.tile(np.array([100.0, 100.0, 100.0], np.float32), (len(subhalos), 1)))
        sg.create_dataset("SubhaloVmax", data=np.array([150.0, 80.0, 120.0, 50.0, 60.0, 60.0], np.float32))
        n_sub = len(subhalos)                       # the rest only for tools/build_targets.py (no random numbers)
        sg.create_dataset("SubhaloMassType", data=(lens * np.array([5.76e-6, 3.07e-5, 0, 0, 4.4e-6, 0])).astype(np.float32))
        sg.create_dataset("SubhaloSFR", data=np.array([0.5, 0.0, 1.0, 0.0, 0.1, 0.1], np.float32))
        for k in ("SubhaloStarMetallicity", "SubhaloGasMetallicity"):
            sg.create_dataset(k, data=np.full(n_sub, 0.01, np.float32))
        sg.create_dataset("SubhaloVelDisp", data=np.array([100.0, 60.0, 80.0, 40.0, 50.0, 50.0], np.float32))
        sg.create_dataset("SubhaloSpin", data=np.full((n_sub, 3), 100.0, np.float32))
        sg.create_dataset("SubhaloStellarPhotometrics", data=np.tile(np.array([-19, -20, -21, -22, -20, -20.7, -21, -21],
                                                                               np.float32), (n_sub, 1)))
        sg.create_dataset("SubhaloBHMass", data=np.full(n_sub, 1e-4, np.float32))
        sg.create_dataset("SubhaloVmaxRad", data=np.array([20.0, 10.0, 15.0, 8.0, 8.0, 8.0], np.float32))
    starts = np.vstack([np.zeros(6, np.int64), np.cumsum(lens, axis=0)[:-1]])
    odir = root / "offsets"
    odir.mkdir(exist_ok=True)
    with h5py.File(odir / f"offsets_{snap:03d}.hdf5", "w") as f:
        fo = np.zeros((2, 6), np.int64)
        for t in split:
            fo[1, t] = split[t]
        f.create_dataset("FileOffsets/SnapByType", data=fo)
        f.create_dataset("Subhalo/SnapByType", data=starts)
    return {"full": full, "starts": starts, "lens": lens}


def region_truth(truth, s, t, radius_kpc, scale=1.0):
    """Rows of subhalo s, type t, inside the sphere (wind removed), straight from the synthetic arrays."""
    a, n = truth["starts"][s, t], truth["lens"][s, t]
    d = {k: v[a:a + n] for k, v in truth["full"][t].items()}
    r = np.linalg.norm(ph.relative_positions(d["Coordinates"], SUBHALOS[s][1], BOX) * scale / H, axis=1)
    keep = r <= radius_kpc
    if t == 4:
        keep &= d["GFM_StellarFormationTime"] > 0
    return {k: v[keep] for k, v in d.items()}


def run(*cmd):
    p = subprocess.run([sys.executable, "-s", *map(str, cmd)], capture_output=True, text=True, timeout=600,
                       env={**os.environ, "PYTHONPATH": os.environ.get("PYTHONPATH", "")})
    assert p.returncode == 0, (cmd, p.stdout[-2000:], p.stderr[-2000:])
    return p.stdout


truth = make_snapshot(TMP / "snap")
truth91 = make_snapshot(TMP / "snap", 91, A_91, SUBHALOS_91)
cfg = Config(root=str(TMP / "snap"), out=str(TMP / "out"), budget=256, cap=3000, shard_size=2, hi_min_eff=50.0,
             chunk_rows=1500)
snap = Snapshot(cfg.root, cfg.snap)

# ---------------------------------------------------------------- selection
table = select(cfg, snap)
assert table["subhalo"].tolist() == [0, 1, 2], table["subhalo"]
assert table["central"].tolist() == [True, False, True]
assert (table["snapshot"] == 99).all() and np.allclose(table["redshift"], 0.0)
assert np.allclose(table["rhalf_star_kpc"], np.array([5.0, 3.0, 4.0]) / H)
assert shard_plan(table, 2).max() == 1
code = assign_splits(np.arange(1000) // 3, RNG.normal(9, 1, 1000), (0.8, 0.1, 0.1), 4869)
share = np.bincount(code, minlength=3) / 1000
assert abs(share[0] - 0.8) < 0.03 and abs(share[1] - 0.1) < 0.03, share
t91 = select(dataclasses.replace(cfg, snap=91), Snapshot(cfg.root, 91))
assert t91["subhalo"].tolist() == [0, 1, 2, 3] and (t91["snapshot"] == 91).all()
assert np.allclose(t91["redshift"], 1 / A_91 - 1)
assert np.allclose(t91["rhalf_star_kpc"], np.array([5.0, 3.0, 4.0, 4.0]) * A_91 / H), "comoving radii times a/h"
try:
    read_catalog(cfg.root, 91, [], ["SubhaloGrNr"], expect_redshift=0.0)
    raise AssertionError("a catalog of another redshift must be refused")
except ValueError:
    pass
print("PASS selection: flag, star/DM counts and size filters, snapshot and redshift recorded, radii in physical kpc "
      "at a < 1; a catalog of another snapshot is refused; splits close to 80/10/10")

# ---------------------------------------------------------------- lineage and splits across snapshots
group = RNG.integers(0, 400, 1500)
lm = RNG.normal(9.5, 0.8, 1500)
units = lineage.unit_keys(np.full(1500, 99), group)
first, reg, n_new = lineage.assign(99, units, lm, {}, (0.8, 0.1, 0.1), 4869)
assert np.array_equal(first, assign_splits(group, lm, (0.8, 0.1, 0.1), 4869)), "first snapshot = the old halo split"
assert n_new == len(np.unique(group)) and len(reg) == n_new
again, reg2, n_again = lineage.assign(99, units, lm, reg, (0.8, 0.1, 0.1), 4869)
assert np.array_equal(again, first) and n_again == 0 and reg2 == reg
b = lineage.parse_simple({"Main": [[99, 5], [91, 2], [95, 4]], "Mergers": [[80, 1]]})
assert b[:, 0].tolist() == [91, 95, 99]
br = {int(k): lineage.parse_simple({"Main": v}) for k, v in BRANCHES_91.items()}
desc, ok = lineage.z0_descendants(91, np.array([0, 1, 2, 3, 9]), br)
assert desc.tolist() == [0, 1, 5, -1, -1] and ok.tolist() == [True, True, True, True, False]
z0_grnr = np.array([s[0] for s in SUBHALOS], np.int32)
usnap, ugroup, zg = lineage.split_units(91, np.array([0, 0, 1, 2, 3]), desc, z0_grnr)
assert usnap.tolist() == [99, 99, 99, 91, 91] and ugroup.tolist() == [0, 0, 4, 2, 3] and zg.tolist() == [0, 0, 4, -1, -1]


class FakeClient:
    api_base = "https://example.invalid/api/TNG50-1"

    def __init__(self, fail=()):
        self.fail, self.calls = set(fail), 0

    def get_json(self, path):
        self.calls += 1
        s = int(path.split("/")[3])
        if s in self.fail:
            raise RuntimeError("HTTP 504")
        return {"Main": BRANCHES_91[s], "Mergers": []}


cache = TMP / "lineage_test.h5"
fc = FakeClient(fail={3})
got = lineage.fetch_branches(91, [0, 1, 2, 3], cache, fc, workers=2, log=lambda *a: None)
assert sorted(got) == [0, 1, 2] and fc.calls == 4
fc2 = FakeClient()
got = lineage.fetch_branches(91, [0, 1, 2, 3], cache, fc2, workers=2, log=lambda *a: None)
assert sorted(got) == [0, 1, 2, 3] and fc2.calls == 1, "cached branches are not fetched again"
assert all(np.array_equal(lineage.read_branches(cache)[s], br[s]) for s in br)
from galaxyclip3d.pointclouds.tng_api import ApiError                                  # noqa: E402


class StatusClient(FakeClient):
    def __init__(self, status, fatal=False):
        super().__init__()
        self.status, self.fatal = status, fatal

    def get_json(self, path):
        raise ApiError("test", self.status, fatal=self.fatal)


got = lineage.fetch_branches(91, [7], TMP / "lineage_404.h5", StatusClient(404), log=lambda *a: None)
assert len(got[7]) == 0, "no tree at the API: an empty branch, not a failure to retry"
assert lineage.z0_descendants(91, np.array([7]), got)[1].tolist() == [False]
try:
    lineage.fetch_branches(91, [8, 9], TMP / "lineage_401.h5", StatusClient(401, fatal=True), log=lambda *a: None)
    raise AssertionError("a rejected key must stop the fetching")
except ApiError:
    pass

# branches cached for later snapshots: used only if they reach z = 0 and agree, and only after a check with the API
P = lineage.parse_simple
LATER = [{10: P({"Main": [[90, 20], [91, 21], [99, 10]]}),
          11: P({"Main": [[91, 22], [95, 23], [99, 11]]})},
         {30: P({"Main": [[91, 26], [93, 30]]}),                       # ends before z = 0: not used for 26
          31: P({"Main": [[90, 24], [91, 25], [99, 12]]}),
          32: P({"Main": [[89, 40], [91, 25], [99, 13]]})}]            # disagrees with 31 about 25: not used
TRUTH = {21: LATER[0][10], 22: LATER[0][11], 25: LATER[1][31], 26: P({"Main": [[90, 50], [91, 26], [96, 51]]}),
         27: P({"Main": [[91, 27], [99, 14]]})}
assert sorted(lineage.reusable_branches(91, [21, 22, 25, 26, 27], LATER)) == [21, 22]


class TruthClient(FakeClient):
    def __init__(self, truth):
        super().__init__()
        self.truth, self.asked = truth, []

    def get_json(self, path):
        self.calls += 1
        s = int(path.split("/")[3])
        self.asked.append(s)
        return {"Main": self.truth[s].tolist(), "Mergers": []}


subs = [21, 22, 25, 26, 27]
tc = TruthClient(TRUTH)                                  # check 1 of the 2 reusable: identical, so 1 request saved
got = lineage.fetch_branches(91, subs, TMP / "reuse1.h5", tc, workers=2, log=lambda *a: None, reuse=LATER, verify=1)
assert tc.calls == 4 and {25, 26, 27} <= set(tc.asked), tc.asked
assert all(np.array_equal(got[s], TRUTH[s]) for s in subs)
assert all(np.array_equal(lineage.read_branches(TMP / "reuse1.h5")[s], TRUTH[s]) for s in subs), "reused ones cached"
tc0 = TruthClient(TRUTH)                                 # no check: no request for 21 and 22
got = lineage.fetch_branches(91, subs, TMP / "reuse0.h5", tc0, workers=2, log=lambda *a: None, reuse=LATER, verify=0)
assert sorted(tc0.asked) == [25, 26, 27] and all(np.array_equal(got[s], TRUTH[s]) for s in subs)
other = {**TRUTH, 22: P({"Main": [[91, 22], [99, 11]]})}         # the API says otherwise for 22
msgs = []
tcx = TruthClient(other)
got = lineage.fetch_branches(91, subs, TMP / "reuse_x.h5", tcx, workers=2, log=msgs.append, reuse=LATER, verify=2)
assert sorted(tcx.asked) == subs, "one difference in the check: every branch from the API (the checked ones once)"
assert all(np.array_equal(got[s], other[s]) for s in subs) and any("every branch comes from the API" in m for m in msgs)
print("PASS lineage: the first snapshot's split equals the old halo split, rerunning changes nothing, branches parsed "
      "and cached (failed requests retried on the next run), descendants turned into z = 0 halos, own halo without one; "
      "branches of later snapshots reused only if they reach z = 0 and agree, after a check with the API (one "
      "difference and all come from the API)")

# ---------------------------------------------------------------- Stage G: the split by final descendant
sys.path.insert(0, str(REPO / "tools"))
import split_by_descendant as SBD                                                     # noqa: E402

def test_split_by_descendant():
    """Stage G split on a toy store (no shared names with the rest of this file)."""
    B = lambda rows: np.asarray(rows, np.int64)                                           # noqa: E731
    assert SBD.z0_points({0: {1: B([[91, 7], [99, 1]]), 2: B([[91, 7], [99, 2]]), 3: B([[91, 8], [99, 3]]),
                              4: B([[91, 9], [95, 9]])}}) == {(99, 1): 1, (99, 2): 2, (91, 8): 3, (99, 3): 3}, \
        "a point on two z = 0 branches is left out, branches that end early give no points"
    # z = 0 galaxies 10-14 in halos 0-4; main branches cached for 10-13, none for 14
    Z0_GRNR = np.array([-1] * 10 + [0, 1, 2, 3, 4], np.int32)
    CACHES = {99: {10: B([[50, 100], [91, 110], [99, 10]]), 11: B([[50, 101], [91, 111], [95, 115], [99, 11]]),
                   12: B([[91, 112], [99, 12]]), 13: B([[91, 113], [99, 13]])},
              91: {110: B([[50, 100], [91, 110], [99, 10]]),
                   201: B([[50, 101], [91, 111], [95, 115]]),   # a satellite: the branch of the galaxy it merges into, cut
                   202: B([[90, 400], [91, 401]]),               # another galaxy's branch that ends early: walked
                   203: B([[91, 203], [92, 302]]),               # its own branch, ending before z = 0: walked
                   204: B([[91, 401]]), 205: B([[91, 405]])},
              50: {200: B([[50, 101], [91, 111], [95, 115]])}}  # the same satellite at snapshot 50
    #            snapshot  subhalo  branch  z0  split  unit (snapshot, halo)
    ROWS = [(99, 10, 1, 10, 0, 99, 0), (99, 11, 1, 11, 1, 99, 1), (99, 12, 1, 12, 0, 99, 2), (99, 13, 1, 13, 0, 99, 3),
            (91, 110, 1, 10, 0, 99, 0), (50, 200, 0, -1, 0, 50, 7), (91, 201, 0, -1, 1, 91, 8), (91, 202, 0, -1, 0, 91, 9),
            (91, 203, 1, -1, 1, 91, 10), (91, 204, 0, -1, 0, 91, 11), (91, 205, 0, -1, 1, 91, 12)]
    INDEX = {k: np.array([r[c] for r in ROWS], dt) for c, (k, dt) in enumerate(
        [("snapshot", np.int16), ("subhalo", np.int64), ("has_branch", bool), ("z0_subhalo", np.int64),
         ("split", np.int8), ("unit_snap", np.int16), ("unit_group", np.int64)])}
    INDEX.update(mstar=np.array([1e10, 3e10, 5e9, 2e9, 8e9, 1e9, 1.2e9, 4e9, 6e8, 1.5e9, 2e11]),
                 n_stars_full=np.full(len(ROWS), 9000), n_dm_full=np.full(len(ROWS), 9000),
                 central=np.array([1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1], bool),
                 rhalf_star_kpc=np.array([2.0, 3.0, 1.5, 4.0, 1.8, 1.0, 1.1, 2.5, 0.9, 1.2, 6.0]))
    TARGETS = {"log_m200c": np.array([12.0, 13.6, 11.2, 11.8, 11.9, 13.4, 13.5, 13.5, 11.0, 13.5, 12.6]),
               "log_ssfr": np.array([-10.0, -11.5, -9.8, -10.2, -9.9, -12.0, -11.8, -9.5, -10.0, -11.2, -np.inf]),
               "gas_fraction": np.array([0.8, 0.1, 0.9, 0.7, 0.85, 0.0, 0.0, 0.6, 0.9, 0.3, 0.75])}
    REGISTRY = {int(lineage.unit_keys(np.array([s]), np.array([g]))[0]): (int(c), int(s)) for *_, c, s, g in ROWS}
    # SubLink descendants (desc_snap, desc_sfid, grnr) as the API's subhalo records give them
    API = {(50, 200): (91, 201, 0), (91, 201): (95, 115, 0), (91, 202): (92, 300, 0), (92, 300): (93, 301, 0),
           (93, 301): (95, 115, 0), (91, 203): (92, 302, 0), (92, 302): (-1, -1, 42), (91, 204): (92, 300, 0),
           (91, 205): (99, 14, 0)}


    class DescClient:
        def __init__(self, api):
            self.api, self.calls = api, 0

        def get_json(self, path):
            self.calls += 1
            _, s, _, h = path.strip("/").split("/")
            ds, dh, g = self.api[(int(s), int(h))]
            return {"desc_snap": ds, "desc_sfid": dh, "grnr": g}


    class NoClient:
        def get_json(self, path):
            raise AssertionError(f"no request expected, got {path}")


    points = SBD.z0_points(CACHES)
    walks = TMP / "walks.json"
    wk = SBD.Walker(DescClient(API), points, walks)
    desc, rep = SBD.final_descendants(INDEX, CACHES, points, wk, check=2, seed=1, workers=1, log=lambda *a: None)
    assert desc["z0_final"].tolist() == [10, 11, 12, 13, 10, 11, 11, 11, -1, 11, 14]
    assert desc["source"].tolist() == [0, 0, 0, 0, 0, 1, 1, 2, 3, 2, 2], "linked / cache / walk / no descendant"
    assert desc["merge_snap"].tolist() == [-1] * 5 + [95, 95, 95, 92, 95, 99]
    assert desc["merge_subhalo"].tolist() == [-1] * 5 + [115, 115, 115, 302, 115, 14] and desc["end_group"][8] == 42
    assert rep == {"cache": 2, "cache_on_branch_itself": 0, "to_walk": 4, "checked": 2, "same_z0": 2,
                   "same_merge_point": 2}, rep
    assert wk.requests == 9, "each point asked once: the satellite's two entries and 202/204 share their walks"
    unit_snap, unit_group = SBD.units(INDEX, desc, Z0_GRNR)
    assert unit_snap.tolist() == [99] * 8 + [92, 99, 99] and unit_group.tolist() == [0, 1, 2, 3, 0, 1, 1, 1, 42, 1, 4]
    keys = lineage.unit_keys(unit_snap, unit_group)
    assert SBD.new_units(keys, REGISTRY) == 2, "the halo of a chain without descendant and a z = 0 halo not in splits.h5"
    COV = {"snapshot": INDEX["snapshot"].astype(np.int64), "log_mstar": np.log10(INDEX["mstar"]),
           "central": INDEX["central"], "log_rhalf": np.log10(INDEX["rhalf_star_kpc"]), **TARGETS,
           "merging": desc["source"] != 0}
    blocks = SBD.strata(COV)
    assert blocks["host_mass"].tolist() == [3, 6, 1, 2, 2, 5, 6, 6, 1, 6, 4], "log M200c bins (13.5 opens the top one)"
    assert blocks["quenched"].tolist() == [0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1], "sSFR below 1e-11, or no star formation"
    assert blocks["gas"].tolist() == [3, 1, 3, 2, 3, 0, 0, 2, 3, 1, 2] and blocks["merging"].tolist() == [0] * 5 + [1] * 6
    assert blocks["host_mass x snapshot"].max() < 7 * 3 and blocks["snapshot"].tolist() == [2] * 4 + [1, 0] + [1] * 5
    obj = SBD.Objective(keys, blocks, SBD.used_mask(INDEX), 0.2)
    split, dealt = SBD.deal_balanced(obj, 4869, log=lambda *a: None)
    again, dealt2 = SBD.deal_balanced(obj, 4869, log=lambda *a: None)
    assert np.array_equal(split, again) and {**dealt, "seconds": 0} == {**dealt2, "seconds": 0}, "a seed, one split"
    val = np.zeros(len(obj.uniq), bool)
    val[obj.inv[split == 1]] = True
    assert np.array_equal(val[obj.inv], split == 1), "whole units"
    assert all(obj.of_units(np.where(np.arange(len(val)) == u, ~val, val)) >= obj.of_units(val) - 1e-9
               for u in range(len(val))), "no single move lowers the objective"
    assert dealt["final"] <= dealt["greedy"] and abs(obj.of_entries(split) - dealt["final"]) < 1e-3
    table = {"split": split, "unit_snap": unit_snap, "unit_group": unit_group, "z0_final": desc["z0_final"],
             "source": desc["source"], "merge_snap": desc["merge_snap"], "merge_subhalo": desc["merge_subhalo"]}
    assert set(SBD.checks(INDEX, table).values()) == {0} and "linked_split_changed" not in SBD.checks(INDEX, table)
    merged = desc["merge_snap"] >= 0
    point = desc["merge_snap"].astype(np.int64) * lineage.KEY_SCALE + desc["merge_subhalo"]
    assert SBD.mixed(point[merged], INDEX["split"][merged]) == 1 and SBD.mixed(point[merged], split[merged]) == 0, \
        "the satellite sat in training at snapshot 50 and in validation at 91; now in one split"
    bad = dict(table, split=split.copy())
    bad["split"][1] = 1 - split[1]                                       # a linked galaxy moved alone
    c = SBD.checks(INDEX, bad)
    assert c["z0_galaxies_in_both_splits"] == 1 and c["units_in_both_splits"] == 1, c
    again, _ = SBD.final_descendants(INDEX, CACHES, points, SBD.Walker(NoClient(), points, walks), check=2, seed=1,
                                     workers=3, log=lambda *a: None)
    assert all(np.array_equal(again[k], desc[k]) for k in desc), "a second run takes every walk from the JSON cache"
    wrong = {**API, (91, 201): (99, 12, 0)}                              # the API puts the satellite into galaxy 12
    wx = SBD.Walker(DescClient(wrong), points)
    dx, rx = SBD.final_descendants(INDEX, CACHES, points, wx, check=2, seed=1, workers=1, log=lambda *a: None)
    assert rx["same_z0"] == 0 and dx["source"][[5, 6]].tolist() == [2, 2] and dx["z0_final"][[5, 6]].tolist() == [12, 12], \
        "the cache disagrees with the API: every entry is walked"
    # the whole tool on a store folder
    st = TMP / "sbd_store"
    for s, cache in CACHES.items():
        (st / f"snap_{s:03d}").mkdir(parents=True, exist_ok=True)
        lineage.write_branches(st / f"snap_{s:03d}" / "lineage.h5", cache, {})
    Config(split=(0.8, 0.2)).save(st / "config.json")
    from galaxyclip3d.pointclouds.layout import write_table                                # noqa: E402
    write_table(st / "index.h5", INDEX, {})
    lineage.save_splits(st, REGISTRY, Z0_GRNR, ("train", "val"))
    try:
        SBD.main(["--data", str(st), "--check", "2", "--workers", "1"], client=DescClient(API))
        raise AssertionError("the dealing needs every snapshot's targets.h5")
    except SystemExit as e:
        assert "targets.h5" in str(e), e
    for s in (99, 91, 50):                                   # rows in another order: matched on subhalo
        m = np.flatnonzero(INDEX["snapshot"] == s)[::-1]
        write_table(st / f"snap_{s:03d}" / "targets.h5",
                    {"subhalo": INDEX["subhalo"][m], **{k: v[m] for k, v in TARGETS.items()}}, {})
    got = SBD.read_covariates(st, INDEX)
    assert all(np.allclose(got[k], COV[k]) for k in got), "covariates from index.h5 and targets.h5"
    SBD.main(["--data", str(st), "--check", "2", "--workers", "1"], client=DescClient(API))
    out = read_table(st / SBD.OUT_NAME)
    assert out["split"].tolist() == split.tolist() and out["z0_final"].tolist() == desc["z0_final"].tolist()
    assert out["subhalo"].tolist() == INDEX["subhalo"].tolist() and (st / SBD.WALKS_NAME).exists()
    with h5py.File(st / SBD.OUT_NAME) as f:
        assert json.loads(f.attrs["summary"])["all"]["moves"]["train -> val"] == int(((INDEX["split"] == 0) &
                                                                                       (split == 1)).sum())
        assert json.loads(f.attrs["dealing"])["final"] == dealt["final"] and f.attrs["splits"] == "train,val"
        assert set(json.loads(f.attrs["summary"])["balance"]) == {"snapshot", "host_mass", "stellar_mass", "central",
                                                                   "quenched", "gas", "size", "merging"}
    before = (st / SBD.OUT_NAME).stat().st_mtime_ns
    SBD.main(["--data", str(st), "--check", "2"], client=NoClient())
    assert (st / SBD.OUT_NAME).stat().st_mtime_ns == before, "a rerun with the same input changes nothing"
    tampered = dict(out, split=1 - out["split"])
    write_table(st / SBD.OUT_NAME, tampered, {})
    try:
        SBD.main(["--data", str(st), "--check", "2"], client=NoClient())
        raise AssertionError("a file that would change must be refused without --force")
    except SystemExit:
        pass
    SBD.main(["--data", str(st), "--check", "2", "--force"], client=NoClient())
    assert read_table(st / SBD.OUT_NAME)["split"].tolist() == split.tolist()
    print("PASS split by final descendant: points on z = 0 branches (ambiguous ones left out), a satellite's cut-off "
          "branch read as the galaxy it merges into (checked against API walks; one disagreement and every entry is "
          "walked), walks stopping at a cached branch, at z = 0 and without descendant, shared walks asked once and "
          "cached, units from the final descendants, covariates read from index.h5 and targets.h5 (in any row order; a "
          "missing targets.h5 refused) and binned, whole units dealt to balance them (one split per seed, no single "
          "move lowers the objective), a satellite split across training and validation now in one split, checks catch "
          "a linked galaxy moved alone, the tool writes once, reruns change nothing, a differing file is refused "
          "without --force")


def test_deal_balanced():
    """deal_balanced on 400 synthetic halos of very different sizes, the big ones massive, quenched and gas-poor."""
    rng = np.random.default_rng(11)
    size = np.minimum(np.ceil(rng.pareto(1.2, 400) * 4 + 1), 300).astype(int)
    keys = np.repeat(np.arange(400) * 7 + 3, size)
    n = len(keys)
    host = np.repeat(11 + 0.9 * np.log10(size) + rng.normal(0, 0.2, 400), size)
    cov = {"snapshot": rng.choice([50, 67, 78, 84, 91, 99], n), "log_mstar": rng.normal(9.4, 0.6, n),
           "central": np.r_[True, keys[1:] != keys[:-1]], "log_rhalf": rng.normal(0.4, 0.2, n), "log_m200c": host,
           "log_ssfr": np.where(rng.random(n) < (host - 10.5) / 4, -11.5, -10.0),
           "gas_fraction": np.clip(rng.normal(0.7, 0.2, n) - 0.15 * (host - 11), 0, 1), "merging": rng.random(n) < 0.06}
    used = rng.random(n) < 0.75
    blocks = SBD.strata(cov)
    obj = SBD.Objective(keys, blocks, used, 0.2)
    split, dealt = SBD.deal_balanced(obj, 3, log=lambda *a: None)
    assert SBD.mixed(keys, split) == 0 and abs(split[used].mean() - 0.2) < 0.01, split[used].mean()
    rand = SBD.random_objective(obj, 50, 3)
    assert dealt["final"] <= dealt["greedy"] and dealt["final"] < np.quantile(rand, 0.05) / 3, (dealt, rand.min())
    for name in ("host_mass", "quenched", "central", "snapshot", "gas", "size"):
        lab = blocks[name][used]
        for b in np.unique(lab):
            m = lab == b
            if m.sum() >= 200 and len(np.unique(keys[used][m])) >= 20:
                assert abs(split[used][m].mean() - 0.2) < 0.03, (name, b, split[used][m].mean())
    again, _ = SBD.deal_balanced(obj, 3, log=lambda *a: None)
    assert np.array_equal(again, split)
    print(f"PASS balanced dealing: {n:,} entries in 400 halos of 1-300, whole halos, validation {split[used].mean():.3f} "
          f"of the used entries and within 0.03 of 0.2 in every well-filled bin, objective {dealt['final']:.2f} against "
          f"{np.quantile(rand, 0.05):.1f}-{np.quantile(rand, 0.95):.1f} for random halo-level splits (5th-95th "
          f"percentile), the same split from the same seed")


test_split_by_descendant()
test_deal_balanced()

# ---------------------------------------------------------------- extraction
rows = {s: {k: v[i] for k, v in table.items()} for i, s in enumerate(table["subhalo"])}
e0 = extract(snap, cfg, rows[0])
r_ext = cfg.extract_radius * rows[0]["rhalf_star_kpc"]
true_stars = region_truth(truth, 0, 4, r_ext)
assert e0["counts"]["n_stars_r10"] == len(true_stars["Masses"])
assert e0["counts"]["n_stars_r10"] <= 6000 - N_WIND
assert abs(e0["counts"]["n_stars_stored"] - 3000) < 200, e0["counts"]["n_stars_stored"]
assert np.abs(e0["stars"]["pos"].mean(0)).max() < 2.0, "positions must be wrapped around the centre"
assert np.linalg.norm(e0["stars"]["pos"], axis=1).max() <= r_ext * 1.0001
est = (e0["stars"]["mass"] * e0["stars"]["wcorr"]).sum()
true_m = true_stars["Masses"].astype(np.float64).sum() * 1e10 / H
assert abs(est / true_m - 1) < 0.03, (est, true_m)
true_gas = region_truth(truth, 0, 0, r_ext)
true_hi = (ph.X_H * true_gas["NeutralHydrogenAbundance"] * true_gas["Masses"]).astype(np.float64).sum() * 1e10 / H
est_hi = (e0["gas"]["m_hi"] * e0["gas"]["wcorr"]).sum()
assert abs(est_hi / true_hi - 1) < 0.05, (est_hi, true_hi)
assert np.allclose(e0["dm"]["wcorr"], e0["dm"]["wcorr"][0]), "uniform capping for dark matter"
counts = [e0["counts"][f"n_dm_r{k:g}"] for k in cfg.radii]
assert counts == sorted(counts)
pi = inclusion_probabilities(RNG.pareto(1.0, 10000) + 0.01, 500)
assert abs(pi.sum() - 500) < 1e-6 and pi.max() <= 1
print("PASS extraction: box edge wrapped, sphere cut, wind removed, capping keeps the mass and HI totals unbiased")

e1 = extract(snap, cfg, rows[1])
assert len(e1["gas"]["pos"]) == 0 and e1["counts"]["hi_eff_r10"] == 0.0 and e1["counts"]["n_gas_r5"] == 0
e2 = extract(snap, cfg, rows[2])
g2 = region_truth(truth, 2, 0, cfg.extract_radius * rows[2]["rhalf_star_kpc"])
assert e2["counts"]["n_gas_stored"] == len(g2["Masses"]) and np.all(e2["gas"]["wcorr"] == 1)
mu = 4 / (1 + 3 * 0.76 + 4 * 0.76 * g2["ElectronAbundance"].astype(np.float64))
t_k = (5 / 3 - 1) * g2["InternalEnergy"].astype(np.float64) * 1e10 * mu * 1.67262192e-24 / 1.380649e-16
assert np.allclose(np.sort(e2["gas"]["log_t"]), np.sort(np.log10(t_k)).astype(np.float32), rtol=1e-5)
rel = ph.relative_positions(g2["Coordinates"], SUBHALOS[2][1], BOX) / H
assert np.allclose(np.sort(e2["gas"]["pos"][:, 0]), np.sort(rel[:, 0]).astype(np.float32), atol=1e-4)
assert np.allclose(e2["gas"]["vel"].mean(0), (g2["Velocities"].astype(np.float64) - 100).mean(0), atol=1e-3)
print("PASS units and derived fields: positions in kpc, velocities relative to the galaxy, temperatures; "
      "a galaxy without gas gets empty gas arrays")

snap91 = Snapshot(cfg.root, 91)
cfg91 = dataclasses.replace(cfg, snap=91, cap=10 ** 9)          # uncapped, to compare particle by particle
row91 = {k: v[2] for k, v in t91.items()}
e91 = extract(snap91, cfg91, row91)
r91 = cfg.extract_radius * row91["rhalf_star_kpc"]
g91 = region_truth(truth91, 2, 0, r91, scale=A_91)
assert e91["counts"]["n_gas_stored"] == len(g91["Masses"])
rel91 = ph.relative_positions(g91["Coordinates"], SUBHALOS[2][1], BOX) * A_91 / H
assert np.allclose(np.sort(e91["gas"]["pos"][:, 0]), np.sort(rel91[:, 0]).astype(np.float32), atol=1e-4)
assert np.allclose(e91["gas"]["vel"].mean(0), (g91["Velocities"].astype(np.float64) * np.sqrt(A_91) - 100).mean(0),
                   atol=1e-3)
s91 = region_truth(truth91, 2, 4, r91, scale=A_91)
u91 = ph.Units(H, A_91, BOX, 0.3089, 0.6911)
want_age = ph.cosmic_time_gyr(A_91, u91) - ph.cosmic_time_gyr(s91["GFM_StellarFormationTime"].astype(np.float64), u91)
assert np.allclose(np.sort(e91["stars"]["age"]), np.sort(np.maximum(want_age, 0)).astype(np.float32), atol=1e-4)
assert e91["stars"]["age"].max() < ph.cosmic_time_gyr(A_91, u91), "ages count from the snapshot's own time"
print("PASS a = 0.9: positions times a/h, velocities times sqrt(a), stellar ages from the snapshot's time")

# ---------------------------------------------------------------- shards, sampling
path = TMP / "shard_test.h5"
gal = {k: v[[0, 1, 2]] for k, v in table.items()}
write_shard(path, gal, [e0, e1, e2], {"config": cfg.to_json()})
sh = Shard(path)
for i, e in enumerate([e0, e1, e2]):
    for typ in ("gas", "dm", "stars"):
        back = sh.particles(i, typ)
        for f, v in e[typ].items():
            assert np.array_equal(back[f], v), (i, typ, f)
print("PASS shard files: everything written comes back unchanged")

parts0 = {t: sh.particles(0, t) for t in ("stars", "dm", "gas")}
radius = cfg.train_radius * rows[0]["rhalf_star_kpc"]
c = draw(parts0, radius, 150.0, cfg.budget, np.random.default_rng(3))
for m in MODALITIES:
    assert c[m].shape == (cfg.budget, len(FEATURES[m])) and c[m].dtype == np.float32
gas_xyz = {tuple(x) for x in c["gas"][:, :3]}
assert not any(tuple(x) in gas_xyz for x in c["hi"][:, :3]), "gas and HI share coordinates"
assert np.abs(c["stars"][:, :3]).max() <= 1.0 + 1e-6
rot = random_rotation(np.random.default_rng(5))
assert np.allclose(rot @ rot.T, np.eye(3)) and abs(np.linalg.det(rot) - 1) < 1e-9
r1 = np.random.default_rng(5)
c_rot = draw(parts0, radius, 150.0, cfg.budget, r1, rotate=True)
r2 = np.random.default_rng(5)
r2.normal(size=4)                                            # the draws the rotation consumed
c_plain = draw(parts0, radius, 150.0, cfg.budget, r2, rotate=False)
for m in MODALITIES:
    assert np.allclose(c_rot[m][:, :3], c_plain[m][:, :3] @ rot.T, atol=1e-5), m
    assert np.allclose(c_rot[m][:, 3:6], c_plain[m][:, 3:6] @ rot.T, atol=1e-5), m
    assert np.allclose(c_rot[m][:, 6:], c_plain[m][:, 6:]), m
c1 = draw({t: sh.particles(1, t) for t in ("stars", "dm", "gas")}, cfg.train_radius * rows[1]["rhalf_star_kpc"], 80.0,
          cfg.budget, np.random.default_rng(0))
assert not c1["gas"].any() and not c1["hi"].any() and c1["stars"].any()
print("PASS sampling: shapes, positions scaled to the sphere, no gas/HI coordinate sharing, one rotation for all "
      "modalities, empty clouds for missing gas")

# ---------------------------------------------------------------- command-line pipeline: snapshot 99, then 91 added
cfg_path = TMP / "cfg.json"
cfg_path.write_text(cfg.to_json())
(TMP / "branches_99.json").write_text(json.dumps(BRANCHES_99))
(TMP / "branches_91.json").write_text(json.dumps(BRANCHES_91))
out = TMP / "out"
s99 = snapshot_dir(out, 99)
out.mkdir()       # units recorded beforehand keep their split (a few units alone would all be dealt to train): z = 0
PRESET = {int(lineage.unit_keys(99, 0)): (0, 99), int(lineage.unit_keys(99, 1)): (1, 99),    # halos 0 -> train,
          int(lineage.unit_keys(99, 4)): (2, 99)}                                           # 1 -> val, 4 -> test
lineage.save_splits(out, PRESET, None, ("train", "val", "test"))
run(REPO / "tools" / "build_selection.py", "--config", cfg_path, "--branches", TMP / "branches_99.json")
sel99 = read_table(s99 / "selection.h5")
assert sel99["split"].tolist() == [0, 0, 1], "a halo's galaxies share a split; recorded units keep theirs"
assert (sel99["unit_snap"] == 99).all() and np.array_equal(sel99["unit_group"], sel99["group"])
assert np.array_equal(sel99["z0_subhalo"], sel99["subhalo"]) and sel99["has_branch"].all()
reg99, z0 = lineage.load_splits(out)
assert reg99 == PRESET and np.array_equal(z0, z0_grnr), "snapshot 99's SubhaloGrNr kept in splits.h5"
assert Config.load(out / "config.json").snap is None and Config.load(s99 / "config.json").snap == 99
(s99 / "shards").mkdir(exist_ok=True)
(s99 / "shards" / "shard_0000.h5.part").write_text("leftover of a killed job")
log = run(REPO / "tools" / "build_pointclouds.py", "--out", out, "--snap", 99, "--all", "--workers", "2")
assert shard_path(out, 99, 0).exists() and shard_path(out, 99, 1).exists(), log
assert not list((s99 / "shards").glob("*.part"))
assert "0 shards to build" in run(REPO / "tools" / "build_pointclouds.py", "--out", out, "--snap", 99, "--all")
sh0 = Shard(shard_path(out, 99, 0))
assert sh0.file.attrs["snapshot"] == 99 and (sh0.galaxies()["snapshot"] == 99).all()
sh0.close()
run(REPO / "tools" / "finalize_pointclouds.py", "--out", out, "--snap", 99, "--stats-galaxies", "5")
assert read_table(out / "index.h5")["subhalo"].tolist() == [0, 1, 2]
stats = json.loads((out / "feature_stats.json").read_text())
assert set(stats) >= set(MODALITIES)
try:
    import matplotlib                                                             # noqa: F401
    want_pdf = ["--pdf", str(TMP / "clouds.pdf"), "--galaxies", "3"]
except ImportError:
    want_pdf = []
check = subprocess.run([sys.executable, "-s", str(REPO / "tools" / "check_pointclouds.py"), "--out", str(out),
                        "--snap", "99", *want_pdf], capture_output=True, text=True, env={**os.environ})
assert check.returncode == 0 and "no problems" in check.stdout, (check.stdout, check.stderr)
assert not want_pdf or (TMP / "clouds.pdf").stat().st_size > 10000
out2 = TMP / "out2"
run(REPO / "tools" / "build_selection.py", "--config", cfg_path, "--out", out2, "--branches", TMP / "branches_99.json")
run(REPO / "tools" / "build_pointclouds.py", "--out", out2, "--snap", 99, "--all")
for s in range(2):
    a, b = Shard(shard_path(out, 99, s)), Shard(shard_path(out2, 99, s))
    for typ in ("gas", "dm", "stars"):
        for f in a.file[typ]:
            assert np.array_equal(a.file[typ][f][()], b.file[typ][f][()]), (s, typ, f)
bad = dataclasses.replace(cfg, budget=512)
(TMP / "cfg_bad.json").write_text(bad.to_json())
p = subprocess.run([sys.executable, "-s", str(REPO / "tools" / "build_selection.py"), "--config",
                    str(TMP / "cfg_bad.json"), "--snap", "91", "--branches", str(TMP / "branches_91.json")],
                   capture_output=True, text=True)
assert p.returncode != 0 and "different settings" in p.stderr
print("PASS pipeline, snapshot 99: selection with splits by halo, shards with a leftover .part file, rerun skips "
      "finished shards, shards record their snapshot, index, feature statistics, frozen sets, quality checks and PDF; "
      "two builds are identical; a snapshot with other settings is refused")

stats_before = (out / "feature_stats.json").read_text()
frozen_before = {f.name: f.read_bytes() for f in (s99 / "frozen").glob("*.h5")}
run(REPO / "tools" / "build_selection.py", "--config", cfg_path, "--snap", 91, "--branches", TMP / "branches_91.json")
s91dir = snapshot_dir(out, 91)
sel91 = read_table(s91dir / "selection.h5")
reg, _ = lineage.load_splits(out)
assert sel91["subhalo"].tolist() == [0, 1, 2, 3] and (sel91["snapshot"] == 91).all()
assert sel91["z0_subhalo"].tolist() == [0, 1, 5, -1] and sel91["z0_group"].tolist() == [0, 0, 4, -1]
assert sel91["unit_snap"].tolist() == [99, 99, 99, 91] and sel91["unit_group"].tolist() == [0, 0, 4, 2]
assert sel91["split"][0] == sel91["split"][1] == sel99["split"][0], "versions of one galaxy share a split"
assert sel91["split"].tolist()[:3] == [0, 0, 2], "the units' recorded splits, z = 0 halos 0, 0 and 4"
assert len(reg) == 4 and reg[int(lineage.unit_keys(91, 2))][1] == 91, "the unit without a z = 0 descendant is new"
assert {k: v for k, v in reg.items() if v[1] == 99} == reg99, "earlier units keep their split"
run(REPO / "tools" / "build_selection.py", "--config", cfg_path, "--snap", 91, "--branches", TMP / "branches_91.json")
assert lineage.load_splits(out)[0] == reg, "running the selection again changes nothing"
run(REPO / "tools" / "build_pointclouds.py", "--out", out, "--snap", 91, "--all")
run(REPO / "tools" / "finalize_pointclouds.py", "--out", out, "--snap", 91, "--stats-galaxies", "5")
for sn in (99, 91):                       # frozen sets at the stored sphere as well, where every test galaxy is usable
    run(REPO / "tools" / "finalize_pointclouds.py", "--out", out, "--snap", sn, "--radius", 10)
every = read_table(out / "index.h5")
assert every["snapshot"].tolist() == [91, 91, 91, 91, 99, 99, 99] and every["subhalo"].tolist() == [0, 1, 2, 3, 0, 1, 2]
assert (out / "feature_stats.json").read_text() == stats_before, "feature statistics stay fixed"
assert {f.name: (s99 / "frozen" / f.name).read_bytes() for f in (s99 / "frozen").glob("*_r5.h5")} == frozen_before, \
    "snapshot 99 untouched"
summary = json.loads((out / "snapshots.json").read_text())
assert sorted(summary) == ["91", "99"] and abs(summary["91"]["redshift"] - (1 / A_91 - 1)) < 1e-9
check = subprocess.run([sys.executable, "-s", str(REPO / "tools" / "check_pointclouds.py"), "--out", str(out),
                        "--snap", "91"], capture_output=True, text=True, env={**os.environ})
assert check.returncode == 0 and "no problems" in check.stdout, (check.stdout, check.stderr)
print("PASS adding snapshot 91: units from merger-tree branches (z = 0 halo, or its own halo without one), a galaxy's "
      "versions share a split, new units recorded, rerun changes nothing, dataset index over both snapshots, "
      "feature statistics and snapshot 99's files unchanged, quality checks")

try:
    import torch                                                                  # noqa: F401
except ImportError:
    print("SKIP loader: no torch in this environment (run on a GPU node's venv)")
else:
    from galaxyclip3d.dataset import MassBalancedSampler, PointCloudDataset
    R = 10.0                                              # every synthetic galaxy is usable at the stored sphere
    ds = PointCloudDataset(out, "train", radius=R)
    assert len(ds) > 0
    item = ds[0]
    assert all(item[m].shape == (cfg.budget, len(FEATURES[m])) for m in MODALITIES) and item["mask"].shape == (4,)
    assert len(list(iter(MassBalancedSampler(ds)))) == len(ds)
    for snaps in ([91], [99]):
        d1 = PointCloudDataset(out, "train", radius=R, snapshots=snaps)
        assert all(d1[i]["snapshot"] == snaps[0] for i in range(len(d1)))
    sizes = {sp: len(PointCloudDataset(out, sp, radius=R)) for sp in ("train", "val", "test")}
    assert sum(sizes.values()) == len(every["subhalo"]) and min(sizes.values()) > 0, sizes
    seen = set()
    for split in ("val", "test"):
        dv = PointCloudDataset(out, split, radius=R)
        for i in range(len(dv)):
            assert np.array_equal(dv[i]["stars"].numpy(), dv[i]["stars"].numpy()), "frozen clouds must not change"
            seen.add(dv[i]["snapshot"])
    assert seen == {91, 99}, seen
    from galaxyclip3d.dataset import galaxy_masks
    from galaxyclip3d.pointclouds.layout import frozen_path
    b2 = cfg.budget // 2                                  # another point count, with frozen sets of its own
    kept = [out / "index.h5", out / "snapshots.json", out / "feature_stats.json", s99 / "index.h5",
            *sorted((s99 / "frozen").glob("*.h5"))]
    before = {p: p.read_bytes() for p in kept}
    for sn in (99, 91):
        run(REPO / "tools" / "finalize_pointclouds.py", "--out", out, "--snap", sn, "--radius", 10, "--budget", b2,
            "--frozen-only")
    assert all(p.read_bytes() == v for p, v in before.items()), "--frozen-only leaves every other file alone"
    assert frozen_path(out, 99, "val", R, b2).exists() and frozen_path(out, 91, "test", R, b2).exists()
    for split in ("train", "val"):
        dh = PointCloudDataset(out, split, radius=R, budget=b2)
        assert all(dh[0][m].shape == (b2, len(FEATURES[m])) for m in MODALITIES), split
    try:
        PointCloudDataset(out, "val", radius=R, budget=b2 + 1)
        raise AssertionError("a point count without frozen sets must be refused")
    except FileNotFoundError:
        pass
    both = PointCloudDataset(out, "train", radius=R, common_radii=[5.0])
    u10, m10 = galaxy_masks(every, cfg, 10.0)
    u5, m5 = galaxy_masks(every, cfg, 5.0)
    assert np.array_equal(both.rows, np.flatnonzero(u10 & u5 & (every["split"] == 0)))
    assert np.array_equal(both.mask, m10 & m5)
    s7a, s7b, s8 = (PointCloudDataset(out, "train", radius=R, draw_seed=s) for s in (7, 7, 8))
    assert all(np.array_equal(s7a[i][m].numpy(), s7b[i][m].numpy()) for i in range(3) for m in MODALITIES), \
        "a draw seed fixes each training galaxy's draw and orientation"
    assert not np.array_equal(s7a[0]["stars"].numpy(), s8[0]["stars"].numpy()), "another seed draws otherwise"
    assert not np.array_equal(ds[0]["stars"].numpy(), ds[0]["stars"].numpy()), "without a seed every call draws anew"

    # dark matter in a sphere of its own (dm_aperture="vmax"): R_vmax and the particle count come from targets.h5
    from galaxyclip3d.dataset import dm_vmax_radius
    from galaxyclip3d.pointclouds.layout import snapshot_dir, write_table
    try:
        PointCloudDataset(out, "train", radius=R, dm_aperture="vmax")
        raise AssertionError("without r_vmax_kpc in targets.h5 the vmax sphere must be refused")
    except FileNotFoundError:
        pass
    r_dm = 0.3 * R * every["rhalf_star_kpc"]                      # inside the stored 10 radii, a third of the sphere
    n_dm = np.full(len(r_dm), 1e9)
    beyond, sparse = 0, 1                                         # rows: one sphere too large, one with too few particles
    r_dm[beyond] = 1.5 * cfg.extract_radius * every["rhalf_star_kpc"][beyond]
    n_dm[sparse] = cfg.min_particles - 1
    for sn in (91, 99):
        rows = np.flatnonzero(every["snapshot"] == sn)
        write_table(snapshot_dir(out, sn) / "targets.h5", {"subhalo": every["subhalo"][rows], "r_vmax_kpc": r_dm[rows],
                                                           "n_dm_rvmax": n_dm[rows]}, {"snapshot": sn})
    want = np.arange(len(r_dm)) >= 2
    assert np.array_equal(np.isfinite(dm_vmax_radius(out, every, cfg)), want), "too large or too sparse: left out"
    # unrotated, so the stars (drawn first) match exactly; later draws and orientations use the random stream after
    # the dark matter, which differs with its sphere
    star_sphere = PointCloudDataset(out, "train", radius=R, draw_seed=3, rotation="none")
    dmv = PointCloudDataset(out, "train", radius=R, draw_seed=3, rotation="none", dm_aperture="vmax")
    assert np.array_equal(dmv.rows, np.intersect1d(star_sphere.rows, np.flatnonzero(want)))
    for i in range(len(dmv)):
        a, b = dmv[i], star_sphere[int(np.flatnonzero(star_sphere.rows == dmv.rows[i])[0])]
        rdm = np.linalg.norm(a["dm"][:, :3].numpy(), axis=1)
        assert rdm.max() <= 1 + 1e-5 and rdm.max() > 0.6, "dark matter cut at and scaled by its own sphere"
        assert np.linalg.norm(b["dm"][:, :3].numpy(), axis=1).max() <= 1 + 1e-5
        assert np.array_equal(a["stars"].numpy(), b["stars"].numpy()), "stars keep the stellar sphere and the draw"
    vv = [PointCloudDataset(out, "val", radius=R, dm_aperture="vmax") for _ in range(2)]
    assert not vv[0].frozen and vv[0].draw_seed == cfg.seed and len(vv[0]) > 0
    assert all(np.array_equal(vv[0][i][m].numpy(), vv[1][i][m].numpy()) for i in range(len(vv[0]))
               for m in MODALITIES), "validation clouds with the vmax sphere are seeded, the same every time"
    try:
        PointCloudDataset(out, "val", radius=R, dm_aperture="vmax", frozen=True)
        raise AssertionError("frozen (stellar-sphere) clouds must be refused with the vmax sphere")
    except ValueError:
        pass
    # the same galaxies with the stellar sphere (rvmax_subset, the matched control): clouds as without it
    sub = PointCloudDataset(out, "train", radius=R, draw_seed=3, rotation="none", rvmax_subset=True)
    assert np.array_equal(sub.rows, dmv.rows), "the galaxies of the vmax sphere"
    for i in range(len(sub)):
        b = star_sphere[int(np.flatnonzero(star_sphere.rows == sub.rows[i])[0])]
        assert all(np.array_equal(sub[i][m].numpy(), b[m].numpy()) for m in MODALITIES), "stellar-sphere clouds"
    sv, full = PointCloudDataset(out, "val", radius=R, rvmax_subset=True), PointCloudDataset(out, "val", radius=R)
    assert sv.frozen and len(sv) > 0 and np.array_equal(sv.rows, vv[0].rows), "frozen clouds, same galaxies"
    for i in range(len(sv)):
        b = full[int(np.flatnonzero(full.rows == sv.rows[i])[0])]
        assert all(np.array_equal(sv[i][m].numpy(), b[m].numpy()) for m in MODALITIES), "the frozen clouds"
    for sn in (91, 99):
        (snapshot_dir(out, sn) / "targets.h5").unlink()
    # Stage E: a higher particle threshold (gas follows it), fewer modalities
    lowest = np.minimum(every["n_stars_r10"], every["n_dm_r10"])
    held_out = np.isin(every["split"], [1, 2])                    # galaxies with frozen clouds
    thr = max(int(t) for t in lowest[held_out] if t > cfg.min_particles and (lowest < t).any())  # drops some, keeps one
    u_thr = (every["n_stars_r10"] >= thr) & (every["n_dm_r10"] >= thr)
    for split, code in (("train", 0), ("val", 1), ("test", 2)):
        d_thr = PointCloudDataset(out, split, radius=R, min_particles=thr)
        assert np.array_equal(d_thr.rows, np.flatnonzero(u_thr & (every["split"] == code))), split
        assert np.array_equal(d_thr.mask[:, 2], every["n_gas_r10"] >= thr), "the gas modality needs as many cells"
    fs = {1: "val", 2: "test"}[int(every["split"][np.flatnonzero(held_out & u_thr)[0]])]
    f_thr, f_all = PointCloudDataset(out, fs, radius=R, min_particles=thr), PointCloudDataset(out, fs, radius=R)
    assert f_thr.frozen and 0 < len(f_thr) <= len(f_all) and len(f_thr) < len(lowest)
    for i in range(len(f_thr)):
        b = f_all[int(np.flatnonzero(f_all.rows == f_thr.rows[i])[0])]
        assert all(np.array_equal(f_thr[i][m].numpy(), b[m].numpy()) for m in MODALITIES), "the same frozen clouds"
    full = PointCloudDataset(out, "val", radius=R)
    three = PointCloudDataset(out, "val", radius=R, modalities=["gas", "stars", "dm"])
    assert three.modalities == ("stars", "dm", "gas") and not three.mask[:, 3].any()
    for i in range(len(three)):
        a, b = three[i], full[i]
        assert "hi" not in a and not a["mask"][3] and np.array_equal(a["mask"][:3].numpy(), b["mask"][:3].numpy())
        assert all(np.array_equal(a[m].numpy(), b[m].numpy()) for m in three.modalities), \
            "frozen clouds and their rotations as with all four modalities"
    s3, s4 = (PointCloudDataset(out, "train", radius=R, draw_seed=7, rotation="none", modalities=mods)
              for mods in (["stars", "dm", "gas"], None))
    assert all(np.array_equal(s3[i][m].numpy(), s4[i][m].numpy()) for i in range(3) for m in ("stars", "dm", "gas")), \
        "seeded draws of the kept modalities as with all four (HI is drawn last)"
    assert set(s3[0]) & set(MODALITIES) == {"stars", "dm", "gas"}
    for bad in (dict(min_particles=cfg.min_particles - 1), dict(modalities=[]), dict(modalities=["stars", "xray"]),
                dict(modalities=["dm", "dm"]), dict(modalities=["stars", "dm"], gas_required=True),
                dict(budget=cfg.min_particles + 1)):
        try:
            PointCloudDataset(out, "train", radius=R, **bad)
            raise AssertionError(f"{bad} should be refused")
        except ValueError:
            pass
    print("PASS loader: both snapshots or one, snapshot in every item, shapes, masks, mass-balanced sampler, frozen "
          "validation clouds per snapshot; another point count with its own frozen sets (--frozen-only touches "
          "nothing else, a count without them is refused); galaxies usable at several spheres; a draw seed makes "
          "training draws reproducible; dark matter in a sphere of its own (R_vmax): galaxies outside the stored "
          "particles or with too few are left out, the other clouds are unchanged, validation clouds are seeded; the "
          "same galaxies with the stellar sphere keep their clouds, frozen ones for validation; a higher particle "
          "threshold keeps the galaxies above it (the gas modality too) with their frozen clouds, a lower one is "
          "refused; fewer modalities return only those, with the frozen clouds, rotations and seeded draws they "
          "have with all four")

# ---------------------------------------------------------------- streaming build (tools/stream_snapshot.py)
def h5_arrays(path):
    out_ = {}
    with h5py.File(path, "r") as f:
        f.visititems(lambda k, v: out_.__setitem__(k, v[()]) if isinstance(v, h5py.Dataset) else None)
    return out_


out_s, raw_s = TMP / "out_stream", TMP / "raw_stream"
out_s.mkdir()
lineage.save_splits(out_s, PRESET, None, ("train", "val", "test"))       # the same preset units as `out`
src_files = sorted((TMP / "snap" / "snapshots").rglob("*.hdf5"))
for sn, br in ((99, "branches_99.json"), (91, "branches_91.json")):
    if sn == 91:            # settings file, read at the start: valid values replace the command line's, others not
        (out_s / "stream_overrides.json").write_text(json.dumps({"fetch_workers": 3, "max_backoff": 60,
                                                                 "retries": 0, "colour": "red"}))
    log = run(REPO / "tools" / "stream_snapshot.py", "run", "--config", cfg_path, "--out", out_s, "--snap", sn,
              "--source", f"local:{TMP / 'snap'}", "--raw", raw_s, "--branches", TMP / br, "--fetch-workers", 2,
              "--extract-workers", 2, "--min-free-gb", 0)
    assert f"=== snapshot {sn} finished" in log, log[-3000:]
    if sn == 91:
        assert "fetch_workers 2 -> 3" in log and "max_backoff 900 -> 60" in log, log[-3000:]
        assert "retries = 0 ignored" in log and "unknown setting 'colour' ignored" in log, log[-3000:]
        (out_s / "stream_overrides.json").unlink()
    for name in ("selection.h5",):
        a, b = h5_arrays(snapshot_dir(out, sn) / name), h5_arrays(snapshot_dir(out_s, sn) / name)
        assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a), (sn, name)
    shards = sorted((snapshot_dir(out, sn) / "shards").glob("shard_*.h5"))
    assert shards and len(shards) == len(list((snapshot_dir(out_s, sn) / "shards").glob("shard_*.h5")))
    for sp in shards:
        a, b = h5_arrays(sp), h5_arrays(snapshot_dir(out_s, sn) / "shards" / sp.name)
        assert a.keys() == b.keys(), (sn, sp.name, set(a) ^ set(b))
        for k in a:
            assert np.array_equal(a[k], b[k]), (sn, sp.name, k)
    assert not (snapshot_dir(out_s, sn) / "staging").exists() and not (raw_s / "snapshots" / f"{sn:03d}").exists()
    assert (snapshot_dir(out_s, sn) / "index.h5").exists()
assert all(p_.exists() and not p_.is_symlink() for p_ in src_files), "local mode must never delete source files"
a, b = h5_arrays(out / "splits.h5"), h5_arrays(out_s / "splits.h5")
assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
assert "already finished" in run(REPO / "tools" / "stream_snapshot.py", "run", "--config", cfg_path, "--out", out_s,
                                 "--snap", 99, "--source", f"local:{TMP / 'snap'}", "--raw", raw_s, "--min-free-gb", 0)
print("PASS streaming (local source): snapshots 99 and 91 built block by block give the same selection, shards and "
      "splits as the classic build; staging and raw files removed, source files untouched; a finished snapshot "
      "is skipped; a settings file replaces the command line's download settings at the start")

# ---------------------------------------------------------------- download settings changed while a job runs
import argparse                                   # noqa: E402
sys.path.insert(0, str(REPO / "tools"))
import stream_snapshot                            # noqa: E402

ov_path = TMP / "overrides.json"
ns = argparse.Namespace(fetch_workers=25, max_backoff=900.0, retries=20, timeout=600.0)
ov = stream_snapshot.Overrides(ov_path, ns)


def write_ov(text, stamp=[0]):                    # a distinct mtime each time, whatever the filesystem's resolution
    ov_path.write_text(text)
    stamp[0] += 1
    os.utime(ov_path, ns=(stamp[0] * 10**9, stamp[0] * 10**9))


assert ov.tune() == 25 and vars(ns) == dict(fetch_workers=25, max_backoff=900.0, retries=20, timeout=600.0)
write_ov('{"fetch_workers": 50, "max_backoff": 120, "retries": 90}')
assert ov.tune() == 50 and (ns.max_backoff, ns.retries, ns.timeout) == (120.0, 90, 600.0)
assert isinstance(ns.max_backoff, float) and isinstance(ns.retries, int)
write_ov('{"fetch_workers": 50, "max_backoff": 1')                 # half written: everything stays as it was
assert ov.tune() == 50 and (ns.max_backoff, ns.retries) == (120.0, 90)
write_ov('{"fetch_workers": 12, "timeout": 5, "retries": 2.5}')    # settings left out: the command line's again
assert ov.tune() == 12 and (ns.max_backoff, ns.retries, ns.timeout) == (900.0, 20, 600.0)
ov_path.unlink()
assert ov.tune() == 25 and vars(ns) == dict(fetch_workers=25, max_backoff=900.0, retries=20, timeout=600.0)

# the streamer follows tune() while it runs: snapshot 99 again with 80 pretend files of 0.2 s each, one file at a
# time, then 4, then 2; the shards must still equal the classic build's
DRIVER = '''
import dataclasses, json, sys, threading, time
from pathlib import Path
REPO = Path(sys.argv[1])
sys.path[:0] = [str(REPO), str(REPO / "tools")]
import h5py
import numpy as np
from galaxyclip3d.pointclouds.stream import Streamer, assemble
from build_pointclouds import load_snapshot_build


def main():
    src, out_d, root = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    cfg, table = load_snapshot_build(src, 99, str(root))
    cfg = dataclasses.replace(cfg, out=str(out_d))
    with h5py.File(root / "snapshots" / "099" / "snap_099.0.hdf5", "r") as f:
        totals = [int(t) for t in f["Header"].attrs["NumPart_Total"]]
    n_files = 80                                   # each particle type spread evenly over 80 pretend files
    fo = np.stack([np.arange(n_files, dtype=np.int64) * t // n_files for t in totals], axis=1)
    lock = threading.Lock()
    st = {"active": 0, "done": 0, "target": 1, "changed": {}}
    starts = []

    def fetch(j):                                  # the real files are there all along; a fetch only takes time
        with lock:
            st["active"] += 1
            starts.append((time.time(), st["active"]))
        time.sleep(0.2)
        with lock:
            st["active"] -= 1
            st["done"] += 1
        return True

    def tune():
        n = len(streamer.need)
        want = 1 if st["done"] < n // 6 else 4 if st["done"] < n // 2 else 2
        if want != st["target"]:
            st["changed"].setdefault(str(want), time.time())
            st["target"] = want
        return want

    streamer = Streamer(cfg, table, fo, fetch, lambda j: None, lambda j: 0.0, 1.0, 1e12, 1, 2, threading.Event(),
                        print, None, tune=tune, poll_s=0.05)
    ok = streamer.run()
    shards = assemble(cfg, table, {"built_by": "resize test"}, print)
    print("RESULT " + json.dumps({"ok": ok, "need": len(streamer.need), "starts": starts, "changed": st["changed"],
                                   "shards": shards}))


if __name__ == "__main__":
    main()
'''
(TMP / "resize_driver.py").write_text(DRIVER)
out_d = TMP / "out_resize"
txt = run(TMP / "resize_driver.py", REPO, out_s, out_d, TMP / "snap")
res = json.loads(txt.split("RESULT ", 1)[1])
starts, ch = res["starts"], res["changed"]
assert res["ok"] and res["shards"] and res["need"] >= 24, txt[-3000:]
assert "parallel files 1 -> 4" in txt and "parallel files 4 -> 2" in txt, txt[-3000:]
assert all(a == 1 for t, a in starts if t < ch["4"]), "one file at a time before the change"
assert max(a for _, a in starts) <= 4, "never more than the largest number asked for"
assert max(a for t, a in starts if ch["4"] <= t < ch["2"]) >= 3, "more threads start when the number goes up"
late = [a for t, a in starts if t > ch["2"] + 1.0]
assert late and max(late) <= 2, ("threads above a lower number stop after their current file", late)
for sp in sorted((snapshot_dir(out, 99) / "shards").glob("shard_*.h5")):
    a, b = h5_arrays(sp), h5_arrays(snapshot_dir(out_d, 99) / "shards" / sp.name)
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a), sp.name
print(f"PASS download settings while running: the settings file is validated (bad values ignored, a half-written "
      f"file changes nothing, a removed setting falls back to the command line); the streamer follows tune() "
      f"({res['need']} pretend files: 1, then up to {max(a for _, a in starts)}, then at most {max(late)} at a time) "
      f"and still builds the classic shards")

# ---------------------------------------------------------------- whole galaxies (Stage F): extraction, own scales
from galaxyclip3d.pointclouds.config import FULL                                        # noqa: E402
from galaxyclip3d.pointclouds.extract import mass_radius                               # noqa: E402
from galaxyclip3d.pointclouds.sampling import cloud_features, standardize              # noqa: E402

for bad in (dict(train_radius=FULL), dict(split=(0.5, 0.3)), dict(split=(0.4, 0.2, 0.2, 0.2)),
            dict(extract_radius=None, train_radius=4.0)):
    try:
        dataclasses.replace(cfg, **bad)
        raise AssertionError(f"{bad} must be refused")
    except ValueError:
        pass
cfg_f = dataclasses.replace(cfg, extract_radius=None, train_radius=FULL, split=(0.8, 0.2), out=str(TMP / "out_full"))
assert cfg_f.full and not cfg_f.has_test and not cfg.full and cfg.has_test
assert Config.from_dict(json.loads(cfg_f.to_json())) == cfg_f, "the settings survive their JSON file"
assert dataclasses.replace(cfg, extract_radius=None).train_radius == 5.0, "a fixed training sphere stays possible"


def truth_radii(tr, s, t, scale=1.0):
    """(radii in kpc, masses, neutral fractions) of every bound particle of subhalo s, type t (wind removed)."""
    d = region_truth(tr, s, t, np.inf, scale)
    r = np.linalg.norm(ph.relative_positions(d["Coordinates"], SUBHALOS[s][1], BOX) * scale / H, axis=1)
    return r, d.get("Masses"), d.get("NeutralHydrogenAbundance")


rows99 = {s: {k: v[i] for k, v in table.items()} for i, s in enumerate(table["subhalo"])}
f0, f1, f2 = (extract(snap, cfg_f, rows99[s]) for s in (0, 1, 2))
for s, f, e in ((0, f0, e0), (1, f1, e1), (2, f2, e2)):
    for t, name in ((0, "gas"), (1, "dm"), (4, "stars")):
        r, m, x = truth_radii(truth, s, t)
        c = f["counts"]
        assert c[f"n_{name}_full"] == len(r), (s, name, "every bound particle counts (wind cells removed)")
        assert all(c[f"n_{name}_r{k:g}"] == e["counts"][f"n_{name}_r{k:g}"] for k in cfg.radii), "sphere counts kept"
        assert c[f"n_{name}_stored"] == min(len(r), c[f"n_{name}_stored"]) and \
            (c[f"n_{name}_stored"] == len(r) if len(r) <= cfg.cap else abs(c[f"n_{name}_stored"] - cfg.cap) < 250)
        if len(r):
            w = np.ones(len(r)) if name == "dm" else m.astype(np.float64)
            assert np.isclose(c[f"r99_{name}_kpc"], mass_radius(r, w), rtol=1e-9), (s, name, "r99 by mass or number")
            assert abs((r <= c[f"r99_{name}_kpc"]).astype(float) @ w / w.sum() - 0.99) < 0.01
            assert np.isclose(c[f"rmax_{name}_kpc"], r.max(), rtol=1e-9)
            assert np.linalg.norm(f[name]["pos"], axis=1).max() <= c[f"rmax_{name}_kpc"] * 1.0001
        else:
            assert np.isnan(c[f"r99_{name}_kpc"]) and len(f[name]["pos"]) == 0
        if name == "gas" and len(r):
            hi = m.astype(np.float64) * x
            assert np.isclose(c["r99_hi_kpc"], mass_radius(r, hi), rtol=1e-9), "HI extent by neutral-hydrogen mass"
            assert np.isclose(c["hi_eff_full"], hi.sum() ** 2 / (hi ** 2).sum(), rtol=1e-6)
assert f2["counts"]["n_gas_full"] == 2500 > f2["counts"]["n_gas_r10"], "gas beyond 10 R1/2 is kept now"
assert np.all(f2["gas"]["wcorr"] == 1) and f2["counts"]["n_gas_stored"] == 2500, "below the cap: everything, unweighted"
assert np.isnan(f1["counts"]["r99_hi_kpc"]) and f1["counts"]["hi_eff_full"] == 0.0, "no gas, no HI extent"
r_all, m_all, _ = truth_radii(truth, 0, 4)
est = (f0["stars"]["mass"] * f0["stars"]["wcorr"]).sum()
assert abs(est / (m_all.astype(np.float64).sum() * 1e10 / H) - 1) < 0.03, "capped whole galaxy: mass kept unbiased"
print("PASS whole galaxies, extraction: every bound particle up to the cap (wind removed), sphere counts unchanged, "
      "gas beyond 10 R1/2 kept, r99 by mass (stars, gas), number (dark matter) and HI mass equal to a direct "
      "computation, rmax the farthest particle, capped mass unbiased; bad settings refused")

path_f = TMP / "shard_full.h5"
write_shard(path_f, gal, [f0, f1, f2], {"config": cfg_f.to_json()})
shf = Shard(path_f)
for i, f in enumerate((f0, f1, f2)):
    parts = {t: shf.particles(i, t) for t in ("stars", "dm", "gas")}
    scale = {m: f["counts"][f"r99_{m}_kpc"] for m in MODALITIES}
    cs = draw(parts, None, 150.0, cfg.budget, np.random.default_rng(4), rotate=False, scale_kpc=scale, size_input=True)
    cn = draw(parts, None, 150.0, cfg.budget, np.random.default_rng(4), rotate=False, scale_kpc=scale)
    for m in MODALITIES:
        assert cs[m].shape == (cfg.budget, len(FEATURES[m]) + 1) and cloud_features(m, True)[-1] == "log_size"
        assert np.array_equal(cs[m][:, :-1], cn[m]), "log_size is only appended"
        if not np.isfinite(scale[m]):
            assert not cs[m].any(), (i, m, "nothing to draw: all zeros")
            continue
        assert np.allclose(cs[m][:, -1], np.log10(scale[m])), (i, m)
        inside = (np.linalg.norm(cs[m][:, :3], axis=1) <= 1).mean()
        assert inside >= (0.95 if m in ("stars", "dm") else 0.9), (i, m, inside)
        src = "gas" if m == "hi" else m
        if m in ("stars", "dm"):
            assert np.linalg.norm(cs[m][:, :3], axis=1).max() * scale[m] <= f["counts"][f"rmax_{src}_kpc"] * 1.0001
cut = draw({t: shf.particles(0, t) for t in ("stars", "dm", "gas")}, 5.0 * rows99[0]["rhalf_star_kpc"], 150.0,
           cfg.budget, np.random.default_rng(3))
assert all(np.linalg.norm(cut[m][:, :3], axis=1).max() <= 1 + 1e-6 for m in ("stars", "dm")) and cut["dm"].shape == \
    (cfg.budget, len(FEATURES["dm"])), "a sphere can still be cut from whole-galaxy shards"
stats_f = {m: {f: {"mean": 1.0, "std": 2.0} for f in cloud_features(m, True)} for m in MODALITIES}
z = standardize(cs, stats_f, size_input=True)
assert np.allclose(z["dm"][:, -1], (cs["dm"][:, -1] - 1.0) / 2.0) and np.array_equal(z["dm"][:, :6], cs["dm"][:, :6])
try:
    standardize(cs, json.loads(json.dumps({m: {f: v for f, v in stats_f[m].items() if f != "log_size"}
                                           for m in MODALITIES})), size_input=True)
    raise AssertionError("statistics without log_size must be refused with size_input")
except KeyError:
    pass
shf.close()
print("PASS whole galaxies, sampling: no cut, each cloud scaled by its own r99 (at least 95% of the stars and dark "
      "matter inside the unit sphere, none beyond rmax), log_size = log10(r99) appended as the last column and "
      "standardized, empty modalities all zeros; a sphere can still be cut from whole-galaxy shards")

# merged splits: start from `out` (train / val / test units), test moved to val, the old split kept as split_v3
out_f = Path(cfg_f.out)
cfg_f_path = TMP / "cfg_full.json"
cfg_f_path.write_text(cfg_f.to_json())
log = run(REPO / "tools" / "merge_splits.py", "--from", out, "--to", out_f)
reg_out, _ = lineage.load_splits(out)
reg_f, z0_f = lineage.load_splits(out_f)
v3 = lineage.load_unit_column(out_f, "split_v3")
assert set(reg_f) == set(reg_out) and v3 == {k: c for k, (c, _) in reg_out.items()}
assert all(reg_f[k][0] == (1 if c == 2 else c) for k, (c, _) in reg_out.items()) and 2 in v3.values()
assert "nothing changed" in run(REPO / "tools" / "merge_splits.py", "--from", out, "--to", out_f)
status_md, slog = TMP / "STATUS.md", TMP / "full_rebuild.log"
for sn, br in ((99, "branches_99.json"), (91, "branches_91.json")):
    txt = run(REPO / "tools" / "stream_snapshot.py", "run", "--config", cfg_f_path, "--snap", sn,
              "--source", f"local:{TMP / 'snap'}", "--raw", TMP / "raw_full", "--branches", TMP / br,
              "--extract-workers", 2, "--min-free-gb", 0, "--frozen-budgets", cfg.budget // 2,
              "--status-file", status_md, "--status-every", 1, "--status-log", slog, "--status-title", "Test build",
              "--status-snaps", 99, 91)
    slog.write_text(txt)
    assert f"=== snapshot {sn} finished" in txt and "no problems" in txt, txt[-3000:]
    p = subprocess.run([sys.executable, "-s", str(REPO / "tools" / "merge_splits.py"), "--from", str(out), "--to",
                        str(out_f)], capture_output=True, text=True)
    assert p.returncode != 0 and "selected snapshots" in p.stderr, "merging after a selection is refused"
    sel_o, sel_f = read_table(snapshot_dir(out, sn) / "selection.h5"), read_table(snapshot_dir(out_f, sn) / "selection.h5")
    assert np.array_equal(sel_o["subhalo"], sel_f["subhalo"]), "the same galaxies"
    assert np.array_equal(sel_f["split_v3"], sel_o["split"]) and np.array_equal(sel_f["split"],
                                                                               np.minimum(sel_o["split"], 1))
    ph_f = json.loads((snapshot_dir(out_f, sn) / "stream_phase.json").read_text())
    assert ph_f["phase"] == "done" and abs(ph_f["redshift"] - (0.0 if sn == 99 else 1 / A_91 - 1)) < 1e-9
every_f = read_table(out_f / "index.h5")
for col in ("n_stars_full", "n_dm_full", "n_gas_full", "hi_eff_full", "split_v3", *(f"r99_{m}_kpc" for m in MODALITIES),
            *(f"rmax_{t}_kpc" for t in ("stars", "dm", "gas"))):
    assert col in every_f, col
assert set(every_f["split"].tolist()) <= {0, 1} and (every_f["split_v3"] == 2).any()
for sn in (99, 91):
    fz = snapshot_dir(out_f, sn) / "frozen"
    assert sorted(p_.name for p_ in fz.glob("*.h5")) == ["val_full.h5", f"val_full_p{cfg.budget // 2}.h5"], \
        "frozen validation clouds only (no test split), at the dataset's and the extra point count"
    with h5py.File(fz / "val_full.h5", "r") as f:
        assert f["dm"].shape[2] == len(FEATURES["dm"]) + 1 and json.loads(f.attrs["features"])["dm"][-1] == "log_size"
stats_full = json.loads((out_f / "feature_stats.json").read_text())
assert all("log_size" in stats_full[m] for m in MODALITIES) and stats_full["_meta"]["radius"] == FULL
summary_f = json.loads((out_f / "snapshots.json").read_text())
assert set(summary_f["99"]["split_galaxies"]) == {"train", "val"} and "usable_full" in summary_f["99"]
page = status_md.read_text()
assert page.startswith("# Test build") and "| 99 | 0.00 | done" in page and "| 91 | 0.11 | done" in page, page
assert "2 of 2 snapshots done" in page and "Last problem line in the log" in page, page
import threading                                                                        # noqa: E402
from build_pointclouds import load_snapshot_build                                      # noqa: E402
from galaxyclip3d.pointclouds.stream import Streamer                                   # noqa: E402
cfg99, table99 = load_snapshot_build(out_f, 99, str(TMP / "snap"))
with h5py.File(TMP / "snap" / "offsets" / "offsets_099.hdf5", "r") as f:
    fo99 = f["FileOffsets/SnapByType"][()]


def pending():
    return Streamer(cfg99, table99, fo99, lambda j: True, lambda j: None, lambda j: 0.0, 1.0, 1e12, 1, 1,
                    threading.Event(), print).todo


assert not pending(), "every shard written: nothing to extract again, although the staged blocks are deleted"
gone = shard_path(out_f, 99, 0)
kept_bytes = gone.read_bytes()
gone.unlink()
assert pending() and {int(table99["shard"][b.row]) for b in pending()} == {0}, "only the missing shard's blocks"
gone.write_bytes(kept_bytes)
shutil.rmtree(snapshot_dir(out_f, 99) / "staging", ignore_errors=True)
# the status page every few seconds: the log is read incrementally, several writers never meet, and the streamer
# records its progress more often than it logs
lp = TMP / "problems.log"
lp.write_text("first line\nall good\n")
stream_snapshot._SCANNED.clear()
assert stream_snapshot.last_problem(lp) == ""
with open(lp, "a") as f:
    f.write("file 3: attempt 2 failed (HTTP 504); retrying in 30 s\nextracting subhalo 7 dm failed: OSError: boom\n")
assert stream_snapshot.last_problem(lp) == "extracting subhalo 7 dm failed: OSError: boom", "new lines are read"
with open(lp, "a") as f:
    f.write("blocks 5/10\nan unfinished line: error")
assert stream_snapshot.last_problem(lp) == "extracting subhalo 7 dm failed: OSError: boom", "an unfinished line waits"
with open(lp, "a") as f:
    f.write("\n")
assert stream_snapshot.last_problem(lp) == "an unfinished line: error"
stream_snapshot._SCANNED.clear()
assert stream_snapshot.last_problem(lp) == "an unfinished line: error", "a fresh process finds it in the tail"
page2, errors = TMP / "PAGE.md", []


def writer():
    for _ in range(40):
        try:
            stream_snapshot.write_page(page2, out_f, [99, 91], lp, "Two writers", 5)
        except Exception as e:                     # noqa: BLE001
            errors.append(e)


threads = [threading.Thread(target=writer) for _ in range(3)]
for t_ in threads:
    t_.start()
for t_ in threads:
    t_.join()
assert not errors and page2.read_text().startswith("# Two writers") and not list(TMP.glob(".PAGE.md.*")), errors
assert "Rewritten every 5 s" in page2.read_text() and ", build job " in page2.read_text()
DRIVER2 = '''
import json, sys, threading, time
from pathlib import Path
REPO = Path(sys.argv[1])
sys.path[:0] = [str(REPO), str(REPO / "tools")]
import h5py
from galaxyclip3d.pointclouds.stream import Streamer
from build_pointclouds import load_snapshot_build


def main():
    out_d, root = Path(sys.argv[2]), Path(sys.argv[3])
    cfg, table = load_snapshot_build(out_d, 91, str(root))
    with h5py.File(root / "offsets" / "offsets_091.hdf5", "r") as f:
        fo = f["FileOffsets/SnapByType"][()]
    writes, logs = [0], []

    def extra():
        writes[0] += 1
        return {}

    st = Streamer(cfg, table, fo, lambda j: time.sleep(0.6) or True, lambda j: None, lambda j: 0.0, 1.0, 1e12, 1, 2,
                  threading.Event(), logs.append, out_d / "snap_091" / "probe_progress.json", poll_s=30.0,
                  progress_extra=extra, progress_s=0.1)
    ok = st.run()
    print("RESULT " + json.dumps({"ok": ok, "todo": len(st.todo), "writes": writes[0],
                                   "block_logs": sum(m.startswith("blocks ") for m in logs)}))


if __name__ == "__main__":
    main()
'''
(TMP / "progress_driver.py").write_text(DRIVER2)
gone91 = shard_path(out_f, 91, 0)
kept91 = gone91.read_bytes()
gone91.unlink()
res2 = json.loads(run(TMP / "progress_driver.py", REPO, out_f, TMP / "snap").split("RESULT ", 1)[1])
gone91.write_bytes(kept91)
shutil.rmtree(snapshot_dir(out_f, 91) / "staging", ignore_errors=True)
(snapshot_dir(out_f, 91) / "probe_progress.json").unlink()
assert res2["ok"] and res2["todo"] > 0 and res2["writes"] >= 5 and res2["block_logs"] <= 2, res2
st = run(REPO / "tools" / "stream_snapshot.py", "status", "--out", out_f, "--snap", 99, 91, 84)
assert "2 of 3 snapshots done" in st and "waiting" in st, st
print("PASS whole galaxies, build: test units merged into val with the earlier split kept (units and galaxies), a "
      "second merge changes nothing and one after a selection is refused; snapshots 99 and 91 streamed with the "
      "same galaxies, counts and extents in the index, frozen validation clouds with log_size (no test set) at two "
      "point counts, feature statistics with log_size, quality checks passed, the status page and table; staged "
      "blocks are deleted shard by shard and a written shard's blocks are never extracted again; the log is read "
      "incrementally for its last problem, concurrent page writers never meet, and the progress file is written "
      f"every 0.1 s ({res2['writes']} times) while the log line stays at its own pace")

try:
    import torch                                                                  # noqa: F401
except ImportError:
    print("SKIP whole-galaxy loader: no torch in this environment")
else:
    from galaxyclip3d.dataset import PointCloudDataset
    vf = PointCloudDataset(out_f, "val", radius=FULL, size_input=True)
    vn = PointCloudDataset(out_f, "val", radius=FULL)
    vr = PointCloudDataset(out_f, "val", radius=FULL, size_input=True, standardized=False)
    assert vf.frozen and len(vf) == len(vn) > 0
    for i in range(len(vf)):
        a, b, r = vf[i], vn[i], vr[i]
        j = vf.rows[i]
        for m in MODALITIES:
            assert a[m].shape == (cfg.budget, len(FEATURES[m]) + 1) and b[m].shape == (cfg.budget, len(FEATURES[m]))
            assert torch.equal(a[m][:, :-1], b[m]), "without size_input: the same frozen clouds minus log_size"
            if vf.mask[j, MODALITIES.index(m)]:
                want = np.log10(every_f[f"r99_{m}_kpc"][j])
                assert np.allclose(r[m][:, -1].numpy(), want, atol=1e-5)
                assert np.allclose(a[m][:, -1].numpy(), (want - stats_full[m]["log_size"]["mean"])
                                   / stats_full[m]["log_size"]["std"], atol=1e-4)
    usable = (every_f["n_stars_full"] >= cfg.min_particles) & (every_f["n_dm_full"] >= cfg.min_particles)
    tf = PointCloudDataset(out_f, "train", radius=FULL, size_input=True, rotation="none", draw_seed=2,
                           standardized=False)
    assert len(tf) + len(vf) == usable.sum() and np.array_equal(tf.mask[:, 2], every_f["n_gas_full"] >= cfg.min_particles)
    for i in range(len(tf)):
        it = tf[i]
        assert (np.linalg.norm(it["stars"][:, :3].numpy(), axis=1) <= 1).mean() >= 0.95
    assert torch.equal(tf[0]["dm"], PointCloudDataset(out_f, "train", radius=FULL, size_input=True, rotation="none",
                                                      draw_seed=2, standardized=False)[0]["dm"]), "seeded draws repeat"
    five = PointCloudDataset(out_f, "train", radius=5.0)
    assert five[0]["stars"].shape == (cfg.budget, len(FEATURES["stars"])), "a sphere of a whole-galaxy dataset works"
    for kw, err in ((dict(split="test", radius=FULL), "no test split"), (dict(radius=FULL, dm_aperture="vmax"), "spheres"),
                    (dict(radius=5.0, size_input=True), "size_input")):
        try:
            PointCloudDataset(out_f, **kw)
            raise AssertionError(f"{kw} must be refused")
        except ValueError as e:
            assert err in str(e), (kw, e)
    try:
        PointCloudDataset(out, "train", radius=FULL)
        raise AssertionError("radius full on a dataset of spheres must be refused")
    except ValueError as e:
        assert "whole galaxies" in str(e)
    print("PASS whole-galaxy loader: frozen validation clouds with a standardized log_size (cut off without "
          "size_input), training draws mostly inside the unit sphere and seeded, train + val = every usable galaxy "
          "by whole-galaxy counts, a fixed sphere still works; a test split, a dark-matter aperture, size_input at a "
          "sphere and radius full on a dataset of spheres are refused")

# ---------------------------------------------------------------- raw store (Stage F): the snapshot's own values
from galaxyclip3d.pointclouds.extract import READ, convert                              # noqa: E402
from galaxyclip3d.pointclouds.sampling import draw_raw                                  # noqa: E402

for bad, err in ((dict(store="raw"), "whole galaxies"), (dict(store="packed"), "store must be")):
    try:
        dataclasses.replace(cfg, **bad)
        raise AssertionError(f"{bad} must be refused")
    except ValueError as e:
        assert err in str(e), (bad, e)
cfg_r = dataclasses.replace(cfg_f, store="raw", out=str(TMP / "out_raw"))
assert cfg_r.raw and not cfg_f.raw and Config.from_dict(json.loads(cfg_r.to_json())) == cfg_r
assert Config.from_dict({k: v for k, v in json.loads(cfg_f.to_json()).items() if k != "store"}) == cfg_f, \
    "settings files without a store (every dataset so far) are derived stores"
TYPE_NUM = {"gas": 0, "dm": 1, "stars": 4}
x0, x1, x2 = (extract(snap, cfg_r, rows99[s]) for s in (0, 1, 2))
for s, x, f in ((0, x0, f0), (1, x1, f1), (2, x2, f2)):
    for name, t in TYPE_NUM.items():
        a, n = truth["starts"][s, t], truth["lens"][s, t]
        block = {k: v[a:a + n] for k, v in truth["full"][t].items()}
        rows_kept = np.arange(n)
        if n > cfg_r.cap:                              # a uniform random cap rows, in snapshot order
            rows_kept = np.sort(np.random.default_rng([cfg_r.seed, s, t]).choice(n, cfg_r.cap, replace=False))
        assert list(x[name]) == list(READ[name]), "the snapshot's own fields"
        assert x["counts"][f"n_{name}_stored"] == min(n, cfg_r.cap) == len(x[name]["Coordinates"])
        for k, v in x[name].items():
            want = block[k][rows_kept]
            assert v.dtype == want.dtype and v.shape == want.shape and v.tobytes() == want.tobytes(), (s, name, k)
        for k in (f"n_{name}_full", f"rmax_{name}_kpc", f"r99_{name}_kpc", *(f"n_{name}_r{q:g}" for q in cfg.radii)):
            assert np.isclose(x["counts"][k], f["counts"][k], equal_nan=True), (s, k)
assert x0["stars"]["Coordinates"].dtype == np.float64 and x0["counts"]["hi_eff_full"] == f0["counts"]["hi_eff_full"]
assert x1["gas"]["Coordinates"].shape == (0, 3) and x1["gas"]["Coordinates"].dtype == np.float64, "no gas: empty"
wind = int((x0["stars"]["GFM_StellarFormationTime"] <= 0).sum())
expect = N_WIND * cfg_r.cap / truth["lens"][0, 4]
assert abs(wind - expect) < 5 * np.sqrt(expect), (wind, expect)        # every row equally likely, wind cells too
m_block = truth["full"][0]["Masses"][truth["starts"][0, 0]:][:truth["lens"][0, 0]].astype(np.float64)
m_kept = x0["gas"]["Masses"].astype(np.float64)
assert abs(m_kept.mean() - m_block.mean()) < 4 * m_block.std() / np.sqrt(len(m_kept)), "no mass preference"

# shards: raw values back unchanged, physical values computed from them
path_r = TMP / "shard_raw.h5"
gal_r = {k: v[[0, 1, 2]] for k, v in table.items()}
for k in x0["counts"]:
    gal_r[k] = np.asarray([x["counts"][k] for x in (x0, x1, x2)])
write_shard(path_r, gal_r, [x0, x1, x2], {"config": cfg_r.to_json(), "units": units_attr(snap.units)})
shr = Shard(path_r)
assert shr.raw and not sh.raw and shr.units == snap.units
for i, x in enumerate((x0, x1, x2)):
    for typ in ("gas", "dm", "stars"):
        back = shr.particles(i, typ)
        assert sorted(back) == sorted(READ[typ])
        for k, v in x[typ].items():
            assert back[k].dtype == v.dtype and back[k].tobytes() == v.tobytes(), (i, typ, k)
        phys = shr.physical(i, typ)
        keep = x[typ]["GFM_StellarFormationTime"] > 0 if typ == "stars" else np.ones(len(x[typ]["Coordinates"]), bool)
        want = convert(typ, {k: v[keep] for k, v in x[typ].items()}, rows99[i], snap.units, np.ones(keep.sum()))
        for k, v in want.items():
            if k != "wcorr":
                assert np.array_equal(phys[k], v), (i, typ, k)
        if gal_r[f"n_{typ}_stored"][i]:
            assert np.allclose(phys["wcorr"], gal_r[f"n_{typ}_bound"][i] / gal_r[f"n_{typ}_stored"][i])
        assert np.array_equal(shr.particles(i, typ, ["pos", "wcorr"])["pos"], phys["pos"]), "physical values by name"
true_st = region_truth(truth, 0, 4, np.inf)
est = (shr.physical(0, "stars")["mass"] * shr.physical(0, "stars")["wcorr"]).astype(np.float64).sum()
assert abs(est / (true_st["Masses"].astype(np.float64).sum() * 1e10 / H) - 1) < 0.03, "capped mass unbiased"
print("PASS raw store, extraction and shards: the whole bound block (wind cells included) with every value "
      "bit-identical to the snapshot (float64 positions), above the cap a seeded uniform subset of exactly cap rows "
      "(wind cells and masses at their share), counts and extents as for whole galaxies; shard values come back "
      "unchanged, with the units, and physical values (wind left out, wcorr = bound / stored) computed from them")

# drawing: only the drawn points converted, positions untouched
phys0 = {t: shr.physical(0, t) for t in ("stars", "dm", "gas")}
raw0 = {t: shr.particles(0, t) for t in ("stars", "dm", "gas")}
c = draw_raw(raw0, rows99[0], snap.units, 150.0, cfg.budget, np.random.default_rng(5))
for m, typ in (("stars", "stars"), ("dm", "dm"), ("gas", "gas"), ("hi", "gas")):
    assert c[m].shape == (cfg.budget, len(FEATURES[m])) and c[m].dtype == np.float32
    own = {tuple(p) for p in phys0[typ]["pos"]}
    assert all(tuple(p) in own for p in c[m][:, :3]), f"{m}: every point a particle's own position (no shift)"
    assert np.linalg.norm(c[m][:, :3], axis=1).max() > 5, f"{m}: positions in kpc, not divided"
    vel = {tuple(p): v for p, v in zip(map(tuple, phys0[typ]["pos"]), phys0[typ]["vel"])}
    assert all(np.array_equal(vel[tuple(p)], v) for p, v in zip(c[m][:, :3], c[m][:, 3:6])), f"{m}: km/s as stored"
    sc = {p: k for k, p in enumerate(map(tuple, phys0[typ]["pos"]))}           # position -> its particle
    for i_pt in range(0, cfg.budget, 37):
        k = sc[tuple(c[m][i_pt, :3])]
        for col, s_name in enumerate(FEATURES[m][6:]):
            assert np.isclose(c[m][i_pt, 6 + col], phys0[typ][s_name][k]), (m, s_name)
c2 = draw_raw(raw0, rows99[0], snap.units, 150.0, cfg.budget, np.random.default_rng(5), velocities="vmax")
assert np.array_equal(c2["stars"][:, :3], c["stars"][:, :3]) and np.allclose(c2["stars"][:, 3:6] * 150.0,
                                                                            c["stars"][:, 3:6], rtol=1e-5)
r99s = {m: float(f0["counts"][f"r99_{m}_kpc"]) for m in MODALITIES}
c3 = draw_raw(raw0, rows99[0], snap.units, 150.0, cfg.budget, np.random.default_rng(5), positions="r99",
              scale_kpc=r99s, size_input=True)
for m in MODALITIES:
    assert np.allclose(c3[m][:, :3] * r99s[m], c[m][:, :3], rtol=1e-5) and np.allclose(c3[m][:, -1], np.log10(r99s[m]))
c4 = draw_raw(raw0, rows99[0], snap.units, 150.0, cfg.budget, np.random.default_rng(5), radius_kpc=10.0)
assert all(np.linalg.norm(c4[m][:, :3], axis=1).max() <= 10.0 * 1.0001 for m in MODALITIES), "an optional cut"
c5 = draw_raw(raw0, rows99[0], snap.units, 150.0, cfg.budget, np.random.default_rng(5), position_unit_kpc=100.0,
              velocity_unit_kms=200.0)
for m in MODALITIES:          # fixed units: one constant for every modality, nothing else changes
    assert np.allclose(c5[m][:, :3].astype(np.float64) * 100.0, c[m][:, :3], rtol=1e-6, atol=1e-6), m
    assert np.allclose(c5[m][:, 3:6].astype(np.float64) * 200.0, c[m][:, 3:6], rtol=1e-6, atol=1e-4), m
    assert np.array_equal(c5[m][:, 6:], c[m][:, 6:]), "the physical values stay as they are"
for kw, err in ((dict(positions="unit"), "positions"), (dict(velocities="c"), "velocities"),
                (dict(size_input=True), "size_input"), (dict(position_unit_kpc=0.0), "position_unit_kpc"),
                (dict(velocity_unit_kms=-1.0), "velocity_unit_kms")):
    try:
        draw_raw(raw0, rows99[0], snap.units, 150.0, cfg.budget, np.random.default_rng(5), **kw)
        raise AssertionError(f"{kw} must be refused")
    except ValueError as e:
        assert err in str(e)
empty = draw_raw({t: shr.particles(1, t) for t in ("stars", "dm", "gas")}, rows99[1], snap.units, 80.0, cfg.budget,
                 np.random.default_rng(1))
assert not empty["gas"].any() and not empty["hi"].any() and empty["stars"].any(), "no gas: all zeros"
from galaxyclip3d.pointclouds.sampling import weighted_sample                           # noqa: E402

w_few = np.array([0.0, 1.0, 2.0, 0.0, 3.0, 1.0])
for seed in range(20):
    s = weighted_sample(np.random.default_rng(seed), w_few, 10, replace=False, fill=True)
    assert len(s) == 10 and set(s.tolist()) == {1, 2, 4, 5}, "fill: every positive weight at least once, zeros never"
w_many = np.random.default_rng(3).random(1000) + 0.1
for seed in range(5):
    assert np.array_equal(weighted_sample(np.random.default_rng(seed), w_many, 100, False, fill=True),
                          weighted_sample(np.random.default_rng(seed), w_many, 100, False)), "enough: the same draw"
    assert np.array_equal(weighted_sample(np.random.default_rng(seed), w_few, 10, False),
                          np.random.default_rng(seed).choice(6, size=10, p=w_few / w_few.sum())), "no fill: as before"
cfill = draw_raw(raw0, rows99[0], snap.units, 150.0, cfg.budget, np.random.default_rng(5), fill=True)
enough = MODALITIES if len(phys0["gas"]["pos"]) >= cfg.budget else ("stars", "dm")   # gas and HI follow gas's draw
assert all(np.array_equal(cfill[m], c[m]) for m in enough), "fill changes nothing when there are enough particles"
print("PASS raw store, drawing: every point a stored particle's own position in kpc (no shift inside cells, nothing "
      "divided), velocities in km/s and the physical values exactly those of its particle, wind cells never drawn; "
      "v_max, r99 with log_size, fixed units (positions and velocities only, the same for every modality) and a "
      "sphere are options; bad settings refused; a galaxy without gas draws zeros")

# the streaming build of a raw store, compared bit for bit with the snapshots
out_r = Path(cfg_r.out)
cfg_r_path = TMP / "cfg_raw.json"
cfg_r_path.write_text(cfg_r.to_json())
run(REPO / "tools" / "merge_splits.py", "--from", out, "--to", out_r)
for sn, br in ((99, "branches_99.json"), (91, "branches_91.json")):
    txt = run(REPO / "tools" / "stream_snapshot.py", "run", "--config", cfg_r_path, "--snap", sn,
              "--source", f"local:{TMP / 'snap'}", "--raw", TMP / "raw_raw", "--branches", TMP / br,
              "--extract-workers", 2, "--min-free-gb", 0, "--targets")
    assert f"=== snapshot {sn} finished" in txt and "no problems" in txt and "raw store: no frozen" in txt, txt[-3000:]
    assert not (snapshot_dir(out_r, sn) / "frozen").exists(), "nothing frozen"
    sel_f, sel_r = read_table(snapshot_dir(out_f, sn) / "selection.h5"), read_table(snapshot_dir(out_r, sn) / "selection.h5")
    assert np.array_equal(sel_f["subhalo"], sel_r["subhalo"]) and np.array_equal(sel_f["split"], sel_r["split"])
    cmp_txt = run(REPO / "tools" / "check_pointclouds.py", "--out", out_r, "--snap", sn, "--compare-raw", TMP / "snap",
                  "--workers", 2)
    assert "no problems" in cmp_txt and "compared" in cmp_txt, cmp_txt
    sh_r = Shard(shard_path(out_r, sn, 0))
    assert sh_r.raw and sh_r.units.a == (1.0 if sn == 99 else A_91) and sh_r.file["dm"]["Coordinates"].dtype == np.float64
    sh_r.close()
    run(REPO / "tools" / "build_targets.py", "--out", out_f, "--snap", sn, "--root", TMP / "snap", "--workers", 1)
    t_f, t_r = read_table(snapshot_dir(out_f, sn) / "targets.h5"), read_table(snapshot_dir(out_r, sn) / "targets.h5")
    assert np.array_equal(t_f["subhalo"], t_r["subhalo"]) and np.allclose(t_f["log_m200c"], t_r["log_m200c"])
    assert np.allclose(t_f["age_mean_gyr"], t_r["age_mean_gyr"], atol=0.3), "ages from different capped subsets"
    for k in ("log_mgas_sphere", "log_mhi_sphere"):
        ok = t_f[k] > 1
        assert np.allclose(t_f[k][ok], t_r[k][ok], atol=0.03), (k, t_f[k], t_r[k])
assert not (out_r / "feature_stats.json").exists(), "statistics come from the training run"
every_r = read_table(out_r / "index.h5")
for col in ("centre", "bulk_velocity", "n_stars_full", "hi_eff_full", "split_v3", *(f"r99_{m}_kpc" for m in MODALITIES)):
    assert col in every_r, col
assert np.array_equal(every_r["n_dm_full"], every_f["n_dm_full"]) and np.allclose(every_r["r99_gas_kpc"],
                                                                                every_f["r99_gas_kpc"], equal_nan=True)
bad_shard = TMP / "bad_shard.h5"
shutil.copy(shard_path(out_r, 99, 0), bad_shard)
with h5py.File(bad_shard, "r+") as f:
    v = f["stars"]["Masses"][0]
    f["stars"]["Masses"][0] = np.nextafter(v, np.float32(1))       # one value off by one unit in the last place
p = subprocess.run([sys.executable, "-s", str(REPO / "tools" / "check_pointclouds.py"), "--out", str(out_r), "--snap",
                    "99", "--file", str(bad_shard), "--compare-raw", str(TMP / "snap"), "--workers", "1"],
                   capture_output=True, text=True)
assert p.returncode == 1 and "Masses differs from the snapshot" in p.stdout, p.stdout[-2000:]
print("PASS raw store, build: snapshots 99 and 91 streamed with the same galaxies and splits as the whole-galaxy build, "
      "nothing frozen and no feature statistics, quality checks passed, every stored value equal to the snapshot's bit "
      "for bit (and one changed bit is found), targets from the raw values; the index carries centres and extents")

# parallel jobs: one builder per snapshot (lock), whole-dataset steps in turn, the status estimate for shared downloads
import stream_snapshot as ss                                                            # noqa: E402
held = ss.take_lock(out_r, "091")
assert held is not None and ss.take_lock(out_r, "091") is None, "a second process cannot take a held snapshot lock"
skip = run(REPO / "tools" / "stream_snapshot.py", "run", "--config", cfg_r_path, "--snap", 91,
           "--source", f"local:{TMP / 'snap'}", "--raw", TMP / "raw_skip", "--min-free-gb", 0)
assert "is being built by job" in skip and "left to it" in skip and f"process {os.getpid()}" in skip, skip
held.close()
again = run(REPO / "tools" / "stream_snapshot.py", "run", "--config", cfg_r_path, "--snap", 91,
            "--source", f"local:{TMP / 'snap'}", "--raw", TMP / "raw_skip", "--min-free-gb", 0)
assert "already finished" in again, again
out_p = TMP / "out_par"
run(REPO / "tools" / "merge_splits.py", "--from", out, "--to", out_p)
procs = [subprocess.Popen([sys.executable, "-s", str(REPO / "tools" / "stream_snapshot.py"), "run", "--config",
                           str(cfg_r_path), "--out", str(out_p), "--snap", str(sn), "--source", f"local:{TMP / 'snap'}",
                           "--raw", str(TMP / f"raw_par{sn}"), "--branches", str(TMP / br), "--extract-workers", "2",
                           "--min-free-gb", "0", "--targets"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, env={**os.environ, "PYTHONPATH": os.environ.get("PYTHONPATH", "")})
         for sn, br in ((99, "branches_99.json"), (91, "branches_91.json"))]
texts = [p_.communicate(timeout=600)[0] for p_ in procs]
for p_, sn, txt in zip(procs, (99, 91), texts):
    assert p_.returncode == 0 and f"=== snapshot {sn} finished" in txt and "no problems" in txt, txt[-3000:]
    for s_ in range(len(list((snapshot_dir(out_r, sn) / "shards").glob("shard_*.h5")))):
        a_, b_ = h5_arrays(shard_path(out_r, sn, s_)), h5_arrays(shard_path(out_p, sn, s_))
        assert a_.keys() == b_.keys() and all(np.array_equal(a_[k], b_[k], equal_nan=a_[k].dtype.kind == "f")
                                              for k in a_), (sn, s_)
every_p = read_table(out_p / "index.h5")
assert sorted(set(every_p["snapshot"].tolist())) == [91, 99] and len(every_p["subhalo"]) == len(every_r["subhalo"])
assert sorted(json.loads((out_p / "snapshots.json").read_text())) == ["91", "99"]
assert (out_p / ".locks" / "dataset.lock").exists() and (out_p / ".locks" / "099.lock").exists()
ph91 = snapshot_dir(out_p, 91) / "stream_phase.json"
fake = json.loads(ph91.read_text())
others = (ss.running_jobs() or set()) - {os.environ.get("SLURM_JOB_ID", "")}
ph91.write_text(json.dumps({**fake, "phase": "streaming", "job": "1"}))
assert ss.busy_elsewhere(out_p, 91) == "", "a job that is not running builds nothing"
if others:
    ph91.write_text(json.dumps({**fake, "phase": "streaming", "job": sorted(others)[0]}))
    assert ss.busy_elsewhere(out_p, 91).startswith(f"job {sorted(others)[0]}"), "a running job's snapshot is busy"
ph91.write_text(json.dumps(fake))
gb = ss.EST_SUBSET_BYTES
rows_t = [{"kind": "done", "left_bytes": 0.0, "speed": 0.0, "hours_left": 0.0},
          {"kind": "api", "left_bytes": 300 * gb, "speed": 40e6, "hours_left": 9.0},
          {"kind": "api", "left_bytes": 300 * gb, "speed": 40e6, "hours_left": 9.0},
          {"kind": "api", "left_bytes": 679 * gb, "speed": 0.0, "hours_left": 4.3},
          {"kind": "after", "left_bytes": 0.0, "speed": 0.0, "hours_left": 0.5}]
h_t, b_t, v_t = ss.overall_hours(rows_t)
assert b_t == 1279 * gb and v_t == 80e6 and abs(h_t - (1279 * gb / 80e6 / 3600 + ss.EST_AFTER_HOURS)) < 1e-9
assert ss.overall_hours([{"kind": "local", "left_bytes": 0.0, "speed": 0.0, "hours_left": 0.7}])[0] == 0.7
h_idle = ss.overall_hours([{"kind": "api", "left_bytes": 679 * gb, "speed": 0.0, "hours_left": 4.3}])[0]
assert abs(h_idle - (ss.EST_STREAM_HOURS + ss.EST_AFTER_HOURS)) < 1e-9, "no download running: the usual speed"
print("PASS parallel jobs: a held snapshot lock makes another run leave the snapshot alone (and say who holds it), "
      "snapshots 99 and 91 built at the same time into one store equal the sequential build with one index of both, "
      "a phase file naming another running job counts as busy, and the time left is the bytes still to download over "
      "the combined speed")

try:
    import torch                                                                  # noqa: F401
except ImportError:
    print("SKIP raw-store loader: no torch in this environment")
else:
    from galaxyclip3d import dataset as dataset_mod
    from galaxyclip3d.dataset import PointCloudDataset, feature_stats
    tr = PointCloudDataset(out_r, "train")
    assert tr.raw and not tr.frozen and tr.positions == "kpc" and tr.velocities == "kms" and tr.draw_seed is None
    st = tr.stats
    assert set(st["stars"]) == {"age", "log_z"} and set(st["gas"]) == {"log_nh", "log_t", "log_z", "log_b"}
    assert st["dm"] == {} and st["hi"] == {}
    dataset_mod._STATS.clear()
    assert feature_stats(tr, workers=0) == st, "the same settings give the same statistics"
    va = PointCloudDataset(out_r, "val", stats=st)
    vb = PointCloudDataset(out_r, "val", stats=st)
    assert va.draw_seed == cfg_r.seed and len(va) > 0
    for i in range(len(va)):
        a, b = va[i], vb[i]
        assert all(torch.equal(a[m], b[m]) for m in MODALITIES), "every evaluation draws the same clouds"
    t1, t2 = tr[0], tr[0]
    assert not torch.equal(t1["stars"], t2["stars"]), "training draws anew every time"
    raw_va = PointCloudDataset(out_r, "val", standardized=False, rotation="none")
    for i in range(len(raw_va)):
        j, it, std_it = raw_va.rows[i], raw_va[i], va[i]
        shx = Shard(shard_path(out_r, int(every_r["snapshot"][j]), int(every_r["shard"][j])))
        row = int(every_r["row"][j])
        for k, (m, typ) in enumerate((("stars", "stars"), ("dm", "dm"), ("gas", "gas"), ("hi", "gas"))):
            if not raw_va.mask[j, k] or not it[m].any():   # off (too few cells) or nothing to draw from
                continue
            own = {tuple(p) for p in shx.physical(row, typ)["pos"]}
            assert all(tuple(p) in own for p in it[m][:, :3].numpy()), "the loader's points are the particles' own"
            for col, s_name in enumerate(FEATURES[m][6:]):
                if s_name in st[m]:
                    z = (it[m][:, 6 + col].numpy() - st[m][s_name]["mean"]) / st[m][s_name]["std"]
                    assert np.allclose(std_it[m][:, 6 + col].numpy(), z, atol=1e-4), (m, s_name)
            assert np.allclose(np.linalg.norm(std_it[m][:, :3].numpy(), axis=1),
                               np.linalg.norm(it[m][:, :3].numpy(), axis=1), rtol=1e-5), "positions only turned"
        shx.close()
    in_units = PointCloudDataset(out_r, "val", standardized=False, rotation="none", position_unit_kpc=100.0,
                                 velocity_unit_kms=200.0)
    for i in range(len(in_units)):
        a_, b_ = in_units[i], raw_va[i]
        for m in ("stars", "dm", "gas"):
            assert np.allclose(a_[m][:, :3].numpy() * 100.0, b_[m][:, :3].numpy(), rtol=1e-6, atol=1e-5), m
            assert np.allclose(a_[m][:, 3:6].numpy() * 200.0, b_[m][:, 3:6].numpy(), rtol=1e-6, atol=1e-3), m
            assert torch.equal(a_[m][:, 6:], b_[m][:, 6:]), "the physical values do not change"
    assert PointCloudDataset(out_r, "train", position_unit_kpc=100.0, velocity_unit_kms=200.0).stats == st, \
        "positions and velocities are not standardized, so units leave the statistics alone"
    sized = PointCloudDataset(out_r, "val", positions="r99", size_input=True, standardized=False, rotation="none")
    for m in MODALITIES:
        j = sized.rows[0]
        if sized.mask[j, MODALITIES.index(m)]:
            assert np.allclose(sized[0][m][:, -1].numpy(), np.log10(every_r[f"r99_{m}_kpc"][j]), atol=1e-5)
    for kw, err in ((dict(split="test"), "no test split"), (dict(split="val", frozen=True), "raw store"),
                    (dict(size_input=True), "size_input"), (dict(positions="unit"), "positions"),
                    (dict(radius=5.0, positions="r99"), "r99"), (dict(position_unit_kpc=0.0), "positive")):
        try:
            PointCloudDataset(out_r, **kw)
            raise AssertionError(f"{kw} must be refused")
        except ValueError as e:
            assert err in str(e), (kw, e)
    for kw in (dict(positions="kpc"), dict(position_unit_kpc=100.0), dict(repeat_points=True)):
        try:
            PointCloudDataset(out_f, "train", **kw)
            raise AssertionError(f"{kw} on a derived store must be refused")
        except ValueError as e:
            assert "raw stores" in str(e), (kw, e)
    # repeat_points: more points than particles keeps every particle once and repeats only the surplus
    mp = PointCloudDataset(out_r, "val").cfg.min_particles
    try:
        PointCloudDataset(out_r, "val", budget=mp + 1)
        raise AssertionError("a budget above min_particles must be refused without repeat_points")
    except ValueError as e:
        assert "repeat_points" in str(e), e
    same = PointCloudDataset(out_r, "val", standardized=False, rotation="none", repeat_points=True)
    for i in range(len(same)):
        j = same.rows[i]
        enough = MODALITIES if int(every_r["n_gas_full"][j]) >= same.budget else ("stars", "dm")
        assert all(torch.equal(same[i][m], raw_va[i][m]) for m in enough), "the dataset's budget: no change"
    big = 7 + max(int(every_r[f"n_{t}_full"][j]) for t in ("stars", "dm", "gas") for j in same.rows)
    rep = PointCloudDataset(out_r, "val", standardized=False, rotation="none", budget=big, repeat_points=True)
    checked = 0
    for i in range(len(rep)):
        j, it = rep.rows[i], rep[i]
        shx = Shard(shard_path(out_r, int(every_r["snapshot"][j]), int(every_r["shard"][j])))
        row = int(every_r["row"][j])
        for k, (m, typ) in enumerate((("stars", "stars"), ("dm", "dm"), ("gas", "gas"))):
            if not rep.mask[j, k] or not it[m].any():
                continue
            own = {tuple(p) for p in shx.physical(row, typ)["pos"]}
            got = [tuple(p) for p in it[m][:, :3].numpy()]
            assert len(got) == big and set(got) <= own, f"{m}: {big} points, each a particle's own"
            assert set(got) == own, f"{m}: every particle of the galaxy is in the cloud"
            checked += 1
        shx.close()
    assert checked > 0
    print(f"PASS repeat_points: a budget above min_particles refused without it, refused on a derived store, no "
          f"change at the dataset's budget; with a budget of {big} (above every galaxy's particles) each of {checked} "
          f"clouds holds every particle of its galaxy and repeats only the surplus")
    # one short training run on the raw store, then the run reloaded and its validation set embedded
    from galaxyclip3d import train_clip                                              # noqa: E402
    from galaxyclip3d.evaluation import embed, load_run, run_dataset                 # noqa: E402
    run_dir = TMP / "run_raw"
    from galaxyclip3d.pointclouds.layout import write_table                              # noqa: E402
    try:                                                    # every run reads the store's splits_descendant.h5
        train_clip.build_datasets(train_clip.TrainConfig.from_file(None, [f'data="{out_r}"', 'radius="full"']))
        raise AssertionError("the default split file is needed")
    except FileNotFoundError as e:
        assert 'split_file="index.h5"' in str(e), e
    nofile = PointCloudDataset(out_r, "train", standardized=False)
    assert nofile._settings["split_file"] == "index.h5" and nofile.split_file is None, "no split file: index.h5's"
    write_table(out_r / "splits_descendant.h5", {k: every_r[k] for k in ("snapshot", "subhalo", "split")}, {})
    assert PointCloudDataset(out_r, "train", standardized=False).split_file == out_r / "splits_descendant.h5", \
        "a dataset reads the store's split file by default"
    train_clip.main(["--set", f'data="{out_r}"', 'radius="full"', 'encoder="pointnet"', "pointnet_widths=[16,32]",
                     "encoder_dim=32", "embed_dim=16", "batch_size=2", "workers=0", "eval_every=1",
                     "warmup_epochs=1", "epochs=1", 'amp="none"', f'out_dir="{run_dir}"', 'modalities=["stars","dm","gas"]'])
    saved = json.loads((run_dir / "feature_stats.json").read_text())
    assert set(saved) == {"stars", "dm", "gas"} and all(saved[m] == st[m] for m in saved), \
        "the run standardizes with the statistics of its training galaxies (HI left out: the same draws)"
    rcfg, rmodel, rck = load_run(run_dir)
    assert rck["feature_stats"] == saved and rcfg.feature_stats.endswith("feature_stats.json")
    rds = run_dataset(rcfg, "val")
    assert rcfg.split_file == "splits_descendant.h5" and rds.split_file == out_r / "splits_descendant.h5"
    assert rds.stats == saved and rds.draw_seed == cfg_r.seed and len(rds) == len(va)
    emb = embed({"run": rmodel}, rds, workers=0)
    assert all(np.isfinite(emb["run"][m]).all() and emb["run"][m].shape[0] == len(rds) for m in ("stars", "dm", "gas"))
    print("PASS raw-store loader: training statistics computed from seeded draws (the same twice), validation drawn "
          "like training but seeded (identical in every evaluation) while training draws anew, every point a "
          "particle's own position in kpc, scalars standardized and positions only turned, r99 with log_size as an "
          "option; a test split, frozen clouds, size_input with kpc and positions on a derived store are refused; a "
          "dataset reads the store's splits_descendant.h5 by default once it has one (index.h5's split before), a "
          "run needs the file by default, and a one-epoch run on the raw store reads it, saves "
          "its statistics, and the reloaded run embeds the seeded validation set with them")
    # split_file (Stage G): the split from another file in the store, matched on (snapshot, subhalo)
    from galaxyclip3d.dataset import split_column                                        # noqa: E402
    from galaxyclip3d.pointclouds.layout import write_table                              # noqa: E402
    base_tr, base_va = PointCloudDataset(out_r, "train", stats=st), PointCloudDataset(out_r, "val", stats=st)
    moved = [int(base_tr.rows[0]), int(base_va.rows[0])]                    # one training and one validation entry
    new_split = every_r["split"].copy()
    new_split[moved] = 1 - new_split[moved]
    order = np.random.default_rng(5).permutation(len(new_split))           # any row order: matched by key
    cols = {"snapshot": every_r["snapshot"][order], "subhalo": every_r["subhalo"][order], "split": new_split[order]}
    write_table(out_r / "splits_test.h5", cols, {})
    gtr = PointCloudDataset(out_r, "train", stats=st, split_file="splits_test.h5")
    gva = PointCloudDataset(out_r, "val", stats=st, split_file=out_r / "splits_test.h5")   # absolute works too
    assert set(gtr.rows) == (set(base_tr.rows) - {moved[0]}) | {moved[1]}, "the moved entries change sides"
    assert set(gva.rows) == (set(base_va.rows) - {moved[1]}) | {moved[0]}
    assert gtr.split_file == out_r / "splits_test.h5" and base_tr.split_file == out_r / "splits_descendant.h5"
    assert np.array_equal(split_column(every_r, out_r / "splits_test.h5"), new_split)
    assert read_table(out_r / "index.h5")["split"].tolist() == every_r["split"].tolist(), \
        "index.h5 itself is not changed"
    dataset_mod._STATS.clear()
    own = PointCloudDataset(out_r, "train", split_file="splits_test.h5")
    assert own._settings["split_file"] == "splits_test.h5" and \
        PointCloudDataset(out_r, "val", split_file="splits_test.h5").stats == own.stats, \
        "validation is standardized with the statistics of its own split's training galaxies"
    assert len(dataset_mod._STATS) == 1, "one statistics entry, under the split file's settings"
    for name, table, err in (
            ("splits_short.h5", {k: v[1:] for k, v in cols.items()}, "lacks 1 of"),
            ("splits_twice.h5", {k: np.concatenate([v, v[:1]]) for k, v in cols.items()}, "twice"),
            ("splits_test_code.h5", dict(cols, split=np.full(len(order), 2, np.int8)), "beyond"),
            ("splits_cols.h5", {"snapshot": cols["snapshot"], "subhalo": cols["subhalo"]}, "columns")):
        write_table(out_r / name, table, {})
        try:
            PointCloudDataset(out_r, "train", stats=st, split_file=name)
            raise AssertionError(f"{name} must be refused")
        except ValueError as e:
            assert err in str(e), (name, e)
    try:
        PointCloudDataset(out_r, "train", stats=st, split_file="no_such_file.h5")
        raise AssertionError("a missing split file must be refused")
    except FileNotFoundError as e:
        assert 'split_file="index.h5"' in str(e), e
    assert PointCloudDataset(out_r, "train", stats=st, split_file="index.h5").split_file is None, "index.h5: its own"
    print("PASS split_file: the split read from another file of the store (relative or absolute path, any row order) "
          "moves exactly the changed entries between training and validation, index.h5 untouched, statistics "
          "computed from the file's training galaxies; a file missing an entry, listing one twice, with a test code "
          "on a store without test, or without a split column is refused, and so is a missing file")

if os.environ.get("KEEP_TMP"):                    # KEEP_TMP=1 keeps the synthetic data and datasets to look at
    print("kept", TMP)
else:
    shutil.rmtree(TMP, ignore_errors=True)
print("ALL TESTS PASSED")
