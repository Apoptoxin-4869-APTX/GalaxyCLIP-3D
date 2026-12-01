"""Which galaxies at different snapshots are the same object, and the train/val/test split that follows from that.

A galaxy appears at every snapshot of the dataset: a progenitor at snapshot 91 and its descendant at snapshot 99 look
alike. If they sat in different splits, the test set would hold galaxies the model has in effect seen in training. So
splits are given to *split units* shared by all snapshots: the FoF halo at snapshot 99 (z = 0) in which a galaxy's
SubLink main descendant branch ends. At snapshot 99 a galaxy is its own descendant, so the unit is simply its halo,
the rule of the single-snapshot builds. A galaxy whose branch does not reach snapshot 99 falls back to its own halo at
its own snapshot (unit (snap, group)).

Branches come from the TNG API (sublink/simple.json, the main branch: descendants and progenitors as (snapshot,
subhalo) pairs), so linking needs no raw data of other snapshots. A galaxy that lies on a branch already cached for a
later snapshot, one that reaches z = 0, gets that branch without a request (reusable_branches; about 95% of the
galaxies of snapshots 91 and 84, every one identical to its API branch). OUT/splits.h5 keeps every unit's split and snapshot
99's SubhaloGrNr, which turns a descendant into its halo after snapshot 99's raw data is gone. Units seen before keep
their split; new units are dealt like the first snapshot's halos (select.assign_splits): with the dataset seed for the
first snapshot of a dataset, with (seed, snapshot) for every later one.

A dataset can start from another one's units with their test units moved to validation (tools/merge_splits.py, for
the whole-galaxy dataset of Stage F): OUT/splits.h5 then also keeps each unit's earlier split as units/split_v3 (-1 for
units added later), carried along whenever the file is rewritten, and every galaxy gets it as the column split_v3.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np

from .select import assign_splits

Z0_SNAP = 99                       # TNG50-1's last snapshot, z = 0
KEY_SCALE = 10 ** 10               # unit key = unit_snap * KEY_SCALE + unit_group (TNG50-1 has about 1e7 groups)
CARRIED = ("split_v3",)            # per-unit columns kept when OUT/splits.h5 is rewritten (-1 for new units)


# ---------------------------------------------------------------- main branches (cache: OUT/snap_NNN/lineage.h5)
def read_branches(path: Path) -> dict[int, np.ndarray]:
    """subhalo -> (k, 2) int64 array of (snapshot, subhalo) along its main branch, increasing snapshot."""
    if not Path(path).exists():
        return {}
    with h5py.File(path, "r") as f:
        sub, off = f["subhalo"][()], f["offsets"][()]
        pairs = np.stack([f["branch_snap"][()].astype(np.int64), f["branch_subhalo"][()]], axis=1)
    return {int(s): pairs[off[i]:off[i + 1]] for i, s in enumerate(sub)}


def write_branches(path: Path, branches: dict[int, np.ndarray], attrs: dict) -> None:
    subs = np.array(sorted(branches), dtype=np.int64)
    parts = [branches[int(s)] for s in subs]
    pairs = np.concatenate(parts) if parts else np.empty((0, 2), np.int64)
    off = np.concatenate([[0], np.cumsum([len(p) for p in parts])]).astype(np.int64)
    tmp = Path(path).with_name(Path(path).name + ".part")
    with h5py.File(tmp, "w") as f:
        f.create_dataset("subhalo", data=subs)
        f.create_dataset("offsets", data=off)
        f.create_dataset("branch_snap", data=pairs[:, 0].astype(np.int16))
        f.create_dataset("branch_subhalo", data=pairs[:, 1].astype(np.int64))
        for k, v in attrs.items():
            f.attrs[k] = v
    os.replace(tmp, path)


def parse_simple(doc: dict) -> np.ndarray:
    """TNG's sublink/simple.json {'Main': [[snap, subhalo], ...], 'Mergers': ...} -> main branch, increasing snapshot."""
    main = np.asarray(doc.get("Main", []), dtype=np.int64).reshape(-1, 2)
    return main[np.argsort(main[:, 0], kind="stable")]


def reusable_branches(snap: int, subhalos, caches) -> dict[int, np.ndarray]:
    """Branches for galaxies at `snap` taken from branches cached for later snapshots, with no API request: a galaxy
    on a cached branch that reaches z = 0 gets that branch, which is the branch the API gives it (all 9,983 such
    galaxies of snapshots 91 and 84 had identical API branches). Branches that end before z = 0 are not used (the
    API's branches differed for those), nor branches that disagree for the same galaxy."""
    want = {int(s) for s in subhalos}
    found: dict[int, np.ndarray] = {}
    clash: set[int] = set()
    for cache in caches:
        for b in cache.values():
            if len(b) == 0 or not (b[:, 0] == Z0_SNAP).any():
                continue
            for w in b[b[:, 0] == snap, 1]:
                w = int(w)
                if w not in want or w in clash:
                    continue
                if w not in found:
                    found[w] = b
                elif not np.array_equal(found[w], b):
                    clash.add(w)
                    del found[w]
    return found


def fetch_branches(snap: int, subhalos, cache: Path, client, workers: int = 8, log=print, reuse=(),
                   verify: int = 100) -> dict[int, np.ndarray]:
    """Main branches of the given subhalos at `snap`, from the cache or else the API; the cache is updated as results
    come in, so an interrupted run loses little. Subhalos whose requests all failed are missing from the result (and
    asked again next time); a subhalo the API has no tree for (HTTP 404) gets an empty branch.

    `reuse`: branch caches of later snapshots ({subhalo: branch} each, from read_branches). Galaxies lying on one of
    their branches that reach z = 0 take that branch (reusable_branches) once `verify` of them, drawn at random, have
    the same branch at the API; if any differs (or fewer than half can be checked), every branch comes from the API."""
    branches = read_branches(cache)
    todo = [int(s) for s in subhalos if int(s) not in branches]
    attrs = {"snapshot": int(snap), "source": f"{client.api_base}/snapshots/{snap}/subhalos/<id>/sublink/simple.json",
             "fields": "Main branch: (snapshot, subhalo), descendants and progenitors"}
    if not todo:
        return branches
    failed: list[str] = []

    def one(s: int):
        try:
            return s, parse_simple(client.get_json(f"snapshots/{snap}/subhalos/{s}/sublink/simple.json"))
        except Exception as e:                          # noqa: BLE001
            if getattr(e, "status", None) == 404:
                return s, np.empty((0, 2), dtype=np.int64)
            raise

    def fetch(subs: list[int]) -> dict[int, np.ndarray]:
        """API branches of `subs` (failures counted in `failed`), saved into `branches` and the cache as they come."""
        got: dict[int, np.ndarray] = {}
        t0, done = time.time(), 0
        with ThreadPoolExecutor(workers) as pool:
            futures = [pool.submit(one, s) for s in subs]
            for fut in as_completed(futures):
                try:
                    s, b = fut.result()
                    got[s] = branches[s] = b
                except Exception as e:                  # noqa: BLE001  (reported, retried on the next run)
                    if getattr(e, "fatal", False):
                        for f in futures:
                            f.cancel()
                        raise
                    failed.append(str(e))
                done += 1
                if done % 500 == 0 or done == len(subs):
                    write_branches(cache, branches, {**attrs, "updated": time.strftime("%Y-%m-%d %H:%M:%S")})
                    log(f"  {done:,}/{len(subs):,} in {time.time() - t0:.0f} s, {len(failed)} failed")
        return got

    if reuse:
        found = reusable_branches(snap, todo, reuse)
        if found and verify > 0:
            pick = np.random.default_rng(snap).choice(sorted(found), size=min(verify, len(found)), replace=False)
            sample = sorted(int(s) for s in pick)
            log(f"{len(found):,} of {len(todo):,} galaxies lie on branches cached for later snapshots that reach "
                f"z = 0; comparing {len(sample)} of them with the TNG API first")
            api = fetch(sample)
            differ = [s for s in sample if s in api and not np.array_equal(api[s], found[s])]
            if differ or 2 * len(api) < len(sample):
                log(f"  {len(differ)} differ, {len(sample) - len(api)} could not be checked: every branch comes "
                    f"from the API")
                found = {}
            else:
                log(f"  all {len(api)} checked are identical: the other {len(found) - len(api):,} need no request")
        branches.update(found)
        if found:
            attrs["reused"] = (f"{len(found):,} branches taken from branches cached for later snapshots that reach "
                               f"z = 0 ({min(verify, len(found))} compared with the API first, all identical)")
            write_branches(cache, branches, {**attrs, "updated": time.strftime("%Y-%m-%d %H:%M:%S")})
        todo = [s for s in todo if s not in branches]
    if todo:
        log(f"fetching {len(todo):,} merger-tree branches from the TNG API with {workers} parallel requests "
            f"({len(branches):,} cached or reused)")
        fetch(todo)
    if failed:
        log(f"{len(failed)} requests failed, e.g. {failed[0]}")
    return branches


def z0_descendants(snap: int, subhalos: np.ndarray, branches: dict[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(subhalo at snapshot 99 or -1, whether the galaxy has a branch that contains itself) per galaxy."""
    desc = np.full(len(subhalos), -1, dtype=np.int64)
    ok = np.zeros(len(subhalos), dtype=bool)
    for i, s in enumerate(np.asarray(subhalos, dtype=np.int64)):
        b = branches.get(int(s))
        if b is None or not ((b[:, 0] == snap) & (b[:, 1] == s)).any():
            continue
        ok[i] = True
        at = b[b[:, 0] == Z0_SNAP, 1]
        if len(at):
            desc[i] = at[0]
    if snap == Z0_SNAP:                             # every galaxy at z = 0 is its own descendant, branch or not
        desc = np.asarray(subhalos, dtype=np.int64).copy()
    return desc, ok


# ---------------------------------------------------------------- split units and their splits (OUT/splits.h5)
def unit_keys(unit_snap: np.ndarray, unit_group: np.ndarray) -> np.ndarray:
    return np.asarray(unit_snap, dtype=np.int64) * KEY_SCALE + np.asarray(unit_group, dtype=np.int64)


def split_units(snap: int, group: np.ndarray, z0_subhalo: np.ndarray, z0_grnr: np.ndarray | None):
    """(unit_snap, unit_group, z0_group) per galaxy: the z = 0 halo of its descendant, else its own halo."""
    group = np.asarray(group, dtype=np.int64)
    if snap == Z0_SNAP:
        return np.full(len(group), Z0_SNAP, np.int16), group.copy(), group.copy()
    has = z0_subhalo >= 0
    z0_group = np.full(len(group), -1, dtype=np.int64)
    if has.any():
        if z0_grnr is None:
            raise ValueError("snapshot 99's SubhaloGrNr is needed to turn descendants into halos")
        z0_group[has] = z0_grnr[z0_subhalo[has]]
    unit_snap = np.where(has, Z0_SNAP, snap).astype(np.int16)
    unit_group = np.where(has, z0_group, group)
    return unit_snap, unit_group, z0_group


def load_splits(out: Path) -> tuple[dict[int, tuple[int, int]], np.ndarray | None]:
    """({unit key: (split code, snapshot that assigned it)}, snapshot 99's SubhaloGrNr or None)."""
    path = Path(out) / "splits.h5"
    if not path.exists():
        return {}, None
    with h5py.File(path, "r") as f:
        u = f["units"]
        keys = unit_keys(u["unit_snap"][()], u["unit_group"][()])
        reg = {int(k): (int(c), int(a)) for k, c, a in zip(keys, u["split"][()], u["assigned_at"][()])}
        z0 = f["z0/SubhaloGrNr"][()] if "z0/SubhaloGrNr" in f else None
    return reg, z0


def load_unit_column(out: Path, name: str) -> dict[int, int] | None:
    """{unit key: value} of a per-unit column of OUT/splits.h5 (e.g. split_v3), or None where it has none."""
    path = Path(out) / "splits.h5"
    if not path.exists():
        return None
    with h5py.File(path, "r") as f:
        u = f["units"]
        if name not in u:
            return None
        keys = unit_keys(u["unit_snap"][()], u["unit_group"][()])
        return {int(k): int(v) for k, v in zip(keys, u[name][()])}


def save_splits(out: Path, registry: dict[int, tuple[int, int]], z0_grnr: np.ndarray | None, splits_names,
                attrs: dict | None = None, columns: dict[str, dict[int, int]] | None = None) -> None:
    """Write OUT/splits.h5. Columns in CARRIED and the attribute 'merged' of the file being replaced are kept;
    `columns` ({name: {unit key: value}}) sets per-unit columns instead, and `attrs` adds attributes. Units without a
    value get -1."""
    keys = np.array(sorted(registry), dtype=np.int64)
    carried, kept_attrs = {}, {}
    for name in CARRIED:
        old = load_unit_column(out, name)
        if old is not None:
            carried[name] = np.array([old.get(int(k), -1) for k in keys], dtype=np.int8)
    for name, values in (columns or {}).items():
        carried[name] = np.array([values.get(int(k), -1) for k in keys], dtype=np.int8)
    if (Path(out) / "splits.h5").exists():
        with h5py.File(Path(out) / "splits.h5", "r") as f:
            kept_attrs = {k: f.attrs[k] for k in ("merged",) if k in f.attrs}
    tmp = Path(out) / "splits.h5.part"
    with h5py.File(tmp, "w") as f:
        u = f.create_group("units")
        u.create_dataset("unit_snap", data=(keys // KEY_SCALE).astype(np.int16))
        u.create_dataset("unit_group", data=keys % KEY_SCALE)
        u.create_dataset("split", data=np.array([registry[int(k)][0] for k in keys], dtype=np.int8))
        u.create_dataset("assigned_at", data=np.array([registry[int(k)][1] for k in keys], dtype=np.int16))
        for name, values in carried.items():
            u.create_dataset(name, data=values)
        if z0_grnr is not None:
            f.create_dataset("z0/SubhaloGrNr", data=np.asarray(z0_grnr, dtype=np.int32), compression="gzip")
        f.attrs["splits"] = ",".join(splits_names)
        f.attrs["about"] = ("split per split unit = FoF halo (unit_group) at snapshot unit_snap: the z = 0 halo a "
                            "galaxy's SubLink main descendant branch ends in, else its own halo; z0/SubhaloGrNr = "
                            "snapshot 99's subhalo -> halo")
        for k, v in {**kept_attrs, **(attrs or {})}.items():
            f.attrs[k] = v
    os.replace(tmp, Path(out) / "splits.h5")


def assign(snap: int, keys: np.ndarray, log_mstar: np.ndarray, registry: dict[int, tuple[int, int]], fractions,
           seed: int) -> tuple[np.ndarray, dict[int, tuple[int, int]], int]:
    """Split code per galaxy, the registry with this snapshot's new units added, and how many units were new."""
    first = not registry
    code = np.zeros(len(keys), dtype=np.int8)
    known = np.array([int(k) in registry for k in keys], dtype=bool)
    code[known] = [registry[int(k)][0] for k in keys[known]]
    new = ~known
    registry = dict(registry)
    n_new = 0
    if new.any():
        uniq, first_row, inverse = np.unique(keys[new], return_index=True, return_inverse=True)
        dealt = assign_splits(inverse.ravel(), log_mstar[new], fractions, seed if first else [seed, int(snap)])
        code[new] = dealt
        for k, r in zip(uniq, first_row):
            registry[int(k)] = (int(dealt[r]), int(snap))
        n_new = len(uniq)
    return code, registry, n_new


@contextmanager
def dataset_lock(out: Path):
    """One snapshot at a time may change OUT/splits.h5."""
    path = Path(out) / ".splits.lock"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"{path} exists: another build_selection is running, or one was killed (then delete it)")
    try:
        os.write(fd, f"{os.uname().nodename} {os.getpid()} {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode())
        os.close(fd)
        yield
    finally:
        path.unlink(missing_ok=True)
