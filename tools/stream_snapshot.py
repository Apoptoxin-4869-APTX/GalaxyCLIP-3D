"""Add snapshots to a point-cloud dataset without ever storing them: each snapshot's files stream through the job's
local /scratch, are turned into point clouds as they arrive, and are deleted again (galaxyclip3d/pointclouds/stream.py).

    PYTHONPATH=pylibs python3 -s tools/stream_snapshot.py run --config configs/pc_complete.json --snap 91 84 78 67 50
    PYTHONPATH=pylibs python3 -s tools/stream_snapshot.py run --config configs/pc_complete.json --snap 99 \\
        --source local:/cluster/projects/ska/illustris/tng50-1.new --lineage-from .../tng50-1.pointclouds/v3
    python3 tools/stream_snapshot.py status --out DIR --snap 99 91 84 78 67 50   # progress table, from any node
    PYTHONPATH=pylibs python3 -s tools/stream_snapshot.py probe --snap 99 --files 0 300 679   # API subsets vs local

Per snapshot (resumable: run it again after any interruption):
  1. quota check of /cluster/projects/ska (Ceph quota attributes; df shows the whole filesystem instead);
  2. group catalog and offsets into --catalog-root (default tng50-1.new) with download_snapshot.py --catalogs-only,
     kept afterwards (7.4 GB per snapshot);
  3. raw folder RAW/snapshots/NNN plus links to the catalog and offsets, so Snapshot() reads it unchanged;
  4. file 0 first (the header), then the selection with tools/build_selection.py;
  5. streaming: files fetched in order (--source api: only the fields the builder reads, about 37% of each file;
     --source local:DIR: links to a full local copy), each (galaxy, type) block extracted as soon as its files are
     there, each file deleted once its blocks are staged in OUT/snap_NNN/staging/;
  6. shards written from the staged blocks (same plan and content as tools/build_pointclouds.py), then the staging
     folder and the raw files are removed; tools/finalize_pointclouds.py (plus frozen sets of other point counts with
     --frozen-budgets), tools/build_targets.py with --targets, and tools/check_pointclouds.py.

Progress: each snapshot records the step it is at in OUT/snap_NNN/stream_phase.json and its streaming progress in
stream_progress.json; `status` turns them into one table for any number of snapshots, and `run --status-file PATH`
rewrites that table as a Markdown page every --status-every seconds (the snapshots' state, time left, retried
downloads, free quota and the last problem line of --status-log); with a status page the streaming progress is
recorded as often as the page is written (at most every 30 s), the log line stays at every 30 s. `status --markdown
PATH` writes the same page from any node, so a loop can refresh it next to a running job (each writer uses its own
temporary file, and the page names the build job from the snapshots' phase files).

Parallel jobs: several jobs (on any nodes) can build snapshots of one dataset at once. Each snapshot is built under
an exclusive lock, OUT/.locks/NNN.lock (flock on the shared filesystem, released when the process ends), and a run
also leaves alone a snapshot whose phase file names another running SLURM job; such a snapshot is skipped (exit 0),
so jobs given the same list share it out. The steps that write files of the whole dataset (the selection, which may
add split units to splits.h5, and finalize, which rebuilds index.h5 and snapshots.json) take turns under
OUT/.locks/dataset.lock. The status page names every job at work and estimates the time left from the bytes still to
download over the combined download speed, since downloads share the TNG server.

Download settings of a running job can be changed without a restart in OUT/stream_overrides.json, e.g.
{"fetch_workers": 50, "max_backoff": 120, "retries": 90}; they replace the command line's (see Overrides).

Exit codes: 0 done, 1 failed (run again), 2 cannot run (quota, settings, key), 3 stopped by a signal.
The API key comes from ~/.tng_api_key (mode 600) and is never printed; signed redirect URLs are not logged.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "pylibs"))   # numpy/h5py without PYTHONPATH
import h5py
import numpy as np

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
sys.path[:0] = [str(REPO), str(TOOLS)]
from galaxyclip3d.pointclouds.config import Config                          # noqa: E402
from galaxyclip3d.pointclouds.extract import READ, TYPES                   # noqa: E402
from galaxyclip3d.pointclouds.layout import read_table, shard_path, snapshot_dir  # noqa: E402
from galaxyclip3d.pointclouds.stream import Streamer, assemble, staging_dir, subset_query  # noqa: E402

SKA = Path("/cluster/projects/ska")
CATALOG_ROOT = SKA / "illustris" / "tng50-1.new"
PROTECTED = [SKA / "illustris" / "tng50-1", SKA / "illustris" / "tng50-1.new"]   # raw folders never go here
EST_SUBSET_BYTES = 1.7e9          # a snapshot file with only the builder's fields (snapshot 99: 1.09 TB / 680)
EST_STREAM_HOURS = 3.8            # streaming one snapshot from the TNG server (snapshots 91-50, 2026-11-19/20)
EST_AFTER_HOURS = 0.5             # shards, finalize, frozen sets, targets and checks of one snapshot (rough)
REDSHIFT = {99: 0.0, 91: 0.1, 84: 0.2, 78: 0.3, 67: 0.5, 50: 1.0}   # nominal; the recorded value wins
PHASE = "stream_phase.json"
FILES_PER_SNAP = 679              # snapshot files a selection needs (679 of 680 at every snapshot so far)
LOCKS = ".locks"                  # OUT/.locks/NNN.lock: one builder per snapshot; dataset.lock: whole-dataset steps
TERMINAL = ("done", "failed", "stopped")        # phases after which nobody is building the snapshot
OVERRIDES = "stream_overrides.json"
LIVE: dict = {}                   # the snapshot being streamed and its source (for the status page's retry count)
# settings OVERRIDES may change, with their type and allowed range
TUNABLE = {"fetch_workers": (int, 1, 100), "max_backoff": (float, 15, 3600), "retries": (int, 1, 1000),
           "timeout": (float, 30, 3600)}


def log(msg: str) -> None:
    sys.stdout.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}\n")
    sys.stdout.flush()


class Overrides:
    """Download settings in OUT/stream_overrides.json that replace the command line's, e.g.
    {"fetch_workers": 50, "max_backoff": 120, "retries": 90}. Read when a snapshot starts and every 30 s while it
    streams, so a running job takes a change without a restart: max_backoff and timeout count from the next attempt,
    retries from the next file, fetch_workers within a minute (threads above a lower number stop after their current
    file). A setting left out, or the whole file removed, means the command line's value again; an unreadable file
    or a value out of range is reported and ignored."""

    def __init__(self, path: Path, args):
        self.path, self.args = Path(path), args
        self.base = {k: getattr(args, k) for k in TUNABLE}      # the command line's values
        self.seen: int | None = -1                             # mtime of the file last applied; None: no file

    def read(self) -> dict | None:
        """The valid settings in the file ({} if there is none), or None if it cannot be read."""
        try:
            doc = json.loads(self.path.read_text())
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            log(f"{self.path.name}: cannot read it ({e}); settings unchanged")
            return None
        if not isinstance(doc, dict):
            log(f"{self.path.name}: not a JSON object; settings unchanged")
            return None
        values = {}
        for k, v in doc.items():
            if k not in TUNABLE:
                log(f"{self.path.name}: unknown setting {k!r} ignored (known: {', '.join(TUNABLE)})")
                continue
            kind, lo, hi = TUNABLE[k]
            if (isinstance(v, bool) or not isinstance(v, (int, float))
                    or (kind is int and not float(v).is_integer()) or not lo <= v <= hi):
                log(f"{self.path.name}: {k} = {v!r} ignored (needs a{'n integer' if kind is int else ' number'} "
                    f"from {lo:g} to {hi:g})")
                continue
            values[k] = kind(v)
        return values

    def poll(self) -> None:
        """Apply the file if it changed since the last look."""
        try:
            mtime: int | None = self.path.stat().st_mtime_ns
        except FileNotFoundError:
            mtime = None
        except OSError as e:
            log(f"{self.path.name}: cannot look at it ({e}); settings unchanged")
            return
        if mtime == self.seen:
            return
        values = self.read() if mtime is not None else {}
        self.seen = mtime
        if values is None:
            return
        changes = []
        for k in TUNABLE:
            new, old = values.get(k, self.base[k]), getattr(self.args, k)
            if new != old:
                setattr(self.args, k, new)
                changes.append(f"{k} {old:g} -> {new:g}")
        if changes:
            log((f"settings from {self.path}" if mtime is not None else f"{self.path} removed: command-line settings")
                + ": " + ", ".join(changes))

    def tune(self) -> int:
        """For Streamer(tune=...): apply any change; the number of files to fetch in parallel."""
        self.poll()
        return int(self.args.fetch_workers)


def quota_free(path: Path = SKA) -> float | None:
    """Free bytes under the Ceph directory quota of `path`, or None where there is none."""
    try:
        return float(int(os.getxattr(path, "ceph.quota.max_bytes")) - int(os.getxattr(path, "ceph.dir.rbytes")))
    except (OSError, ValueError):
        return None


def catalogs_complete(root: Path, snap: int) -> bool:
    gdir = root / "groupcats" / f"{snap:03d}"
    if not (root / "offsets" / f"offsets_{snap:03d}.hdf5").exists() or not gdir.is_dir():
        return False
    files = list(gdir.glob(f"fof_subhalo_tab_{snap:03d}.*.hdf5"))
    if not files or any(gdir.glob("*.part")):
        return False
    try:
        with h5py.File(gdir / f"fof_subhalo_tab_{snap:03d}.0.hdf5", "r") as f:
            n = f["Header"].attrs.get("NumFiles")
    except OSError:
        return False
    return n is None or len(files) == int(n)


def inside(path: Path, parent: Path) -> bool:
    path, parent = path.resolve(), parent.resolve()
    return path == parent or parent in path.parents


def prepare_raw(raw: Path, catalog_root: Path, snap: int) -> Path:
    """RAW/snapshots/NNN (real folder) with RAW/groupcats and RAW/offsets linking to the kept catalogs."""
    for p in PROTECTED:
        if inside(raw, p):
            sys.exit(f"refusing raw folder {raw}: it lies inside {p}, which holds raw data that is kept")
    sdir = raw / "snapshots" / f"{snap:03d}"
    sdir.mkdir(parents=True, exist_ok=True)
    for sub in ("groupcats", "offsets"):
        link, target = raw / sub, catalog_root / sub
        if link.is_symlink() or link.exists():
            if not link.is_symlink() or link.resolve() != target.resolve():
                sys.exit(f"{link} exists and is not a link to {target}")
        else:
            link.symlink_to(target)
    return sdir


class LocalSource:
    """Links to the files of a full local copy; removing a file removes only the link."""

    def __init__(self, src_root: Path, sdir: Path, snap: int):
        self.src = src_root / "snapshots" / f"{snap:03d}"
        self.sdir, self.snap, self.est = sdir, snap, 0.0
        self.describe = str(src_root)

    def path(self, j: int) -> Path:
        return self.sdir / f"snap_{self.snap:03d}.{j}.hdf5"

    def fetch(self, j: int) -> bool:
        link, target = self.path(j), self.src / f"snap_{self.snap:03d}.{j}.hdf5"
        if not target.exists():
            log(f"missing in the local copy: {target}")
            return False
        if not link.is_symlink():
            link.symlink_to(target)
        return True

    def size(self, j: int) -> float:
        return 0.0

    def remove(self, j: int) -> None:
        p = self.path(j)
        if p.is_symlink():                      # never the file it points to
            p.unlink()


class ApiSource:
    """Snapshot files from the TNG API with only the builder's fields, through download_snapshot.py's retrying
    downloader; every file is checked (particle counts per type against the offsets file, every field present)
    before it gets its final name."""

    def __init__(self, args, sdir: Path, raw: Path, snap: int, file_offsets: np.ndarray, redshift: float):
        import download_snapshot as dl
        self.dl, self.sdir, self.snap, self.fo, self.redshift = dl, sdir, snap, file_offsets, redshift
        self.est = EST_SUBSET_BYTES
        base = args.api_base.rstrip("/")
        self.query = subset_query()
        self.describe = f"{base}/files/snapshot-{snap}.<file>.hdf5?{self.query}"
        self.items = [dl.Item("snapshot", f"snap_{snap:03d}.{j}.hdf5", f"{base}/files/snapshot-{snap}.{j}.hdf5?"
                              f"{self.query}", str(sdir / f"snap_{snap:03d}.{j}.hdf5"), None)
                      for j in range(len(file_offsets))]
        dl.state_dir(raw, snap).mkdir(parents=True, exist_ok=True)
        self.progress = dl.Progress(raw, snap, self.items, args.fetch_workers)
        self.download = dl.Download(args, dl.load_key(), self.items, self.progress, check=self.check, resume=False)
        self.totals: np.ndarray | None = None

    def check(self, item, path: Path) -> None:
        j = int(item.name.split(".")[1])
        p0 = Path(self.items[0].path)
        if self.totals is None and j != 0 and p0.exists():     # file 0 fetched by an earlier pass of this job
            with h5py.File(p0, "r") as f0:
                h0 = f0["Header"].attrs
                self.totals = (h0["NumPart_Total"].astype(np.int64)
                               + (h0["NumPart_Total_HighWord"].astype(np.int64) << 32))
        with h5py.File(path, "r") as f:
            h = f["Header"].attrs
            if abs(float(h["Redshift"]) - self.redshift) > 1e-6 * (1 + self.redshift):
                raise ValueError(f"redshift {float(h['Redshift']):g}, expected {self.redshift:g}")
            if j == 0:
                self.totals = h["NumPart_Total"].astype(np.int64) + (h["NumPart_Total_HighWord"].astype(np.int64) << 32)
            npart = h["NumPart_ThisFile"]
            for name, t in TYPES.items():
                if j + 1 < len(self.fo):
                    expect = int(self.fo[j + 1, t] - self.fo[j, t])
                elif self.totals is not None:
                    expect = int(self.totals[t] - self.fo[j, t])
                else:
                    expect = int(npart[t])
                if int(npart[t]) != expect:
                    raise ValueError(f"{name}: {int(npart[t])} particles, the offsets file says {expect}")
                for fld in READ[name] if expect else ():
                    ds = f.get(f"PartType{t}/{fld}")
                    if ds is None or ds.shape[0] != expect:
                        raise ValueError(f"{name}/{fld} missing or of the wrong length")

    def path(self, j: int) -> Path:
        return Path(self.items[j].path)

    def fetch(self, j: int) -> bool:
        if self.path(j).exists():               # fetched and checked earlier in this job
            return True
        return self.download.get(self.items[j])

    def size(self, j: int) -> float:
        p = self.path(j)
        return float(p.stat().st_size) if p.exists() else 0.0

    def remove(self, j: int) -> None:
        p = self.path(j)
        if p.parent.resolve() != self.sdir.resolve():
            raise RuntimeError(f"refusing to delete {p}: not in {self.sdir}")
        p.unlink(missing_ok=True)
        Path(str(p) + ".part").unlink(missing_ok=True)


def clean_raw(sdir: Path, raw: Path, snap: int, local: bool) -> None:
    for p in sdir.iterdir():
        if p.is_symlink():
            p.unlink()
        elif local:
            raise RuntimeError(f"{p} is a real file in a local-mode raw folder; left alone")
        else:
            p.unlink()
    sdir.rmdir()
    shutil.rmtree(raw / ".download" / f"{snap:03d}", ignore_errors=True)


def take_lock(out: Path, name: str, wait: bool = False):
    """An exclusive lock OUT/.locks/<name>.lock (flock: released when the process ends, and seen by processes on other
    nodes of the shared filesystem), as an open file to close for releasing it; None when another process holds it
    and wait is False. The holder writes its job, host and process into the file."""
    d = Path(out) / LOCKS
    d.mkdir(parents=True, exist_ok=True)
    f = open(d / f"{name}.lock", "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
    except BlockingIOError:
        f.close()
        return None
    f.seek(0)
    f.truncate()
    f.write(f"job {os.environ.get('SLURM_JOB_ID') or '-'} on {socket.gethostname()}, process {os.getpid()}\n")
    f.flush()
    return f


def lock_holder(out: Path, name: str) -> str:
    try:
        return (Path(out) / LOCKS / f"{name}.lock").read_text().strip() or "?"
    except OSError:
        return "?"


@contextmanager
def dataset_lock(out: Path):
    """Steps that write files of the whole dataset (splits.h5, index.h5, snapshots.json) take turns."""
    f = take_lock(out, "dataset", wait=True)
    try:
        yield
    finally:
        f.close()


def running_jobs() -> set[str] | None:
    """This user's running SLURM jobs, or None where squeue cannot answer."""
    env = {k: v for k, v in os.environ.items() if k != "SLURM_JOB_ID"}
    try:
        p = subprocess.run(["squeue", "--me", "-h", "-t", "RUNNING", "-o", "%A"], capture_output=True, text=True,
                           timeout=60, env=env)
    except (OSError, subprocess.SubprocessError):
        return None
    return set(p.stdout.split()) if p.returncode == 0 else None


def busy_elsewhere(out: Path, snap: int) -> str:
    """The other running SLURM job that the snapshot's phase file says is building it (a second guard next to the
    lock), or "" when there is none."""
    ph = _read_json(snapshot_dir(out, snap) / PHASE)
    job = str(ph.get("job") or "")
    if not job or job == os.environ.get("SLURM_JOB_ID", "") or ph.get("phase") in TERMINAL:
        return ""
    running = running_jobs()
    if not running or job not in running:
        return ""
    return f"job {job} on {ph.get('host', '?')}, phase {ph.get('phase')}"


def run_tool(*cmd) -> int:
    log("running " + " ".join(str(c) for c in cmd))
    return subprocess.run([sys.executable, "-s", "-u", *map(str, cmd)]).returncode   # -u: progress shows at once


def set_phase(sdir_out: Path, phase: str, **info) -> None:
    """Record the step a snapshot is at in OUT/snap_NNN/stream_phase.json (read by `status`); 'started' is the first
    pass's start, kept across passes."""
    p = sdir_out / PHASE
    try:
        old = json.loads(p.read_text())
    except (OSError, ValueError):
        old = {}
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    keep = {k: old[k] for k in ("started", "redshift", "source") if k in old}
    doc = {"started": now, **keep, "phase": phase, "since": now, "job": os.environ.get("SLURM_JOB_ID", ""),
           "host": socket.gethostname(), **info}
    sdir_out.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1))
    os.replace(tmp, p)


def stream_one(args, snap: int, stop: threading.Event, overrides: Overrides | None = None) -> int:
    from build_pointclouds import git_commit, load_snapshot_build
    cfg0 = Config.load(args.config)
    out = Path(args.out or cfg0.out)
    sdir_out = snapshot_dir(out, snap)
    log(f"=== snapshot {snap} -> {out}")
    if (sdir_out / "stream_done.json").exists():
        log(f"snapshot {snap} is already finished in {out}")
        return 0
    set_phase(sdir_out, "starting")
    if overrides is not None:
        overrides.poll()
    free = quota_free()
    if free is not None:
        log(f"ska quota: {free / 1e9:,.0f} GB free")
        if free < args.min_free_gb * 1e9 and not (sdir_out / "shards").exists():
            log(f"less than {args.min_free_gb} GB free under the ska quota: not starting snapshot {snap}")
            return 2
    local = args.source.startswith("local:")
    catalog_root = Path(args.source[6:]) if local and not args.catalog_root else Path(args.catalog_root or CATALOG_ROOT)
    if not catalogs_complete(catalog_root, snap):
        set_phase(sdir_out, "catalogs")
        if local:
            log(f"no complete group catalog and offsets for snapshot {snap} in {catalog_root}")
            return 2
        rc = subprocess.run([sys.executable, "-I", str(TOOLS / "download_snapshot.py"), "get", "--dest",
                             str(catalog_root), "--snap", str(snap), "--catalogs-only", "--workers",
                             str(args.catalog_workers)]).returncode
        if rc != 0 or not catalogs_complete(catalog_root, snap):
            log(f"group catalog download for snapshot {snap} ended with code {rc}")
            return 3 if rc == 3 else 1
    raw = Path(args.raw)
    sdir = prepare_raw(raw, catalog_root, snap)
    with h5py.File(raw / "offsets" / f"offsets_{snap:03d}.hdf5", "r") as f:
        fo = f["FileOffsets/SnapByType"][()]
    fo = fo.T if fo.shape[0] == 6 and fo.shape[1] != 6 else fo
    with h5py.File(raw / "groupcats" / f"{snap:03d}" / f"fof_subhalo_tab_{snap:03d}.0.hdf5", "r") as f:
        redshift = float(f["Header"].attrs["Redshift"])
    set_phase(sdir_out, "starting", redshift=redshift, source="local copy" if local else "TNG server")
    source = (LocalSource(Path(args.source[6:]), sdir, snap) if local
              else ApiSource(args, sdir, raw, snap, fo, redshift))
    LIVE.update(snap=snap, source=source)
    if not local:
        source.download.stop = stop             # a signal also ends the running downloads
    if not source.fetch(0):
        log("file 0 could not be fetched")
        return 3 if stop.is_set() else 1

    if not (sdir_out / "selection.h5").exists():
        set_phase(sdir_out, "selection")
        if args.lineage_from:
            src = snapshot_dir(args.lineage_from, snap) / "lineage.h5"
            if src.exists() and not (sdir_out / "lineage.h5").exists():
                sdir_out.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, sdir_out / "lineage.h5")
                log(f"merger-tree branches copied from {src}")
        with dataset_lock(out):                 # it may add split units to the dataset's splits.h5
            rc = run_tool(TOOLS / "build_selection.py", "--config", args.config, "--snap", snap, "--root", raw,
                          "--out", out, *(["--branches", args.branches] if args.branches else []))
        if rc != 0:
            return 1
    cfg, table = load_snapshot_build(out, snap, str(raw))
    t0 = time.time()
    shards_done = all(shard_path(out, snap, s).exists() for s in range(int(table["shard"].max()) + 1))
    if not shards_done:
        if overrides is not None:
            overrides.poll()
        if not local:
            log(f"downloads: {args.fetch_workers} files in parallel, waits of up to {args.max_backoff:g} s between "
                f"attempts, {args.retries} attempts per file, {args.timeout:g} s timeout"
                + (f" (change them in {overrides.path})" if overrides is not None else ""))
        set_phase(sdir_out, "streaming")
        streamer = Streamer(cfg, table, fo, source.fetch, source.remove, source.size, source.est or 1.0,
                            args.max_raw_gb * 1e9, args.fetch_workers, args.extract_workers, stop, log,
                            sdir_out / "stream_progress.json",
                            tune=overrides.tune if overrides is not None else None,
                            progress_extra=None if local else (lambda: {
                                "retries": int(source.progress.retries),
                                "failed_files": len(source.progress.failed)}),
                            progress_s=min(30.0, args.status_every) if args.status_file else None)
        log(f"{streamer.n_blocks:,} blocks ({streamer.n_done0:,} staged before), {len(streamer.need)} files needed, "
            f"widest block {streamer.widest} files")
        if not streamer.run():
            log(f"streaming stopped: {streamer.failed or 'signal'}")
            return 3 if stop.is_set() and not streamer.failed else 1
        log(f"all blocks staged in {(time.time() - t0) / 3600:.2f} h; {streamer.stats['fetched']} files fetched "
            f"({streamer.stats['fetched_bytes'] / 1e9:,.0f} GB on disk), {streamer.stats['deleted']} deleted on the way")
        attrs = {"config": cfg.to_json(), "snapshot": int(snap), "redshift": redshift, "source": source.describe,
                 "git_commit": git_commit(), "host": socket.gethostname(),
                 "created": time.strftime("%Y-%m-%d %H:%M:%S"), "built_by": "tools/stream_snapshot.py"}
        set_phase(sdir_out, "shards")
        assemble(cfg, table, attrs, log)
    n_rows = 0
    for s in range(int(table["shard"].max()) + 1):
        with h5py.File(shard_path(out, snap, s), "r") as f:
            n_rows += len(f["galaxies"]["subhalo"])
    if n_rows != len(table["subhalo"]):
        log(f"the shards hold {n_rows} galaxies, the selection {len(table['subhalo'])}: staging kept")
        return 1
    shutil.rmtree(staging_dir(out, snap), ignore_errors=True)
    clean_raw(sdir, raw, snap, local)
    log(f"shards complete ({n_rows:,} galaxies); staging and raw files removed")
    if not (sdir_out / "index.h5").exists():
        set_phase(sdir_out, "finalize")
        with dataset_lock(out):                 # it rebuilds the dataset's index.h5 and snapshots.json
            rc = run_tool(TOOLS / "finalize_pointclouds.py", "--out", out, "--snap", snap)
        if rc != 0:
            return 1
    from galaxyclip3d.pointclouds.layout import frozen_path
    for budget in () if cfg.raw else args.frozen_budgets or ():       # a raw store freezes nothing
        if budget != cfg.budget and not frozen_path(out, snap, "val", cfg.train_radius, budget).exists():
            set_phase(sdir_out, "frozen", detail=f"{budget} points")
            if run_tool(TOOLS / "finalize_pointclouds.py", "--out", out, "--snap", snap, "--budget", budget,
                        "--frozen-only") != 0:
                return 1
    if args.targets and not (sdir_out / "targets.h5").exists():
        set_phase(sdir_out, "targets")
        if run_tool(TOOLS / "build_targets.py", "--out", out, "--snap", snap, "--root", catalog_root,
                    "--workers", args.extract_workers) != 0:
            return 1
    set_phase(sdir_out, "checks")
    try:
        import matplotlib  # noqa: F401
        pdf = ["--pdf", sdir_out / "qa_clouds.pdf"]
    except ImportError:
        pdf = []
        log("no matplotlib here: quality checks without the PDF (draw it later with tools/check_pointclouds.py --pdf)")
    rc = run_tool(TOOLS / "check_pointclouds.py", "--out", out, "--snap", snap, *pdf)
    if rc != 0:
        log(f"check_pointclouds.py ended with code {rc}; see above")
        return 1
    try:
        started = json.loads((sdir_out / PHASE).read_text()).get("started", "")
    except (OSError, ValueError):
        started = ""
    (sdir_out / "stream_done.json").write_text(json.dumps({
        "snapshot": int(snap), "redshift": redshift, "galaxies": int(n_rows), "source": source.describe,
        "started": started, "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "host": socket.gethostname()},
        indent=1) + "\n")
    set_phase(sdir_out, "done")
    LIVE.clear()
    log(f"=== snapshot {snap} finished")
    return 0


def cmd_run(args) -> int:
    stop = threading.Event()

    def on_signal(signum, _frame):
        log(f"signal {signal.Signals(signum).name}: stopping after the running extractions")
        stop.set()

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, on_signal)
    out = Path(args.out or Config.load(args.config).out)
    overrides = Overrides(out / OVERRIDES, args)
    ended = threading.Event()

    def page() -> None:
        try:
            write_page(Path(args.status_file), out, args.status_snaps or args.snap, args.status_log,
                       args.status_title, args.status_every)
        except Exception as e:                   # noqa: BLE001  (the page must never stop the build)
            log(f"status page not written ({type(e).__name__}: {e})")

    if args.status_file:
        page()

        def every():
            while not ended.wait(args.status_every):
                page()

        threading.Thread(target=every, daemon=True).start()
    rc = 0
    try:
        for snap in args.snap:
            lock = take_lock(out, f"{snap:03d}")
            other = busy_elsewhere(out, snap) if lock is not None else lock_holder(out, f"{snap:03d}")
            if other:
                log(f"=== snapshot {snap} is being built by {other}: left to it")
                if lock is not None:
                    lock.close()
                continue
            try:
                rc = stream_one(args, snap, stop, overrides)
                if rc != 0:
                    set_phase(snapshot_dir(out, snap), "stopped" if rc == 3 else "failed", code=rc)
            finally:
                lock.close()
            if rc != 0:
                break
    finally:
        ended.set()
        if args.status_file:
            page()
    return rc


# ---------------------------------------------------------------- progress table and page
def _read_json(p: Path) -> dict:
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return {}


def _hours(h: float) -> str:
    if not np.isfinite(h):
        return ""
    return "0" if h <= 0 else f"{h * 60:.0f} min" if h < 1 else f"{h:.1f} h"


def snapshot_status(out: Path, snap: int) -> dict:
    """One snapshot's row of the progress table, and its estimated hours left (streaming plus the steps after)."""
    sd = snapshot_dir(out, snap)
    done, ph, pr = (_read_json(sd / n) for n in ("stream_done.json", PHASE, "stream_progress.json"))
    z = done.get("redshift", ph.get("redshift", REDSHIFT.get(snap)))
    local = ph.get("source") == "local copy" or done.get("source", "").startswith("/")
    row = {"Snapshot": str(snap), "z": "" if z is None else f"{float(z):.2f}", "Phase": "waiting", "Files": "",
           "Blocks": "", "Downloaded": "", "Speed": "", "Time left": "", "Last update": "",
           "hours_left": EST_STREAM_HOURS + EST_AFTER_HOURS, "retries": None,
           "kind": "local" if local else "api", "speed": 0.0,       # for overall_hours
           "left_bytes": 0.0 if local else FILES_PER_SNAP * EST_SUBSET_BYTES}
    if pr and not local:
        row["left_bytes"] = max(pr["files_needed"] - pr["files_fetched"], 0) * EST_SUBSET_BYTES
    if pr:
        row["Blocks"] = f"{pr['blocks_done']:,}/{pr['blocks_total']:,}"
        row["Files"] = f"{pr['files_fetched']}/{pr['files_needed']}"
        if pr.get("fetched_bytes"):
            row["Downloaded"] = f"{pr['fetched_bytes'] / 1e9:,.0f} GB"
            row["Speed"] = f"{pr['speed_bytes_s'] / 1e6:.0f} MB/s"
        elif ph.get("source") == "local copy" or done.get("source", "").startswith("/"):
            row["Downloaded"] = "local copy"
        row["retries"] = (pr.get("retries"), pr.get("failed_files"))
    if done:
        row.update({"Phase": f"done ({done.get('galaxies', 0):,} galaxies)", "Time left": "0",
                    "Last update": done.get("finished", ""), "hours_left": 0.0, "kind": "done", "left_bytes": 0.0})
        return row
    if not ph:
        return row
    phase, row["Last update"] = ph["phase"], ph.get("since", "")
    if phase == "streaming" and pr:
        row["Phase"] = f"streaming {pr['blocks_done'] / max(pr['blocks_total'], 1):.0%}" + (
            " (stopped)" if pr.get("state") == "stopped" else "")
        row["Last update"] = pr.get("updated", row["Last update"])
        if pr.get("fetched_bytes"):          # downloads set the pace
            h = (pr["files_needed"] - pr["files_fetched"]) * EST_SUBSET_BYTES / max(pr["speed_bytes_s"], 1.0) / 3600
            row["speed"] = 0.0 if pr.get("state") == "stopped" else float(pr["speed_bytes_s"])
        else:                                # a local copy: the extraction does
            new = pr["blocks_done"] - pr.get("blocks_done_before", 0)
            h = ((pr["blocks_total"] - pr["blocks_done"]) * max(pr.get("elapsed_s", 0), 1) / new / 3600
                 if new > 0 else float("nan"))
        row["Time left"] = _hours(h)
        row["hours_left"] = (h if np.isfinite(h) else EST_STREAM_HOURS) + EST_AFTER_HOURS
    elif phase in ("shards", "finalize", "frozen", "targets", "checks"):
        row["Phase"] = phase + (f" ({ph['detail']})" if ph.get("detail") else "")
        row["Time left"] = f"about {_hours(EST_AFTER_HOURS)}"
        row["hours_left"] = EST_AFTER_HOURS
        row["kind"], row["left_bytes"] = "after", 0.0
    else:                                    # starting, catalogs, selection, stopped, failed
        row["Phase"] = phase + (f" (code {ph['code']})" if "code" in ph else "")
    return row


COLUMNS = ("Snapshot", "z", "Phase", "Files", "Blocks", "Downloaded", "Speed", "Time left", "Last update")


def overall_hours(rows: list[dict]) -> tuple[float, float, float]:
    """(hours left for all of the table's snapshots, bytes still to download, combined download speed in bytes/s).
    Downloads share the TNG server, so the bytes every unfinished snapshot still needs go at the combined speed of
    those downloading now (the usual single-job speed when none is), followed by the steps after the last download;
    local builds and the steps after a download run beside them."""
    left_bytes = sum(r["left_bytes"] for r in rows if r["kind"] == "api")
    speed = sum(r["speed"] for r in rows if r["kind"] == "api")
    beside = max([r["hours_left"] for r in rows if r["kind"] in ("local", "after")], default=0.0)
    if speed <= 0:
        speed = FILES_PER_SNAP * EST_SUBSET_BYTES / (EST_STREAM_HOURS * 3600)
    downloads = left_bytes / speed / 3600 + EST_AFTER_HOURS if left_bytes > 0 else 0.0
    return max(beside, downloads), left_bytes, speed


_SCANNED: dict = {}     # log path -> (bytes looked at, last problem line): a page written again reads only new lines


def last_problem(log_path) -> str:
    """The last line of the log that reports a problem (retried downloads, which are routine, left out). The first
    call reads the log's last 400 kB; later calls in the same process read only what was added since."""
    if not log_path or not Path(log_path).exists():
        return ""
    p = Path(log_path)
    size = p.stat().st_size
    start, hit = _SCANNED.get(str(p), (None, ""))
    first = start is None or size < start       # first look, or the log was replaced
    if first:
        start, hit = max(0, size - 400_000), ""
    with open(p, "rb") as f:
        f.seek(start)
        data = f.read(max(0, size - start))
    skip = data.find(b"\n") + 1 if first and start > 0 else 0     # a partial first line
    end = data.rfind(b"\n") + 1                                    # complete lines only; the rest comes next time
    words = ("fail", "error", "traceback", "cannot", "could not", "refus", "problem", "missing")
    hits = [ln for ln in data[skip:max(end, skip)].decode("utf-8", "replace").splitlines()
            if any(w in ln.lower() for w in words) and "retrying" not in ln.lower() and "no problems" not in ln.lower()]
    if hits:
        hit = hits[-1].strip()[:300]
    _SCANNED[str(p)] = (start + max(end, skip), hit)
    return hit


def write_page(path: Path, out: Path, snaps, log_path=None, title: str | None = None,
               every: float | None = None) -> None:
    """The progress table as a Markdown page, written atomically through a temporary file of this process's own, so
    several writers (the job and a refresh loop) never meet. `every`: seconds between two pages, for the text."""
    rows = [snapshot_status(out, s) for s in snaps]
    n_done = sum(r["hours_left"] == 0 for r in rows)
    left, left_bytes, speed = overall_hours(rows)
    phases = {s: ph for s, ph in ((s, _read_json(snapshot_dir(out, s) / PHASE)) for s in snaps) if ph.get("since")}
    active = [(str(ph["job"]), s, ph.get("host", "?")) for s, ph in phases.items()
              if ph.get("job") and ph.get("phase") not in TERMINAL]
    latest = max(phases.values(), key=lambda ph: ph["since"], default={})     # the build that touched one last
    if active:
        who = (", build job" + ("s " if len(active) > 1 else " ") +
               ", ".join(f"{j} (snapshot {s}, {h})" for j, s, h in active))
    else:
        who = f", build job {latest['job']} on {latest.get('host', '?')}" if latest.get("job") else ""
    lines = [f"# {title or f'Build progress: {out.name}'}", "",
             f"Updated **{time.strftime('%Y-%m-%d %H:%M:%S')}**{who}. Rewritten " +
             (f"every {every:g} s " if every else "") + "while the build runs; if this time stops moving, the build "
             "is waiting in the queue or has ended (`squeue --me`).", "",
             "| " + " | ".join(COLUMNS) + " |",
             "|" + "|".join("---:" if c in ("z", "Files", "Blocks", "Downloaded", "Speed", "Time left") else "---"
                            for c in COLUMNS) + "|"]
    lines += ["| " + " | ".join(r[c] for c in COLUMNS) + " |" for r in rows]
    n_dl = sum(1 for r in rows if r["kind"] == "api" and r["speed"] > 0)
    lines += ["", f"- **Overall:** {n_done} of {len(rows)} snapshots done" +
              ("." if n_done == len(rows) else
               f"; about {_hours(left)} left: about {left_bytes / 1e12:.1f} TB still to download from the TNG server "
               f"at {speed / 1e6:.0f} MB/s ({'the combined speed of ' + str(n_dl) + ' downloads now' if n_dl > 1 else 'the speed now' if n_dl else 'the usual speed'}; "
               f"downloads share the server), then about {_hours(EST_AFTER_HOURS)} for shards, targets and checks.")]
    for r in rows:
        if r["retries"] and r["retries"][0] is not None and not r["Phase"].startswith(("done", "waiting")):
            lines.append(f"- **Downloads of snapshot {r['Snapshot']}** (this pass): {r['retries'][0]:,} requests "
                         f"retried, {r['retries'][1] or 0} files failed for good.")
    free = quota_free()
    if free is not None:
        lines.append(f"- **ska quota:** {free / 1e9:,.0f} GB free.")
    if log_path:
        logs = [Path(log_path)]
        me = os.environ.get("SLURM_JOB_ID", "")
        if me and me in Path(log_path).name:    # the other jobs at work write logs named the same way
            logs += [Path(log_path).with_name(Path(log_path).name.replace(me, j)) for j, _, _ in active if j != me]
        for lp in dict.fromkeys(logs):
            if lp == Path(log_path) or lp.exists():
                prob = last_problem(lp)
                lines.append(f"- **Last problem line in the log** (`{lp}`): " + (f"`{prob}`" if prob else "none."))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{socket.gethostname()}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, path)


def cmd_status(args) -> int:
    out = Path(args.out)
    rows = [snapshot_status(out, s) for s in args.snap]
    width = {c: max(len(c), *(len(r[c]) for r in rows)) for c in COLUMNS}
    print("  ".join(c.ljust(width[c]) for c in COLUMNS))
    for r in rows:
        print("  ".join(r[c].ljust(width[c]) for c in COLUMNS))
    n_done = sum(r["hours_left"] == 0 for r in rows)
    left, left_bytes, speed = overall_hours(rows)
    print(f"{n_done} of {len(rows)} snapshots done" + ("" if n_done == len(rows) else
                                                       f"; about {_hours(left)} left ({left_bytes / 1e12:.1f} TB to "
                                                       f"download at {speed / 1e6:.0f} MB/s)"))
    free = quota_free()
    if free is not None:
        print(f"ska quota: {free / 1e9:,.0f} GB free")
    if args.log:
        print(f"last problem line in {args.log}: {last_problem(args.log) or 'none'}")
    if args.markdown:
        write_page(Path(args.markdown), out, args.snap, args.log, args.status_title, args.every)
        print(f"wrote {args.markdown}")
    return 0


def cmd_probe(args) -> int:
    """Fetch a few files with only the builder's fields and compare every array with a full local copy."""
    snap, root = args.snap[0], Path(args.catalog_root or CATALOG_ROOT)
    raw = Path(args.raw) / "probe"
    sdir = prepare_raw(raw, root, snap)
    with h5py.File(root / "offsets" / f"offsets_{snap:03d}.hdf5", "r") as f:
        fo = f["FileOffsets/SnapByType"][()]
    fo = fo.T if fo.shape[0] == 6 and fo.shape[1] != 6 else fo
    with h5py.File(root / "snapshots" / f"{snap:03d}" / f"snap_{snap:03d}.0.hdf5", "r") as f:
        redshift = float(f["Header"].attrs["Redshift"])
    src = ApiSource(args, sdir, raw, snap, fo, redshift)
    ok_all = True
    for j in sorted(set([0] + list(args.files))):  # file 0 first: the check of the last file needs its totals
        t = time.time()
        ok = src.fetch(j)
        took = time.time() - t
        if not ok:
            log(f"file {j}: download failed")
            ok_all = False
            continue
        size = src.size(j)
        same = True
        with h5py.File(src.path(j), "r") as a, h5py.File(root / "snapshots" / f"{snap:03d}" /
                                                          f"snap_{snap:03d}.{j}.hdf5", "r") as b:
            for name, t_ in TYPES.items():
                for fld in READ[name]:
                    k = f"PartType{t_}/{fld}"
                    if (k in a) != (k in b) or (k in a and not np.array_equal(a[k][()], b[k][()])):
                        same = False
                        log(f"file {j}: {k} differs")
        full = (root / "snapshots" / f"{snap:03d}" / f"snap_{snap:03d}.{j}.hdf5").stat().st_size
        log(f"file {j}: {size / 1e9:.2f} GB ({size / full:.0%} of the full file) in {took:.0f} s "
            f"({size / max(took, 1e-6) / 1e6:.0f} MB/s incl. waiting); arrays identical: {same}")
        ok_all &= same
        src.remove(j)
    shutil.rmtree(raw, ignore_errors=True)
    log("probe " + ("passed" if ok_all else "FAILED"))
    return 0 if ok_all else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["run", "status", "probe"])
    ap.add_argument("--config", help="dataset settings (run), e.g. configs/pc_complete.json")
    ap.add_argument("--out", help="dataset folder instead of the config's")
    ap.add_argument("--snap", type=int, nargs="+", required=True, help="snapshots, processed in this order")
    ap.add_argument("--source", default="api", help="'api' (TNG, only the needed fields) or 'local:DIR' (full copy)")
    ap.add_argument("--catalog-root", help=f"where group catalogs and offsets are kept (default {CATALOG_ROOT}, "
                                           "or the local copy with --source local:DIR)")
    ap.add_argument("--raw", default=f"/scratch/{os.environ.get('USER', 'user')}/tng-stream",
                    help="local folder the raw files pass through (job-private /scratch)")
    ap.add_argument("--lineage-from", help="dataset whose cached merger-tree branches (snap_NNN/lineage.h5) to reuse")
    ap.add_argument("--branches", help="JSON {subhalo: [[snap, subhalo], ...]} for build_selection.py instead of the "
                                       "TNG API (tests)")
    ap.add_argument("--files", type=int, nargs="+", default=[0, 300, 679], help="probe: files to compare")
    ap.add_argument("--frozen-budgets", type=int, nargs="*", default=[],
                    help="run: also frozen sets with these numbers of points per cloud (e.g. 4096 8192)")
    ap.add_argument("--targets", action="store_true",
                    help="run: also tools/build_targets.py (needs the group catalog's halo fields)")
    ap.add_argument("--status-file", help="run: rewrite the progress table as a Markdown page here")
    ap.add_argument("--status-every", type=float, default=120, help="run: seconds between two status pages")
    ap.add_argument("--status-snaps", type=int, nargs="+",
                    help="run: snapshots the status page lists (default: --snap), e.g. all of a build run in parts")
    ap.add_argument("--status-log", help="run: the job's log, whose last problem line the status page shows")
    ap.add_argument("--status-title", help="title of the status page")
    ap.add_argument("--markdown", help="status: also write the table as a Markdown page here")
    ap.add_argument("--every", type=float, help="status: seconds between two pages of a refresh loop (page text only)")
    ap.add_argument("--log", help="status: the job's log, for its last problem line")
    ap.add_argument("--fetch-workers", type=int, default=25, help="files downloaded in parallel")
    ap.add_argument("--catalog-workers", type=int, default=50, help="group-catalog files downloaded in parallel")
    ap.add_argument("--extract-workers", type=int, default=8, help="processes extracting blocks")
    ap.add_argument("--max-raw-gb", type=float, default=300, help="most raw data on local disk at once")
    ap.add_argument("--min-free-gb", type=float, default=120, help="free ska quota needed to start a snapshot")
    ap.add_argument("--retries", type=int, default=20, help="attempts per file")
    ap.add_argument("--max-backoff", type=float, default=900, help="longest wait between attempts, seconds")
    ap.add_argument("--timeout", type=float, default=600, help="seconds without data before an attempt fails (the "
                                                              "server builds reduced files on request)")
    ap.add_argument("--api-base", default="https://www.tng-project.org/api/TNG50-1")
    args = ap.parse_args()
    if args.command == "run":
        if not args.config:
            ap.error("run needs --config")
        return cmd_run(args)
    if args.command == "status":
        if not args.out:
            ap.error("status needs --out")
        return cmd_status(args)
    return cmd_probe(args)


if __name__ == "__main__":
    sys.exit(main())
