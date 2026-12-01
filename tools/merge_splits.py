"""Start a dataset from another one's split units, with the test units moved to validation (Stage F: one merged
validation set and no test set).

    PYTHONPATH=pylibs python3 -s tools/merge_splits.py --from /cluster/projects/ska/illustris/tng50-1.pointclouds/complete \\
        --to /cluster/projects/ska/illustris/tng50-1.pointclouds/complete_full

Writes TO/splits.h5 before TO's first snapshot is selected. It holds every split unit of FROM/splits.h5 (the z = 0
halo a galaxy ends in, or its own halo; see galaxyclip3d/pointclouds/lineage.py), with test (code 2) relabelled val
(code 1) and train unchanged. Each unit's earlier split is kept as units/split_v3, and snapshot 99's SubhaloGrNr comes
along. tools/build_selection.py then gives every galaxy of TO its merged split and its earlier one (column
split_v3), so TO trains on exactly FROM's training galaxies when it selects the same galaxies. Units new to TO are
dealt by TO's config (two shares, train and val).

Refused when TO already holds a selected snapshot, or a splits.h5 that differs from the merged one; with the same
input a second run changes nothing.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from galaxyclip3d.pointclouds import lineage                                   # noqa: E402
from galaxyclip3d.pointclouds.layout import read_table, snapshots_in           # noqa: E402

MERGED_NAMES = ("train", "val")


def merged_units(registry: dict[int, tuple[int, int]]) -> tuple[dict[int, tuple[int, int]], dict[int, int]]:
    """(registry with test units moved to val, {unit key: split before})."""
    return ({k: (1 if c == 2 else c, a) for k, (c, a) in registry.items()},
            {k: c for k, (c, _) in registry.items()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from", dest="src", type=Path, required=True, help="dataset whose split units to start from")
    ap.add_argument("--to", dest="dst", type=Path, required=True, help="new dataset folder (created if missing)")
    args = ap.parse_args()
    registry, z0 = lineage.load_splits(args.src)
    if not registry:
        sys.exit(f"{args.src / 'splits.h5'} is missing or holds no split units")
    if lineage.load_unit_column(args.src, "split_v3") is not None:
        sys.exit(f"{args.src} holds merged splits already")
    merged, before = merged_units(registry)
    if args.dst.exists() and snapshots_in(args.dst):
        sys.exit(f"{args.dst} holds selected snapshots {snapshots_in(args.dst)}: its galaxies have their splits already")
    target = args.dst / "splits.h5"
    if target.exists():
        have, z0_have = lineage.load_splits(args.dst)
        same = (have == merged and lineage.load_unit_column(args.dst, "split_v3") == before
                and (z0 is None) == (z0_have is None) and (z0 is None or np.array_equal(z0, z0_have)))
        if not same:
            sys.exit(f"{target} exists and differs from the merged splits of {args.src}")
        print(f"{target} holds the merged splits already; nothing changed")
        return
    args.dst.mkdir(parents=True, exist_ok=True)
    note = (f"test units of {args.src} moved to val on {time.strftime('%Y-%m-%d %H:%M:%S')}; units/split_v3 keeps "
            f"each unit's split before (0 train, 1 val, 2 test)")
    lineage.save_splits(args.dst, merged, z0, MERGED_NAMES, attrs={"merged": note}, columns={"split_v3": before})
    codes = np.array([c for c, _ in registry.values()])
    print(f"wrote {target}: {len(registry):,} split units; train {(codes == 0).sum():,}, val {(codes == 1).sum():,} "
          f"+ test {(codes == 2).sum():,} -> val {(codes >= 1).sum():,}")
    if (args.src / "index.h5").exists():
        split = read_table(args.src / "index.h5")["split"]
        print(f"galaxies of {args.src.name} (all snapshots): train {(split == 0).sum():,}, val {(split == 1).sum():,} "
              f"+ test {(split == 2).sum():,} -> val {(split >= 1).sum():,}")


if __name__ == "__main__":
    main()
