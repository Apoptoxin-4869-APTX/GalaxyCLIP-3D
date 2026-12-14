"""Training/validation balance of a split: for 24 galaxy properties, the medians, the standardized mean difference
(SMD: difference of the means over the pooled standard deviation) and the two-sample KS distance between training and
validation, each ranked against random halo-level splits (whole split units relabelled at random, as many validation
units as the split has). The rank is the share of those random splits that differ less: what a split that keeps halos
together would show by chance. The entries are those the training config uses (default: g01's, the entries with
8,192 star and dark-matter particles at all six snapshots of complete).

    PYTHONPATH=pylibs:. python3 -s tools/split_balance.py [--config configs/clip_stage_g_g01.json] [--split FILE]
        [--out balance.json] [--permutations 1000]

--split takes the split from another file instead of the config's: an .h5 table with snapshot, subhalo and split (such
as the first, unbalanced splits_descendant.h5 in outputs/clip/stage_g/split_versions/), or an .npy array with one code
per index.h5 row. Properties come from index.h5 and snap_NNN/targets.h5, units from splits_descendant.h5 (DATASET.md,
Split by final descendant).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from galaxyclip3d.evaluation import run_dataset                                # noqa: E402
from galaxyclip3d.pointclouds.layout import read_table                         # noqa: E402
from galaxyclip3d.train_clip import TrainConfig                                # noqa: E402

KEY = 10 ** 10


def lg(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(x > 0, np.log10(np.where(x > 0, x, 1.0)), np.nan)


def match(keys: np.ndarray, table_keys: np.ndarray) -> np.ndarray:
    """Row of table_keys for every key (all must be there)."""
    order = np.argsort(table_keys)
    pos = order[np.minimum(np.searchsorted(table_keys, keys, sorter=order), len(order) - 1)]
    if not np.array_equal(table_keys[pos], keys):
        raise SystemExit("entries missing from a table")
    return pos


def smd(x: np.ndarray, v: np.ndarray, binary: bool) -> float:
    a, b = x[~v], x[v]
    if binary:
        p, q = a.mean(), b.mean()
        d = np.sqrt((p * (1 - p) + q * (1 - q)) / 2)
        return float((q - p) / d) if d > 0 else 0.0
    return float((b.mean() - a.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))


def ks_many(x: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """KS distance between validation and training for every row of the boolean matrix labels."""
    o = np.argsort(x, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(x[o]) != 0), len(x) - 1]          # the last of each run of ties
    L = labels[:, o]
    nv = L.sum(1, keepdims=True)
    return np.abs(np.cumsum(L, axis=1)[:, ends] / nv - np.cumsum(~L, axis=1)[:, ends] / (L.shape[1] - nv)).max(1)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default="configs/clip_stage_g_g01.json", help="training config: store, entries, split")
    ap.add_argument("--split", type=Path, help="another split: .h5 table (snapshot, subhalo, split) or .npy per row")
    ap.add_argument("--out", type=Path, help="write the results as JSON")
    ap.add_argument("--permutations", type=int, default=1000, help="random halo-level splits to rank against")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    cfg = TrainConfig.from_file(args.config, [])
    store = Path(cfg.data)
    tr, va = run_dataset(cfg, "train", standardized=False), run_dataset(cfg, "val", standardized=False)
    idx = tr.index
    rows = np.concatenate([tr.rows, va.rows])
    is_val = np.r_[np.zeros(len(tr.rows), bool), np.ones(len(va.rows), bool)]
    snap, sub = idx["snapshot"][rows].astype(np.int64), idx["subhalo"][rows].astype(np.int64)
    key = snap * KEY + sub
    label = f"{cfg.split_file} (the config's)"
    if args.split is not None:
        if args.split.suffix == ".npy":
            is_val = np.load(args.split)[rows] == 1
        else:
            t = read_table(args.split)
            is_val = t["split"][match(key, t["snapshot"].astype(np.int64) * KEY + t["subhalo"])] == 1
        label = str(args.split)
    sd = read_table(store / "splits_descendant.h5")
    pos = match(key, sd["snapshot"].astype(np.int64) * KEY + sd["subhalo"])
    unit = sd["unit_snap"][pos].astype(np.int64) * KEY + sd["unit_group"][pos]
    z0 = sd["z0_final"][pos].astype(np.int64)
    galaxy = np.where(z0 >= 0, 99 * KEY + z0, -unit)        # the z = 0 galaxy, or the unit of a chain without one
    linked = np.asarray(sd["source"][pos]) == 0

    T: dict[str, np.ndarray] = {}
    for s in np.unique(snap):
        with h5py.File(store / f"snap_{s:03d}" / "targets.h5") as h:
            g = h["galaxies"]
            t = {k: g[k][()] for k in g if g[k].ndim == 1}
        m = snap == s
        p = match(sub[m], t["subhalo"].astype(np.int64))
        for k, v in t.items():
            T.setdefault(k, np.full(len(rows), np.nan))[m] = v[p].astype(np.float64)
    finite = lambda x: np.where(np.isfinite(x), x, np.nan)                       # noqa: E731
    host13 = np.nan_to_num(T["log_m200c"], nan=0) >= 13
    props = {   # name: (values, binary)
        "log M* / Msun (total)": (T["log_mstar_total"], False),
        "log M200c host / Msun": (T["log_m200c"], False),
        "in a host M200c >= 1e13 Msun (fraction)": (host13, True),
        "satellite in a host >= 1e13 Msun (fraction)": (host13 & (T["central"] == 0), True),
        "central (fraction)": (T["central"], True),
        "log sSFR / yr^-1 (SFR > 0)": (finite(T["log_ssfr"]), False),
        "quenched, sSFR < 1e-11 (fraction)": (~(np.nan_to_num(T["log_ssfr"], nan=-99, neginf=-99) >= -11), True),
        "log R1/2,* / kpc": (lg(T["rhalf_star_kpc"]), False),
        "mean stellar age / Gyr": (T["age_mean_gyr"], False),
        "log Z* (stars)": (T["log_z_stars"], False),
        "g - r colour": (T["g_minus_r"], False),
        "gas fraction": (T["gas_fraction"], False),
        "log M_gas / Msun (gas > 0)": (finite(T["log_mgas_total"]), False),
        "log M_HI sphere / Msun (HI > 0)": (finite(T["log_mhi_sphere"]), False),
        "log M_DM / Msun": (T["log_mdm_total"], False),
        "log M_BH / Msun (BH > 0)": (finite(T["log_mbh"]), False),
        "log v_max / km s^-1": (lg(T["vmax"]), False),
        "log sigma_v / km s^-1": (lg(T["veldisp"]), False),
        "log spin / kpc km s^-1": (lg(T["spin"]), False),
        "log N stars (bound)": (lg(idx["n_stars_bound"][rows]), False),
        "log N DM (bound)": (lg(idx["n_dm_bound"][rows]), False),
        "log N gas (bound, > 0)": (lg(idx["n_gas_bound"][rows]), False),
        "redshift": (idx["redshift"][rows].astype(np.float64), False),
        "no z = 0 link of its own (fraction)": (~linked, True),
    }

    uniq_u, u_inv = np.unique(unit, return_inverse=True)
    u_val = np.zeros(len(uniq_u), bool)
    u_val[u_inv[is_val]] = True
    whole = bool(np.array_equal(u_val[u_inv], is_val))
    n_val_units = int(u_val.sum()) if whole else int(round(is_val.mean() * len(uniq_u)))
    rng = np.random.default_rng(args.seed)
    perm = np.empty((args.permutations, len(rows)), bool)
    for i in range(args.permutations):
        lab = np.zeros(len(uniq_u), bool)
        lab[rng.choice(len(uniq_u), n_val_units, replace=False)] = True
        perm[i] = lab[u_inv]

    table = []
    for name, (x, binary) in props.items():
        x = np.asarray(x, dtype=np.float64)
        ok = np.isfinite(x)
        xv, v, P = x[ok], is_val[ok], perm[:, ok]
        obs_smd, obs_ks = smd(xv, v, binary), float(ks_many(xv, v[None])[0])
        null_smd = np.abs([smd(xv, P[i], binary) for i in range(len(P))])
        null_ks = ks_many(xv, P)
        row = {"property": name, "binary": binary, "n_train": int((~v).sum()), "n_val": int(v.sum()),
               "smd": obs_smd, "smd_rank": float((null_smd < abs(obs_smd)).mean()),
               "smd_null95": float(np.quantile(null_smd, 0.95)), "ks": obs_ks,
               "ks_rank": float((null_ks < obs_ks).mean()), "ks_null95": float(np.quantile(null_ks, 0.95))}
        if binary:
            row.update(train=float(xv[~v].mean()), val=float(xv[v].mean()))
        else:
            row.update(train=float(np.median(xv[~v])), val=float(np.median(xv[v])),
                       train_q=np.quantile(xv[~v], [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
                       val_q=np.quantile(xv[v], [0.05, 0.25, 0.5, 0.75, 0.95]).tolist())
        table.append(row)

    cnt = np.bincount(u_inv)
    largest = []
    for u in np.argsort(cnt)[::-1][:10]:
        m = u_inv == u
        largest.append({"unit": f"snapshot {uniq_u[u] // KEY}, halo {uniq_u[u] % KEY}", "entries": int(cnt[u]),
                        "split": "val" if is_val[m].all() else ("train" if not is_val[m].any() else "both"),
                        "log_m200c": round(float(np.nanmax(T["log_m200c"][m])), 2)})
    res = {"split": label, "config": args.config, "whole_units": whole,
           "entries": {"train": int((~is_val).sum()), "val": int(is_val.sum())},
           "per_snapshot": {int(s): {"train": int(((snap == s) & ~is_val).sum()), "val": int(((snap == s) & is_val).sum())}
                            for s in np.unique(snap)},
           "units": {"train": int(len(np.unique(unit[~is_val]))), "val": int(len(np.unique(unit[is_val])))},
           "z0_galaxies": {"train": int(len(np.unique(galaxy[~is_val]))), "val": int(len(np.unique(galaxy[is_val])))},
           "permutations": args.permutations, "properties": table, "largest_units": largest}
    if args.out:
        args.out.write_text(json.dumps(res, indent=1))

    e = res["entries"]
    print(f"{label}: train {e['train']:,}, val {e['val']:,} ({e['val'] / (e['train'] + e['val']):.1%}); z = 0 galaxies "
          f"{res['z0_galaxies']['train']:,} / {res['z0_galaxies']['val']:,}; units {res['units']['train']:,} / "
          f"{res['units']['val']:,}{'' if whole else ' (units in both splits)'}")
    print("validation share per snapshot: " + ", ".join(f"{s}: {d['val'] / (d['train'] + d['val']):.3f}"
                                                         for s, d in res["per_snapshot"].items()))
    print(f"\n{'property':44s} {'train':>9s} {'val':>9s} {'SMD':>7s} {'rank':>5s} {'KS':>6s} {'rank':>5s}")
    for r in table:
        f = (lambda x: f"{100 * x:8.1f}%") if r["binary"] else (lambda x: f"{x:9.3f}")
        print(f"{r['property']:44s} {f(r['train'])} {f(r['val'])} {r['smd']:+7.3f} {100 * r['smd_rank']:4.0f}% "
              f"{r['ks']:6.3f} {100 * r['ks_rank']:4.0f}%")
    print(f"\nrank: share of {args.permutations:,} random halo-level splits with a smaller difference; medians for "
          f"continuous properties\nlargest units: " + "; ".join(f"{u['unit']} ({u['entries']}, 10^{u['log_m200c']}) "
                                                                f"{u['split']}" for u in largest))
    return res


if __name__ == "__main__":
    main()
