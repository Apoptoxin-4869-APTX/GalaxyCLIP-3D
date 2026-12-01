"""One galaxy's particles within a sphere, in physical units, ready for a shard file.

Particles are those bound to the subhalo (one contiguous block per type in the snapshot), centred on SubhaloPos
with the periodic box wrapped, cut to a sphere of cfg.extract_radius stellar half-mass radii, or not cut at all for
whole galaxies (extract_radius null; then each type's extent is recorded too: r99, the radius holding 99% of its bound
mass, and rmax, its farthest bound particle). Wind cells are removed from the stars. Above cfg.cap particles per type
a random subset is kept, each particle with inclusion probability pi = min(1, c q) (Poisson sampling): q follows mass
for stars, is uniform for dark matter, and for gas is half mass, half HI mass, so that mass- and HI-weighted draws both
stay unbiased once weighted by wcorr = 1 / pi.

Raw store (cfg.store "raw"): no conversion and no cut. Each type's whole bound block is kept, wind cells included,
with the fields of READ exactly as the snapshot holds them (RAW_FIELDS), and above cfg.cap a uniform random subset of
exactly cfg.cap rows, kept in snapshot order (no per-particle weights: every row was equally likely). convert() then
turns drawn rows into physical values when clouds are made (pointclouds/sampling.py, draw_raw).
"""
from __future__ import annotations

import numpy as np

from . import physics as ph
from .config import Config
from .snapshot import Snapshot

TYPES = {"gas": 0, "dm": 1, "stars": 4}
READ = {
    "gas": ["Coordinates", "Velocities", "Masses", "Density", "InternalEnergy", "ElectronAbundance",
            "NeutralHydrogenAbundance", "StarFormationRate", "GFM_Metallicity", "MagneticField"],
    "dm": ["Coordinates", "Velocities"],
    "stars": ["Coordinates", "Velocities", "Masses", "GFM_InitialMass", "GFM_Metallicity", "GFM_StellarFormationTime"],
}
FIRST_PASS = {"gas": ["Coordinates", "Masses", "NeutralHydrogenAbundance"], "dm": ["Coordinates"],
              "stars": ["Coordinates", "Masses", "GFM_StellarFormationTime"]}
FIELDS = {      # stored per particle: name -> unit
    "gas": {"pos": "kpc", "vel": "km/s", "mass": "Msun", "m_hi": "Msun", "log_nh": "log10 cm^-3", "log_t": "log10 K",
            "log_z": "log10 Z/Zsun", "log_b": "log10 uG", "x_hi": "neutral H fraction", "sf": "1 if SFR > 0",
            "r_cell": "kpc", "wcorr": "1 / inclusion probability"},
    "dm": {"pos": "kpc", "vel": "km/s", "wcorr": "1 / inclusion probability"},
    "stars": {"pos": "kpc", "vel": "km/s", "mass": "Msun", "mass_init": "Msun", "age": "Gyr", "log_z": "log10 Z/Zsun",
              "wcorr": "1 / inclusion probability"},
}
RAW_UNITS = {   # snapshot fields a raw store keeps unchanged: name -> unit (TNG data specifications)
    "Coordinates": "ckpc/h", "Velocities": "km sqrt(a)/s", "Masses": "1e10 Msun/h",
    "Density": "(1e10 Msun/h)/(ckpc/h)^3", "InternalEnergy": "(km/s)^2", "ElectronAbundance": "per hydrogen nucleus",
    "NeutralHydrogenAbundance": "neutral hydrogen fraction", "StarFormationRate": "Msun/yr",
    "GFM_Metallicity": "metal mass fraction", "MagneticField": "(h/a^2) (UnitPressure)^(1/2)",
    "GFM_InitialMass": "1e10 Msun/h", "GFM_StellarFormationTime": "scale factor at birth (<= 0: wind cell)",
}
RAW_FIELDS = {name: {f: RAW_UNITS[f] for f in READ[name]} for name in READ}
RAW_SHAPES = {"Coordinates": (np.float64, (3,)), "Velocities": (np.float32, (3,)), "MagneticField": (np.float32, (3,))}
B_FLOOR_UG = 1e-6


def stored_fields(cfg: Config) -> dict[str, dict[str, str]]:
    """{type: {field: unit}} that a build with these settings stores per particle."""
    return RAW_FIELDS if cfg.raw else FIELDS


def raw_cat(field: str, parts: list[np.ndarray]) -> np.ndarray:
    """The parts of a snapshot field joined, their type kept (an empty field gets the snapshot's type and shape)."""
    if parts:
        return np.concatenate(parts)
    dtype, tail = RAW_SHAPES.get(field, (np.float32, ()))
    return np.empty((0,) + tail, dtype=dtype)


def inclusion_probabilities(q: np.ndarray, cap: int) -> np.ndarray:
    """pi_i = min(1, c q_i) with sum(pi) = cap."""
    q = np.asarray(q, dtype=np.float64)
    q = q / q.sum()
    lo, hi = float(cap), float(cap) / q[q > 0].min()
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if np.minimum(1.0, mid * q).sum() < cap:
            lo = mid
        else:
            hi = mid
    return np.minimum(1.0, hi * q)


def mass_radius(r: np.ndarray, w: np.ndarray | None, q: float = 0.99) -> float:
    """The radius holding the fraction q of the weights w (r99 for q = 0.99), or of the particles with w None (equal
    weights: found without sorting, which matters for the largest dark-matter blocks); NaN when there is no weight."""
    r = np.asarray(r, dtype=np.float64)
    if w is None:
        if not len(r):
            return float("nan")
        k = min(max(int(np.ceil(q * len(r))) - 1, 0), len(r) - 1)
        return float(np.partition(r, k)[k])
    w = np.asarray(w, dtype=np.float64)
    if not len(r) or w.sum() <= 0:
        return float("nan")
    order = np.argsort(r, kind="stable")
    c = np.cumsum(w[order])
    return float(r[order][min(int(np.searchsorted(c, q * c[-1])), len(r) - 1)])


def _cat(parts: list[np.ndarray], dtype, tail=()) -> np.ndarray:
    return np.concatenate(parts) if parts else np.empty((0,) + tail, dtype=dtype)


def _gather(snap: Snapshot, t: int, start: int, n: int, fields: list[str], rows: np.ndarray, chunk_rows: int) -> dict:
    """The given rows (sorted, relative to start) of a block."""
    out = {f: [] for f in fields}
    for row0, ch in snap.blocks(t, start, n, fields, chunk_rows):
        k = len(next(iter(ch.values())))
        a, b = np.searchsorted(rows, [row0, row0 + k])
        if b > a:
            local = rows[a:b] - row0
            for f in fields:
                out[f].append(ch[f][local])
    return out


def convert(name: str, d: dict, galaxy: dict, units: ph.Units, wcorr: np.ndarray) -> dict[str, np.ndarray]:
    """Raw snapshot fields -> stored fields (physical units, float32)."""
    n = len(wcorr)
    if n == 0:
        return {f: np.empty((0, 3) if f in ("pos", "vel") else (0,), dtype=np.uint8 if f == "sf" else np.float32)
                for f in FIELDS[name]}
    out = {"pos": units.kpc(ph.relative_positions(d["Coordinates"], galaxy["centre"], units.box)),
           "vel": units.kms(d["Velocities"]) - np.asarray(galaxy["bulk_velocity"])}
    if name == "gas":
        m = units.msun(d["Masses"])
        rho = units.density_msun_kpc3(d["Density"])
        x_hi = np.asarray(d["NeutralHydrogenAbundance"], dtype=np.float64)
        out.update(mass=m, m_hi=ph.X_H * x_hi * m, log_nh=np.log10(ph.hydrogen_density_cm3(rho)),
                   log_t=np.log10(ph.temperature_k(d["InternalEnergy"], d["ElectronAbundance"])),
                   log_z=ph.log_metallicity(d["GFM_Metallicity"]),
                   log_b=np.log10(np.maximum(ph.field_strength_ug(d["MagneticField"], units), B_FLOOR_UG)),
                   x_hi=x_hi, sf=(np.asarray(d["StarFormationRate"]) > 0).astype(np.uint8),
                   r_cell=ph.cell_radius_kpc(m, rho))
    elif name == "stars":
        out.update(mass=units.msun(d["Masses"]), mass_init=units.msun(d["GFM_InitialMass"]),
                   age=ph.stellar_age_gyr(d["GFM_StellarFormationTime"], units),
                   log_z=ph.log_metallicity(d["GFM_Metallicity"]))
    out["wcorr"] = wcorr
    return {k: v if k == "sf" else np.asarray(v, dtype=np.float32) for k, v in out.items()}


def extract_type(snap: Snapshot, cfg: Config, galaxy: dict, name: str) -> tuple[dict[str, np.ndarray], dict]:
    """One particle type ('gas', 'dm' or 'stars') of one galaxy: ({field: array}, {count column: value}).

    A derived store (cfg.store "derived") gets the particles inside the sphere (or every bound particle for whole
    galaxies), wind cells removed, capped with a weighted subset and converted to physical values (convert). A raw
    store (cfg.store "raw") gets every row of the subhalo's bound block, wind cells included, above the cap a uniform
    random subset of exactly cfg.cap rows in snapshot order, with the fields of READ exactly as the snapshot holds
    them. Counts and extents describe the galaxy's particles either way (wind cells left out, before the cap).

    Reads only the snapshot files that hold this galaxy's block of that type, so a streaming build
    (stream.py) can run it as soon as those files are on disk."""
    u = snap.units
    t = TYPES[name]
    rh = float(galaxy["rhalf_star_kpc"])
    radii_kpc = np.asarray(cfg.radii) * rh
    r_ext = np.inf if cfg.full else cfg.extract_radius * rh
    counts: dict = {}
    start, n = int(galaxy["offsets"][t]), int(galaxy[f"n_{name}_bound"])
    two_pass = n > cfg.cap                      # the sphere may still need capping: decide after a light pass
    fields = FIRST_PASS[name] if two_pass else READ[name]
    rows, radius, mass, hi, real = [], [], [], [], []
    raw = {f: [] for f in fields}
    for row0, ch in snap.blocks(t, start, n, fields, cfg.chunk_rows):
        r = np.linalg.norm(u.kpc(ph.relative_positions(ch["Coordinates"], galaxy["centre"], u.box)), axis=1)
        ok = ch["GFM_StellarFormationTime"] > 0 if name == "stars" else np.ones(len(r), dtype=bool)  # wind: not stars
        keep = np.ones(len(r), dtype=bool) if cfg.raw else (r <= r_ext) & ok    # a raw store keeps the whole block
        sel = np.flatnonzero(keep)
        rows.append(row0 + sel)
        radius.append(r[sel])
        real.append(ok[sel])
        if name in ("gas", "stars"):
            mass.append(np.asarray(ch["Masses"][sel], dtype=np.float64))
        if name == "gas":
            hi.append(mass[-1] * ch["NeutralHydrogenAbundance"][sel])
        if not two_pass:
            for f in fields:
                raw[f].append(ch[f][sel])
    rows, radius, real = _cat(rows, np.int64), _cat(radius, np.float64), _cat(real, bool)
    m_all = _cat(mass, np.float64)
    rr = radius[real]                           # the galaxy's particles: wind cells left out
    for k, rk in zip(cfg.radii, radii_kpc):
        counts[f"n_{name}_r{k:g}"] = int((rr <= rk).sum())
    if name == "gas":
        hi_all = _cat(hi, np.float64)
        for k, rk in zip(cfg.radii, radii_kpc):
            w = hi_all[radius <= rk]
            counts[f"hi_eff_r{k:g}"] = float(w.sum() ** 2 / (w ** 2).sum()) if w.sum() > 0 else 0.0
    if cfg.full:            # the whole galaxy: counts, and the extents (r99 scales clouds in sampling.draw)
        counts[f"n_{name}_full"] = int(len(rr))
        counts[f"rmax_{name}_kpc"] = float(rr.max()) if len(rr) else float("nan")
        counts[f"r99_{name}_kpc"] = mass_radius(rr, None if name == "dm" else m_all[real])
        if name == "gas":
            counts["hi_eff_full"] = float(hi_all.sum() ** 2 / (hi_all ** 2).sum()) if hi_all.sum() > 0 else 0.0
            counts["r99_hi_kpc"] = mass_radius(radius, hi_all)
    rng = np.random.default_rng([cfg.seed, int(galaxy["subhalo"]), t])
    if len(rows) > cfg.cap and cfg.raw:         # uniform: every row equally likely, exactly cap of them, in order
        take = np.zeros(len(rows), dtype=bool)
        take[rng.choice(len(rows), cfg.cap, replace=False)] = True
    elif len(rows) > cfg.cap:
        if name == "dm":
            q = np.ones(len(rows))
        else:
            q = m_all / m_all.sum()
            if name == "gas" and hi_all.sum() > 0:
                q = 0.5 * q + 0.5 * hi_all / hi_all.sum()
        pi = inclusion_probabilities(q, cfg.cap)
        take = rng.random(len(rows)) < pi
        wcorr = 1.0 / pi[take]
    else:
        take = np.ones(len(rows), dtype=bool)
        wcorr = np.ones(len(rows))
    counts[f"n_{name}_stored"] = int(take.sum())
    if two_pass:
        raw = _gather(snap, t, start, n, READ[name], rows[take], cfg.chunk_rows)
        data = {f: raw_cat(f, v) for f, v in raw.items()}
    else:
        data = {f: raw_cat(f, v)[take] for f, v in raw.items()}
    if cfg.raw:
        return data, counts
    return convert(name, data, galaxy, u, wcorr), counts


def extract(snap: Snapshot, cfg: Config, galaxy: dict) -> dict:
    """{'gas'|'dm'|'stars': {field: array}, 'counts': {column: value}} for one row of the selection table."""
    out: dict = {"counts": {}}
    for name in TYPES:
        out[name], counts = extract_type(snap, cfg, galaxy, name)
        out["counts"].update(counts)
    return out
