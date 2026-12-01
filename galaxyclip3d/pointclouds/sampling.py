"""Point clouds drawn from a galaxy's stored particles: the four modalities of GalaxyCLIP-3D.

    stars  star particles, drawn by mass             x y z vx vy vz age log_z
    dm     dark-matter particles, drawn uniformly    x y z vx vy vz
    gas    gas cells, drawn by mass                  x y z vx vy vz log_nh log_t log_z log_b x_hi sf
    hi     gas cells, drawn by neutral-H mass        x y z vx vy vz x_hi

Positions are divided by the sphere radius and velocities by the galaxy's maximum circular velocity. Every draw is
weighted by wcorr, which undoes the capping in extract.py.

Whole galaxies (datasets built with extract_radius null; dataset radius "full"): no sphere is cut. Each cloud is drawn
from every stored particle of its modality and divided by that modality's own r99, the radius holding 99% of its bound
mass (stars by mass, dark matter by number, gas by mass, HI by neutral-hydrogen mass), so every cloud fills about the
unit sphere at full resolution, with about 1% of its points beyond it. The absolute size that this removes comes back
as one more input column, log_size = log10(r99 / kpc), the same for every point of the cloud (size_input; it is last,
see cloud_features). Gas and HI points are moved to a random place inside their
cell's sphere, so the two clouds never share exact coordinates. HI is drawn with replacement, because a few cells can
hold most of the neutral gas; the others without.

Raw stores (Stage F; config store "raw"): draw_raw() draws from the snapshot's own values and converts only the
drawn points (extract.convert), so the stored data stay untouched and every choice below is made here, when clouds
are drawn, for training and validation alike. Positions are the particles' own, in kpc from the galaxy's centre
(the periodic box wrapped): no shift inside gas cells (positions="kpc"; "r99" divides each cloud by its own r99, with
size_input adding log_size). Velocities are in km/s relative to the galaxy's bulk motion (velocities="kms"; "vmax"
divides them by its maximum circular velocity). position_unit_kpc and velocity_unit_kms express them in fixed units
(e.g. 100 kpc and 200 km/s): one constant for every modality, galaxy and snapshot, so this is only a change of units.
The clouds of one galaxy keep their common centre and their sizes relative to one another, and every galaxy keeps its
absolute size and speed, while the numbers stay near 1 for the encoders. Draw weights come from the raw
fields (raw_weights); the store's cap is a uniform subset, so they need no correction.

Orientation: draw() can turn all four clouds by one random rotation, but then they share an orientation and can be
matched by it instead of by physics (matching only the direction of the stars' and the gas's angular momentum finds
the right galaxy among 394 for 35% of them). orient() gives every modality its own random rotation, and with mirror
also a reflection half of the time; that is what training uses.
"""
from __future__ import annotations

import numpy as np

from . import physics as ph
from .extract import READ, convert

MODALITIES = ("stars", "dm", "gas", "hi")
SOURCE = {"stars": "stars", "dm": "dm", "gas": "gas", "hi": "gas"}
SCALARS = {"stars": ("age", "log_z"), "dm": (), "gas": ("log_nh", "log_t", "log_z", "log_b", "x_hi", "sf"),
           "hi": ("x_hi",)}
FEATURES = {m: ("x", "y", "z", "vx", "vy", "vz") + SCALARS[m] for m in MODALITIES}
STANDARDIZE = {"stars": ("age", "log_z"), "gas": ("log_nh", "log_t", "log_z", "log_b")}
INPUTS = ("all", "no_velocities", "no_scalars")
SIZE = "log_size"       # last column of whole-galaxy clouds with size_input: log10 of the cloud's scale (r99) in kpc
POSITIONS = ("kpc", "r99")      # raw stores: positions as they are (kpc), or each cloud divided by its own r99
VELOCITIES = ("kms", "vmax")    # raw stores: velocities as they are (km/s), or divided by the galaxy's v_max


def cloud_features(modality: str, size_input: bool = False) -> tuple[str, ...]:
    """The columns of a drawn cloud: FEATURES[modality], with size_input followed by log_size."""
    return FEATURES[modality] + ((SIZE,) if size_input else ())


def input_columns(modality: str, inputs: str = "all", size_input: bool = False) -> list[int]:
    """Columns of cloud_features(modality, size_input) an encoder sees, for input ablations: everything, positions and
    the physical values (no_velocities), or positions and velocities (no_scalars; log_size counts as a physical
    value). Positions stay first, where the patch encoder expects them."""
    n = len(cloud_features(modality, size_input))
    if inputs == "all":
        return list(range(n))
    if inputs == "no_velocities":
        return [0, 1, 2, *range(6, n)]
    if inputs == "no_scalars":
        return list(range(6))
    raise ValueError(f"inputs must be one of {INPUTS}, got {inputs!r}")


def weights(modality: str, p: dict[str, np.ndarray]) -> np.ndarray:
    if modality == "dm":
        return p["wcorr"].astype(np.float64)
    key = "m_hi" if modality == "hi" else "mass"
    return p[key].astype(np.float64) * p["wcorr"]


def weighted_sample(rng: np.random.Generator, w: np.ndarray, k: int, replace: bool, fill: bool = False) -> np.ndarray:
    """k indices drawn with probability proportional to w; without replacement uses Efraimidis-Spirakis keys. With
    fewer than k positive weights the draw is with replacement; with `fill` instead every positive-weight index comes
    once and only the remaining k - n are drawn by weight with replacement, in random order, so the whole galaxy is in
    the cloud and only the surplus repeats. Enough positive weights: `fill` changes nothing (same draws)."""
    if replace or (not fill and (w > 0).sum() < k):
        return rng.choice(len(w), size=k, p=w / w.sum())
    pos = np.flatnonzero(w > 0)
    if len(pos) < k:
        extra = rng.choice(len(w), size=k - len(pos), p=w / w.sum())
        return rng.permutation(np.concatenate([pos, extra]))
    with np.errstate(divide="ignore"):
        keys = np.where(w > 0, np.log(rng.random(len(w))) / w, -np.inf)
    return np.argpartition(-keys, k - 1)[:k]


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Uniform random rotation matrix (from a random unit quaternion)."""
    a, b, c, d = (q := rng.normal(size=4)) / np.linalg.norm(q)
    return np.array([[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                     [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
                     [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d]])


ORIENTATIONS = ("independent", "shared", "none")


def random_orthogonal(rng: np.random.Generator, mirror: bool = True) -> np.ndarray:
    """A uniform random rotation; with mirror, also a reflection (determinant -1) half of the time. Gravity and gas
    dynamics look the same in a mirror, and galaxies turn either way, so a mirrored galaxy is still a valid one."""
    r = random_rotation(rng)
    if mirror and rng.random() < 0.5:
        r = r.copy()
        r[:, 0] = -r[:, 0]
    return r


def orient(clouds: dict[str, np.ndarray], rng: np.random.Generator, mode: str = "independent",
           mirror: bool = True) -> dict[str, np.ndarray]:
    """Turn positions and velocities (columns 0-2 and 3-5) of each cloud: every modality by its own random matrix
    ("independent"), all by one ("shared"), or not at all ("none"). A matrix is drawn for every modality in
    MODALITIES order, whether its cloud is empty or left out of `clouds`, so a seeded rng gives a modality the same
    matrix every time, whichever other modalities are there."""
    if mode not in ORIENTATIONS:
        raise ValueError(f"orientation must be one of {ORIENTATIONS}, not {mode!r}")
    if mode == "none":
        return dict(clouds)
    shared = random_orthogonal(rng, mirror) if mode == "shared" else None
    out = {}
    for mod in MODALITIES:
        r = shared if shared is not None else random_orthogonal(rng, mirror)
        if mod not in clouds:
            continue
        c = np.array(clouds[mod], dtype=np.float32, copy=True)
        c[:, 0:3] = c[:, 0:3] @ r.T
        c[:, 3:6] = c[:, 3:6] @ r.T
        out[mod] = c
    return out


def in_ball(rng: np.random.Generator, n: int) -> np.ndarray:
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True) * rng.random((n, 1)) ** (1.0 / 3.0)


def _per_modality(value, mod: str):
    """value[mod] for a {modality: value} dict, else value itself (its type kept: numpy compares a float32 array with a
    Python float in float32, with a numpy float64 in float64, so converting would move particles at the sphere's edge)."""
    if value is None:
        return None
    return float(value[mod]) if isinstance(value, dict) else value


def draw(particles: dict[str, dict[str, np.ndarray]], radius_kpc: float | dict[str, float] | None, vmax: float,
         budget: int, rng: np.random.Generator, rotate: bool = True, modalities=MODALITIES,
         scale_kpc: float | dict[str, float] | None = None, size_input: bool = False) -> dict[str, np.ndarray]:
    """{modality: (budget, len(cloud_features(modality, size_input))) float32} for each of `modalities` (the others
    are not drawn); all zeros when a modality has nothing to draw from. radius_kpc is one sphere for every modality,
    {modality: radius} (e.g. a dark-matter sphere of its own), or None: no cut, every stored particle (whole
    galaxies). Each cloud's positions are divided by its scale: scale_kpc (one value or {modality: value}, e.g. each
    modality's r99), by default its own sphere's radius. With size_input, a last column holds log10 of that scale in
    kpc for every point. A modality without a positive, finite scale counts as having nothing to draw from."""
    rot = random_rotation(rng) if rotate else np.eye(3)
    vscale = vmax if vmax > 0 else 1.0
    out = {}
    for mod in MODALITIES:
        if mod not in modalities:
            continue
        p = particles[SOURCE[mod]]
        r_mod = _per_modality(radius_kpc, mod)
        s_mod = r_mod if scale_kpc is None else _per_modality(scale_kpc, mod)
        if s_mod is None:
            raise ValueError("draw needs a sphere (radius_kpc) or a scale (scale_kpc)")
        inside = (np.arange(len(p["pos"])) if r_mod is None
                  else np.flatnonzero(np.linalg.norm(p["pos"], axis=1) <= r_mod))
        w = weights(mod, {k: v[inside] for k, v in p.items() if k in ("mass", "m_hi", "wcorr")})
        if len(inside) == 0 or w.sum() <= 0 or not np.isfinite(s_mod) or s_mod <= 0:
            out[mod] = np.zeros((budget, len(cloud_features(mod, size_input))), dtype=np.float32)
            continue
        pick = inside[weighted_sample(rng, w, budget, replace=(mod == "hi"))]
        pos = p["pos"][pick].astype(np.float64)
        if mod in ("gas", "hi"):
            pos += in_ball(rng, len(pick)) * p["r_cell"][pick, None]
        cols = [pos @ rot.T / s_mod, p["vel"][pick].astype(np.float64) @ rot.T / vscale]
        cols += [p[f][pick, None].astype(np.float64) for f in SCALARS[mod]]
        if size_input:
            cols.append(np.full((len(pick), 1), np.log10(s_mod)))
        out[mod] = np.concatenate(cols, axis=1).astype(np.float32)
    return out


def raw_weights(modality: str, p: dict[str, np.ndarray]) -> np.ndarray:
    """Draw weights from a raw store's fields: stars by mass (wind cells 0), dark matter uniformly, gas by mass, HI by
    neutral-hydrogen mass. The store's cap kept a uniform subset, so the weights need no correction."""
    if modality == "dm":
        return np.ones(len(p["Coordinates"]))
    m = p["Masses"].astype(np.float64)
    if modality == "stars":
        return m * (p["GFM_StellarFormationTime"] > 0)
    if modality == "hi":
        return m * p["NeutralHydrogenAbundance"].astype(np.float64)
    return m


def draw_raw(particles: dict[str, dict[str, np.ndarray]], galaxy: dict, units: ph.Units, vmax: float, budget: int,
             rng: np.random.Generator, modalities=MODALITIES, radius_kpc: float | dict | None = None,
             positions: str = "kpc", velocities: str = "kms", scale_kpc: float | dict | None = None,
             size_input: bool = False, position_unit_kpc: float = 1.0,
             velocity_unit_kms: float = 1.0, fill: bool = False) -> dict[str, np.ndarray]:
    """{modality: (budget, len(cloud_features(modality, size_input))) float32} for each of `modalities`, from a raw
    store's particles ({type: {snapshot field: array}}) of the galaxy with galaxy["centre"] (code units) and
    galaxy["bulk_velocity"] (km/s). `budget` points are drawn by raw_weights (HI with replacement, the others
    without) and only those are converted to physical values (extract.convert). Nothing else touches the positions
    unless asked: positions="r99" divides each cloud by scale_kpc (one value or {modality: value}) and size_input then
    adds log10 of it as a last column; velocities="vmax" divides velocities by vmax. position_unit_kpc and
    velocity_unit_kms (with positions="kpc", velocities="kms") are fixed units, the same for every modality and
    galaxy: positions / position_unit_kpc, velocities / velocity_unit_kms. radius_kpc (one value or
    {modality: value}) draws only particles within that distance of the centre. All zeros when a modality has
    nothing to draw from. A modality with fewer particles than `budget` is drawn with replacement, or with `fill`
    (the dataset's repeat_points) every particle once and only the surplus again by weight (weighted_sample)."""
    if positions not in POSITIONS:
        raise ValueError(f"positions must be one of {POSITIONS}, got {positions!r}")
    if velocities not in VELOCITIES:
        raise ValueError(f"velocities must be one of {VELOCITIES}, got {velocities!r}")
    if size_input and positions != "r99":
        raise ValueError('size_input needs positions="r99" (positions in kpc keep their size)')
    for name, unit in (("position_unit_kpc", position_unit_kpc), ("velocity_unit_kms", velocity_unit_kms)):
        if not np.isfinite(unit) or unit <= 0:
            raise ValueError(f"{name} must be a positive number, got {unit}")
    vscale = (vmax if vmax > 0 else 1.0) if velocities == "vmax" else float(velocity_unit_kms)
    out = {}
    for mod in MODALITIES:
        if mod not in modalities:
            continue
        src = SOURCE[mod]
        p = particles[src]
        width = len(cloud_features(mod, size_input))
        w = raw_weights(mod, p)
        if radius_kpc is not None and len(w):
            d = units.kpc(ph.relative_positions(p["Coordinates"], galaxy["centre"], units.box))
            w = w * (np.linalg.norm(d, axis=1) <= _per_modality(radius_kpc, mod))
        s_mod = _per_modality(scale_kpc, mod) if positions == "r99" else 1.0
        if not len(w) or w.sum() <= 0 or s_mod is None or not np.isfinite(s_mod) or s_mod <= 0:
            out[mod] = np.zeros((budget, width), dtype=np.float32)
            continue
        pick = weighted_sample(rng, w, budget, replace=(mod == "hi"), fill=fill)
        v = convert(src, {f: p[f][pick] for f in READ[src]}, galaxy, units, np.ones(len(pick)))
        pscale = s_mod if positions == "r99" else float(position_unit_kpc)
        cols = [v["pos"] if pscale == 1.0 else v["pos"].astype(np.float64) / pscale,
                v["vel"] if vscale == 1.0 else v["vel"].astype(np.float64) / vscale]
        cols += [v[f][:, None] for f in SCALARS[mod]]
        if size_input:
            cols.append(np.full((len(pick), 1), np.log10(s_mod)))
        out[mod] = np.concatenate(cols, axis=1).astype(np.float32)
    return out


def standardize(clouds: dict[str, np.ndarray], stats: dict, size_input: bool = False) -> dict[str, np.ndarray]:
    """Subtract the training mean and divide by the training spread for the features in STANDARDIZE, and for
    log_size with size_input."""
    out = {}
    for mod, arr in clouds.items():
        arr = arr.copy()
        cols = cloud_features(mod, size_input)
        for f in STANDARDIZE.get(mod, ()) + ((SIZE,) if size_input else ()):
            if f not in stats[mod]:
                raise KeyError(f"the feature statistics have no {mod} {f}: they come from a dataset without it")
            j = cols.index(f)
            arr[:, j] = (arr[:, j] - stats[mod][f]["mean"]) / stats[mod][f]["std"]
        out[mod] = arr
    return out
