"""Pictures of the point clouds the encoders get: snapshot 99's frozen validation clouds (stars, dark matter, gas;
4,096 points each by default), inside the training sphere of 5 stellar half-mass radii.

    PYTHONPATH=pylibs:. python -s tools/galaxy_clouds.py [--out outputs/clip/stage_e/galaxy_clouds] [--budget 4096]

The clouds are read through the training code (evaluation.run_dataset with e18's settings), so positions are in units
of the sphere's radius and velocities in units of the galaxy's v_max, exactly as the encoders get them; the physical
values are shown unstandardised (the encoders see age, metallicity, density, temperature and magnetic field
standardised). Four example galaxies are picked from the validation galaxies with gas by a fixed rule: the most
massive quenched one, the most rotation-supported Milky-Way-mass star-forming one (spin / (v_max R_half)), a
star-forming one near 10^10 Msun and the most gas-rich one below 10^9.5 Msun.

For readability the galaxy is turned into its stellar frame (z along the stars' angular momentum, x along their long
axis in that plane) and all three clouds are turned the same way; training and evaluation instead turn every modality
by its own random rotation, which the last figure shows. Figures (PDF and PNG):

  clouds_examples    the four galaxies face-on: stars by age, dark matter by speed, gas by density
  clouds_views       the disk galaxy face-on (as above) and edge-on by line-of-sight velocity (rotation)
  clouds_as_encoded  the same galaxy as the encoders get it at evaluation: each cloud with its own frozen rotation
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from clip_report import AQUA, BLUE, INK, INK2, MUTED, NEUTRAL, ORANGE, RED, save                       # noqa: E402
from galaxyclip3d.evaluation import run_dataset                                                      # noqa: E402
from galaxyclip3d.pointclouds.sampling import FEATURES, MODALITIES                                   # noqa: E402
from galaxyclip3d.probes import load_targets, lookup                                                 # noqa: E402
from galaxyclip3d.train_clip import TrainConfig                                                      # noqa: E402

import matplotlib.pyplot as plt                                                                      # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize                                    # noqa: E402
from matplotlib.patches import Circle                                                                # noqa: E402

STAGE_E = REPO / "outputs" / "clip" / "stage_e"
MODS = ("stars", "dm", "gas")
RAMP = {"stars": LinearSegmentedColormap.from_list("stars", ["#c9dcf5", BLUE, "#0d2c57"]),
        "dm": LinearSegmentedColormap.from_list("dm", ["#f9d3c1", ORANGE, "#5a2210"]),
        "gas": LinearSegmentedColormap.from_list("gas", ["#c4ecdc", AQUA, "#0a4a33"])}
LOS = LinearSegmentedColormap.from_list("los", [BLUE, "#e1e0d9", RED])        # approaching / receding
COLOUR_BY = {"stars": ("age", "stellar age (Gyr)", (0.0, 12.0)),
             "dm": ("speed", "speed / v_max", (0.0, 1.6)),
             "gas": ("log_nh", "gas density, log n_H (cm⁻³)", (-5.0, 0.5))}
NAME = {"stars": "stars", "dm": "dark matter", "gas": "gas"}


def values(cloud: np.ndarray, mod: str, what: str) -> np.ndarray:
    if what == "speed":
        return np.linalg.norm(cloud[:, 3:6], axis=1)
    return cloud[:, FEATURES[mod].index(what)]


def stellar_frame(stars: np.ndarray) -> np.ndarray:
    """Rows: x along the stars' long axis in their disc plane, y, z along their angular momentum (inner half)."""
    pos, vel = stars[:, :3], stars[:, 3:6]
    inner = np.linalg.norm(pos, axis=1) < 0.5
    z = np.cross(pos[inner], vel[inner]).sum(axis=0)
    z = z / np.linalg.norm(z)
    w, v = np.linalg.eigh(np.cov(pos[inner].T))
    x = v[:, np.argmax(w)]
    x = x - (x @ z) * z
    x = x / np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def turned(cloud: np.ndarray, rot: np.ndarray) -> np.ndarray:
    out = cloud.copy()
    out[:, :3], out[:, 3:6] = cloud[:, :3] @ rot.T, cloud[:, 3:6] @ rot.T
    return out


def pick(props: dict, has_gas: np.ndarray) -> list[tuple[int, str]]:
    """(row, short description) of the four example galaxies (fixed rule, see the module docstring)."""
    lm, ss, gf = props["log_mstar_total"], props["log_ssfr"], props["gas_fraction"]
    support = props["spin"] / np.maximum(props["vmax"] * props["rhalf_star_kpc"], 1e-6)
    ok = has_gas & np.isfinite(lm)
    out = []
    q = np.flatnonzero(ok & (ss < -11))
    out.append((int(q[np.argmax(lm[q])]) if len(q) else int(np.flatnonzero(ok)[np.argmax(lm[ok])]), "massive, quenched"))
    d = np.flatnonzero(ok & (lm > 10.4) & (lm < 10.9) & (ss > -10.6))
    out.append((int(d[np.argmax(support[d])]), "Milky-Way mass, star-forming disc"))
    m = np.flatnonzero(ok & (lm > 9.85) & (lm < 10.15) & (ss > -10.5))
    out.append((int(m[np.argmax(support[m])]), "10¹⁰ M☉, star-forming"))
    lo = np.flatnonzero(ok & (lm < 9.5))
    out.append((int(lo[np.argmax(gf[lo])]), "low mass, gas-rich"))
    return out


def panel(ax, xy: np.ndarray, c: np.ndarray, cmap, norm, order: str = "none", size: float = 0.9) -> None:
    idx = {"none": np.arange(len(c)), "up": np.argsort(c), "down": np.argsort(-c)}[order]
    ax.scatter(xy[idx, 0], xy[idx, 1], c=c[idx], cmap=cmap, norm=norm, s=size, lw=0, alpha=0.9, rasterized=True)
    ax.add_patch(Circle((0, 0), 1.0, fill=False, lw=0.7, ec=NEUTRAL))
    ax.add_patch(Circle((0, 0), 0.2, fill=False, lw=0.6, ec=MUTED, ls=(0, (2, 2))))
    ax.set_xlim(-1.04, 1.04)
    ax.set_ylim(-1.04, 1.04)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


ORDER = {"stars": "down", "dm": "none", "gas": "up"}      # young stars and dense gas drawn last (on top)
VIEW = (28, -55)                                           # 3-d figures: elevation above the disc plane, azimuth


def panel3d(ax, xyz: np.ndarray, c: np.ndarray, cmap, norm, order: str = "none", size: float = 0.8) -> None:
    """A 3-d view of one cloud inside its sphere: three light rings (the disc plane and two meridians) of radius 1."""
    idx = {"none": np.arange(len(c)), "up": np.argsort(c), "down": np.argsort(-c)}[order]
    ax.scatter(xyz[idx, 0], xyz[idx, 1], xyz[idx, 2], c=c[idx], cmap=cmap, norm=norm, s=size, lw=0, alpha=0.9,
               depthshade=False, rasterized=True)
    t = np.linspace(0, 2 * np.pi, 181)
    ax.plot(np.cos(t), np.sin(t), 0 * t, color=NEUTRAL, lw=0.7)
    ax.plot(np.cos(t), 0 * t, np.sin(t), color=NEUTRAL, lw=0.45, alpha=0.7)
    ax.plot(0 * t, np.cos(t), np.sin(t), color=NEUTRAL, lw=0.45, alpha=0.7)
    for lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        lim(-1, 1)
    ax.set_box_aspect((1, 1, 1), zoom=1.28)
    ax.view_init(elev=VIEW[0], azim=VIEW[1])
    ax.set_axis_off()


def colourbar(fig, mod: str, cax) -> None:
    what, label, lim = COLOUR_BY[mod]
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(*lim), cmap=RAMP[mod]), cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, colors=MUTED, labelcolor=INK2, length=2)
    cb.set_label(label, fontsize=7.5, color=INK2)


def fig_examples(out: Path, gals: list[dict]) -> None:
    fig = plt.figure(figsize=(10.4, 7.6))
    gs = fig.add_gridspec(3, len(gals) + 1, width_ratios=[1] * len(gals) + [0.05], wspace=0.06, hspace=0.08,
                          left=0.08, right=0.93, top=0.86, bottom=0.08)
    for r, mod in enumerate(MODS):
        what, _, lim = COLOUR_BY[mod]
        for c, g in enumerate(gals):
            ax = fig.add_subplot(gs[r, c])
            cl = g["frame"][mod]
            panel(ax, cl[:, [0, 1]], values(cl, mod, what), RAMP[mod], Normalize(*lim), ORDER[mod])
            if r == 0:
                ax.set_title(f"{g['title']}\nlog M* {g['lm']:.1f} · log sSFR {g['ss']:.1f} · gas {g['gf']:.2f}\n"
                             f"subhalo {g['subhalo']}", fontsize=7.6, color=INK, loc="center", linespacing=1.3)
            if c == 0:
                ax.text(-0.08, 0.5, NAME[mod], transform=ax.transAxes, rotation=90, ha="right", va="center",
                        fontsize=9, color=INK)
        colourbar(fig, mod, fig.add_subplot(gs[r, -1]))
    fig.text(0.5, 0.035, "face-on (z along the stars' angular momentum), 4,096 points per cloud as the encoders get "
             "them; circle: the 5 R½ sphere (radius 1 in the encoders' units), dashed: 1 R½", ha="center", fontsize=7,
             color=MUTED)
    save(fig, out, "clouds_examples")


def fig_views(out: Path, g: dict) -> None:
    fig = plt.figure(figsize=(8.6, 6.4))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.05], wspace=0.06, hspace=0.16, left=0.08, right=0.9,
                          top=0.9, bottom=0.07)
    for c, mod in enumerate(MODS):
        what, _, lim = COLOUR_BY[mod]
        cl = g["frame"][mod]
        ax = fig.add_subplot(gs[0, c])
        panel(ax, cl[:, [0, 1]], values(cl, mod, what), RAMP[mod], Normalize(*lim), ORDER[mod])
        ax.set_title(NAME[mod], fontsize=9, color=INK)
        bx = fig.add_subplot(gs[1, c])
        panel(bx, cl[:, [0, 2]], cl[:, 4], LOS, Normalize(-1, 1), "none")          # edge-on, line of sight = y
        if c == 0:
            ax.text(-0.08, 0.5, "face-on\n(colour: age, speed, density)", transform=ax.transAxes, rotation=90,
                    ha="right", va="center", fontsize=8, color=INK, linespacing=1.3)
            bx.text(-0.08, 0.5, "edge-on\n(colour: line-of-sight velocity)", transform=bx.transAxes, rotation=90,
                    ha="right", va="center", fontsize=8, color=INK, linespacing=1.3)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-1, 1), cmap=LOS), cax=fig.add_subplot(gs[1, 3]))
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, colors=MUTED, labelcolor=INK2, length=2)
    cb.set_label("line-of-sight velocity / v_max\n(blue towards us, red away)", fontsize=7.5, color=INK2)
    fig.text(0.49, 0.955, f"{g['title']}: log M* {g['lm']:.1f}, log sSFR {g['ss']:.1f}, gas fraction {g['gf']:.2f}, "
             f"subhalo {g['subhalo']}", ha="center", fontsize=8.5, color=INK)
    fig.text(0.49, 0.03, "stars and gas rotate in the disc, the dark matter does not; circle: the 5 R½ sphere, "
             "dashed: 1 R½; same colour scales as clouds_examples", ha="center", fontsize=7, color=MUTED)
    save(fig, out, "clouds_views")


def fig_as_encoded(out: Path, g: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 3.2), gridspec_kw={"wspace": 0.06})
    for ax, mod in zip(axes, MODS):
        what, _, lim = COLOUR_BY[mod]
        cl = g["encoded"][mod]
        panel(ax, cl[:, [0, 1]], values(cl, mod, what), RAMP[mod], Normalize(*lim), ORDER[mod])
        ax.set_title(NAME[mod], fontsize=9, color=INK)
    fig.text(0.5, 0.02, f"the same galaxy (subhalo {g['subhalo']}) as the encoders get it at evaluation: every cloud "
             "turned by its own fixed random rotation (and mirrored half the time), seen along the input's z axis",
             ha="center", fontsize=7, color=MUTED)
    save(fig, out, "clouds_as_encoded")


def fig3d_examples(out: Path, gals: list[dict]) -> None:
    fig = plt.figure(figsize=(10.6, 8.0))
    gs = fig.add_gridspec(3, len(gals) + 1, width_ratios=[1] * len(gals) + [0.045], wspace=0.0, hspace=0.02,
                          left=0.07, right=0.93, top=0.87, bottom=0.07)
    for r, mod in enumerate(MODS):
        what, _, lim = COLOUR_BY[mod]
        for c, g in enumerate(gals):
            ax = fig.add_subplot(gs[r, c], projection="3d")
            cl = g["frame"][mod]
            panel3d(ax, cl[:, :3], values(cl, mod, what), RAMP[mod], Normalize(*lim), ORDER[mod])
            if r == 0:
                ax.set_title(f"{g['title']}\nlog M* {g['lm']:.1f} · log sSFR {g['ss']:.1f} · gas {g['gf']:.2f}\n"
                             f"subhalo {g['subhalo']}", fontsize=7.6, color=INK, loc="center", linespacing=1.3)
            if c == 0:
                ax.text2D(-0.02, 0.5, NAME[mod], transform=ax.transAxes, rotation=90, ha="right", va="center",
                          fontsize=9, color=INK)
        colourbar(fig, mod, fig.add_subplot(gs[r, -1]))
    fig.text(0.5, 0.035, f"3-d view {VIEW[0]}° above the stars' disc plane (z along their angular momentum), 4,096 "
             "points per cloud as the encoders get them; rings: the 5 R½ sphere (radius 1 in the encoders' units)",
             ha="center", fontsize=7, color=MUTED)
    save(fig, out, "clouds3d_examples")


def fig3d_views(out: Path, g: dict) -> None:
    fig = plt.figure(figsize=(8.8, 6.6))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.05], wspace=0.0, hspace=0.06, left=0.07, right=0.9,
                          top=0.9, bottom=0.07)
    for c, mod in enumerate(MODS):
        what, _, lim = COLOUR_BY[mod]
        cl = g["frame"][mod]
        ax = fig.add_subplot(gs[0, c], projection="3d")
        panel3d(ax, cl[:, :3], values(cl, mod, what), RAMP[mod], Normalize(*lim), ORDER[mod])
        ax.set_title(NAME[mod], fontsize=9, color=INK)
        bx = fig.add_subplot(gs[1, c], projection="3d")
        panel3d(bx, cl[:, :3], cl[:, 4], LOS, Normalize(-1, 1), "none")            # velocity along y
        if c == 0:
            ax.text2D(-0.02, 0.5, "colour: age, speed, density", transform=ax.transAxes, rotation=90, ha="right",
                      va="center", fontsize=8, color=INK)
            bx.text2D(-0.02, 0.5, "colour: velocity along y", transform=bx.transAxes, rotation=90, ha="right",
                      va="center", fontsize=8, color=INK)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-1, 1), cmap=LOS), cax=fig.add_subplot(gs[1, 3]))
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, colors=MUTED, labelcolor=INK2, length=2)
    cb.set_label("velocity along y / v_max\n(the edge-on line of sight)", fontsize=7.5, color=INK2)
    fig.text(0.49, 0.955, f"{g['title']}: log M* {g['lm']:.1f}, log sSFR {g['ss']:.1f}, gas fraction {g['gf']:.2f}, "
             f"subhalo {g['subhalo']}", ha="center", fontsize=8.5, color=INK)
    fig.text(0.49, 0.03, "the disc's two halves move in opposite directions in the stars and the gas (rotation); the "
             "dark matter shows no such pattern; rings: the 5 R½ sphere", ha="center", fontsize=7, color=MUTED)
    save(fig, out, "clouds3d_views")


def fig3d_as_encoded(out: Path, g: dict) -> None:
    fig = plt.figure(figsize=(8.4, 3.4))
    gs = fig.add_gridspec(1, 3, wspace=0.0, left=0.02, right=0.98, top=0.88, bottom=0.1)
    for c, mod in enumerate(MODS):
        what, _, lim = COLOUR_BY[mod]
        ax = fig.add_subplot(gs[0, c], projection="3d")
        cl = g["encoded"][mod]
        panel3d(ax, cl[:, :3], values(cl, mod, what), RAMP[mod], Normalize(*lim), ORDER[mod])
        ax.set_title(NAME[mod], fontsize=9, color=INK)
    fig.text(0.5, 0.03, f"the same galaxy (subhalo {g['subhalo']}) as the encoders get it at evaluation: every cloud "
             "turned by its own fixed random rotation (and mirrored half the time); rings: the input's axes planes",
             ha="center", fontsize=7, color=MUTED)
    save(fig, out, "clouds3d_as_encoded")


VEL = [(3, "v_x / v_max", "along the long axis"), (4, "v_y / v_max", "edge-on line of sight"),
       (5, "v_z / v_max", "along the stars' spin")]
SCALAR_LABEL = {"age": "stellar age (Gyr)", "log_z": "metallicity, log Z/Z☉", "log_nh": "density, log n_H (cm⁻³)",
                "log_t": "temperature, log T (K)", "log_b": "magnetic field, log B (µG)",
                "x_hi": "neutral hydrogen fraction", "sf": "star-forming (SFR > 0)"}


def fig_properties(out: Path, g: dict, three_d: bool) -> None:
    """Every column the encoders get, one panel each, for the disc galaxy: positions place the points, colour shows
    one velocity component or physical value. Rows: stars, dark matter, gas (two rows)."""
    from matplotlib.colors import ListedColormap
    rows = [("stars", [("v", 0), ("v", 1), ("v", 2), ("s", "age"), ("s", "log_z")]),
            ("dm", [("v", 0), ("v", 1), ("v", 2)]),
            ("gas", [("v", 0), ("v", 1), ("v", 2), ("s", "log_nh"), ("s", "log_t")]),
            ("gas", [("s", "log_z"), ("s", "log_b"), ("s", "x_hi"), ("s", "sf")])]
    fig = plt.figure(figsize=(10.2, 10.2) if three_d else (10.6, 10.6))
    gs = fig.add_gridspec(2 * len(rows), 5, height_ratios=[1, 0.045] * len(rows), wspace=0.0 if three_d else 0.12,
                          hspace=0.12 if three_d else 0.42, left=0.05, right=0.99, top=0.93, bottom=0.05)
    sf_map = ListedColormap(["#c4ecdc", "#0a4a33"])
    for r, (mod, cols) in enumerate(rows):
        cl = g["frame"][mod]
        for c, (kind, key) in enumerate(cols):
            ax = fig.add_subplot(gs[2 * r, c], projection="3d" if three_d else None)
            if kind == "v":
                j, name, note = VEL[key]
                vals, cmap, norm, order, title = cl[:, j], LOS, Normalize(-1, 1), "none", f"{name}\n({note})"
            else:
                vals = cl[:, FEATURES[mod].index(key)]
                if key == "sf":
                    cmap, norm = sf_map, Normalize(-0.5, 1.5)
                elif key == "age":
                    cmap, norm = RAMP[mod], Normalize(0, 12)
                elif key == "x_hi":
                    cmap, norm = RAMP[mod], Normalize(0, 1)
                else:
                    lo, hi = np.percentile(vals, [2, 98])
                    cmap, norm = RAMP[mod], Normalize(lo, hi)
                order, title = ("down" if key == "age" else "up"), SCALAR_LABEL[key]
            (panel3d if three_d else panel)(ax, cl[:, :3] if three_d else cl[:, [0, 1]], vals, cmap, norm, order)
            ax.set_title(title, fontsize=7.4, color=INK, linespacing=1.2, pad=-2 if three_d else 3)
            if c == 0:
                lab = NAME[mod] + (" (cont.)" if r == 3 else "")
                (ax.text2D if three_d else ax.text)(-0.04, 0.5, lab, transform=ax.transAxes, rotation=90,
                                                    ha="right", va="center", fontsize=9, color=INK)
            if kind == "s":                                         # its own small colour bar
                cax = fig.add_subplot(gs[2 * r + 1, c])
                a, pos = ax.get_position(), cax.get_position()
                y = a.y0 + 0.05 * a.height if three_d else pos.y0  # 3-d: in the empty bottom of the panel's box
                cax.set_position([a.x0 + 0.2 * a.width, y, 0.6 * a.width, 0.011])
                cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
                cb.outline.set_visible(False)
                cb.ax.tick_params(labelsize=6.4, colors=MUTED, labelcolor=INK2, length=2)
                if key == "sf":
                    cb.set_ticks([0, 1], labels=["no", "yes"])
        if mod == "dm":                                             # the shared velocity scale in the free cells
            cax = fig.add_subplot(gs[2 * r, 3:5])
            cax.set_axis_off()
            inner = cax.inset_axes([0.12, 0.46, 0.76, 0.07])
            cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-1, 1), cmap=LOS), cax=inner,
                              orientation="horizontal")
            cb.outline.set_visible(False)
            cb.ax.tick_params(labelsize=7, colors=MUTED, labelcolor=INK2, length=2)
            cb.set_label("every velocity panel: velocity component / v_max", fontsize=7.6, color=INK2)
            cax.text(0.5, 0.18, "dark matter has no physical values: only\npositions and velocities", ha="center",
                     va="center", fontsize=7.4, color=MUTED, transform=cax.transAxes)
    view = (f"3-d view {VIEW[0]}° above the disc plane" if three_d else "face-on")
    fig.text(0.52, 0.965, f"every input the encoders get · {g['title']}: log M* {g['lm']:.1f}, log sSFR {g['ss']:.1f}, "
             f"subhalo {g['subhalo']}", ha="center", fontsize=9, color=INK)
    fig.text(0.52, 0.012, f"{view}; positions place the points (stellar frame: x along the long axis, z along the "
             "stars' spin; the encoders get a randomly turned frame); physical values unstandardised, colour ranges "
             "2–98% of this galaxy except age, HI fraction and star formation", ha="center", fontsize=6.8,
             color=MUTED)
    save(fig, out, "clouds3d_properties" if three_d else "clouds_properties")


DISP = LinearSegmentedColormap.from_list("dispersion", ["#f6f2fa", "#d9c8ea", "#a07fc4"])   # light: arrows stay dark
DISP_NORM = Normalize(0.0, 0.8)
ARROW = 0.18                     # data units (sphere radius 1) for an arrow of 1 v_max


def velocity_field(ax, cl: np.ndarray, plane=(0, 1), bins: int = 15, min_count: int = 6):
    """Mean velocity per grid cell as arrows (the in-plane components), each cell coloured by the velocity
    dispersion inside it (1-d, from all three components, / v_max); cells with fewer than min_count points stay
    blank. Returns the quiver, for a key."""
    xy, v3 = cl[:, list(plane)], cl[:, 3:6]
    edges = np.linspace(-1, 1, bins + 1)
    ix = np.clip(np.digitize(xy[:, 0], edges) - 1, 0, bins - 1)
    iy = np.clip(np.digitize(xy[:, 1], edges) - 1, 0, bins - 1)
    cell = iy * bins + ix
    n = np.bincount(cell, minlength=bins * bins).astype(float)
    mean = np.stack([np.bincount(cell, v3[:, k], bins * bins) for k in range(3)], axis=1) / np.maximum(n, 1)[:, None]
    sq = np.stack([np.bincount(cell, v3[:, k] ** 2, bins * bins) for k in range(3)], axis=1) / np.maximum(n, 1)[:, None]
    sigma = np.sqrt(np.clip(sq - mean ** 2, 0, None).sum(axis=1) / 3)
    ok = n >= min_count
    S = np.ma.masked_where(~ok, sigma).reshape(bins, bins)
    ax.pcolormesh(edges, edges, S, cmap=DISP, norm=DISP_NORM, shading="flat", rasterized=True)
    centres = (edges[:-1] + edges[1:]) / 2
    X, Y = np.meshgrid(centres, centres)
    U = np.ma.masked_where(~ok, mean[:, plane[0]]).reshape(bins, bins)
    V = np.ma.masked_where(~ok, mean[:, plane[1]]).reshape(bins, bins)
    q = ax.quiver(X, Y, U, V, angles="xy", scale_units="xy", scale=1 / ARROW, width=0.0065, headwidth=3.6,
                  headlength=4.2, color=INK, pivot="middle")
    ax.add_patch(Circle((0, 0), 1.0, fill=False, lw=0.7, ec=NEUTRAL))
    ax.set_xlim(-1.04, 1.04)
    ax.set_ylim(-1.04, 1.04)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return q


def dispersion_bar(fig, cax, horizontal: bool = False) -> None:
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=DISP_NORM, cmap=DISP), cax=cax,
                      orientation="horizontal" if horizontal else "vertical")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, colors=MUTED, labelcolor=INK2, length=2)
    cb.set_label("velocity dispersion in the cell / v_max\n(random motion; arrows: the mean motion)", fontsize=7.5,
                 color=INK2)


def fig_velocity_field(out: Path, g: dict) -> None:
    fig = plt.figure(figsize=(8.8, 6.6))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.05], wspace=0.06, hspace=0.14, left=0.08, right=0.88,
                          top=0.9, bottom=0.09)
    q = None
    for c, mod in enumerate(MODS):
        cl = g["frame"][mod]
        ax = fig.add_subplot(gs[0, c])
        q = velocity_field(ax, cl, (0, 1))
        ax.set_title(NAME[mod], fontsize=9, color=INK)
        bx = fig.add_subplot(gs[1, c])
        velocity_field(bx, cl, (0, 2))
        if c == 0:
            ax.text(-0.08, 0.5, "face-on\n(arrows: v_x, v_y)", transform=ax.transAxes, rotation=90, ha="right",
                    va="center", fontsize=8, color=INK, linespacing=1.3)
            bx.text(-0.08, 0.5, "edge-on\n(arrows: v_x, v_z)", transform=bx.transAxes, rotation=90, ha="right",
                    va="center", fontsize=8, color=INK, linespacing=1.3)
    dispersion_bar(fig, fig.add_subplot(gs[:, 3]))
    q.axes.quiverkey(q, X=0.74, Y=0.06, U=0.5, label="arrow of 0.5 v_max", labelpos="E", coordinates="figure",
                     fontproperties={"size": 7.5}, color=INK, labelcolor=INK2)
    fig.text(0.48, 0.955, f"velocity field · {g['title']}: log M* {g['lm']:.1f}, log sSFR {g['ss']:.1f}, subhalo "
             f"{g['subhalo']}", ha="center", fontsize=8.5, color=INK)
    fig.text(0.48, 0.025, "mean velocity of the points in each cell of a 15 × 15 grid (blank: fewer than 6 points); "
             "stars and gas circle the centre in ordered rotation, the dark matter moves randomly (short mean arrows, "
             "high dispersion); circle: the 5 R½ sphere", ha="center", fontsize=6.8, color=MUTED)
    save(fig, out, "clouds_velocity_field")


def fig_properties_arrows(out: Path, g: dict) -> None:
    """The property atlas with each modality's three velocity panels replaced by one arrow panel (face-on)."""
    from matplotlib.colors import ListedColormap
    rows = [("stars", ["field", "age", "log_z"]), ("dm", ["field"]),
            ("gas", ["field", "log_nh", "log_t", "log_z"]), ("gas", ["log_b", "x_hi", "sf"])]
    fig = plt.figure(figsize=(9.0, 10.4))
    gs = fig.add_gridspec(2 * len(rows), 4, height_ratios=[1, 0.045] * len(rows), wspace=0.12, hspace=0.42,
                          left=0.07, right=0.99, top=0.93, bottom=0.05)
    sf_map = ListedColormap(["#c4ecdc", "#0a4a33"])
    q = None
    for r, (mod, cols) in enumerate(rows):
        cl = g["frame"][mod]
        for c, key in enumerate(cols):
            ax = fig.add_subplot(gs[2 * r, c])
            if key == "field":
                q = velocity_field(ax, cl, (0, 1))
                ax.set_title("velocity field\n(arrows: mean v_x, v_y)", fontsize=7.4, color=INK, linespacing=1.2)
            else:
                vals = cl[:, FEATURES[mod].index(key)]
                if key == "sf":
                    cmap, norm = sf_map, Normalize(-0.5, 1.5)
                elif key == "age":
                    cmap, norm = RAMP[mod], Normalize(0, 12)
                elif key == "x_hi":
                    cmap, norm = RAMP[mod], Normalize(0, 1)
                else:
                    lo, hi = np.percentile(vals, [2, 98])
                    cmap, norm = RAMP[mod], Normalize(lo, hi)
                panel(ax, cl[:, [0, 1]], vals, cmap, norm, "down" if key == "age" else "up")
                ax.set_title(SCALAR_LABEL[key], fontsize=7.4, color=INK)
                cax = fig.add_subplot(gs[2 * r + 1, c])
                a = ax.get_position()
                cax.set_position([a.x0 + 0.2 * a.width, cax.get_position().y0, 0.6 * a.width, 0.011])
                cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
                cb.outline.set_visible(False)
                cb.ax.tick_params(labelsize=6.4, colors=MUTED, labelcolor=INK2, length=2)
                if key == "sf":
                    cb.set_ticks([0, 1], labels=["no", "yes"])
            if c == 0:
                ax.text(-0.06, 0.5, NAME[mod] + (" (cont.)" if r == 3 else ""), transform=ax.transAxes, rotation=90,
                        ha="right", va="center", fontsize=9, color=INK)
        if mod == "dm":                                             # the dispersion scale and arrow key in the gap
            cax = fig.add_subplot(gs[2 * r, 1:4])
            cax.set_axis_off()
            inner = cax.inset_axes([0.12, 0.72, 0.76, 0.07])
            dispersion_bar(fig, inner, horizontal=True)
            p = cax.get_position()
            q.axes.quiverkey(q, X=p.x0 + 0.40 * p.width, Y=p.y0 + 0.30 * p.height, U=0.5,
                             label="arrow of 0.5 v_max", labelpos="E", coordinates="figure",
                             fontproperties={"size": 7.5}, color=INK, labelcolor=INK2)
            cax.text(0.5, 0.08, "dark matter has no physical values: only positions and velocities", ha="center",
                     va="center", fontsize=7.2, color=MUTED, transform=cax.transAxes)
    fig.text(0.53, 0.965, f"every input the encoders get · {g['title']}: log M* {g['lm']:.1f}, log sSFR {g['ss']:.1f}, "
             f"subhalo {g['subhalo']}", ha="center", fontsize=9, color=INK)
    fig.text(0.53, 0.012, "face-on (stellar frame); velocities: mean of each 15 × 15 grid cell as an arrow, the cell "
             "coloured by the dispersion inside it; physical values unstandardised, colour ranges 2–98% of this galaxy "
             "except age, HI fraction and star formation", ha="center", fontsize=6.6, color=MUTED)
    save(fig, out, "clouds_properties_arrows")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=Path("/cluster/projects/ska/illustris/tng50-1.pointclouds/complete"))
    ap.add_argument("--targets", type=Path, default=Path("/cluster/projects/ska/illustris/tng50-1.pointclouds/v3"))
    ap.add_argument("--out", type=Path, default=STAGE_E / "galaxy_clouds")
    ap.add_argument("--budget", type=int, default=4096, help="points per cloud (frozen file of that budget)")
    ap.add_argument("--3d", dest="three_d", action="store_true",
                    help="draw the 3-d versions (clouds3d_examples, clouds3d_views, clouds3d_as_encoded) instead")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "axes.unicode_minus": True})

    cfg = TrainConfig.from_file(str(STAGE_E / "e18_complete_independent" / "config.json"),
                                [f"data={args.data}", "snapshots=[99]", f"points={args.budget}"])
    plain = run_dataset(cfg, "val", rotation="none", standardized=False)
    encoded = run_dataset(cfg, "val", rotation="independent", standardized=False)
    subhalo = plain.index["subhalo"][plain.rows]
    has_gas = plain.mask[plain.rows][:, MODALITIES.index("gas")].astype(bool)
    props = lookup(load_targets(args.targets, 99), subhalo)
    gals = []
    for i, title in pick(props, has_gas):
        item = plain[i]
        clouds = {m: item[m].numpy().astype(np.float64) for m in MODS}
        rot = stellar_frame(clouds["stars"])
        gals.append({"title": title, "subhalo": int(subhalo[i]), "lm": float(props["log_mstar_total"][i]),
                     "ss": float(props["log_ssfr"][i]), "gf": float(props["gas_fraction"][i]),
                     "frame": {m: turned(clouds[m], rot) for m in MODS},
                     "encoded": {m: encoded[i][m].numpy().astype(np.float64) for m in MODS}})
        print(f"{title:36s} subhalo {int(subhalo[i]):7d}  log M* {gals[-1]['lm']:.2f}  log sSFR {gals[-1]['ss']:.2f}  "
              f"gas fraction {gals[-1]['gf']:.2f}")
    disc = gals[1]
    if args.three_d:
        fig3d_examples(args.out, gals)
        fig3d_views(args.out, disc)
        fig3d_as_encoded(args.out, disc)
        fig_properties(args.out, disc, three_d=True)
        print(f"wrote {args.out}/clouds3d_examples, clouds3d_views, clouds3d_as_encoded, clouds3d_properties")
        return
    fig_examples(args.out, gals)
    fig_views(args.out, disc)
    fig_as_encoded(args.out, disc)
    fig_properties(args.out, disc, three_d=False)
    fig_velocity_field(args.out, disc)
    fig_properties_arrows(args.out, disc)
    print(f"wrote {args.out}/clouds_examples, clouds_views, clouds_as_encoded, clouds_properties, "
          "clouds_velocity_field, clouds_properties_arrows")


if __name__ == "__main__":
    main()
