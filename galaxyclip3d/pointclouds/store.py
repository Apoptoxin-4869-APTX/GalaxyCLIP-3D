"""Shard files: the particles of a group of galaxies, concatenated per type with offsets, written atomically.

A shard of a raw store (config store "raw") holds the snapshot's own fields (extract.RAW_FIELDS) and the snapshot's
units in its attributes; Shard.particles() still gives the physical values (pos, vel, mass, age, ...) when they are
asked for by name, computed on the fly by extract.convert (Shard.physical), so tools work on either store.
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import h5py
import numpy as np

from .config import Config
from .extract import FIELDS, READ, RAW_UNITS, convert, stored_fields
from .physics import Units

DERIVED = {f for fields in FIELDS.values() for f in fields}         # field names of physical values


def units_attr(units: Units) -> str:
    """A snapshot's units (scale factor, h, box, cosmology) as a shard attribute."""
    return json.dumps(dataclasses.asdict(units))


def write_shard(path: str | Path, galaxies: dict[str, np.ndarray], particles: list[dict], attrs: dict,
                fields: dict | None = None) -> None:
    """galaxies: column -> array (one entry per galaxy); particles: extract() output per galaxy, same order.
    fields: {type: {field: unit}} to write; by default those the build stores (attrs["config"]), else FIELDS."""
    path = Path(path)
    if fields is None:
        fields = stored_fields(Config.from_dict(json.loads(attrs["config"]))) if "config" in attrs else FIELDS
    tmp = path.with_name(path.name + ".part")
    with h5py.File(tmp, "w") as f:
        g = f.create_group("galaxies")
        for k, v in galaxies.items():
            g.create_dataset(k, data=np.asarray(v))
        for name, flds in fields.items():
            grp = f.create_group(name)
            sizes = [len(next(iter(p[name].values()))) for p in particles]
            grp.create_dataset("offsets", data=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64))
            for fld, unit in flds.items():
                arr = np.concatenate([p[name][fld] for p in particles])
                chunks = (min(65536, len(arr)),) + arr.shape[1:] if len(arr) else None
                grp.create_dataset(fld, data=arr, chunks=chunks).attrs["unit"] = unit
        for k, v in attrs.items():
            f.attrs[k] = v if isinstance(v, (str, int, float)) else json.dumps(v)
    os.replace(tmp, path)


class Shard:
    """Read access to one shard. The file opens on first use, so a Shard can be handed to forked loader workers."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._file = None
        self._galaxies = None
        self._units = None

    @property
    def file(self) -> h5py.File:
        if self._file is None:
            self._file = h5py.File(self.path, "r")
        return self._file

    @property
    def raw(self) -> bool:
        """The shard holds the snapshot's own values (a raw store)."""
        return "Coordinates" in self.file["dm"]

    @property
    def units(self) -> Units:
        """The snapshot's units, from the shard's attributes (raw stores write them)."""
        if self._units is None:
            if "units" not in self.file.attrs:
                raise KeyError(f"{self.path} records no units (only raw stores do)")
            self._units = Units(**json.loads(self.file.attrs["units"]))
        return self._units

    def galaxies(self) -> dict[str, np.ndarray]:
        if self._galaxies is None:
            self._galaxies = {k: v[()] for k, v in self.file["galaxies"].items()}
        return self._galaxies

    def particles(self, row: int, name: str, fields=None) -> dict[str, np.ndarray]:
        """The stored fields of one galaxy's particles of a type (all of them by default). Physical values asked for
        by name from a raw shard (e.g. "pos", "age") come from physical()."""
        grp = self.file[name]
        if fields is None:
            fields = [k for k in grp if k != "offsets"]
        if self.raw and any(f in DERIVED for f in fields):
            d = self.physical(row, name)
            return {f: d[f] for f in fields}
        a, b = grp["offsets"][row:row + 2]
        return {f: grp[f][a:b] for f in fields}

    def physical(self, row: int, name: str) -> dict[str, np.ndarray]:
        """A raw shard's particles of one galaxy and type as physical values, as a derived store holds them
        (extract.convert: positions in kpc from the centre, velocities in km/s relative to the galaxy, masses in Msun,
        stellar ages, ...), wind cells left out of the stars, and wcorr = bound / stored rows (the uniform cap)."""
        raw = self.particles(row, name, list(READ[name]))
        if name == "stars":
            keep = raw["GFM_StellarFormationTime"] > 0
            raw = {f: v[keep] for f, v in raw.items()}
        g = self.galaxies()
        stored, bound = int(g[f"n_{name}_stored"][row]), int(g[f"n_{name}_bound"][row])
        galaxy = {"centre": g["centre"][row], "bulk_velocity": g["bulk_velocity"][row]}
        wcorr = np.full(len(raw["Coordinates"]), bound / stored if stored else 1.0)
        return convert(name, raw, galaxy, self.units, wcorr)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


assert not DERIVED & set(RAW_UNITS), "raw and physical field names must differ"
