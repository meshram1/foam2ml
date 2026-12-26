"""An OpenFOAM case directory: its mesh, time directories and fields."""
from __future__ import annotations

from functools import cached_property
from pathlib import Path

import numpy as np

from .mesh import Mesh
from .parsing import FieldData, FoamFormatError, read_field

# components per cell value, by OpenFOAM field class
_WIDTH = {"volScalarField": 1, "volVectorField": 3, "volSphericalTensorField": 1,
          "volSymmTensorField": 6, "volTensorField": 9}


def _as_time(name: str) -> float | None:
    try:
        return float(name)
    except ValueError:
        return None


class Case:
    """A single OpenFOAM case.

    >>> case = Case("cavity")
    >>> case.mesh.n_cells
    400
    >>> U = case.field("U")          # latest time by default, shape (n_cells, 3)
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not (self.path / "constant" / "polyMesh").is_dir():
            hint = ""
            if (self.path / "processor0").is_dir():
                hint = "; this looks like a decomposed case, so run reconstructParMesh and reconstructPar first"
            raise FileNotFoundError(f"{self.path} is not an OpenFOAM case (no constant/polyMesh){hint}")

    @cached_property
    def mesh(self) -> Mesh:
        return Mesh.read(self.path)

    def times(self) -> list[str]:
        """Time directory names, sorted numerically ('0', '0.1', ...)."""
        dirs = [d.name for d in self.path.iterdir() if d.is_dir() and _as_time(d.name) is not None]
        return sorted(dirs, key=_as_time)

    @property
    def latest_time(self) -> str:
        times = self.times()
        if not times:
            raise FileNotFoundError(f"{self.path} has no time directories")
        return times[-1]

    def field_names(self, time: str | None = None) -> list[str]:
        d = self.path / (time or self.latest_time)
        return sorted(f.name[:-3] if f.name.endswith(".gz") else f.name
                      for f in d.iterdir() if f.is_file() and not f.name.startswith("."))

    def read(self, name: str, time: str | None = None) -> FieldData:
        """Full field definition, including boundary patches."""
        return read_field(self.path / (time or self.latest_time) / name)

    def field(self, name: str, time: str | None = None) -> np.ndarray:
        """Cell values of a field as an array: (n_cells,) for scalars, (n_cells, 3) for vectors.

        A uniform internalField is expanded to one value per cell. Raises FoamFormatError if the number of
        values or components does not match the mesh and the field class.
        """
        fd = self.read(name, time)
        if fd.field_class.startswith(("surface", "point")):
            raise FoamFormatError(f"field '{name}' is a {fd.field_class}, with values on faces or points, not cells; "
                                  f"use Case.read('{name}') for its raw values")
        n = self.mesh.n_cells
        data = np.asarray(fd.internal, dtype=np.float64)
        width = _WIDTH.get(fd.field_class)
        if width is None:                         # not a vol*Field: take the width from the values
            width = data.shape[1] if data.ndim == 2 else (data.size if fd.internal_uniform else 1)
        if fd.internal_uniform:
            if data.size != width:
                raise FoamFormatError(f"field '{name}' ({fd.field_class}) has a uniform value of {data.size} "
                                      f"components, expected {width}")
            return np.full(n, float(data.ravel()[0])) if width == 1 else np.tile(data.ravel(), (n, 1))
        got = data.shape[1] if data.ndim == 2 else 1
        if len(data) != n or got != width:
            raise FoamFormatError(f"field '{name}' ({fd.field_class}) has {len(data)} values of {got} components "
                                  f"for {n} cells; expected {n} values of {width}")
        return data

    def __repr__(self) -> str:
        return f"Case({str(self.path)!r}, times={self.times()})"
