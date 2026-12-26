# Reading cases

```python
from foam2ml import Case

case = Case("cavity")
case.times()                  # ['0', '0.1', '0.2', ...], sorted numerically
case.latest_time              # '0.5'
case.field_names()            # ['U', 'p', ...] at the latest time

U = case.field("U")           # (n_cells, 3), latest time
p = case.field("p", "0.1")    # (n_cells,), a chosen time
```

A uniform `internalField` is expanded to one value per cell, so `field()` always returns per-cell arrays.
Face fields such as `phi` raise an error; `case.read("phi").internal` gives their raw values.

## File formats

| Written by OpenFOAM as | Supported |
|---|---|
| ASCII | Yes |
| ASCII, gzipped (`writeCompression on`) | Yes |
| Binary (`writeFormat binary`) | Yes, including word sizes declared in the file's `arch` entry |
| Decomposed (`processor*` directories) | Not yet: reconstruct the case first |

You don't need to choose a format: foam2ml reads it from each file's header.

## The mesh

```python
mesh = case.mesh
mesh.n_cells, mesh.n_faces, mesh.n_internal_faces, mesh.n_points
mesh.cell_centres             # (n_cells, 3)
mesh.cell_volumes             # (n_cells,)
mesh.face_centres             # (n_faces, 3)
mesh.face_areas               # (n_faces, 3), pointing out of the owner cell
mesh.owner, mesh.neighbour    # OpenFOAM's face-to-cell addressing

mesh.patches                  # list of Patch(name, type, n_faces, start_face)
mesh.patch_cells("movingWall")   # the cell next to each face of that patch
mesh.is_2d, mesh.normal_axis  # True and 2 for a one-cell-thick mesh in the xy plane
```

## Boundary values

`field()` returns cell values. For boundary definitions, use `read()`:

```python
data = case.read("U")
data.boundary["movingWall"]   # {'type': 'fixedValue', 'value': array([1., 0., 0.])}
```

A patch value that's a macro or table, as often appears in a `0/` directory, is left out rather than guessed. Fields that OpenFOAM has already written to a later time directory have explicit values.
