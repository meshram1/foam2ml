# Changelog

## 0.1.1

Fixes to `Case.field()`, which also affect `to_graph` and `to_grid`:

- A field with the wrong number of values now raises `FoamFormatError`. Some were silently repeated for every cell.
- Face and point fields such as `phi` now raise a clear error. They gave a meaningless array or ran out of memory.
- A uniform vector on a mesh with exactly 3 cells now has shape `(3, 3)`.

The `pyg` extra now needs PyTorch older than 2.16, because PyTorch Geometric 2.8.1 fails to import with 2.16.

## 0.1.0

First release.

- Read OpenFOAM cases without OpenFOAM installed: ASCII and binary files, plain or gzipped.
- Mesh geometry that follows OpenFOAM's own algorithms, checked against OpenFOAM 10's output.
- `to_graph`: cells as nodes and faces as edges, with named columns, for GNNs (2D and 3D).
- `to_grid`: resample 2D cases onto regular grids for neural operators, with a fluid mask and signed distance.
- Tutorial notebook that trains a GNN and an FNO on real `simpleFoam` results.
