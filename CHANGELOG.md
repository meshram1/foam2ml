# Changelog

## 0.1.0

First release.

- Read OpenFOAM cases without OpenFOAM installed: ASCII and binary files, plain or gzipped.
- Mesh geometry that follows OpenFOAM's own algorithms, checked against OpenFOAM 10's output.
- `to_graph`: cells as nodes and faces as edges, with named columns, for GNNs (2D and 3D).
- `to_grid`: resample 2D cases onto regular grids for neural operators, with a fluid mask and signed distance.
- Tutorial notebook that trains a GNN and an FNO on real `simpleFoam` results.
