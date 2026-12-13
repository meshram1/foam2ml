# foam2ml

Turn OpenFOAM cases into machine-learning data: graphs for GNNs, grids for neural operators (FNOs).

It reads OpenFOAM's files directly, so you don't need OpenFOAM installed. NumPy is its only required dependency.

## Install

```bash
pip install foam2ml
```

Add PyTorch Geometric support with `pip install "foam2ml[pyg]"`. Needs Python 3.9 or newer.

## Quick start

```python
from foam2ml import Case, patch_bounds, to_graph, to_grid

case = Case("airFoil2D")
U = case.field("U")                       # (n_cells, 3), latest time

graph = to_graph(case, fields=["U", "p"])
data = graph.to_pyg()                     # torch_geometric Data

grid = to_grid(case, fields=["U", "p"], shape=(256, 128),
               bounds=patch_bounds(case.mesh, "walls", pad=0.6))
x, y = grid.to_torch()                    # channel-first tensors for an FNO
```

## Tutorial

The [tutorial notebook](https://colab.research.google.com/github/meshram1/foam2ml/blob/main/examples/airfoil_tutorial.ipynb) trains a GNN and an FNO on 36 real `simpleFoam` airfoil cases, then checks each model's lift against CFD. It runs on Colab, with no OpenFOAM install.

![Lift from the GNN and FNO against CFD](img/lift_check.png)

## What it doesn't do yet

- `to_grid` handles 2D meshes only. `to_graph` works in 2D and 3D.
- Decomposed cases must be reconstructed first (`reconstructParMesh`, `reconstructPar`).
- It reads volume fields, and doesn't read surface or point fields into arrays.
- It's been tested on OpenFOAM 10. Other versions use the same file formats but haven't been tested yet.

Found a case it can't read? Please [open an issue](https://github.com/meshram1/foam2ml/issues).
