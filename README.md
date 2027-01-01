# foam2ml

Turn OpenFOAM cases into machine-learning data: graphs for GNNs, grids for neural operators (FNOs).

It reads OpenFOAM's ASCII, binary and gzipped files directly, with no OpenFOAM install needed. Mesh geometry matches OpenFOAM 10's own output to rounding error, including on a 185k-cell `snappyHexMesh` mesh.

**[Documentation](https://meshram1.github.io/foam2ml/)** | **[Tutorial on Colab](https://colab.research.google.com/github/meshram1/foam2ml/blob/main/examples/airfoil_tutorial.ipynb)**: train a GNN and an FNO on real `simpleFoam` results

## Install

```bash
pip install foam2ml
```

Needs Python 3.9+ and NumPy. Add `[pyg]` for PyTorch Geometric export.

## Read a case

```python
from foam2ml import Case

case = Case("cavity")
U = case.field("U")            # (n_cells, 3), latest time
p = case.field("p", "0.1")
case.mesh.cell_centres         # matches OpenFOAM's own values
```

## Graph

```python
from foam2ml import to_graph

g = to_graph("airFoil2D", fields=["U", "p"])
data = g.to_pyg()              # torch_geometric Data
g.save("case.npz")
```

Cells are nodes, faces are edges. `x` holds position, cell size and boundary-patch tags; `y` holds the fields.
Every column is named. Works in 2D and 3D.

## FNO grid

```python
from foam2ml import Case, patch_bounds, to_grid

case = Case("airFoil2D")
gs = to_grid(case, fields=["U", "p"], shape=(256, 128),
             bounds=patch_bounds(case.mesh, "walls", pad=0.6))
x, y = gs.to_torch()           # (4, 256, 128) inputs, (3, 256, 128) targets
```

Inputs are a fluid mask, signed distance to the walls, and coordinates. Values never cross solid bodies.
`gs.sample(prediction, points)` maps a grid prediction back onto the mesh. 2D meshes only.

## Benchmarks

Compared with converting the case by `foamToVTK` and loading it with NVIDIA's [PhysicsNeMo-Curator](https://github.com/NVIDIA/physicsnemo-curator):

- **Speed:** 2-4x faster from OpenFOAM case to graph on 3D hex meshes of 125,000 to 2 million cells.
- **Accuracy of a trained model:** on 10 airfoil shapes not seen in training, the same MeshGraphNet had 15-33% lower error with foam2ml's graphs (3 seeds). A wall tag added to the other graph by hand gives most of the surface-pressure gain, but little of the velocity gain.

Tables, method and limits are on the [benchmarks page](https://meshram1.github.io/foam2ml/benchmarks/).

## Limits

Decomposed cases must be reconstructed first. Tested on OpenFOAM 10; other versions use the same file formats but haven't been tested yet. [Issues](https://github.com/meshram1/foam2ml/issues) are welcome, especially for cases it can't read.

## License

Apache-2.0. Not approved or endorsed by OpenCFD Ltd, owner of the OPENFOAM® trade mark.
