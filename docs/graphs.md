# Graphs for GNNs

`to_graph` makes each cell a node and each internal face an edge. It works in 2D and 3D.

```python
from foam2ml import to_graph

g = to_graph("cavity", fields=["U", "p"], params={"Re": 10.0})
print(g.x_names)      # ['pos_x', 'pos_y', 'area', 'on_movingWall', 'on_fixedWalls']
print(g.y_names)      # ['U_x', 'U_y', 'p']
print(g.edge_names)   # ['dx', 'dy', 'dist', 'length', 'n_x', 'n_y']

g.column("area")      # look up any node input by name
```

| Attribute | Contents |
|---|---|
| `x` | Inputs: position, cell size (`area` in 2D, `volume` in 3D), and a 0/1 column per boundary patch |
| `y` | Targets: the fields you asked for. On 2D meshes, vectors keep only the in-plane components |
| `edge_index` | `(2, n_edges)`, both directions of each face by default |
| `edge_attr` | Displacement between cell centres, its length, face size, and face normal. Reversed edges have flipped displacement and normal |
| `params` | Case-level values you supply, such as speed or angle |

Values aren't normalised, so that stays your choice. Cell sizes can span several orders of magnitude, and logarithms often help: the [tutorial](https://colab.research.google.com/github/meshram1/foam2ml/blob/main/examples/airfoil_tutorial.ipynb) shows one way to do it.

## Options

```python
to_graph(case, patch_tags="type")      # one column per patch type rather than per patch name
to_graph(case, patch_tags="none")      # no patch columns
to_graph(case, include_volume=False)   # no cell size column
to_graph(case, bidirectional=False)    # one edge per face
to_graph(case.mesh)                    # mesh only, no fields
```

## Using it

```python
from foam2ml import Graph

data = g.to_pyg()         # torch_geometric.data.Data, needs foam2ml[pyg]

g.save("case.npz")        # loads back with NumPy alone
g = Graph.load("case.npz")
```
