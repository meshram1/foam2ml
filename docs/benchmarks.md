# Benchmarks

foam2ml is compared here with another way to get a graph from an OpenFOAM case: convert it with `foamToVTK`, then load the VTK file with NVIDIA's [PhysicsNeMo-Curator](https://github.com/NVIDIA/physicsnemo-curator). Curator's `VTKSource` was used with `point_source="cell_centroids"` and `manifold_dim=1`, which makes cells the nodes and shared faces the edges, as in foam2ml.

Everything ran on one laptop (RTX 4050, WSL2) with OpenFOAM 10.

## Speed

Time from a solved OpenFOAM case to a graph in memory. The Curator time includes `foamToVTK`. Median of 3 runs.

| Case | Cells | foamToVTK + Curator | foam2ml | Speedup |
|---|---|---|---|---|
| 3D cavity, hex | 125,000 | 2.7 s | 0.7 s | 3.9x |
| 3D cavity, hex | 512,000 | 9.4 s | 3.3 s | 2.8x |
| 3D cavity, hex | 1,000,000 | 17.9 s | 6.7 s | 2.7x |
| 3D cavity, hex | 1,953,125 | 35.4 s | 15.7 s | 2.2x |
| DrivAer car, `snappyHexMesh` | 440,046 | 7.7 s (`-poly`), 11.4 s (default) | 1.8 s | 4.2x, 6.2x |

- The cavity files are ASCII and the car files are binary, so compare the two routes within a row, not one row with another.
- On the cavity meshes, both routes give the same number of nodes and edges.
- On the car, foam2ml's nodes and edges match OpenFOAM's cells and internal faces exactly. By default, `foamToVTK` splits polyhedral cells, so that graph has 851,732 nodes for 440,046 cells; `-poly` keeps them whole.
- At 2 million cells, foam2ml's peak memory is slightly higher (2.0 GB against 1.7 GB). On the smaller meshes it is lower.
- If you only need cell centres and fields, without edges, Curator's Rust reader for `.vtu` files is faster than foam2ml.

The car is OpenFOAM's `drivaerFastback` tutorial, not the DrivAerNet dataset.

## Does the extra information help a model?

foam2ml's graphs also carry cell size, boundary-patch tags, face length and face direction. To see whether these help, the same PhysicsNeMo `MeshGraphNet` was trained on three versions of the same graphs:

- **Curator:** cell position and angle of attack, with edge vector and distance.
- **Curator + wall tag:** the same, plus one input that marks cells touching the airfoil.
- **foam2ml:** everything `to_graph` returns, plus angle of attack.

**Data:** 80 `simpleFoam` cases (Spalart-Allmaras, Re 2.6 million) from 40 NACA 4-digit shapes at 2 angles each, every shape with its own mesh of 6,424 to 8,500 cells. The model trains on 30 shapes and is tested on the other 10.

Mean relative L2 error on the 10 unseen shapes, averaged over 3 seeds (lower is better):

| | Curator | Curator + wall tag | foam2ml | foam2ml vs Curator |
|---|---|---|---|---|
| Pressure on the airfoil surface | 0.185 | 0.142 | **0.124** | -33% |
| Pressure, whole field | 0.166 | 0.153 | **0.129** | -22% |
| U_y | 0.172 | 0.167 | **0.125** | -27% |
| U_x | 0.223 | 0.221 | **0.190** | -15% |

- Every foam2ml run beat every plain Curator run on all four measures.
- **Surface pressure:** the wall tag alone gives about 70% of the gain. The runs with a wall tag (0.120 to 0.168) and with foam2ml (0.117 to 0.135) overlap, so the remaining difference is not settled.
- **Velocity and whole-field pressure:** the wall tag gives about 5-35% of the gain, and every foam2ml run beat every wall-tag run.
- Training took the same time for all three.

### Limits of this test

- Three seeds, one model and one family of shapes at one flow speed. The test shapes are new, but inside the training range of camber and thickness.
- Settings were not tuned for any version.
- Errors are measured against OpenFOAM, not experiments, and are still too large for design work.
- It does not show which of the other inputs matters most.
