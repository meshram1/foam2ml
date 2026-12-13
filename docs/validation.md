# Validation

foam2ml computes mesh geometry itself, so the tests compare it to what OpenFOAM reports. Each row below compares against OpenFOAM 10's `writeCellCentres` and `writeCellVolumes` at `writePrecision 17`.

| Mesh | Cells | Type | Worst cell-centre error (relative to domain size) | Worst cell-volume error (relative) |
|---|---:|---|---:|---:|
| `pipeCyclic` | 1,250 | 3D, `blockMesh` | 5.3e-16 | 6.2e-15 |
| `TJunction` | 3,875 | 3D, `blockMesh` | 3.3e-16 | 9.5e-15 |
| `windAroundBuildings` | 185,237 | 3D, `snappyHexMesh` | 6.5e-16 | 6.3e-14 |

The test suite also runs:

- **Geometry checks** on the `cavity`, `pitzDaily` and `airFoil2D` tutorials, and a check that each cell's face-area vectors sum to zero.
- **Format checks:** a case converted to binary by `foamFormatConvert` reads the same as its ASCII version, and real gzipped output from `simpleFoam` reads correctly.
- **Malformed input,** which should raise a clear error rather than return wrong numbers.

Tests that need OpenFOAM skip themselves when it's not sourced, so CI doesn't exercise them. Run them locally:

```bash
source /opt/openfoam10/etc/bashrc
pytest
```

The tests have only been run against OpenFOAM 10. If you use another version, a report of whether they pass would help.
