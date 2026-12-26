import os
import re
import shutil
import subprocess

import numpy as np
import pytest

from foam2ml import Case, FoamFormatError, Mesh
from foam2ml.parsing import read_field

from .conftest import openfoam_available


def test_cavity_sizes(cavity_dir):
    mesh = Mesh.read(cavity_dir)
    # from the polyMesh header note: nPoints: 882 nCells: 400 nFaces: 1640 nInternalFaces: 760
    assert (mesh.n_points, mesh.n_cells, mesh.n_faces, mesh.n_internal_faces) == (882, 400, 1640, 760)
    assert mesh.is_2d and mesh.normal_axis == 2


def test_geometry_matches_openfoam(cavity_dir):
    mesh = Mesh.read(cavity_dir)
    C = read_field(cavity_dir / "0.5" / "C").internal
    V = read_field(cavity_dir / "0.5" / "V").internal
    np.testing.assert_allclose(mesh.cell_centres, C, rtol=0, atol=1e-15)
    np.testing.assert_allclose(mesh.cell_volumes, V, rtol=1e-12)
    assert mesh.cell_volumes.sum() == pytest.approx(0.1 * 0.1 * 0.01, rel=1e-12)


def test_cells_are_closed(cavity_dir):
    """Divergence theorem: each cell's outward face-area vectors sum to zero."""
    mesh = Mesh.read(cavity_dir)
    closure = np.zeros((mesh.n_cells, 3))
    np.add.at(closure, mesh.owner, mesh.face_areas)
    np.add.at(closure, mesh.neighbour, -mesh.face_areas[: mesh.n_internal_faces])
    assert np.abs(closure).max() < 1e-18


def test_adjacency(cavity_dir):
    mesh = Mesh.read(cavity_dir)
    edges = mesh.cell_adjacency()
    assert edges.shape == (2, 760)
    assert (edges[0] < edges[1]).all()                      # OpenFOAM's owner < neighbour ordering
    degree = np.bincount(edges.ravel(), minlength=mesh.n_cells)
    assert degree.min() == 2 and degree.max() == 4          # corner cells have 2 in-plane neighbours


def test_case_fields(cavity_dir):
    case = Case(cavity_dir)
    assert case.times() == ["0", "0.5"] and case.latest_time == "0.5"
    assert case.field("U").shape == (400, 3)
    assert case.field("p").shape == (400,)
    np.testing.assert_array_equal(case.field("U", "0"), np.zeros((400, 3)))   # uniform expanded
    assert set(case.mesh.patch_cells("movingWall")) == set(range(380, 400))


# ---- live comparison against OpenFOAM on harder meshes (skipped without OpenFOAM) -----------

TUTORIALS = f"{os.environ.get('FOAM_TUTORIALS', '/opt/openfoam10/tutorials')}/incompressible/simpleFoam"


def _run(cmd, cwd):
    subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True)


@pytest.mark.skipif(not openfoam_available(), reason="OpenFOAM not installed")
@pytest.mark.parametrize("tutorial,needs_blockmesh", [("pitzDaily", True), ("airFoil2D", False)])
def test_geometry_matches_openfoam_live(tmp_path, tutorial, needs_blockmesh):
    """Graded (pitzDaily) and curved, strongly stretched (airFoil2D) meshes, where a naive
    vertex-average cell centre would be visibly wrong."""
    src = f"{TUTORIALS}/{tutorial}"
    if not shutil.os.path.isdir(src):
        pytest.skip(f"{src} not found")
    case_dir = tmp_path / tutorial
    shutil.copytree(src, case_dir)
    cd = case_dir / "system" / "controlDict"
    cd.write_text(cd.read_text().replace("writePrecision  6;", "writePrecision  17;")
                  .replace("writePrecision 6;", "writePrecision 17;"))
    if needs_blockmesh:
        _run(["blockMesh"], case_dir)
    _run(["postProcess", "-func", "writeCellCentres", "-time", "0"], case_dir)
    _run(["postProcess", "-func", "writeCellVolumes", "-time", "0"], case_dir)

    mesh = Mesh.read(case_dir)
    C = read_field(case_dir / "0" / "C").internal
    V = read_field(case_dir / "0" / "V").internal
    scale = np.ptp(mesh.points, axis=0).max()
    np.testing.assert_allclose(mesh.cell_centres, C, rtol=0, atol=1e-12 * scale)
    np.testing.assert_allclose(mesh.cell_volumes, V, rtol=1e-9)


def _set_write_options(case_dir, **options):
    """Replace (or add) top-level controlDict entries such as writeFormat."""
    cd = case_dir / "system" / "controlDict"
    text = cd.read_text()
    for key, value in options.items():
        text, n = re.subn(rf"^{key}\s+[^;]*;", f"{key} {value};", text, flags=re.M)
        if not n:
            text += f"\n{key} {value};\n"
    cd.write_text(text)


@pytest.mark.skipif(not openfoam_available(), reason="OpenFOAM not installed")
@pytest.mark.parametrize("write_format,compression,suffix", [("binary", "off", ""), ("ascii", "on", ".gz")])
def test_write_formats_from_openfoam_live(tmp_path, write_format, compression, suffix):
    """A case OpenFOAM itself solved and rewrote. (OpenFOAM refuses compressed binary, so that
    combination is only covered by test_gzip_is_transparent.)"""
    src = f"{TUTORIALS}/pitzDaily"
    if not shutil.os.path.isdir(src):
        pytest.skip(f"{src} not found")
    case_dir = tmp_path / "pitzDaily"
    shutil.copytree(src, case_dir)
    _set_write_options(case_dir, writeFormat=write_format, writeCompression=compression, writePrecision=17,
                       endTime=2, writeInterval=2)
    _run(["blockMesh"], case_dir)
    _run(["simpleFoam"], case_dir)
    _run(["foamFormatConvert", "-constant", "-latestTime"], case_dir)
    _run(["postProcess", "-func", "writeCellCentres", "-latestTime"], case_dir)
    assert (case_dir / "constant" / "polyMesh" / f"points{suffix}").is_file()
    assert (case_dir / "2" / f"U{suffix}").is_file()

    case = Case(case_dir)
    assert "U" in case.field_names()
    assert case.field("U").shape == (case.mesh.n_cells, 3)
    np.testing.assert_allclose(case.mesh.cell_centres, case.field("C"), rtol=0, atol=1e-12)


def test_warped_face_uses_projected_area_weights():
    """Hand-checked against OpenFOAM's primitiveMeshFaceCentresAndAreas on a non-planar quad."""
    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0.5], [0, 1, 0.0]], dtype=float)
    mesh = Mesh(points=pts, face_offsets=np.array([0, 4]), face_points=np.arange(4),
                owner=np.array([0]), neighbour=np.empty(0, dtype=np.int64), patches=[])
    avg = pts.mean(axis=0)
    nxt = np.roll(pts, -1, axis=0)
    n = np.cross(nxt - pts, avg - pts)
    unit = n.sum(axis=0) / np.linalg.norm(n.sum(axis=0))
    weights = n @ unit
    expected = (weights[:, None] * (pts + nxt + avg)).sum(axis=0) / (3 * weights.sum())
    magnitude_weighted = (np.linalg.norm(n, axis=1)[:, None] * (pts + nxt + avg)).sum(axis=0) / (3 * np.linalg.norm(n, axis=1).sum())
    np.testing.assert_allclose(mesh.face_centres[0], expected, rtol=1e-14)
    assert np.abs(expected - magnitude_weighted).max() > 1e-4      # the test would catch the old weighting


# ---- field shapes follow the field class, not the number of values ---------------------------

def _case_with_field(tmp_path, cavity_dir, cls, internal):
    import shutil
    case = tmp_path / "case"
    shutil.copytree(cavity_dir, case)
    (case / "0.5" / "T").write_text(f"FoamFile {{ format ascii; class {cls}; object T; }}\n"
                                    f"internalField {internal};\nboundaryField\n{{\n}}\n")
    return Case(case)


def test_too_few_values_is_an_error(tmp_path, cavity_dir):
    case = _case_with_field(tmp_path, cavity_dir, "volScalarField", "nonuniform List<scalar> 2(1 2)")
    with pytest.raises(FoamFormatError, match="2 values"):
        case.field("T")


def test_vector_values_in_a_scalar_field_is_an_error(tmp_path, cavity_dir):
    case = _case_with_field(tmp_path, cavity_dir, "volScalarField", "uniform (1 0 0)")
    with pytest.raises(FoamFormatError, match="expected 1"):
        case.field("T")


def test_uniform_vector_on_a_three_cell_mesh(tmp_path, cavity_dir):
    case = _case_with_field(tmp_path, cavity_dir, "volVectorField", "uniform (1 2 3)")
    case.mesh.__dict__["n_cells"] = 3                       # the cell count that used to be ambiguous
    np.testing.assert_array_equal(case.field("T"), [[1, 2, 3]] * 3)


def test_uniform_tensor_and_scalar_expand(tmp_path, cavity_dir):
    case = _case_with_field(tmp_path, cavity_dir, "volSymmTensorField", "uniform (1 0 0 1 0 1)")
    assert case.field("T").shape == (400, 6)
    case = _case_with_field(tmp_path / "s", cavity_dir, "volScalarField", "uniform 2.5")
    np.testing.assert_array_equal(case.field("T"), np.full(400, 2.5))


def test_face_field_is_not_returned_as_a_cell_field(tmp_path, cavity_dir):
    case = _case_with_field(tmp_path, cavity_dir, "surfaceScalarField", "nonuniform List<scalar> 3(1 2 3)")
    with pytest.raises(FoamFormatError, match="faces or points"):
        case.field("T")
    assert case.read("T").internal.shape == (3,)              # the raw values are still readable
