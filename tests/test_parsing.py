import gzip
import shutil

import numpy as np
import pytest

from foam2ml import Case, Mesh, parsing
from foam2ml.parsing import (FoamFormatError, read_boundary, read_faces, read_field, read_labels,
                             read_points)

HEADER = """FoamFile
{{
    format      {fmt};
    class       {cls};
    object      {obj};
}}
// * * comment * * //
"""


def write(tmp_path, name, cls, body, fmt="ascii"):
    p = tmp_path / name
    p.write_text(HEADER.format(fmt=fmt, cls=cls, obj=name) + body)
    return p


def test_polymesh_files(cavity_dir):
    poly = cavity_dir / "constant" / "polyMesh"
    assert read_points(poly / "points").shape == (882, 3)
    assert read_labels(poly / "owner").shape == (1640,)
    assert read_labels(poly / "neighbour").shape == (760,)
    offsets, ids = read_faces(poly / "faces")
    assert offsets.shape == (1641,) and offsets[-1] == ids.size == 1640 * 4


def test_boundary(cavity_dir):
    patches = read_boundary(cavity_dir / "constant" / "polyMesh" / "boundary")
    assert [(p.name, p.type) for p in patches] == [
        ("movingWall", "wall"), ("fixedWalls", "wall"), ("frontAndBack", "empty")]
    assert patches[0].start_face == 760
    assert patches[-1].start_face + patches[-1].n_faces == 1640


def test_classic_and_compact_faces_agree(tmp_path):
    classic = write(tmp_path, "faces", "faceList", "3\n(\n4(0 1 2 3)\n3(3 2 4)\n4(1 5 6 2)\n)\n")
    compact = write(tmp_path, "facesCompact", "faceCompactList",
                    "4\n(\n0 4 7 11\n)\n11\n(\n0 1 2 3 3 2 4 1 5 6 2\n)\n")
    for off_ids_a, off_ids_b in zip(read_faces(classic), read_faces(compact)):
        np.testing.assert_array_equal(off_ids_a, off_ids_b)


def test_truncated_binary_is_a_clear_error(tmp_path):
    p = write(tmp_path, "owner", "labelList", "2\n(\x00\x01)\n", fmt="binary")
    with pytest.raises(FoamFormatError, match="truncated"):
        read_labels(p)


def test_count_mismatch_is_caught(tmp_path):
    p = write(tmp_path, "owner", "labelList", "3\n(\n0 1\n)\n")
    with pytest.raises(FoamFormatError, match="header says 3"):
        read_labels(p)


def test_fields_uniform_and_nonuniform(cavity_dir):
    U0 = read_field(cavity_dir / "0" / "U")
    assert np.allclose(U0.internal, [0, 0, 0])
    assert U0.boundary["movingWall"]["type"] == "fixedValue"
    assert np.allclose(U0.boundary["movingWall"]["value"], [1, 0, 0])
    assert U0.boundary["frontAndBack"] == {"type": "empty"}

    U = read_field(cavity_dir / "0.5" / "U")
    assert U.field_class == "volVectorField" and U.internal.shape == (400, 3)
    p = read_field(cavity_dir / "0.5" / "p")
    assert p.internal.shape == (400,)


def test_nonuniform_boundary_value(tmp_path):
    body = """dimensions [0 1 -1 0 0 0 0];
internalField   nonuniform List<scalar> 3(1.5 2.5 -3e-2);
boundaryField
{
    inlet  { type fixedValue; value nonuniform List<vector> 2((1 0 0) (2 0 0)); }
    outlet { type zeroGradient; }
}
"""
    f = read_field(write(tmp_path, "T", "volScalarField", body))
    np.testing.assert_allclose(f.internal, [1.5, 2.5, -0.03])
    np.testing.assert_allclose(f.boundary["inlet"]["value"], [[1, 0, 0], [2, 0, 0]])
    assert f.boundary["outlet"] == {"type": "zeroGradient"}


# ---- binary and compressed files: written by OpenFOAM itself (foamFormatConvert) ------------

def test_binary_mesh_matches_ascii(cavity_dir, cavity_binary_dir):
    a, b = Mesh.read(cavity_dir), Mesh.read(cavity_binary_dir)
    np.testing.assert_array_equal(a.points, b.points)
    np.testing.assert_array_equal(a.face_offsets, b.face_offsets)
    np.testing.assert_array_equal(a.face_points, b.face_points)
    np.testing.assert_array_equal(a.owner, b.owner)
    np.testing.assert_array_equal(a.neighbour, b.neighbour)
    assert [p.name for p in a.patches] == [p.name for p in b.patches]


@pytest.mark.parametrize("name", ["U", "p"])
def test_binary_field_matches_ascii(cavity_dir, cavity_binary_dir, name):
    a, b = Case(cavity_dir), Case(cavity_binary_dir)
    # The ASCII reference has fewer printed digits than the binary doubles hold.
    np.testing.assert_allclose(a.field(name, "0.5"), b.field(name, "0.5"), rtol=1e-4, atol=1e-8)
    assert a.read(name, "0.5").boundary.keys() == b.read(name, "0.5").boundary.keys()


@pytest.mark.parametrize("source", ["cavity", "cavity_binary"])
def test_gzip_is_transparent(tmp_path, request, source):
    src = request.getfixturevalue("cavity_dir" if source == "cavity" else "cavity_binary_dir")
    case_dir = tmp_path / source
    shutil.copytree(src, case_dir)
    for f in [*(case_dir / "constant" / "polyMesh").iterdir(), *(case_dir / "0.5").iterdir()]:
        if f.name != "boundary":                        # OpenFOAM never compresses boundary
            (f.parent / (f.name + ".gz")).write_bytes(gzip.compress(f.read_bytes()))
            f.unlink()
    plain, gz = Case(src), Case(case_dir)
    assert "U" in gz.field_names("0.5")
    np.testing.assert_array_equal(plain.mesh.cell_centres, gz.mesh.cell_centres)
    np.testing.assert_array_equal(plain.field("U", "0.5"), gz.field("U", "0.5"))


def test_binary_honours_arch_word_sizes(tmp_path):
    """Single-precision scalars and 64-bit labels, as declared in the header's arch entry."""
    head = 'FoamFile\n{\n format binary;\n arch "LSB;label=64;scalar=32";\n class %s;\n object x;\n}\n'
    pts = tmp_path / "points"
    values = np.array([[0, 1, 2], [3, 4, 5]], dtype="<f4")
    pts.write_bytes((head % "vectorField").encode() + b"2\n(" + values.tobytes() + b")\n")
    np.testing.assert_array_equal(read_points(pts), values)
    labels = tmp_path / "owner"
    labels.write_bytes((head % "labelList").encode() + b"3\n(" + np.array([7, 8, 9], "<i8").tobytes() + b")\n")
    np.testing.assert_array_equal(read_labels(labels), [7, 8, 9])


def test_binary_wrong_word_size_is_an_error_not_garbage(tmp_path):
    f = tmp_path / "owner"
    f.write_bytes(b"FoamFile\n{\n format binary;\n class labelList;\n object owner;\n}\n"
                  b"3\n(" + np.array([1, 2, 3], "<i8").tobytes() + b")\n")   # 64-bit data, no arch entry
    with pytest.raises(FoamFormatError, match="word size"):
        read_labels(f)


def test_binary_list_bytes_cannot_confuse_the_parser(tmp_path):
    """Raw doubles can contain any byte, including ';', '}' and '//'."""
    tricky = np.frombuffer(b";;;;}}}}" + b"////{{{{" + b"))))((((", dtype="<f8")
    f = tmp_path / "p"
    f.write_bytes(b"FoamFile\n{\n format binary;\n class volScalarField;\n object p;\n}\n"
                  b"internalField nonuniform List<scalar> 3(" + tricky.tobytes() + b");\n"
                  b"boundaryField\n{\n wall\n {\n type fixedValue;\n value nonuniform List<scalar> 3("
                  + tricky.tobytes() + b");\n }\n}\n")
    data = read_field(f)
    np.testing.assert_array_equal(data.internal, tricky)
    np.testing.assert_array_equal(data.boundary["wall"]["value"], tricky)


# ---- forms that real cases contain ------------------------------------------------------------

def test_patch_names_with_punctuation(tmp_path):
    f = tmp_path / "boundary"
    f.write_text("""FoamFile { format ascii; class polyBoundaryMesh; object boundary; }
2
(
    inlet-1 { type patch; nFaces 2; startFace 10; }
    motorBike_frt-fairing:001%1 { type wall; inGroups List<word> 1(wall); nFaces 3; startFace 12; }
)
""")
    assert [p.name for p in read_boundary(f)] == ["inlet-1", "motorBike_frt-fairing:001%1"]


def _field_file(tmp_path, internal, boundary=""):
    f = tmp_path / "p"
    f.write_text("FoamFile { format ascii; class volScalarField; object p; }\n"
                 f"internalField {internal};\nboundaryField\n{{\n{boundary}\n}}\n")
    return f


def test_compact_uniform_list(tmp_path):
    data = read_field(_field_file(tmp_path, "nonuniform List<scalar> 4{0.5}"))
    np.testing.assert_array_equal(data.internal, [0.5] * 4)


def test_empty_patch_values(tmp_path):
    data = read_field(_field_file(tmp_path, "uniform 0", "a { type fixedValue; value nonuniform 0(); }\n"
                                  "b { type fixedValue; value nonuniform List<scalar> 0(); }"))
    assert data.boundary["a"]["value"].size == 0 and data.boundary["b"]["value"].size == 0


def test_macro_on_a_patch_does_not_hide_the_internal_field(tmp_path):
    data = read_field(_field_file(tmp_path, "uniform 1", "inlet { type fixedValue; value uniform $flow; }"))
    assert data.internal == 1.0 and "value" not in data.boundary["inlet"]


def test_macro_in_internal_field_is_a_clear_error(tmp_path):
    with pytest.raises(FoamFormatError, match="macros"):
        read_field(_field_file(tmp_path, "uniform $flow"))


def test_decomposed_case_gets_a_hint(tmp_path):
    (tmp_path / "processor0").mkdir()
    with pytest.raises(FileNotFoundError, match="reconstructPar"):
        Case(tmp_path)


def _write_faces(path, body):
    path.write_text("FoamFile\n{\n    format ascii;\n    class faceList;\n    object faces;\n}\n" + body)
    return path


def test_faces_of_mixed_sizes(tmp_path):
    f = _write_faces(tmp_path / "faces", "3\n(\n3(0 1 2)\n5(4 3 2 1 0)\n4 (7 6\n 5 4)\n)\n// ***** //\n")
    offsets, ids = parsing.read_faces(f)
    assert offsets.tolist() == [0, 3, 8, 12]
    assert ids.tolist() == [0, 1, 2, 4, 3, 2, 1, 0, 7, 6, 5, 4]


@pytest.mark.parametrize("body", [
    "2\n(\n4(0 1 2)\n4(0 1 2 3)\n)\n",         # wrong face size
    "2\n(\n4(0 1 2 3)\n3(0 1 2 3)\n)\n",       # wrong size on the last face
    "3\n(\n3(0 1 2)\n3(1 2 3)\n)\n",           # wrong face count
])
def test_malformed_faces_are_rejected(tmp_path, body):
    with pytest.raises(parsing.FoamFormatError):
        parsing.read_faces(_write_faces(tmp_path / "faces", body))


@pytest.mark.parametrize("text", ["1 2 x", "x", "1 2 $value"])
def test_non_numeric_text_is_rejected(text):
    with pytest.raises(ValueError):
        parsing._numbers(text, np.float64)


def test_numbers_special_values():
    np.testing.assert_array_equal(parsing._numbers("(1e-3 -2.5 nan inf -inf)", np.float64),
                                  [1e-3, -2.5, np.nan, np.inf, -np.inf])
