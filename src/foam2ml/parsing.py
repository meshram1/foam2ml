"""Readers for OpenFOAM's file formats: ASCII and binary, plain or gzip-compressed.

Covers what foam2ml needs: polyMesh files (points, faces, owner, neighbour, boundary)
and volume field files (internalField plus per-patch boundary values).
"""
from __future__ import annotations

import gzip
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)
_LINE_COMMENT = re.compile(r"//[^\n]*")
_HEADER = re.compile(r"FoamFile\s*\{(.*?)\}", re.S)
_ENTRY = re.compile(r"(\w+)\s+([^;]*);")
_LIST_START = re.compile(r"(\d+)\s*\(")
_BIN_LIST = re.compile(rb"List<(\w+)>\s*(\d+)\s*\(")
_BLOCK = re.compile(r"__foam2ml_block_(\d+)__")
_WIDTH = {"scalar": 1, "label": 1, "vector": 3, "sphericalTensor": 1, "symmTensor": 6, "tensor": 9}


class FoamFormatError(ValueError):
    """Raised when a file is not in a format foam2ml can read."""


def _strip_comments(text: str) -> str:
    return _LINE_COMMENT.sub("", _BLOCK_COMMENT.sub("", text))


def _read_bytes(path: Path) -> bytes:
    """File contents, transparently using `name.gz` when `name` itself is absent."""
    gz = path.with_name(path.name + ".gz")
    if path.is_file():
        data = path.read_bytes()
    elif gz.is_file():
        data = gz.read_bytes()
    else:
        raise FileNotFoundError(path)
    return gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data


def _split_header(data: bytes) -> tuple[dict, bytes]:
    """The FoamFile header entries, and the raw bytes after the header."""
    m = re.search(rb"FoamFile\s*\{(.*?)\}", data[:8192], re.S)
    if not m:
        return {}, data
    text = _strip_comments(m.group(1).decode("latin-1"))
    header = {k: v.strip().strip('"') for k, v in _ENTRY.findall(text)}
    arch = re.search(r'arch\s+"([^"]*)"', text)         # its value contains ';', which _ENTRY would split on
    if arch:
        header["arch"] = arch.group(1)
    return header, data[m.end():]


def _text_body(body: bytes) -> str:
    return _strip_comments(body.decode("latin-1"))


def read_foam_file(path: str | Path) -> tuple[dict, str]:
    """Return (header, body) for a file whose body is text; raw binary lists are not decoded here."""
    header, body = _split_header(_read_bytes(Path(path)))
    return header, _text_body(body)


def _is_binary(header: dict) -> bool:
    return header.get("format", "ascii") == "binary"


def _dtypes(header: dict) -> tuple[np.dtype, np.dtype]:
    """(label, scalar) dtypes from the header's arch entry, e.g. "LSB;label=32;scalar=64"."""
    arch = header.get("arch", "")
    order = ">" if "MSB" in arch else "<"
    label = re.search(r"label=(\d+)", arch)
    scalar = re.search(r"scalar=(\d+)", arch)
    return (np.dtype(f"{order}i{int(label.group(1)) // 8 if label else 4}"),
            np.dtype(f"{order}f{int(scalar.group(1)) // 8 if scalar else 8}"))


def _raw_list(body: bytes, start: int, dtype: np.dtype, width: int, path: Path, what: str) -> tuple[np.ndarray, int]:
    """Decode one binary list "N(<raw bytes>)" at or after start; returns (values, index past ')')."""
    m = re.compile(rb"(\d+)\s*\(").search(body, start)
    if not m:
        raise FoamFormatError(f"{path}: no binary list of {what} found")
    count = int(m.group(1)) * width
    end = m.end() + count * dtype.itemsize
    if end >= len(body) or body[end:end + 1] != b")":
        raise FoamFormatError(f"{path}: binary list of {what} is truncated or has an unexpected word size")
    return np.frombuffer(body, dtype, count, m.end()).astype(np.float64 if dtype.kind == "f" else np.int64), end + 1


def _top_list(body: str, path: Path) -> tuple[int, str]:
    """Count and inner text of the single top-level list that forms a polyMesh file's body."""
    m = _LIST_START.search(body)
    end = body.rfind(")")
    if not m or end < m.end():
        raise FoamFormatError(f"{path}: no top-level list found")
    return int(m.group(1)), body[m.end():end]


def _numbers(text: str, dtype) -> np.ndarray:
    """All numbers in text, ignoring parentheses. Raises ValueError if anything else is present."""
    cleaned = text.replace("(", " ").replace(")", " ")
    if not cleaned.strip():
        return np.empty(0, dtype=dtype)
    # fromstring parses in C; split() would build one Python string per number (gigabytes on large meshes).
    # On bad input NumPy only warns and returns what it read so far, so turn that into an error.
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        try:
            return np.fromstring(cleaned, dtype=dtype, sep=" ")
        except DeprecationWarning as e:
            raise ValueError(f"not numeric: {cleaned.strip()[:60]!r}") from e


def _check(n_expected: int, n_got: int, path: Path, what: str) -> None:
    if n_expected != n_got:
        raise FoamFormatError(f"{path}: header says {n_expected} {what}, read {n_got}")


def read_labels(path: str | Path) -> np.ndarray:
    """A labelList such as owner or neighbour, as an int64 array."""
    path = Path(path)
    header, raw = _split_header(_read_bytes(path))
    if _is_binary(header):
        return _raw_list(raw, 0, _dtypes(header)[0], 1, path, "labels")[0]
    n, inner = _top_list(_text_body(raw), path)
    labels = _numbers(inner, np.int64)
    _check(n, labels.size, path, "labels")
    return labels


def read_points(path: str | Path) -> np.ndarray:
    """A vectorField such as points, as an (N, 3) float64 array."""
    path = Path(path)
    header, raw = _split_header(_read_bytes(path))
    if _is_binary(header):
        return _raw_list(raw, 0, _dtypes(header)[1], 3, path, "points")[0].reshape(-1, 3)
    n, inner = _top_list(_text_body(raw), path)
    pts = _numbers(inner, np.float64)
    if pts.size % 3:
        raise FoamFormatError(f"{path}: {pts.size} values is not a multiple of 3")
    pts = pts.reshape(-1, 3)
    _check(n, len(pts), path, "points")
    return pts


def read_faces(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Faces in CSR form: (offsets, point_ids), so face i is point_ids[offsets[i]:offsets[i+1]].

    Handles both the classic faceList ("4(0 1 22 21)") and faceCompactList (offsets list + labels list).
    """
    path = Path(path)
    header, raw = _split_header(_read_bytes(path))
    if _is_binary(header):
        if header.get("class") != "faceCompactList":
            raise FoamFormatError(f"{path}: binary faces must be a faceCompactList, got {header.get('class')!r}")
        label = _dtypes(header)[0]
        offsets, end = _raw_list(raw, 0, label, 1, path, "face offsets")
        ids, _ = _raw_list(raw, end, label, 1, path, "face point labels")
        return offsets, ids
    body = _text_body(raw)
    if header.get("class") == "faceCompactList":
        first = _LIST_START.search(body)
        close = body.index(")", first.end())
        offsets = _numbers(body[first.end():close], np.int64)
        _check(int(first.group(1)), offsets.size, path, "offsets")
        second = _LIST_START.search(body, close + 1)
        ids = _numbers(body[second.end():body.rfind(")")], np.int64)
        _check(int(second.group(1)), ids.size, path, "point labels")
        return offsets, ids
    n, inner = _top_list(body, path)
    # Mark each "(" with -1, so "4(0 1 22 21)" becomes 4 -1 0 1 22 21: the value before a mark is a face size.
    values = _numbers(inner.replace("(", " -1 "), np.int64)
    marks = np.nonzero(values == -1)[0]
    _check(n, len(marks), path, "faces")
    if n == 0:
        return np.zeros(1, dtype=np.int64), np.empty(0, dtype=np.int64)
    sizes = values[marks - 1]
    if marks[0] != 1 or not np.array_equal(sizes, np.diff(marks, append=values.size + 1) - 2):
        raise FoamFormatError(f"{path}: a face size does not match its number of points")
    is_point = np.ones(values.size, dtype=bool)
    is_point[marks] = False
    is_point[marks - 1] = False
    ids = values[is_point]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    return offsets, ids


@dataclass(frozen=True)
class Patch:
    """One boundary patch: faces start_face .. start_face + n_faces - 1."""

    name: str
    type: str
    n_faces: int
    start_face: int
    extra: dict = field(default_factory=dict)

    @property
    def face_slice(self) -> slice:
        return slice(self.start_face, self.start_face + self.n_faces)


def read_boundary(path: str | Path) -> list[Patch]:
    """The polyMesh boundary file, as a list of Patch in file order."""
    path = Path(path)
    _, body = read_foam_file(path)
    n, inner = _top_list(body, path)
    patches = []
    for name, block in re.findall(r"([^\s{}();]+)\s*\{([^}]*)\}", inner):
        entries = {k: v.strip() for k, v in _ENTRY.findall(block)}
        patches.append(Patch(
            name=name,
            type=entries.pop("type"),
            n_faces=int(entries.pop("nFaces")),
            start_face=int(entries.pop("startFace")),
            extra=entries,
        ))
    _check(n, len(patches), path, "patches")
    return patches


def _parse_value(text: str, path: Path, what: str, blocks: list | None = None):
    """Parse 'uniform X' or 'nonuniform List<T> N(...)'. Returns a float, a (3,) array, or an array."""
    text = text.strip()
    if text.startswith("uniform"):
        try:
            v = _numbers(text[len("uniform"):], np.float64)
        except ValueError:
            raise FoamFormatError(f"{path}: {what} is not numeric ({text[:60]!r}); macros and tables are only "
                                  "resolved once OpenFOAM has written the field to a time directory") from None
        return float(v[0]) if v.size == 1 else v
    if re.fullmatch(r"nonuniform\s+0\s*\(\s*\)", text):
        return np.empty(0)
    block = _BLOCK.search(text)
    if block:
        return blocks[int(block.group(1))]
    m = re.match(r"nonuniform\s+List<(\w+)>\s*(\d+)\s*([({])", text)
    if not m:
        raise FoamFormatError(f"{path}: cannot parse {what}: {text[:60]!r}")
    kind, n = m.group(1), int(m.group(2))
    width = _WIDTH.get(kind)
    if width is None:
        raise FoamFormatError(f"{path}: unsupported list type List<{kind}> in {what}")
    if m.group(3) == "{":                                # compact form for repeated values: N{value}
        one = _numbers(text[m.end():text.rfind("}")], np.float64)
        _check(width, one.size, path, f"values in {what}")
        return np.full(n, one[0]) if width == 1 else np.tile(one, (n, 1))
    vals = _numbers(text[m.end():text.rfind(")")], np.float64)
    _check(n * width, vals.size, path, f"values in {what}")
    return vals if width == 1 else vals.reshape(n, width)


def _extract_binary_lists(body: bytes, header: dict, path: Path) -> tuple[str, list]:
    """Decode every raw "List<T> N(...)" and leave a text placeholder, so what remains parses as text."""
    label, scalar = _dtypes(header)
    parts, blocks, pos = [], [], 0
    search_from = 0
    while True:
        m = _BIN_LIST.search(body, search_from)
        if not m:
            parts.append(body[pos:])
            break
        kind = m.group(1).decode()
        width = _WIDTH.get(kind)
        if width is None:                                # e.g. List<word>, which is text even in binary files
            search_from = m.end()
            continue
        values, end = _raw_list(body, m.start(2), label if kind == "label" else scalar, width, path, f"List<{kind}>")
        blocks.append(values if width == 1 else values.reshape(-1, width))
        parts += [body[pos:m.start()], b"List<%s> __foam2ml_block_%d__" % (m.group(1), len(blocks) - 1)]
        pos = search_from = end
    return b"".join(parts).decode("latin-1"), blocks


@dataclass
class FieldData:
    """A volume field: internal cell values plus boundary patch definitions."""

    name: str
    field_class: str
    internal: float | np.ndarray
    boundary: dict[str, dict]
    internal_uniform: bool = False   # True when the file says "internalField uniform ..."


def read_field(path: str | Path) -> FieldData:
    """A volScalarField / volVectorField file (internalField and boundaryField)."""
    path = Path(path)
    header, raw = _split_header(_read_bytes(path))
    blocks: list = []
    if _is_binary(header):
        text, blocks = _extract_binary_lists(raw, header, path)
        body = _strip_comments(text)
    else:
        body = _text_body(raw)
    m = re.search(r"internalField\s+", body)
    if not m:
        raise FoamFormatError(f"{path}: no internalField")
    end = body.index(";", m.end())
    internal_text = body[m.end():end]
    internal = _parse_value(internal_text, path, "internalField", blocks)

    boundary = {}
    bm = re.search(r"boundaryField\s*\{", body)
    if bm:
        for name, block in re.findall(r"([^\s{};]+)\s*\{([^{}]*)\}", body[bm.end():]):
            entry = {"type": (re.search(r"type\s+(\w+)\s*;", block) or [None, None])[1]}
            vm = re.search(r"\bvalue\s+((?:non)?uniform[^;]*);", block)
            if vm:
                try:
                    entry["value"] = _parse_value(vm.group(1), path, f"value on patch {name}", blocks)
                except FoamFormatError:                  # a macro or table: internal values are still usable
                    pass
            boundary[name.strip('"')] = entry
    return FieldData(name=header.get("object", path.name), field_class=header.get("class", ""),
                     internal=internal, boundary=boundary,
                     internal_uniform=internal_text.lstrip().startswith("uniform"))
