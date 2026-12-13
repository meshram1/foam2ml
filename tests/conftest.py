import os
import shutil
from pathlib import Path

import pytest

DATA = Path(__file__).parent / "data"


@pytest.fixture
def cavity_dir() -> Path:
    """OpenFOAM's lid-driven cavity (20x20x1 cells), solved to t=0.5.

    0.5/C and 0.5/V are OpenFOAM's own cell centres and volumes (writeCellCentres /
    writeCellVolumes at writePrecision 17), used as ground truth.
    """
    return DATA / "cavity"


def openfoam_available() -> bool:
    """True only in a sourced OpenFOAM environment; binaries alone on PATH are not enough to run them."""
    return bool(os.environ.get("WM_PROJECT_DIR")) and shutil.which("postProcess") is not None \
        and shutil.which("blockMesh") is not None


@pytest.fixture
def cavity_binary_dir() -> Path:
    """The same cavity case, converted by OpenFOAM's foamFormatConvert to writeFormat binary."""
    return DATA / "cavity_binary"
