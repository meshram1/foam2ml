"""Regenerate the tutorial dataset: OpenFOAM's airFoil2D tutorial at many angles of attack.

    source /opt/openfoam10/etc/bashrc
    python examples/airfoil_dataset/generate.py --out airfoil_aoa --jobs 8

Speed is fixed; only the freestream direction changes. Each case is solved with simpleFoam until
its residual controls are met, then only the mesh and the final U and p are kept, in binary.
Cases that do not reach the residual controls within 1000 iterations are dropped.
"""
import argparse
import math
import os
import re
import shutil
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SPEED = 26.0     # m/s, close to the tutorial's own freestream of about 26
ANGLES = [-5 + 0.5 * i for i in range(41)]   # -5 to +15 degrees


def run(cmd: list, cwd: Path) -> None:
    with open(cwd / f"log.{cmd[0]}", "w") as log:
        subprocess.run(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, check=True)


def solve(aoa: float, out: Path, tutorial: Path) -> str:
    case = out / f"aoa_{aoa:+06.2f}"
    shutil.rmtree(case, ignore_errors=True)
    shutil.copytree(tutorial, case)
    u = (SPEED * math.cos(math.radians(aoa)), SPEED * math.sin(math.radians(aoa)), 0.0)
    f = case / "0" / "U"
    text, n = re.subn(r"\(\s*25\.75\s+3\.62\s+0\s*\)", f"({u[0]:.6f} {u[1]:.6f} 0)", f.read_text())
    if not n:
        text, n = re.subn(r"freestreamValue\s+uniform\s*\([^)]*\)", f"freestreamValue uniform ({u[0]:.6f} {u[1]:.6f} 0)", text)
    assert n, "could not find the freestream velocity in 0/U"
    f.write_text(text)

    cd = case / "system" / "controlDict"
    text = cd.read_text()
    text = re.sub(r"^endTime\s+[^;]*;", "endTime 1000;", text, flags=re.M)
    text = re.sub(r"^writeInterval\s+[^;]*;", "writeInterval 1000;", text, flags=re.M)
    text = re.sub(r"^purgeWrite\s+[^;]*;", "purgeWrite 1;", text, flags=re.M)
    text = re.sub(r"^writeFormat\s+[^;]*;", "writeFormat binary;", text, flags=re.M)
    cd.write_text(text)

    run(["simpleFoam"], case)
    run(["foamFormatConvert", "-constant"], case)
    latest = max((d for d in case.iterdir() if re.fullmatch(r"\d+", d.name) and d.name != "0"), key=lambda d: int(d.name))
    keep = case.parent / (case.name + ".keep")
    shutil.rmtree(keep, ignore_errors=True)
    (keep / "constant").mkdir(parents=True)
    shutil.copytree(case / "constant" / "polyMesh", keep / "constant" / "polyMesh")
    (keep / latest.name).mkdir()
    for name in ("U", "p"):
        shutil.copy(latest / name, keep / latest.name / name)
    log = (case / "log.simpleFoam").read_text()
    shutil.rmtree(case)
    keep.rename(case)
    if "SIMPLE solution converged" not in log:
        shutil.rmtree(case)
        return f"{case.name}: DROPPED, not converged in {latest.name} iterations"
    return f"{case.name}: converged in {latest.name} iterations"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("airfoil_aoa"))
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    args = ap.parse_args()
    tutorial = Path(os.environ["FOAM_TUTORIALS"]) / "incompressible" / "simpleFoam" / "airFoil2D"
    args.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.jobs) as ex:
        for line in ex.map(lambda a: solve(a, args.out, tutorial), ANGLES):
            print(line, flush=True)
    archive = args.out.with_name(args.out.name + ".tar.xz")
    with tarfile.open(archive, "w:xz") as tar:
        tar.add(args.out, arcname=args.out.name)
    print(f"{archive}: {archive.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
