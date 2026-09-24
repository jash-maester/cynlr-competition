"""Idempotent extraction pipeline: zip -> nipkg -> exe -> LVzp -> VIs -> XML.

Usage:  uv run python re/tools/extract.py [--zip Chasing_the_Dot_pkg.zip] [--out re/extracted]

Outputs (all under --out, gitignored):
  app/                 ProgramFiles/Chase_the_Dot (exe, ini, data/aaa, data/bbb)
  Cy_RL_PS_LVzp.bin    descrambled zip of the VI hierarchy
  vis/                 VIs/CTLs of interest + pylabview XML dumps (BDHb/FPHb/DFDS...)
"""
from __future__ import annotations

import argparse
import io
import os
import struct
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYLABVIEW = HERE / "pylabview_src"
INTEREST = ("Mouse Pointer", "B-Spline", "Ramp Pattern", "Interpolate", "Notification_1_0")


def ar_members(data: bytes) -> dict[str, bytes]:
    """Minimal GNU ar reader (nipkg is a Debian-style ar archive)."""
    assert data[:8] == b"!<arch>\n", "not an ar archive"
    pos, out = 8, {}
    while pos + 60 <= len(data):
        hdr = data[pos : pos + 60]
        name = hdr[:16].decode().strip().rstrip("/")
        size = int(hdr[48:58].decode().strip())
        body = data[pos + 60 : pos + 60 + size]
        out[name] = body
        pos += 60 + size + (size & 1)
    return out


def carve_rsrc(exe: bytes) -> bytes:
    """Return the LVAR RSRC container embedded in the exe (header + data + info map)."""
    base = exe.find(b"RSRC\r\n\x00\x03LVAR")
    assert base >= 0, "no LVAR container in exe"
    _, _, _, _, info_off, info_sz, _, _ = struct.unpack(">6sH4s4sIIII", exe[base : base + 32])
    return exe[base : base + info_off + info_sz]


def run_pylabview(src: Path, xml: Path) -> None:
    env = dict(os.environ, PYTHONPATH=str(PYLABVIEW))
    subprocess.run(
        [sys.executable, "-W", "ignore", str(PYLABVIEW / "pylabview" / "readRSRC.py"), "-x", "-i", str(src), "-m", str(xml)],
        env=env,
        cwd=xml.parent,
        check=False,
        capture_output=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="Chasing_the_Dot_pkg.zip")
    ap.add_argument("--out", default="re/extracted")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. zip -> nipkg
    with zipfile.ZipFile(a.zip) as z:
        nipkg = next(n for n in z.namelist() if "dotchasingproblem_" in n and n.endswith(".nipkg"))
        pkg = z.read(nipkg)
    members = ar_members(pkg)
    (out / "control.txt").write_bytes(members["control.tar.gz"])

    # 2. nipkg -> ProgramFiles
    with tarfile.open(fileobj=io.BytesIO(members["data.tar.gz"]), mode="r:gz") as t:
        for m in t.getmembers():
            if m.isfile() and "Chase_the_Dot/" in m.name:
                rel = m.name.split("Chase_the_Dot/", 1)[1]
                dst = out / "app" / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(t.extractfile(m).read())

    # 3. exe -> LVAR container -> LVzp zip (pylabview descrambles the XOR coding)
    exe = (out / "app" / "Cy_RL_PS.exe").read_bytes()
    llb = out / "Cy_RL_PS.llb"
    llb.write_bytes(carve_rsrc(exe))
    run_pylabview(llb, out / "Cy_RL_PS.xml")
    lvzp = out / "Cy_RL_PS_LVzp.bin"
    assert lvzp.exists(), "pylabview did not produce the LVzp zip"

    # 4. LVzp -> VIs of interest -> XML
    vis = out / "vis"
    vis.mkdir(exist_ok=True)
    with zipfile.ZipFile(lvzp) as z:
        for info in z.infolist():
            if any(k in info.filename for k in INTEREST):
                name = Path(info.filename).name.replace("~", "").replace(" ", "_")
                (vis / name).write_bytes(z.read(info))
    for f in sorted(vis.glob("*.vi")) + sorted(vis.glob("*.ctl")):
        d = vis / f.stem
        d.mkdir(exist_ok=True)
        run_pylabview(f, d / f"{f.stem}.xml")
    print("extracted to", out)


if __name__ == "__main__":
    main()
