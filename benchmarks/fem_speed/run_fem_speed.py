#!/usr/bin/env python3
"""Time the FEM engine phase by phase and, optionally, check a trial build
against a baseline build.

A generated motor-like model (iron stator and rotor, 12 coils, 4 magnets) is
solved with a linear iron (mu_r 2000) and with a B-H table. Each run sets
OMFDM_PROFILE=1, so the solver prints FEM_PROFILE phase times; the median of
--repeats runs is reported per phase.

With --baseline, the same cases also run on the baseline executable, and the
script fails (exit 1) unless the trial reproduces the baseline: identical mesh
hash, and Az, energy and forces equal within --rtol. Use it to show that a
speed change does not change results.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOLVER = ROOT / "build_fem_phase0" / "Release" / "MagFDMsolver.exe"
BH = ("B-H: [[0,50,100,200,500,1000,2000,5000,10000,50000,100000],"
      "[0,0.5,0.9,1.2,1.4,1.5,1.6,1.75,1.85,2.0,2.05]]")


def make_image(path: Path, w: int) -> None:
    im = Image.new("RGB", (w, w), (255, 255, 255))
    d = ImageDraw.Draw(im)
    c, s = w / 2, w / 256
    d.ellipse((c - 110 * s, c - 110 * s, c + 110 * s, c + 110 * s), fill=(0, 0, 255))
    d.ellipse((c - 72 * s, c - 72 * s, c + 72 * s, c + 72 * s), fill=(255, 255, 255))
    d.ellipse((c - 68 * s, c - 68 * s, c + 68 * s, c + 68 * s), fill=(0, 0, 255))
    d.ellipse((c - 20 * s, c - 20 * s, c + 20 * s, c + 20 * s), fill=(255, 255, 255))
    for k in range(12):
        x, y = c + 90 * s * math.cos(k * math.pi / 6), c + 90 * s * math.sin(k * math.pi / 6)
        d.ellipse((x - 9 * s, y - 9 * s, x + 9 * s, y + 9 * s), fill=(255, 0, 0) if k % 2 else (255, 128, 0))
    for k in range(4):
        a = k * math.pi / 2 + math.pi / 4
        x, y = c + 58 * s * math.cos(a), c + 58 * s * math.sin(a)
        d.rectangle((x - 8 * s, y - 8 * s, x + 8 * s, y + 8 * s), fill=(0, 200, 0) if k % 2 else (0, 120, 0))
    im.save(path)


def make_config(path: Path, w: int, nonlinear: bool) -> None:
    dx = 0.25e-3 * 256 / w
    iron = BH if nonlinear else "mu_r: 2000"
    path.write_text(
        f"""mesh: {{ dx: {dx:.17g}, dy: {dx:.17g} }}
materials:
  air: {{ rgb: [255,255,255], mu_r: 1 }}
  iron: {{ rgb: [0,0,255], {iron}, calc_force: true }}
  coil: {{ rgb: [255,0,0], mu_r: 1, jz: 1.0e7 }}
  ret: {{ rgb: [255,128,0], mu_r: 1, jz: -1.0e7 }}
  pm: {{ rgb: [0,200,0], mu_r: 1.05, magnetization: {{ Br: 1.2, angle: 0 }}, calc_force: true }}
  pmr: {{ rgb: [0,120,0], mu_r: 1.05, magnetization: {{ Br: 1.2, angle: 180 }} }}
boundary_conditions:
  left: {{ type: dirichlet, value: 0 }}
  right: {{ type: dirichlet, value: 0 }}
  bottom: {{ type: dirichlet, value: 0 }}
  top: {{ type: dirichlet, value: 0 }}
nonlinear_solver: {{ enabled: true }}
export: {{ format: csv, async: false }}
solver:
  engine: fem
""",
        encoding="utf-8",
    )


PHASE = re.compile(r"^FEM_PROFILE ([a-z_+]+) ([0-9.]+) s$")


def run_once(exe: Path, cfg: Path, png: Path, out: Path) -> dict:
    shutil.rmtree(out, ignore_errors=True)
    env = dict(os.environ, OMFDM_PROFILE="1")
    t0 = time.perf_counter()
    p = subprocess.run([str(exe), str(cfg), str(png), str(out)], capture_output=True,
                       text=True, errors="replace", env=env)
    wall = time.perf_counter() - t0
    log = p.stdout + p.stderr
    if p.returncode != 0:
        raise RuntimeError(f"{exe.name} failed (rc={p.returncode}) on {cfg.name}:\n{log[-1500:]}")
    phases = {}
    for line in log.splitlines():
        m = PHASE.match(line.strip())
        if m:
            phases[m.group(1)] = phases.get(m.group(1), 0.0) + float(m.group(2))
    return {"wall": wall, "phases": phases,
            "newton": len(re.findall(r"FEM_PROFILE newton iter=", log))}


def read_results(out: Path) -> dict:
    with (out / "Az" / "step_0001.csv").open(newline="") as f:
        az = [float(v) for row in csv.reader(f) for v in row if v]
    forces = {}
    with (out / "Forces" / "step_0001.csv").open() as f:
        for line in f:
            cols = line.strip().split(",")
            if line.startswith("#") or cols[0] in ("Material", "_SYSTEM_TOTAL"):
                continue
            forces[cols[0]] = (float(cols[4]), float(cols[5]))
    mesh = json.loads((out / "Mesh" / "mesh.json").read_text())
    return {"az": az, "energy": float((out / "Energy.txt").read_text()), "forces": forces,
            "hash": mesh["hash"], "nodes": mesh["nodes"]}


def rel_diff(a: dict, b: dict) -> dict:
    scale = max(abs(v) for v in a["az"]) or 1.0
    d_az = max(abs(x - y) for x, y in zip(a["az"], b["az"])) / scale
    d_e = abs(a["energy"] - b["energy"]) / max(abs(a["energy"]), 1e-300)
    d_f = 0.0
    for k, fa in a["forces"].items():
        fb = b["forces"].get(k, (math.nan, math.nan))
        s = max(abs(fa[0]), abs(fa[1]), 1e-12)
        d_f = max(d_f, abs(fa[0] - fb[0]) / s, abs(fa[1] - fb[1]) / s)
    return {"az": d_az, "energy": d_e, "force": d_f, "mesh_identical": a["hash"] == b["hash"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", type=Path, default=DEFAULT_SOLVER, help="trial MagFDMsolver executable")
    ap.add_argument("--baseline", type=Path, help="baseline executable to compare results with")
    ap.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 1024])
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--rtol", type=float, default=1e-8, help="allowed relative Az/energy/force difference")
    ap.add_argument("--workdir", type=Path, help="keep inputs and outputs here (default: temporary)")
    args = ap.parse_args()

    work = args.workdir or Path(tempfile.mkdtemp(prefix="fem_speed_"))
    work.mkdir(parents=True, exist_ok=True)
    ok = True
    report = []
    for w in args.sizes:
        png = work / f"motor_{w}.png"
        make_image(png, w)
        for nonlinear in (False, True):
            case = f"{w}px_{'bh' if nonlinear else 'linear'}"
            cfg = work / f"{case}.yaml"
            make_config(cfg, w, nonlinear)
            runs = [run_once(args.exe, cfg, png, work / f"{case}_trial") for _ in range(args.repeats)]
            phases = {k: statistics.median(r["phases"].get(k, 0.0) for r in runs) for k in runs[0]["phases"]}
            row = {"case": case, "wall_s": statistics.median(r["wall"] for r in runs),
                   "newton_iterations": runs[0]["newton"],
                   "phases_s": {k: phases[k] for k in ("build_mesh", "solve", "refine+solve", "export") if k in phases}}
            if args.baseline:
                base = [run_once(args.baseline, cfg, png, work / f"{case}_base") for _ in range(args.repeats)]
                row["baseline_wall_s"] = statistics.median(r["wall"] for r in base)
                d = rel_diff(read_results(work / f"{case}_base"), read_results(work / f"{case}_trial"))
                row["difference"] = d
                if not d["mesh_identical"] or max(d["az"], d["energy"], d["force"]) > args.rtol:
                    ok = False
            report.append(row)
            line = f"{case:>12}  wall {row['wall_s']:7.2f} s"
            if args.baseline:
                d = row["difference"]
                line += (f" (baseline {row['baseline_wall_s']:6.2f} s)  mesh {'same' if d['mesh_identical'] else 'DIFFERENT'}"
                         f"  dAz {d['az']:.1e}  dE {d['energy']:.1e}  dF {d['force']:.1e}")
            line += "  | " + "  ".join(f"{k} {v:.2f}" for k, v in row["phases_s"].items())
            print(line, flush=True)
    (work / "fem_speed.json").write_text(json.dumps(report, indent=2))
    print(f"results: {work / 'fem_speed.json'}")
    if not ok:
        print("FAIL: trial results differ from the baseline", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
