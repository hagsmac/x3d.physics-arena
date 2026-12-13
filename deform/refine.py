"""Mesh refinement of the cantilever in MuJoCo flex: is the stiffness a solver error or a meshing one?

  .venv/bin/python -m deform.refine      # -> runs/deform/refinement.json

Linear tetrahedra lock in bending: with two or three elements through the thickness they are far too stiff,
and they converge to the beam answer only as the mesh is refined. Measured 2026-12-13 (MuJoCo 4.1.0, 1/600 s):
  21x3x3  (400 tets)    tip 5.16 mm, f1 7.78 Hz
  41x5x5  (3200 tets)   tip 7.99 mm, f1 6.77 Hz
  61x7x7  (10800 tets)  tip 8.98 mm, f1 6.46 Hz        Timoshenko 10.10 mm, Euler-Bernoulli f1 6.20 Hz
So an X3D file should carry the material (E, nu, density) and let the engine pick its simulation mesh; a
stiffness tuned to one mesh is wrong on the next.
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, "deform")
import deform_py as D  # noqa: E402
from arena.score_compliance import fit_oscillation  # noqa: E402


def main(levels=((21, 3), (41, 5), (61, 7))):
    ir0 = json.load(open("runs/ir/deform_cantilever.json"))
    L, b = ir0["size"][0], ir0["size"][1]
    out = []
    for nx, nyz in levels:
        ir = dict(ir0, grid=[nx, nyz, nyz])
        ys, zs = np.linspace(-b / 2, b / 2, nyz) + 1.0, np.linspace(-b / 2, b / 2, nyz)
        ir["nodes"] = [[x, y, z] for x in np.linspace(0, L, nx) for y in ys for z in zs]
        ir["tip"] = [(((nx - 1) * nyz + j) * nyz + k) for j in range(nyz) for k in range(nyz)]
        t0 = time.time()
        e = D.mujoco_flex(ir, 1 / 600)
        y0 = np.array(ir["nodes"])[ir["tip"], 1].mean()
        d = []
        for _ in range(150):
            for _ in range(10):
                e["step"](1 / 600)
            d.append(y0 - e["nodes"]().reshape(-1, 3)[ir["tip"], 1].mean())
        fit = fit_oscillation(np.arange(150) / 60, np.array(d), ir0["expect"]["f1"])
        row = {"grid": [nx, nyz, nyz], "tets": (nx - 1) * (nyz - 1) ** 2 * 5, "tip": fit["offset"], "f1": fit["f"], "seconds": time.time() - t0}
        out.append(row)
        print(row, flush=True)
    json.dump({"engine": "mujoco", "expect": ir0["expect"], "levels": out}, open("runs/deform/refinement.json", "w"), indent=1)


if __name__ == "__main__":
    main()
