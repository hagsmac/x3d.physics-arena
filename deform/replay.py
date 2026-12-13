"""Deformable runs back to X3D: every engine's rope (or beam) side by side, animated by CoordinateInterpolator.

  python -m deform.replay         # -> site/data/deform_<scene>.x3d

Plain X3D 4.0 Interchange plus Text: a TimeSensor drives one CoordinateInterpolator per engine into that engine's
Coordinate. No physics component is needed to watch a deformable replay; the analytic equilibrium is drawn in
white behind them.
"""
import glob
import json
import math
import os
from xml.sax.saxutils import quoteattr

import numpy as np


from deform.score import UNVERIFIED  # noqa: E402


def main(out="site/data", fps=15):
    os.makedirs(out, exist_ok=True)
    for scene in ("catenary", "cantilever"):
        ir = json.load(open(f"runs/ir/deform_{scene}.json"))
        runs = [json.load(open(p)) for p in sorted(glob.glob(f"runs/deform/*/{scene}__s*.json"))]
        runs = [r for r in runs if np.all(np.isfinite(np.array(r["frames"], dtype=float))) and (scene, r["engine"]) not in UNVERIFIED]
        best = {}
        for r in runs:   # one row per engine: its finest run
            if r["engine"] not in best or r["substeps"] > best[r["engine"]]["substeps"]:
                best[r["engine"]] = r
        # a wall: one cell per engine, the reference drawn in every cell (catenary: the exact discrete equilibrium;
        # cantilever: the undeformed beam), labels under each cell. Beam deflections are drawn x20.
        n = len(best)
        cols = 3
        cw, ch_ = (1.35, 0.62) if scene == "catenary" else (0.75, 0.42)
        exag = 1.0 if scene == "catenary" else 20.0
        fsz = 0.07 if scene == "catenary" else 0.04
        rows_ = (n + cols - 1) // cols
        dur = ir["duration"]
        W, Hh = cols * cw, rows_ * ch_
        dist = 1.15 * max(Hh, W / 1.6) / (2 * math.tan(0.45))
        cx0 = 0.0 if scene == "catenary" else 0.25
        cy0 = (1.5 - 0.15) if scene == "catenary" else 1.0
        parts = ['<?xml version="1.0" encoding="UTF-8"?>', '<X3D profile="Immersive" version="4.0"><Scene>',
                 f'<WorldInfo title={quoteattr(scene + " - deformable replay" + (" (deflection x20)" if exag != 1 else ""))}/>',
                 '<Background skyColor="0.05 0.06 0.09"/>',
                 f'<Viewpoint description="all engines" position="{cx0:.3f} {cy0 - Hh / 2 + ch_ / 2:.3f} {dist:.3f}" fieldOfView="0.9"/>',
                 f'<TimeSensor DEF="CLOCK" cycleInterval="{dur:.6g}" loop="true"/>']
        ref = np.array(ir["expect"]["equilibrium"]) if scene == "catenary" else np.array(ir["nodes"])
        hue = [(0.95, 0.55, 0.2), (0.3, 0.75, 0.95), (0.55, 0.9, 0.4), (0.95, 0.35, 0.55), (0.75, 0.55, 0.95),
               (0.95, 0.85, 0.3), (0.4, 0.9, 0.85), (0.9, 0.6, 0.6), (0.6, 0.6, 0.95)]
        for k, (eng, r) in enumerate(sorted(best.items())):
            ox, oy = (k % cols - (cols - 1) / 2) * cw, -(k // cols) * ch_
            F = np.array(r["frames"], dtype=float).reshape(len(r["frames"]), -1, 3)
            F = F[::max(1, round(1 / (fps * r["h"])))]
            if exag != 1:
                F[:, :, 1] = ref[None, :, 1] + exag * (F[:, :, 1] - ref[None, :, 1])
            F[:, :, 0] += ox; F[:, :, 1] += oy
            R = ref.copy(); R[:, 0] += ox; R[:, 1] += oy
            keys = " ".join(f"{i / (len(F) - 1):.5f}" for i in range(len(F)))
            kv = " ".join(f"{x:.4f}" for x in F.reshape(-1))
            ident = "E_" + "".join(c if c.isalnum() else "_" for c in eng)
            col = " ".join(f"{c:.2f}" for c in hue[k % 9])
            pts0 = " ".join(f"{x:.4f}" for x in F[0].reshape(-1))
            if scene == "catenary":
                line = f'coordIndex="{" ".join(map(str, range(F.shape[1])))} -1"'
                geom = f'<IndexedLineSet {line}><Coordinate DEF="{ident}_C" point="{pts0}"/></IndexedLineSet>'
                refg = f'<IndexedLineSet {line}><Coordinate point="{" ".join(f"{x:.4f}" for x in R.reshape(-1))}"/></IndexedLineSet>'
            else:
                geom = f'<PointSet><Coordinate DEF="{ident}_C" point="{pts0}"/></PointSet>'
                refg = f'<PointSet><Coordinate point="{" ".join(f"{x:.4f}" for x in R.reshape(-1))}"/></PointSet>'
            lx = ox if scene == "catenary" else ox + 0.25
            ly = oy + (1.5 - 0.40) if scene == "catenary" else oy + 0.86
            parts += [f'<Shape><Appearance><Material emissiveColor="0.45 0.47 0.55"/></Appearance>{refg}</Shape>',
                      f'<Shape><Appearance><Material emissiveColor="{col}"/></Appearance>{geom}</Shape>',
                      f'<CoordinateInterpolator DEF="{ident}_I" key="{keys}" keyValue="{kv}"/>',
                      f'<ROUTE fromNode="CLOCK" fromField="fraction_changed" toNode="{ident}_I" toField="set_fraction"/>',
                      f'<ROUTE fromNode="{ident}_I" fromField="value_changed" toNode="{ident}_C" toField="set_point"/>',
                      f'<Transform translation="{lx:.3f} {ly:.3f} 0"><Shape><Appearance><Material emissiveColor="{col}"/></Appearance>'
                      f'<Text string={quoteattr(chr(34) + eng + chr(34))}><FontStyle size="{fsz}" justify=\'"MIDDLE" "MIDDLE"\'/></Text></Shape></Transform>']
        parts.append('</Scene></X3D>')
        open(f"{out}/deform_{scene}.x3d", "w").write("\n".join(parts) + "\n")
        print(scene, len(best), "engines ->", f"{out}/deform_{scene}.x3d")


if __name__ == "__main__":
    main()
