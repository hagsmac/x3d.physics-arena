"""Every engine's run, back into X3D: one scene per test, a wall of engines replaying in lockstep.

  python -m arena.replay [--out site/data]

Each engine's trajectory becomes plain X3D animation: a shared TimeSensor drives a PositionInterpolator and an
OrientationInterpolator per body. No physics code is needed to watch any engine, in any X3D browser: the scene
is the interchange format for simulation results, not only for the setup. Also writes a compact JSON per
scene (energy and verdict timelines) for the page's charts.
"""
from __future__ import annotations

import glob
import json
import math
import re
import os
import sys
from xml.sax.saxutils import escape as _xesc

ORDER = ["rapier", "rapier-native", "havok", "physx", "jolt", "bullet", "bullet-direct", "cannon", "oimo",
         "mujoco", "mujoco-rk4", "chrono", "newton-xpbd", "newton-semi", "newton-featherstone", "newton-mujoco",
         "newton-kamino", "newton-steel"]
COLOR = {"rapier": "0.37 0.83 0.63", "rapier-native": "0.55 0.95 0.75", "havok": "0.98 0.55 0.25", "physx": "0.46 0.73 0.32",
         "jolt": "0.95 0.35 0.45", "bullet": "0.48 0.65 1.0", "bullet-direct": "0.35 0.45 0.8", "cannon": "0.55 0.6 1.0",
         "oimo": "0.85 0.6 0.95", "mujoco": "0.2 0.75 0.95", "mujoco-rk4": "0.45 0.88 1.0", "chrono": "1.0 0.82 0.3",
         "newton-xpbd": "0.75 0.95 0.35", "newton-semi": "0.6 0.8 0.3", "newton-featherstone": "0.5 0.9 0.5",
         "newton-mujoco": "0.35 0.9 0.8", "newton-kamino": "0.9 0.9 0.5", "newton-steel": "0.75 0.78 0.85"}
FPS = 30


def attr(v) -> str:
    """Text inside a double-quoted XML attribute."""
    return _xesc(str(v), {'"': "&quot;", "'": "&apos;"})


def mfs(v) -> str:
    """One MFString item inside a single-quoted attribute: '"..."'."""
    return attr(str(v).replace("\\", "\\\\").replace('"', '\\"'))


def aa(q):
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    if w < 0:
        x, y, z, w = -x, -y, -z, -w
    s = math.sqrt(max(0.0, 1 - w * w))
    a = 2 * math.acos(min(1.0, w))
    return (0.0, 1.0, 0.0, 0.0) if s < 1e-6 else (x / s, y / s, z / s, a)


def fmt(v):
    return " ".join(f"{x:.4g}" for x in v)


def geom(b, vis=1.0):
    s = b["shape"]
    if s["kind"] == "box":
        return f'<Box size="{fmt([x * vis for x in s["size"]])}"/>'
    if s["kind"] == "sphere":
        return f'<Sphere radius="{s["size"][0]:.4g}"/>'
    return f'<Cylinder radius="{s["size"][0]:.4g}" height="{2 * s["size"][1]:.4g}"/>'


def scene_x3d(sc, runs, results):
    dyn = [b for b in sc["bodies"] if not b["fixed"]]
    fixed = [b for b in sc["bodies"] if b["fixed"]]
    # the stage footprint: the MEDIAN engine's sweep, so one engine whose bodies fly off does not shrink every
    # stage on the wall (its debris may leave its stage; the verdict label says why)
    boxes = []
    for r in runs.values():
        xs, ys = [], []
        for f in r["frames"][:: max(1, len(r["frames"]) // 60)]:
            for st in f["s"].values():
                if all(math.isfinite(c) for c in st["p"]) and abs(st["p"][0]) < 20 and abs(st["p"][1]) < 20:
                    xs.append(st["p"][0]); ys.append(st["p"][1])
        if xs:
            boxes.append((min(xs), max(xs), min(ys), max(ys)))
    med = lambda k: sorted(b[k] for b in boxes)[len(boxes) // 2] if boxes else 0.0
    x0, x1, y0, y1 = med(0), med(1), med(2), med(3)
    span_x = max(1.8, x1 - x0) + 1.0
    span_y = max(1.6, y1 - y0) + 1.3
    cx = (x0 + x1) / 2
    engines = [e for e in ORDER if e in runs]
    cols = 9 if len(engines) > 12 else 6 if len(engines) > 8 else 4   # two wide rows suit a wide stage
    T = sc["duration"]
    out = ['<?xml version="1.0" encoding="UTF-8"?>', '<X3D profile="Immersive" version="4.0"><head>',
           f'<meta name="title" content="{attr(sc["name"])}: every engine, replayed as X3D animation"/>',
           '<meta name="generator" content="x3d.physics-arena arena/replay.py"/></head><Scene>',
           '<Background skyColor="0.04 0.05 0.08"/><NavigationInfo type=\'"EXAMINE" "ANY"\' headlight="true"/>',
           f'<TimeSensor DEF="CLOCK" cycleInterval="{T:.4g}" loop="true"/>']
    rows = math.ceil(len(engines) / cols)
    W, Hh = cols * span_x, rows * span_y
    # frame the whole wall: X3D's fieldOfView spans the canvas's shorter side (height on this wide stage)
    wx = (cols - 1) * span_x / 2
    wy = (y1 + 0.2 + (y0 - 0.9 - (rows - 1) * span_y)) / 2
    wh = (y1 + 0.2) - (y0 - 0.9 - (rows - 1) * span_y)
    d = 1.12 * max(wh, W / 2.1) / (2 * math.tan(0.45))   # fieldOfView 0.9 rad spans the shorter (vertical) side of a ~2.1:1 stage
    out.append(f'<Viewpoint DEF="WALL" description="all engines" fieldOfView="0.9" position="{wx:.4g} {wy:.4g} {d:.4g}" centerOfRotation="{wx:.4g} {wy:.4g} 0"/>')
    for k, e in enumerate(engines):
        r = runs[e]
        res = results.get(e, {})
        ox, oy = (k % cols) * span_x - cx, -(k // cols) * span_y
        col = COLOR.get(e, "0.8 0.8 0.8")
        verdict = res.get("verdict", "")
        vcol = {"PASS": "0.3 0.9 0.5", "NEAR": "1 0.8 0.3", "FAR": "1 0.4 0.4", "BLEW UP": "1 0.2 0.2"}.get(verdict, "0.7 0.7 0.7")
        vy = oy + (y0 + y1) / 2 - 0.3
        out.append(f'<Viewpoint DEF="VP_{e.replace("-", "_")}" description="{attr(e)}" position="{ox + cx:.4g} {vy:.4g} {max(span_x * 0.95, span_y * 1.35):.4g}" '
                   f'centerOfRotation="{ox + cx:.4g} {vy:.4g} 0"/>')
        out.append(f'<Transform DEF="E_{e.replace("-", "_")}" translation="{ox:.4g} {oy:.4g} 0">')
        out.append(f'<Transform translation="{cx - span_x / 2 + 0.15:.3g} {y0 - 0.45:.3g} 0.75"><Shape><Appearance><Material emissiveColor="{col}" diffuseColor="0 0 0"/></Appearance>'
                   f'<Text string=\'"{mfs(e)}  {mfs(verdict)}"\'><FontStyle size="0.24" family=\'"SANS"\' style="BOLD"/></Text></Shape></Transform>')
        out.append(f'<Transform translation="{cx - span_x / 2 + 0.15:.3g} {y0 - 0.72:.3g} 0.75"><Shape><Appearance><Material emissiveColor="{vcol}" diffuseColor="0 0 0"/></Appearance>'
                   f'<Text string=\'"{mfs(res.get("headline", "")[:46])}"\'><FontStyle size="0.15" family=\'"SANS"\'/></Text></Shape></Transform>')
        for b in fixed:   # static geometry, trimmed to the stage
            size = b["shape"]["size"]
            vis = [min(size[0], span_x - 0.3), size[1], min(size[2], 1.2)] if b["shape"]["kind"] == "box" and b["name"] == "GROUND" else None
            g = f'<Box size="{fmt(vis)}"/>' if vis else geom(b)
            pos = [b["position"][0] if not vis else cx, b["position"][1] + (size[1] / 2 - vis[1] / 2 if vis else 0), b["position"][2]]
            out.append(f'<Transform translation="{fmt(pos)}"><Shape><Appearance><Material diffuseColor="0.16 0.18 0.22"/></Appearance>{g}</Shape></Transform>')
        if not r["finite"]:
            out.append('</Transform>')
            continue
        step = max(1, round(1 / (r["h"] * FPS)))
        frames = r["frames"][::step]
        keys = [f["t"] / T for f in frames]
        for i, b in enumerate(dyn):
            nm = re.sub(r"[^A-Za-z0-9_]", "_", f'{e}_{b["name"]}')
            P = [frames[j]["s"][b["name"]]["p"] for j in range(len(frames))]
            Q = [aa(frames[j]["s"][b["name"]]["q"]) for j in range(len(frames))]
            shade = 0.55 + 0.45 * ((i % 3) / 2)
            c = " ".join(f"{float(x) * shade:.3g}" for x in col.split())
            out.append(f'<Transform DEF="{nm}" translation="{fmt(P[0])}" rotation="{fmt(Q[0])}"><Shape><Appearance><Material diffuseColor="{c}" specularColor="0.3 0.3 0.3"/></Appearance>{geom(b)}</Shape></Transform>')
            out.append(f'<PositionInterpolator DEF="{nm}_P" key="{fmt(keys)}" keyValue="{", ".join(fmt(p) for p in P)}"/>')
            out.append(f'<OrientationInterpolator DEF="{nm}_Q" key="{fmt(keys)}" keyValue="{", ".join(fmt(q) for q in Q)}"/>')
            out.append(f'<ROUTE fromNode="CLOCK" fromField="fraction_changed" toNode="{nm}_P" toField="set_fraction"/>')
            out.append(f'<ROUTE fromNode="CLOCK" fromField="fraction_changed" toNode="{nm}_Q" toField="set_fraction"/>')
            out.append(f'<ROUTE fromNode="{nm}_P" fromField="value_changed" toNode="{nm}" toField="set_translation"/>')
            out.append(f'<ROUTE fromNode="{nm}_Q" fromField="value_changed" toNode="{nm}" toField="set_rotation"/>')
        out.append('</Transform>')
    out += ['</Scene></X3D>']
    return "\n".join(out) + "\n", engines


def series(sc, run):
    """Total kinetic energy (J) per frame at the page's rate, and the run's step times, for the charts."""
    if not run["finite"]:
        return None
    by = {b["name"]: b for b in sc["bodies"]}
    step = max(1, round(1 / (run["h"] * FPS)))
    ke = []
    for f in run["frames"][::step]:
        e = 0.0
        for n, st in f["s"].items():
            b = by[n]
            e += 0.5 * b["mass"] * sum(v * v for v in st["v"])
        ke.append(round(e, 4))
    return ke


def main(root="runs", out="site/data"):
    os.makedirs(out, exist_ok=True)
    scenes = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(f"{root}/ir/*.json")}
    results = json.load(open(f"{root}/results.json"))
    index = {}
    for name, sc in scenes.items():
        runs, res, ser = {}, {}, {}
        for f in glob.glob(f"{root}/*/{name}__s1.json"):
            r = json.load(open(f))
            if r["engine"].startswith("cosim-"):
                continue
            runs[r["engine"]] = r
        for r in results:
            if r["scene"] == name and r["substeps"] == 1:
                res[r["engine"]] = r
        x3d, engines = scene_x3d(sc, runs, res)
        open(f"{out}/{name}.x3d", "w").write(x3d)
        for e in engines:
            ser[e] = series(sc, runs[e])
        json.dump({"scene": name, "expect": sc["expect"], "duration": sc["duration"], "fps": FPS, "ke": ser}, open(f"{out}/{name}.series.json", "w"))
        index[name] = {"engines": engines, "bytes": len(x3d)}
        print(f"{name:14} {len(engines)} engines  {len(x3d) / 1e6:.2f} MB")
    json.dump(index, open(f"{out}/index.json", "w"), indent=1)


if __name__ == "__main__":
    main(*(sys.argv[1:]))
