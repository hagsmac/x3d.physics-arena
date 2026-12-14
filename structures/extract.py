"""Extract a structural analysis model from each masterclass generator, aligned with its X3D scene.

  python3 -I extract.py <generator.py> <out.json>

Every member in these generators is drawn through MeshBucket.add_beam (or add_tapered_strut / add_frustum):
one call, two end points, a radius. We record those calls per bucket, let the generator build its X3D document
as usual, then walk that document (Transform, Group, Switch, DEF/USE) composing transforms, and emit each
bucket's members in world coordinates wherever its Shape is instanced. End points are merged at 1 mm, so
members that meet in the drawing share a node in the model. Duplicate members (the same Shape reused for an
X-ray layer, say) collapse to one.

The generator is imported, not executed as a script: its __main__ (which writes files) does not run.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from defusedxml import ElementTree as ET   # generator output is untrusted: no entity expansion


def load(path):
    spec = importlib.util.spec_from_file_location("gen", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def instrument(mod):
    rec: dict[str, list] = {}
    MB = mod.MeshBucket
    depth = {"n": 0}

    def wrap(name, kind):
        orig = getattr(MB, name, None)
        if orig is None:
            return

        def f(self, *a, **k):
            if depth["n"] == 0:
                if kind == "beam":
                    p0, p1, r = a[0], a[1], (a[2] if len(a) > 2 else k.get("radius"))
                    r0 = r1 = r
                elif kind == "taper":
                    p0, p1 = a[0], a[1]
                    r0 = k.get("r_end", a[2] if len(a) > 2 else 0.12)
                    r1 = k.get("r_mid", a[3] if len(a) > 3 else 0.22)
                else:   # frustum
                    p0, p1 = a[0], a[1]
                    r0 = a[2] if len(a) > 2 else k.get("r0")
                    r1 = a[3] if len(a) > 3 else k.get("r1")
                if r0 and r1 and r0 > 0 and math.dist(p0, p1) > 1e-5:
                    rec.setdefault(self.def_name, []).append((tuple(p0), tuple(p1), float(r0), float(r1), kind))
            depth["n"] += 1
            try:
                return orig(self, *a, **k)
            finally:
                depth["n"] -= 1
        setattr(MB, name, f)

    wrap("add_beam", "beam")
    wrap("add_tapered_strut", "taper")
    wrap("add_frustum", "frustum")
    wrap("add_prism_frustum", "frustum")
    return rec


# ---------------------------------------------------------------- 4x4 transforms
def mat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def T(t):
    return [[1, 0, 0, t[0]], [0, 1, 0, t[1]], [0, 0, 1, t[2]], [0, 0, 0, 1]]


def S(s):
    return [[s[0], 0, 0, 0], [0, s[1], 0, 0], [0, 0, s[2], 0], [0, 0, 0, 1]]


def R(axis_angle):
    x, y, z, a = axis_angle
    n = math.sqrt(x * x + y * y + z * z) or 1.0
    x, y, z = x / n, y / n, z / n
    c, s, C = math.cos(a), math.sin(a), 1 - math.cos(a)
    return [[c + x * x * C, x * y * C - z * s, x * z * C + y * s, 0],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s, 0],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C, 0], [0, 0, 0, 1]]


def vec(s, n, d):
    if not s:
        return d
    v = [float(t) for t in s.replace(",", " ").split()]
    return v[:n]


def apply(M, p):
    return tuple(M[i][0] * p[0] + M[i][1] * p[1] + M[i][2] * p[2] + M[i][3] for i in range(3))


def walk(root, rec):
    defs = {e.get("DEF"): e for e in root.iter() if e.get("DEF")}
    out = []
    I = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]

    def visit(e, M, stack):
        if e.get("USE"):
            ref = defs.get(e.get("USE"))
            if ref is None or id(ref) in stack:
                return
            e = ref
        if e.tag == "Transform":
            t = vec(e.get("translation"), 3, [0, 0, 0])
            c = vec(e.get("center"), 3, [0, 0, 0])
            r = vec(e.get("rotation"), 4, [0, 0, 1, 0])
            s = vec(e.get("scale"), 3, [1, 1, 1])
            M = mat_mul(M, mat_mul(T(t), mat_mul(T(c), mat_mul(R(r), mat_mul(S(s), T([-c[0], -c[1], -c[2]]))))))
        if e.tag == "Shape":
            name = e.get("DEF")
            if name in rec:
                for p0, p1, r0, r1, kind in rec[name]:
                    out.append((apply(M, p0), apply(M, p1), r0, r1, kind, name))
            return
        kids = list(e)
        if e.tag == "Switch":   # only the active choice is in the scene; -1 is a prototype library
            w = int(e.get("whichChoice", "-1"))
            kids = [kids[w]] if 0 <= w < len(kids) else []
        for ch in kids:
            visit(ch, M, stack | {id(e)})

    visit(root.find(".//Scene"), I, frozenset())
    return out


def build(gen_path):
    mod = load(gen_path)
    rec = instrument(mod)
    xml = mod.generate_x3d_document()
    root = ET.fromstring(xml.encode("utf-8"))
    segs = walk(root, rec)
    key = lambda p: (round(p[0] * 1000), round(p[1] * 1000), round(p[2] * 1000))
    nodes, idx = [], {}

    def node(p):
        k = key(p)
        if k not in idx:
            idx[k] = len(nodes)
            nodes.append([round(p[0], 4), round(p[1], 4), round(p[2], 4)])
        return idx[k]

    members, seen = [], set()
    for p0, p1, r0, r1, kind, bucket in segs:
        i, j = node(p0), node(p1)
        if i == j:
            continue
        mk = (min(i, j), max(i, j))
        if mk in seen:
            continue
        seen.add(mk)
        members.append({"i": i, "j": j, "r0": r0, "r1": r1, "kind": kind, "bucket": bucket})
    return {"nodes": nodes, "members": members, "buckets": sorted({m["bucket"] for m in members})}


if __name__ == "__main__":
    model = build(sys.argv[1])
    json.dump(model, open(sys.argv[2], "w"))
    from collections import Counter
    c = Counter(m["bucket"] for m in model["members"])
    print(sys.argv[1].rsplit("/", 1)[-1], len(model["nodes"]), "nodes", len(model["members"]), "members")
    for b, n in c.most_common():
        print(f"   {b:36} {n}")
