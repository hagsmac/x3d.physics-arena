"""Beyond rigid bodies: two deformable scenes with textbook answers, the X3D that carries them, and the IR.

  python -m deform.scenes            # -> scenes/catenary.x3d, scenes/cantilever.x3d, runs/ir/deform_*.json

catenary    a 1.2 m chain, 25 nodes, pinned 1.0 m apart, released from the continuum shape. Continuous answer: S = 2 c sinh(a / c), sag = c (cosh(a/c) - 1).
            The scorer uses the exact equilibrium of the 24-link discrete chain (minimum potential energy under
            length constraints), so an engine is not marked down for being a chain rather than a continuum.
cantilever  a 0.5 m x 50 mm x 50 mm beam clamped at x = 0 under its own weight, E = 36.8 MPa, nu = 0.3, rho = 1000.
            Euler-Bernoulli: tip deflection q L^4 / (8 E I) = 10.0 mm (2% of L, small-deflection regime); Timoshenko
            adds q L^2 / (2 k G A) for shear (+1%); first bending mode f1 = 1.8751^2 / (2 pi) sqrt(E I / (rho A L^4)).

X3D has no deformable node. These scenes carry the geometry as ordinary X3D (IndexedLineSet, IndexedFaceSet,
Coordinate), which every browser renders, plus a physics:deformable MetadataSet with physical parameters only:
mass or density, Young's modulus and Poisson's ratio, stretch compliance, the pinned vertex indices. Replays
come back as a CoordinateInterpolator on that same Coordinate: native X3D, no extension needed to watch them.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

G = 9.81


# ------------------------------------------------------------------ catenary
def catenary_continuous(S: float, span: float) -> dict:
    a = span / 2
    lo, hi = 1e-3, 1e3   # solve 2 c sinh(a / c) = S for c (monotone decreasing in c)
    for _ in range(200):
        c = math.sqrt(lo * hi)
        if 2 * c * math.sinh(a / c) > S:
            lo = c
        else:
            hi = c
    return {"c": c, "sag": c * (math.cosh(a / c) - 1)}


def chain_equilibrium(nodes: np.ndarray, masses: np.ndarray, pinned: list[int]) -> np.ndarray:
    """Minimum potential energy of a chain of point masses joined by inextensible links (exact discrete answer)."""
    from scipy.optimize import minimize
    L = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    free = [i for i in range(len(nodes)) if i not in pinned]
    def unpack(z):
        P = nodes[:, :2].copy()
        P[free] = z.reshape(-1, 2)
        return P
    energy = lambda z: float(np.sum(masses * G * unpack(z)[:, 1]))
    cons = [{"type": "eq", "fun": (lambda z, i=i: np.linalg.norm(unpack(z)[i + 1] - unpack(z)[i]) - L[i])} for i in range(len(L))]
    r = minimize(energy, nodes[free, :2].ravel(), constraints=cons, method="SLSQP", options={"maxiter": 2000, "ftol": 1e-14})
    out = nodes.copy()
    out[:, :2] = unpack(r.x)
    return out


def catenary():
    S, span, n, lam, y0 = 1.2, 1.0, 25, 0.1, 1.5     # length m, pin spacing m, nodes, kg/m, pin height m
    # Start ON the continuum catenary (nodes at equal arc length): an undamped engine never settles from a far-off
    # start, and the time average of a swinging chain sits above its equilibrium. So this scene measures holding
    # the equilibrium under load: link stretch and solver convergence, against the exact discrete chain.
    cont = catenary_continuous(S, span)
    c, a = cont["c"], span / 2
    s_i = np.linspace(0, S, n)
    x = c * np.arcsinh(s_i / c - math.sinh(a / c))
    nodes = np.stack([x, y0 - c * (math.cosh(a / c) - np.cosh(x / c)), np.zeros(n)], axis=1)
    m_node = lam * S / (n - 1)
    masses = np.full(n, m_node); masses[[0, -1]] = m_node / 2
    eq = chain_equilibrium(nodes, masses, [0, n - 1])
    return {
        "name": "catenary", "kind": "rope", "gravity": [0, -G, 0], "duration": 4.0, "dt": 1 / 60,
        "nodes": nodes.tolist(), "edges": [[i, i + 1] for i in range(n - 1)], "pinned": [0, n - 1],
        "masses": masses.tolist(), "material": {"linearDensity": lam, "stretchCompliance": 0.0},
        "expect": {"what": "a 1.2 m chain pinned 1.0 m apart hangs as a catenary",
                   "sag_continuous": cont["sag"], "c": cont["c"], "sag_discrete": float(y0 - eq[:, 1].min()),
                   "equilibrium": eq.tolist(), "y0": y0, "settle_window": 2.0},
    }


# ------------------------------------------------------------------ cantilever
def cantilever():
    L, b, E, nu, rho = 0.5, 0.05, 3.68e7, 0.3, 1000.0
    A, I = b * b, b ** 4 / 12
    q = rho * A * G
    eb = q * L ** 4 / (8 * E * I)
    Gs, kappa = E / (2 * (1 + nu)), 5 / 6
    timo = eb + q * L * L / (2 * kappa * Gs * A)
    f1 = 1.8751 ** 2 / (2 * math.pi) * math.sqrt(E * I / (rho * A * L ** 4))
    nx, ny, nz = 21, 3, 3     # grid of vertices; the solver engines tetrahedralise or use it as they need
    xs, ys, zs = np.linspace(0, L, nx), np.linspace(-b / 2, b / 2, ny) + 1.0, np.linspace(-b / 2, b / 2, nz)
    nodes = [[x, y, z] for x in xs for y in ys for z in zs]
    idx = lambda i, j, k: (i * ny + j) * nz + k
    pinned = [idx(0, j, k) for j in range(ny) for k in range(nz)]
    tip = [idx(nx - 1, j, k) for j in range(ny) for k in range(nz)]
    return {
        "name": "cantilever", "kind": "solid", "gravity": [0, -G, 0], "duration": 3.0, "dt": 1 / 60,
        "nodes": nodes, "grid": [nx, ny, nz], "size": [L, b, b], "origin": [0.0, 1.0 - b / 2, -b / 2],
        "pinned": pinned, "tip": tip, "material": {"youngsModulus": E, "poissonRatio": nu, "density": rho},
        "expect": {"what": "clamped beam under its own weight: tip deflection and first bending frequency",
                   "tip_euler_bernoulli": eb, "tip_timoshenko": timo, "f1": f1, "settle_window": 1.0},
    }


# ------------------------------------------------------------------ X3D
def _f(v) -> str:
    return " ".join(f"{x:.6g}" for x in v)


def to_x3d(sc: dict) -> str:
    m = sc["material"]
    md = "".join(f'<MetadataDouble name="{k}" value="{v:.9g}"/>' for k, v in m.items())
    md += f'<MetadataInteger name="pinned" value="{" ".join(map(str, sc["pinned"]))}"/>'
    md += f'<MetadataString name="model" value=\'"{sc["kind"]}"\'/>'
    if "masses" in sc:
        md += f'<MetadataDouble name="mass" value="{sum(sc["masses"]):.9g}"/>'
    exp = "".join(f'<MetadataDouble name="{k}" value="{v:.9g}"/>' for k, v in sc["expect"].items() if isinstance(v, float))
    pts = " ".join(_f(p) for p in sc["nodes"])
    if sc["kind"] == "rope":
        geom = (f'<IndexedLineSet coordIndex="{" ".join(str(i) for i in range(len(sc["nodes"])))} -1">'
                f'<Coordinate DEF="{sc["name"].upper()}_PTS" point="{pts}"/></IndexedLineSet>')
    else:   # the solid's surface as faces of the vertex grid; the volume lives in the metadata grid
        nx, ny, nz = sc["grid"]
        idx = lambda i, j, k: (i * ny + j) * nz + k
        quads = []
        for i in range(nx - 1):
            for j in range(ny - 1):
                quads += [[idx(i, j, 0), idx(i + 1, j, 0), idx(i + 1, j + 1, 0), idx(i, j + 1, 0)],
                          [idx(i, j, nz - 1), idx(i, j + 1, nz - 1), idx(i + 1, j + 1, nz - 1), idx(i + 1, j, nz - 1)]]
            for k in range(nz - 1):
                quads += [[idx(i, 0, k), idx(i, 0, k + 1), idx(i + 1, 0, k + 1), idx(i + 1, 0, k)],
                          [idx(i, ny - 1, k), idx(i + 1, ny - 1, k), idx(i + 1, ny - 1, k + 1), idx(i, ny - 1, k + 1)]]
        md += f'<MetadataInteger name="grid" value="{_f(sc["grid"])}"/>'
        geom = (f'<IndexedFaceSet solid="false" coordIndex="{" ".join(" ".join(map(str, q)) + " -1" for q in quads)}">'
                f'<Coordinate DEF="{sc["name"].upper()}_PTS" point="{pts}"/></IndexedFaceSet>')
    return "\n".join([
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!DOCTYPE X3D PUBLIC "ISO//Web3D//DTD X3D 4.0//EN" "https://www.web3d.org/specifications/x3d-4.0.dtd">',
        '<X3D profile="Interchange" version="4.0">', f'<head><meta name="title" content="{sc["name"]}"/></head>', '<Scene>',
        f'<MetadataSet name="physics:scene"><MetadataString name="name" value=\'"{sc["name"]}"\'/>'
        f'<MetadataDouble name="duration" value="{sc["duration"]}"/><MetadataDouble name="authoredTimestep" value="{sc["dt"]:.9g}"/>'
        f'<MetadataDouble name="gravity" value="{_f(sc["gravity"])}"/></MetadataSet>',
        f'<MetadataSet name="physics:expect">{exp}</MetadataSet>',
        f'<Shape DEF="{sc["name"].upper()}"><MetadataSet name="physics:deformable" containerField="metadata">{md}</MetadataSet>'
        f'<Appearance><Material emissiveColor="0.9 0.7 0.3" diffuseColor="0.9 0.7 0.3"/></Appearance>{geom}</Shape>',
        '</Scene>', '</X3D>']) + "\n"


SCENES = [catenary, cantilever]

if __name__ == "__main__":
    os.makedirs("scenes", exist_ok=True); os.makedirs("runs/ir", exist_ok=True)
    for make in SCENES:
        sc = make()
        open(f"scenes/{sc['name']}.x3d", "w").write(to_x3d(sc))
        json.dump(sc, open(f"runs/ir/deform_{sc['name']}.json", "w"))
        e = sc["expect"]
        print(sc["name"], {k: round(v, 5) for k, v in e.items() if isinstance(v, float)})
