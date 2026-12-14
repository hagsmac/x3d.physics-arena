"""Analysis models for the four masterclass structures, aligned with their X3D scenes.

  python3 build_models.py            # models/<name>.json  (consumed by lib/x3d-struct.mjs)

Geometry comes from extract.py (the generators' own member lines). This file adds what a drawing does not say:
which members carry load and which are only mass, materials, assumed sections (listed in each model's
'assumptions' so the page can show them), supports, and connector links where the drawing leaves members
near but not on each other. Every such choice is recorded in the model.

Member record: [i, j, group, drawRadius]; group record: {name, type, E, G, rho, fy, section}. Sections are
thin tubes of the drawn radius with a wall fraction k (A = pi r^2 (2k - k^2)), solid rods, or explicit A / I.
"""
from __future__ import annotations

import collections
import json
import math
import os

G0 = 9.81
OUT = "models"


def load(name):
    return json.load(open(f"{OUT}/{name}.raw.json"))


class Model:
    def __init__(self, name):
        self.name, self.nodes, self.members, self.groups, self.gidx = name, [], [], [], {}
        self.key = {}
        self.fixed = {}
        self.mass = collections.defaultdict(float)
        self.assumptions, self.notes, self.meta = [], [], {}
        self.merge = {}

    def node(self, p, tol=1e-3):
        # snap to an existing node within tol, looking in the neighbouring cells too: plain rounding splits points that
        # straddle a cell boundary (94.2475 and 94.2474 m became two nodes and cut the Ferris rim)
        k = tuple(int(math.floor(c / tol)) for c in p)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    n = self.key.get((k[0] + dx, k[1] + dy, k[2] + dz))
                    if n is not None and math.dist(self.nodes[n], p) <= tol:
                        return n
        self.key[k] = len(self.nodes)
        self.nodes.append([round(c, 4) for c in p])
        return self.key[k]

    def group(self, name, type_, E, rho, section, fy=None, G=None, label=None, draw=True):
        if name not in self.gidx:
            self.gidx[name] = len(self.groups)
            self.groups.append({"name": name, "label": label or name, "type": type_, "E": E, "G": G or E / 2.6, "rho": rho,
                                "fy": fy, "section": section, "draw": draw})
        return self.gidx[name]

    def member(self, i, j, g, r=0.1, T0=0.0):
        if i != j:
            self.members.append([i, j, self.gidx[g] if isinstance(g, str) else g, round(r, 4), round(T0, 2)])

    def fix(self, n, dofs="111111"):
        self.fixed[n] = dofs

    def link(self, i, j):   # stiff connector closing a drawn gap; counted and disclosed
        # finite stiffness (about 1000x a typical member) keeps the matrix well conditioned; gaps < 5 cm are merged
        if math.dist(self.nodes[i], self.nodes[j]) < 0.05:
            self.merge[j] = i if i not in self.merge else self.merge[i]
            return
        self.group("link", "frame", 2.1e12, 0.0, {"A": 0.2, "Iy": 0.02, "Iz": 0.02, "J": 0.04}, label="connector (stiff)", draw=False)
        self.member(i, j, "link", 0.0)

    def apply_merges(self):
        """Collapse merged nodes (connectors under 5 cm), then renumber nodes and drop unused ones."""
        root = lambda n: self.merge.get(n, n) if self.merge.get(n, n) == n else root(self.merge[n])
        mem = []
        for m in self.members:
            i, j = root(m[0]), root(m[1])
            if i != j:
                mem.append([i, j] + m[2:])
        used = sorted({x for m in mem for x in m[:2]} | set(self.fixed) | {n for n in self.mass if self.mass[n]})
        used = sorted({root(n) for n in used})
        ren = {n: k for k, n in enumerate(used)}
        self.nodes = [self.nodes[n] for n in used]
        self.members = [[ren[m[0]], ren[m[1]]] + m[2:] for m in mem]
        self.fixed = {ren[root(n)]: v for n, v in self.fixed.items()}
        mass = collections.defaultdict(float)
        for n, v in self.mass.items():
            mass[ren[root(n)]] += v
        self.mass = mass
        def remap(x):
            if isinstance(x, list):
                return [remap(y) for y in x]
            if isinstance(x, dict):
                return {k: remap(v) for k, v in x.items()}
            return x
        self._ren = lambda n: ren[root(n)]
        return ren, root

    def save(self, node_keys=()):
        ren, root = self.apply_merges()
        for k in node_keys:   # meta entries that hold node indices
            v = self.meta[k]
            self.meta[k] = {kk: [ren[root(n)] for n in vv] for kk, vv in v.items()} if isinstance(v, dict) else [ren[root(n)] for n in v]
        self.meta["merged"] = len(self.merge)
        n_links = sum(1 for m in self.members if self.groups[m[2]]["name"] == "link")
        self.meta["connectors"] = n_links
        d = {"name": self.name, "nodes": self.nodes, "members": self.members, "groups": self.groups,
             "fixed": {str(k): v for k, v in self.fixed.items()}, "mass": {str(k): round(v, 1) for k, v in self.mass.items() if v},
             "assumptions": self.assumptions, "notes": self.notes, "meta": self.meta}
        json.dump(d, open(f"{OUT}/{self.name}.json", "w"), separators=(",", ":"))
        by = collections.Counter(self.groups[m[2]]["label"] for m in self.members)
        print(f"{self.name}: {len(self.nodes)} nodes, {len(self.members)} members, {n_links} connectors, {len(self.fixed)} supports, "
              f"{sum(self.mass.values()) / 1000:.0f} t point mass; " + ", ".join(f"{k} {v}" for k, v in by.most_common()))


def nearest(nodes, idxs, p):
    best, bd = None, 1e18
    for i in idxs:
        d = math.dist(nodes[i], p)
        if d < bd:
            best, bd = i, d
    return best, bd


def connect_to_supports(M, max_pairs=4, max_d=12.0, label=""):
    """Tie every component that no support reaches to the supported structure: link its max_pairs closest node pairs
    (each within max_d), and repeat until all are reached. Returns (links added, longest link)."""
    added, longest = 0, 0.0
    for _ in range(20):
        f = components(len(M.nodes), [(a, b) for a, b, *_ in M.members])
        used = {x for m in M.members for x in m[:2]}
        sup_roots = {f(n) for n in M.fixed}
        floating = collections.defaultdict(list)
        for n in used:
            if f(n) not in sup_roots:
                floating[f(n)].append(n)
        if not floating:
            break
        grounded = [n for n in used if f(n) in sup_roots]
        grid = collections.defaultdict(list)
        for n in grounded:
            grid[tuple(int(c // 4) for c in M.nodes[n])].append(n)
        for comp in floating.values():
            pairs = []
            for n in comp:
                g = tuple(int(c // 4) for c in M.nodes[n])
                r = 1 + int(max_d // 4)
                cand = [x for dx in range(-r, r + 1) for dy in range(-r, r + 1) for dz in range(-r, r + 1) for x in grid.get((g[0] + dx, g[1] + dy, g[2] + dz), [])]
                if cand:
                    b, d = nearest(M.nodes, cand, M.nodes[n])
                    if d <= max_d:
                        pairs.append((d, n, b))
            pairs.sort()
            for d, n, b in pairs[:max_pairs]:
                M.link(n, b)
                added += 1
                longest = max(longest, d)
    return added, longest


def components(n_nodes, edges):
    par = list(range(n_nodes))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for i, j in edges:
        par[f(i)] = f(j)
    return f


# ===================================================================== tensegrity
def tensegrity():
    raw = load("tensegrity")
    M = Model("tensegrity")
    Ti = dict(E=114e9, rho=4430, fy=880e6)        # Ti-6Al-4V
    strand = dict(E=160e9, rho=7850, fy=1570e6)   # steel strand, fy as ultimate tensile strength
    systems = {"Helix120": "Snelson Helix 120", "TIcos": "Fuller T-icosahedron", "Cantilever": "Simplex cantilever"}
    for key, label in systems.items():
        M.group(f"{key}_strut", "truss", Ti["E"], Ti["rho"], {"tube": 0.0512}, fy=Ti["fy"], label=f"{label}: struts")
        M.group(f"{key}_cable", "cable", strand["E"], strand["rho"], {"rodFill": 0.15}, fy=strand["fy"], label=f"{label}: tendons")
    sysnodes = collections.defaultdict(set)
    for m in raw["members"]:
        b = m["bucket"]
        key = next((k for k in systems if b.startswith(k)), None)
        if key is None:
            continue   # Jitterbug (a kinematic demonstration) and the plaza are not load paths
        i, j = M.node(raw["nodes"][m["i"]]), M.node(raw["nodes"][m["j"]])
        kind = "strut" if "Strut" in b else "cable"
        M.member(i, j, f"{key}_{kind}", max(m["r0"], m["r1"]))
        sysnodes[key] |= {i, j}
    # display tethers: tendons with a free end at plaza level (degree-1 nodes) are the scene's ground ties, not
    # part of the structure. Dropped; the structures get the supports a real installation would have.
    deg = collections.Counter(x for m in M.members for x in m[:2])
    tethers = [m for m in M.members if deg[m[0]] == 1 or deg[m[1]] == 1]
    M.members = [m for m in M.members if not (deg[m[0]] == 1 or deg[m[1]] == 1)]
    for key in sysnodes:
        sysnodes[key] = {n for n in sysnodes[key] if deg[n] > 1}
    M.notes.append(f"{len(tethers)} display tethers to the plaza (tendons with one free end) left out of the load path")
    # helix: base ring pinned (a bearing plinth); cantilever: root triangle pinned to the anchor pylon
    hel = sorted(sysnodes["Helix120"], key=lambda n: M.nodes[n][1])
    y0 = M.nodes[hel[0]][1]
    for n in hel:
        if M.nodes[n][1] < y0 + 0.3:
            M.fix(n, "111000")
    can = sysnodes["Cantilever"]
    zroot = max(M.nodes[n][2] for n in can if M.nodes[n][1] > 1.0)   # the stage-0 triangle (ground anchors aside)
    for n in can:
        if M.nodes[n][2] > zroot - 0.3 or M.nodes[n][1] < 1.0:
            M.fix(n, "111000")
    # T-icosahedron floats: a 3-2-1 restraint (statically determinate, so it carries no force under the
    # self-stress). B is held across AB, C across the plane ABC.
    ti = sorted(sysnodes["TIcos"])
    A_, B_ = ti[0], max(ti, key=lambda n: math.dist(M.nodes[n], M.nodes[ti[0]]))
    ab = [M.nodes[B_][q] - M.nodes[A_][q] for q in range(3)]
    def off_line(n):
        ac = [M.nodes[n][q] - M.nodes[A_][q] for q in range(3)]
        cr = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]]
        return math.hypot(*cr), cr
    C_ = max((n for n in ti if n not in (A_, B_)), key=lambda n: off_line(n)[0])
    normal = off_line(C_)[1]
    along = max(range(3), key=lambda q: abs(ab[q]))
    M.fix(A_, "111000")
    M.fix(B_, "".join("0" if q == along else "1" for q in range(3)) + "000")
    M.fix(C_, "".join("1" if q == max(range(3), key=lambda q: abs(normal[q])) else "0" for q in range(3)) + "000")
    M.meta["systems"] = {k: sorted(v) for k, v in sysnodes.items()}
    M.meta["restraint"] = {"Helix120": "base ring pinned (bearing plinth)", "Cantilever": "root triangle pinned to the anchor pylon",
                           "TIcos": "3-2-1 kinematic restraint (statically determinate: no reactions under self-equilibrated loads)"}
    M.assumptions += ["Struts: Ti-6Al-4V tubes at the drawn mid radius, wall = r/20 (E 114 GPa, 4430 kg/m3, fy 880 MPa)",
                      "Tendons: steel strand at 15% of the drawn circle (about 39% of the drawn diameter; E 160 GPa, ultimate 1570 MPa)",
                      "Sections calibrated so the Helix 120 weighs 66.8 t, the mass the masterclass states",
                      "Joints: pins (a tensegrity's struts carry only axial force)",
                      "Jitterbug pavilion excluded: a kinematic demonstration, not a load path"]
    M.save(("systems",))


# ===================================================================== Eiffel
def eiffel():
    raw = load("eiffel")
    M = Model("eiffel")
    structural = {"Leg_NE_Iron": "legs", "Leg_NE_Highlight": "legs", "Shaft_IronDark": "shaft", "Shaft_IronMid": "shaft",
                  "Shaft_IronLight": "shaft", "Shaft_BeltGirders": "belt girders", "Platforms_DeckRings": "platform girders",
                  "Top_CampanileHighlight": "campanile"}
    # wall fraction k calibrated so that ALL iron drawn (structural + decorative) weighs 7,300 t, the tower's ironwork
    rho = 7700.0
    iron = [m for m in raw["members"] if m["bucket"] not in ("Top_GlassPavilion", "Top_LanternRoof")]
    s = sum(math.pi * (0.5 * (m["r0"] + m["r1"])) ** 2 * math.dist(raw["nodes"][m["i"]], raw["nodes"][m["j"]]) for m in iron)
    target = 7.3e6
    q = target / (rho * s)                    # = 2k - k^2
    k = 1 - math.sqrt(1 - q)
    M.meta["wall_fraction"] = k
    E = 190e9
    for label in sorted(set(structural.values())):
        M.group(label, "frame", E, rho, {"tube": k}, fy=220e6, label=label)
    keep, mass_only = [], []
    for m in raw["members"]:
        (keep if m["bucket"] in structural else mass_only).append(m)
    for m in keep:
        i, j = M.node(raw["nodes"][m["i"]]), M.node(raw["nodes"][m["j"]])
        M.member(i, j, structural[m["bucket"]], max(m["r0"], m["r1"]))
    nstruct = len(M.nodes)
    # stitch: every component that is not the main one is tied to its nearest main nodes within 2.5 m
    def stitch(maxd):
        f = components(len(M.nodes), [(a, b) for a, b, *_ in M.members])
        sizes = collections.Counter(f(n) for n in range(nstruct))
        main = sizes.most_common(1)[0][0]
        grid = collections.defaultdict(list)
        for n in range(nstruct):
            if f(n) == main:
                grid[tuple(int(c // 3) for c in M.nodes[n])].append(n)
        added = 0
        for n in range(nstruct):
            if f(n) == main:
                continue
            p = M.nodes[n]
            g = tuple(int(c // 3) for c in p)
            cand = [x for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) for x in grid.get((g[0] + dx, g[1] + dy, g[2] + dz), [])]
            if not cand:
                continue
            b, d = nearest(M.nodes, cand, p)
            if d <= maxd:
                M.link(n, b)
                added += 1
        return added, len(sizes)
    added, ncomp = stitch(0.6)
    # supports: the 4 x 8 leg posts at ground level, pinned
    ymin = min(p[1] for p in M.nodes)
    for n, p in enumerate(M.nodes):
        if p[1] < ymin + 0.05:
            M.fix(n, "111000")
    # the first-floor girders join each leg cage to the shaft: tie every leg node at the platform to its nearest shaft node
    f = components(len(M.nodes), [(a, b) for a, b, *_ in M.members])
    shaft_root = collections.Counter(f(n) for n in range(nstruct) if M.nodes[n][1] > 70).most_common(1)[0][0]
    shaft_ring = [n for n in range(nstruct) if f(n) == shaft_root and abs(M.nodes[n][1] - 57.63) < 0.5]
    ties = 0
    for n in range(nstruct):
        if f(n) != shaft_root and abs(M.nodes[n][1] - 57.63) < 0.5 and math.hypot(M.nodes[n][0], M.nodes[n][2]) > 20:
            b, d = nearest(M.nodes, shaft_ring, M.nodes[n])
            if d < 10:
                M.link(n, b); ties += 1
    M.meta["platform_ties"] = ties
    more, longest = connect_to_supports(M, max_pairs=8, max_d=10.0)
    M.notes.append(f"The drawing is {ncomp} separate pieces. Stiff connectors join them: gaps under 5 cm are merged, the leg cages "
                   f"are tied to the shaft at the first platform ({ties} ties: they meet it 4-6 m from its corner nodes), and loose "
                   f"pieces are tied to the supported frame (longest link {longest:.1f} m)")
    # platform floors: in-plane diaphragms (a frame spider to a centre node at each level). The drawing shows the decks
    # but not the floor framing that braces the shaft base; without it the face nodes flap out of plane.
    M.group("diaphragm", "frame", 190e9, 0.0, {"A": 0.05, "Iy": 0.002, "Iz": 0.002, "J": 0.004}, label="platform diaphragm (added)", draw=False)
    for y in (57.63, 115.73, 276.13):
        ring = [n for n in range(nstruct) if abs(M.nodes[n][1] - y) < 0.3]
        c = M.node((0.0, y, 0.0))
        for n in ring:
            M.member(n, c, "diaphragm", 0.0)
    deg_now = collections.Counter(x for m in M.members for x in m[:2])
    # decorative iron, railings, lift, lantern: mass spread over the nearest well-framed structural nodes
    idxs = list(range(nstruct))
    grid = collections.defaultdict(list)
    for n in idxs:
        grid[tuple(int(c // 8) for c in M.nodes[n])].append(n)
    for m in mass_only:
        a, b = raw["nodes"][m["i"]], raw["nodes"][m["j"]]
        r = 0.5 * (m["r0"] + m["r1"])
        L = math.dist(a, b)
        heavy = m["bucket"] in ("Top_GlassPavilion", "Top_LanternRoof")
        w = (r * r * math.pi * L * 250.0) if heavy else math.pi * r * r * (2 * k - k * k) * L * rho
        mid = [(a[t] + b[t]) / 2 for t in range(3)]
        g = tuple(int(c // 8) for c in mid)
        cand = [x for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) for x in grid.get((g[0] + dx, g[1] + dy, g[2] + dz), [])] or idxs
        degc = deg_now
        framed = [x for x in cand if degc[x] >= 5] or cand
        near6 = sorted(framed, key=lambda x: math.dist(M.nodes[x], mid))[:6]
        for x in near6:
            M.mass[x] += w / len(near6)
    # platforms: superimposed dead + visitor load as mass on the deck-ring nodes at each level
    for y, area in ((57.63, 4200), (115.73, 1400), (276.13, 350)):
        deg = collections.Counter(x for m in M.members for x in m[:2])
        # platform weight goes to well-framed nodes (5+ members), as the platform girders would deliver it
        ring = [n for n, p in enumerate(M.nodes[:nstruct]) if abs(p[1] - y) < 1.5 and math.hypot(p[0], p[2]) > 3 and deg[n] >= 5]
        for n in ring:
            M.mass[n] += area * 400.0 / len(ring)   # 4 kN/m2 (finishes, fittings, crowds) as 400 kg/m2
    M.meta["platforms"] = [57.63, 115.73, 276.13]
    M.meta["profile"] = {"first": 57.63, "second": 115.73, "top": 276.13}
    M.assumptions += [f"All drawn iron is a thin tube of the drawn radius, wall = {k:.3f} r, so the ironwork weighs 7,300 t (the tower's recorded iron mass)",
                      "Puddled wrought iron: E 190 GPa, 7,700 kg/m3, yield 220 MPa",
                      "Riveted joints as rigid frame connections; legs pinned at the 32 ground posts",
                      "Arches and spandrels are decorative (as on the real tower): mass only, no stiffness",
                      "Railings, lift spine, lantern and pavilion: mass only",
                      "Platforms: 4 kN/m2 superimposed (finishes and crowds) on 4,200 / 1,400 / 350 m2",
                      "Platform floors added as in-plane diaphragms at 57.6, 115.7 and 276.1 m (the drawing omits the floor framing)"]
    M.save()


# ===================================================================== cable-stayed bridge
def bridge():
    raw = load("bridge")
    M = Model("bridge")
    DECK_Y, HALF, TOWER_X, Y_MERGE, MAST_TOP = 148.0, 380.0, 210.0, 236.0, 296.0
    steel = 210e9
    M.group("deck", "frame", steel, 16300 / 1.1, {"A": 1.1, "Iz": 4.0, "Iy": 55.0, "J": 8.0}, fy=355e6, label="box girder")
    M.group("leg", "frame", steel, 9400, {"A": 1.0, "Iy": 3.0, "Iz": 3.0, "J": 4.0}, fy=355e6, label="mast legs")
    M.group("needle", "frame", steel, 9400, {"A": 0.7, "Iy": 1.6, "Iz": 1.6, "J": 2.4}, fy=355e6, label="mast needle")
    M.group("strut", "frame", steel, 9400, {"A": 0.3, "Iy": 0.2, "Iz": 0.2, "J": 0.3}, fy=355e6, label="mast struts")
    M.group("pier", "frame", 36e9, 2500, {"A": 14.0, "Iy": 9.0, "Iz": 34.0, "J": 20.0}, fy=40e6, label="split pier blades")
    M.group("stay", "cable", 195e9, 7850, {"A": 0.012}, fy=1860e6, label="stay cables")
    M.group("bearing", "truss", steel, 0.0, {"A": 0.5}, label="pier bearing", draw=False)
    # stays from the generator, real towers only (the third, mid-span copy is the scene bug noted in the README)
    stays = []
    for m in raw["members"]:
        if m["bucket"] != "Tower_StayCables":
            continue
        a, b = raw["nodes"][m["i"]], raw["nodes"][m["j"]]
        top, bot = (a, b) if a[1] > b[1] else (b, a)
        if abs(abs(top[0]) - TOWER_X) < 1:
            stays.append((top, bot))
    M.meta["stays_in_scene"] = sum(1 for m in raw["members"] if m["bucket"] == "Tower_StayCables")
    M.meta["stays_modelled"] = len(stays)
    # deck spine at the anchor level, nodes at every anchor x and every bay joint
    ya = stays[0][1][1]
    xs = sorted({round(s[1][0], 3) for s in stays} | {round(-HALF + 20 * i, 3) for i in range(39)} | {-TOWER_X, TOWER_X})
    spine = {x: M.node((x, ya, 0.0)) for x in xs}
    for x0, x1 in zip(xs[:-1], xs[1:]):
        M.member(spine[x0], spine[x1], "deck", 1.0)
    for top, bot in stays:
        anc = M.node(bot)
        M.link(spine[round(bot[0], 3)], anc)
    # towers
    pier_top = {}
    for tx in (-TOWER_X, TOWER_X):
        lv = [14.0 + (DECK_Y - 14.0) * i / 10 for i in range(11)]
        blades = {}
        for sz in (-1, 1):
            pts = [M.node((tx, y, sz * (10.5 + 3.8 * math.sin(math.pi * (y - 14.0) / (DECK_Y - 14.0))))) for y in lv]
            for a, b in zip(pts[:-1], pts[1:]):
                M.member(a, b, "pier", 3.0)
            M.fix(pts[0])
            blades[sz] = pts
        # cross-head beam under the deck and a tie at mid-height
        head = M.node((tx, DECK_Y - 2.0, 0.0))
        for sz in (-1, 1):
            M.member(blades[sz][-1], head, "pier", 2.0)
        M.member(blades[-1][5], blades[1][5], "pier", 1.6)
        M.member(head, spine[tx], "bearing")
        pier_top[tx] = head
        # mast: twin legs to the merge, struts, needle; nodes at every stay anchor height
        anchors = sorted({round(t[1], 3) for t, _ in stays if abs(t[0] - tx) < 1})
        needle_y = sorted({Y_MERGE - 2.0, Y_MERGE, MAST_TOP} | {y for y in anchors if y >= Y_MERGE - 2.0})
        needle = {y: M.node((tx, y, 0.0)) for y in needle_y}
        for a, b in zip(needle_y[:-1], needle_y[1:]):
            M.member(needle[a], needle[b], "needle", 1.65)
        leg_nodes = {}
        for sz in (-1, 1):
            ys = sorted({DECK_Y - 2.0, 176.0, 206.0, Y_MERGE} | {y for y in anchors if y < Y_MERGE - 2.0})
            zf = lambda y: sz * (11.2 + (1.1 - 11.2) * (y - (DECK_Y - 2.0)) / (Y_MERGE - (DECK_Y - 2.0)))
            pts = {y: M.node((tx, y, zf(y))) for y in ys}
            for a, b in zip(ys[:-1], ys[1:]):
                M.member(pts[a], pts[b], "leg", 2.1)
            M.member(blades[sz][-1], pts[DECK_Y - 2.0], "leg", 2.1)
            M.link(pts[Y_MERGE], needle[Y_MERGE])
            leg_nodes[sz] = pts
        for yc in (176.0, 206.0):
            M.member(leg_nodes[-1][yc], leg_nodes[1][yc], "strut", 0.85)
        # stays: top anchors tied to the mast at their height
        for top, bot in stays:
            if abs(top[0] - tx) > 1:
                continue
            t = M.node(top)
            y = round(top[1], 3)
            host = needle.get(y) if y in needle else leg_nodes[1 if top[2] > 0 else -1].get(y)
            if host is None:
                host, _ = nearest(M.nodes, list(needle.values()), top)
            if host != t:
                M.link(t, host)
    for top, bot in stays:
        M.member(M.node(top), M.node(bot), "stay", 0.16)
    # abutments: west pinned (no torsion), east sliding
    M.fix(spine[xs[0]], "111100")
    M.fix(spine[xs[-1]], "011100")
    M.meta.update({"deck_y": ya, "spine": [spine[x] for x in xs], "spine_x": xs, "towers": [-TOWER_X, TOWER_X],
                   "pier_heads": [pier_top[-TOWER_X], pier_top[TOWER_X]], "deck_depth": 4.0, "deck_width": 24.0,
                   "lanes_z": [5.0, -5.0], "half_span": HALF})
    M.assumptions += ["Orthotropic steel box girder: A 1.1 m2, I_vertical 4.0 m4, I_lateral 55 m4, J 8 m4; dead load 160 kN/m",
                      "Steel masts (S355) as boxes: legs A 1.0 m2 / I 3.0 m4, needle A 0.7 / I 1.6, struts A 0.3 / I 0.2",
                      "Split pier blades: C50 concrete, A 14 m2 each, fixed at the caissons (y = 14 m)",
                      "88 stays, parallel strand, E 195 GPa, GUTS 1,860 MPa; areas resized to 45% GUTS after tuning",
                      "Deck floats longitudinally on the pier cross-heads (vertical bearing); west abutment pinned, east sliding",
                      "Deck and mast anchors tied to the spine and mast axes by rigid arms"]
    M.notes.append("Scene bug: the generator DEFs Tower_Canonical in place at x = 0 and also USEs it at x = +/-210 m, so the X3D shows a "
                   "third pylon and 44 extra stays in the middle of the main span. The model uses the two real towers (88 stays).")
    M.save(("spine", "pier_heads"))


# ===================================================================== Ferris wheel
def ferris():
    raw = load("ferris")
    M = Model("ferris")
    steel = dict(E=210e9, rho=7850, fy=355e6)
    HUB_Y = 137.0
    M.group("rim_chord", "frame", steel["E"], steel["rho"], {"tube": 0.12}, fy=steel["fy"], label="rim chords")
    M.group("rim_web", "frame", steel["E"], steel["rho"], {"tube": 0.12}, fy=steel["fy"], label="rim webbing")
    M.group("spoke", "cable", 160e9, 7850, {"A": 0.0064}, fy=1570e6, label="spoke cables")
    M.group("spindle", "frame", steel["E"], steel["rho"], {"A": 3.2, "Iy": 8.0, "Iz": 8.0, "J": 16.0}, fy=steel["fy"], label="hub spindle")
    M.group("pylon_chord", "frame", steel["E"], steel["rho"], {"tube": 0.1}, fy=steel["fy"], label="pylon chords")
    M.group("pylon_lattice", "frame", steel["E"], steel["rho"], {"tube": 0.1}, fy=steel["fy"], label="pylon lattice")
    role = {"Sector_RimChords": "rim_chord", "Sector_TrussWebbing": "rim_web",
            "Sector_TensionCables": "spoke", "Pylon_Fore_Chords": "pylon_chord", "Pylon_Fore_Lattice": "pylon_lattice",
            "Pylon_Fore_Bearings": "pylon_chord"}
    rotor, pylon = set(), set()
    spoke_hub_ends = []
    for m in raw["members"]:
        g = role.get(m["bucket"])
        if g is None:
            continue
        a, b = raw["nodes"][m["i"]], raw["nodes"][m["j"]]
        i, j = M.node(a), M.node(b)
        M.member(i, j, g, max(m["r0"], m["r1"]))
        (pylon if g.startswith("pylon") else rotor).update((i, j))
        if g == "spoke":
            ra, rb = math.hypot(a[0], a[1] - HUB_Y), math.hypot(b[0], b[1] - HUB_Y)
            spoke_hub_ends.append(i if ra < rb else j)
    # the spindle on the axis, with nodes where spokes and bearings meet it
    zs = sorted({-22.5, -19.5, 0.0, 19.5, 22.5} | {round(M.nodes[n][2], 3) for n in spoke_hub_ends})
    axis = {z: M.node((0.0, HUB_Y, z)) for z in zs}
    for a, b in zip(zs[:-1], zs[1:]):
        M.member(axis[a], axis[b], "spindle", 3.1)
    for n in set(spoke_hub_ends):
        M.link(n, axis[round(M.nodes[n][2], 3)])
    # bearings: pylon nodes near the spindle ends tie to it
    for zb in (-19.5, 19.5):
        near = [n for n in pylon if math.dist(M.nodes[n], (0.0, HUB_Y, zb)) < 8.0]
        for n in near:
            M.link(n, axis[zb])
        M.meta.setdefault("bearing_links", []).append(len(near))
    # pylon feet
    ymin = min(M.nodes[n][1] for n in pylon)
    for n in pylon:
        if M.nodes[n][1] < ymin + 1.5:
            M.fix(n)
    more, longest = connect_to_supports(M, max_pairs=4, max_d=8.0)
    M.notes.append(f"{more} connectors tie pylon lattice pieces that share no node with the chords (longest {longest:.1f} m)")
    # stitch rotor pieces that the drawing leaves apart (within 1.5 m)
    f = components(len(M.nodes), [(a, b) for a, b, *_ in M.members])
    main = collections.Counter(f(n) for n in rotor).most_common(1)[0][0]
    mains = [n for n in rotor if f(n) == main]
    stitched = 0
    for n in rotor:
        if f(n) != main:
            b, d = nearest(M.nodes, mains, M.nodes[n])
            if d < 1.5:
                M.link(n, b); stitched += 1
    M.notes.append(f"{stitched} rotor nodes joined to the main rim by connectors (gaps under 1.5 m)")
    # capsules: 36 x (12 t cabin + 2.4 t of passengers) on the rim node nearest each carrier, plus cradle steel
    rim = [n for n in rotor if math.hypot(M.nodes[n][0], M.nodes[n][1] - HUB_Y) > 110]
    caps = []
    for k in range(36):
        th = 2 * math.pi * k / 36
        n, _ = nearest(M.nodes, rim, (125.0 * math.cos(th), HUB_Y + 125.0 * math.sin(th), 0.0))
        M.mass[n] += 14400.0
        caps.append(n)
    # cradles and the outboard gold accent arcs: mass only (decorative chains, not load paths)
    cradle = sum(math.pi * m["r0"] ** 2 * 0.25 * math.dist(raw["nodes"][m["i"]], raw["nodes"][m["j"]]) * 7850
                 for m in raw["members"] if m["bucket"] in ("Capsule_GoldCradle", "Sector_RimGoldAccent"))
    for n in caps:
        M.mass[n] += cradle / 36
    M.meta.update({"hub_y": HUB_Y, "axis": [axis[z] for z in zs], "axis_z": zs, "rotor": sorted(rotor), "pylon": sorted(pylon),
                   "capsule_nodes": caps, "spoke_group": M.gidx["spoke"], "cradle_t": cradle / 1000})
    M.assumptions += ["Rim and pylons: S355 tubes of the drawn radius, wall = 0.12 r (rim) and 0.10 r (pylons)",
                      "144 spokes: locked-coil cables, A 6,400 mm2 (about 95 mm diameter), E 160 GPa, ultimate 1,570 MPa",
                      "Spoke hub ends tied rigidly to the 45 m spindle (A 3.2 m2, I 8 m4); bearings tie the spindle to the A-frames",
                      "36 capsules at 14.4 t each (12 t cabin + 30 passengers) on the nearest rim node, plus the cradle steel",
                      "The wheel is held against rotation by its drive (no free spin in the static model)",
                      "Capsule cradles and the outboard gold accent arcs: mass only"]
    M.save(("axis", "rotor", "pylon", "capsule_nodes"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (tensegrity, eiffel, bridge, ferris):
        f()
