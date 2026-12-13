"""Deformable adapters (Python engines): MuJoCo flex, Project Chrono (chain / FEA beams), NVIDIA Newton.

  .venv/bin/python deform/deform_py.py runs/ir/deform_catenary.json mujoco,newton-xpbd,newton-semi
  .mamba/chrono/bin/python deform/deform_py.py runs/ir/deform_cantilever.json chrono

Each engine may need a smaller internal step than the scene's 1/60 s for stability (explicit elasticity is
bounded by the stiffest element's w h < 2). The run records that inner step, so the comparison stays honest:
'needs 167 substeps' is itself a result.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np


def tets_of_grid(nx, ny, nz):
    idx = lambda i, j, k: (i * ny + j) * nz + k
    out = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                v = [idx(i, j, k), idx(i + 1, j, k), idx(i + 1, j + 1, k), idx(i, j + 1, k),
                     idx(i, j, k + 1), idx(i + 1, j, k + 1), idx(i + 1, j + 1, k + 1), idx(i, j + 1, k + 1)]
                T = ([[0, 1, 3, 4], [1, 2, 3, 6], [1, 4, 5, 6], [3, 4, 6, 7], [1, 3, 4, 6]] if (i + j + k) % 2 == 0
                     else [[1, 2, 0, 5], [2, 3, 0, 7], [2, 5, 6, 7], [0, 5, 7, 4], [2, 0, 5, 7]])
                out += [[v[a] for a in t] for t in T]
    return out


# ============================================================ MuJoCo flex
def mujoco_flex(ir, inner_dt):
    import mujoco
    g = ir["gravity"]
    n = len(ir["nodes"])
    if ir["kind"] == "rope":
        pts = " ".join(f"{x:.9g}" for p in ir["nodes"] for x in p)
        el = " ".join(f"{a} {b}" for a, b in ir["edges"])
        m_node = max(ir["masses"])
        body = (f'<flexcomp name="F" type="direct" dim="1" point="{pts}" element="{el}" mass="{m_node * n:.9g}" radius="0.005">'
                f'<edge equality="true" solref="0.004 1"/><contact contype="0" conaffinity="0"/><pin id="{" ".join(map(str, ir["pinned"]))}"/></flexcomp>')
        note = "flexcomp dim=1, inextensible edges as equality constraints"
    else:
        nx, ny, nz = ir["grid"]
        L, b, _ = ir["size"]
        mat = ir["material"]
        mass = mat["density"] * L * b * b
        o = ir["origin"]
        pos = [o[0] + L / 2, o[1] + b / 2, o[2] + b / 2]
        body = (f'<flexcomp name="F" type="grid" dim="3" count="{nx} {ny} {nz}" spacing="{L / (nx - 1):.9g} {b / (ny - 1):.9g} {b / (nz - 1):.9g}" '
                f'pos="{pos[0]:.9g} {pos[1]:.9g} {pos[2]:.9g}" mass="{mass:.9g}" radius="0.001">'
                f'<elasticity young="{mat["youngsModulus"]:.9g}" poisson="{mat["poissonRatio"]:.9g}" damping="0"/>'
                f'<edge equality="false"/><contact contype="0" conaffinity="0"/><pin gridrange="0 0 0 0 {ny - 1} {nz - 1}"/></flexcomp>')
        note = "flexcomp dim=3, linear elasticity (young, poisson), explicit passive forces"
    # MuJoCo 4.x integrates flex elasticity implicitly only under integrator="discrete"
    integ = "discrete" if ir["kind"] == "solid" else "implicitfast"
    xml = (f'<mujoco><option timestep="{inner_dt:.9g}" gravity="{g[0]} {g[1]} {g[2]}" integrator="{integ}"/>'
           f'<worldbody>{body}</worldbody></mujoco>')
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # flexcomp may number vertices differently from the IR: match by initial position
    P0 = data.flexvert_xpos.copy()
    ref = np.array(ir["nodes"])
    order = np.array([int(np.argmin(np.sum((P0 - q) ** 2, axis=1))) for q in ref])
    return {"version": f"MuJoCo {mujoco.__version__}", "notes": [note],
            "step": lambda h: mujoco.mj_step(model, data), "nodes": lambda: data.flexvert_xpos[order].ravel().copy()}


# ============================================================ Project Chrono
def chrono(ir, inner_dt):
    import pychrono as ch
    import pychrono.fea as fea
    V = lambda v: ch.ChVector3d(*v)
    sysm = ch.ChSystemSMC()
    sysm.SetGravitationalAcceleration(V(ir["gravity"]))
    if ir["kind"] == "rope":   # point masses held by exact distance constraints: the discrete chain itself
        sysm.SetSolverType(ch.ChSolver.Type_PSOR)
        sysm.GetSolver().AsIterative().SetMaxIterations(200)
        B = []
        for i, p in enumerate(ir["nodes"]):
            b = ch.ChBody()
            b.SetPos(V(p)); b.SetMass(ir["masses"][i]); b.SetInertiaXX(V([1e-6] * 3))
            b.SetFixed(i in ir["pinned"]); sysm.Add(b); B.append(b)
        for a, c in ir["edges"]:
            lk = ch.ChLinkDistance()
            lk.Initialize(B[a], B[c], False, V(ir["nodes"][a]), V(ir["nodes"][c]))
            sysm.Add(lk)
        nodes = lambda: np.array([[b.GetPos().x, b.GetPos().y, b.GetPos().z] for b in B]).ravel()
        note = "ChBody point masses + ChLinkDistance (exact inextensible links)"
    else:   # Euler-Bernoulli beam elements: the theory the analytic answer comes from
        nx = ir["grid"][0]
        L, b, _ = ir["size"]
        mat = ir["material"]
        mesh = fea.ChMesh()
        sec = fea.ChBeamSectionEulerAdvanced()
        sec.SetAsRectangularSection(b, b)
        sec.SetYoungModulus(mat["youngsModulus"])
        sec.SetShearModulusFromPoisson(mat["poissonRatio"])
        sec.SetDensity(mat["density"])
        sec.SetRayleighDamping(0.0)
        builder = fea.ChBuilderBeamEuler()
        y = ir["origin"][1] + b / 2
        builder.BuildBeam(mesh, sec, nx - 1, V([0, y, 0]), V([L, y, 0]), V([0, 1, 0]))
        beam_nodes = builder.GetLastBeamNodes()   # SWIG: hold the vector (and builder) or the node proxies dangle
        beam_nodes[0].SetFixed(True)
        tipnode = beam_nodes[len(beam_nodes) - 1]
        keep = (builder, beam_nodes, sec, mesh)
        mesh.SetAutomaticGravity(True)
        sysm.Add(mesh)
        sysm.SetSolverType(ch.ChSolver.Type_SPARSE_QR) if hasattr(ch.ChSolver, "Type_SPARSE_QR") else sysm.SetSolverType(ch.ChSolver.Type_MINRES)
        sysm.SetTimestepperType(ch.ChTimestepper.Type_EULER_IMPLICIT_LINEARIZED)
        ref = np.array(ir["nodes"])
        ny_, nz_ = ir["grid"][1], ir["grid"][2]
        cols = [[(i * ny_ + j) * nz_ + k for j in range(ny_) for k in range(nz_)] for i in range(nx)]

        def nodes(_keep=keep):   # beam node i sits on grid column i's axis: carry its deflection to the column
            out = ref.copy()
            for i, col in enumerate(cols):
                out[col, 1] = ref[col, 1] + (beam_nodes[i].GetPos().y - y)
            return out.ravel()
        note = f"FEA: {nx - 1} ChElementBeamEuler elements, rectangular section, linearized implicit Euler"
    return {"version": "Project Chrono (pychrono, conda-forge)", "notes": [note],
            "step": lambda h: sysm.DoStepDynamics(h), "nodes": nodes}


# ============================================================ NVIDIA Newton
def newton_engine(ir, inner_dt, solver_name):
    import newton
    import warp as wp
    wp.config.quiet = True
    B = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=tuple(ir["gravity"]))
    if ir["kind"] == "rope":
        for i, p in enumerate(ir["nodes"]):
            B.add_particle(tuple(p), (0.0, 0.0, 0.0), 0.0 if i in ir["pinned"] else ir["masses"][i], radius=0.005)
        ke = 2.0e4   # stiff springs: 'inextensible' to about 0.2 percent
        for a, c in ir["edges"]:
            B.add_spring(a, c, ke, 1.0, 0)
        note = f"particles + springs ke {ke:g} N/m"
    else:
        nx, ny, nz = ir["grid"]
        L, b, _ = ir["size"]
        E, nu, rho = ir["material"]["youngsModulus"], ir["material"]["poissonRatio"], ir["material"]["density"]
        mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
        B.add_soft_grid(pos=wp.vec3(*ir["origin"]), rot=wp.quat_identity(), vel=wp.vec3(0.0, 0.0, 0.0),
                        dim_x=nx - 1, dim_y=ny - 1, dim_z=nz - 1, cell_x=L / (nx - 1), cell_y=b / (ny - 1), cell_z=b / (nz - 1),
                        density=rho, k_mu=mu, k_lambda=lam, k_damp=0.0, fix_left=True)
        note = f"add_soft_grid, Neo-Hookean tets, Lame mu {mu:.3g} lambda {lam:.3g}"
    if solver_name == "vbd":
        B.color()   # VBD solves vertex blocks in parallel by graph colour
    model = B.finalize(device="cpu")
    s0, s1, ctl = model.state(), model.state(), model.control()
    S = newton.solvers
    solver = {"xpbd": lambda: S.SolverXPBD(model, iterations=20), "semi": lambda: S.SolverSemiImplicit(model),
              "vbd": lambda: S.SolverVBD(model)}[solver_name]()
    st = {"a": s0, "b": s1}
    P0 = s0.particle_q.numpy()
    ref = np.array(ir["nodes"])
    order = np.array([int(np.argmin(np.sum((P0 - q) ** 2, axis=1))) for q in ref])

    def step(h):
        a, b = st["a"], st["b"]
        a.clear_forces()
        solver.step(a, b, ctl, None, h)
        st["a"], st["b"] = b, a
    return {"version": f"Newton {newton.__version__} (CPU)", "notes": [note], "step": step,
            "nodes": lambda: st["a"].particle_q.numpy()[order].ravel().copy()}


# inner step per engine and scene: the largest that is stable (found by halving; recorded with the run)
INNER = {("mujoco", "rope"): 1 / 600, ("mujoco", "solid"): 1 / 600, ("chrono", "rope"): 1 / 600, ("chrono", "solid"): 1 / 600,
         ("newton-xpbd", "rope"): 1 / 600, ("newton-semi", "rope"): 1 / 6000, ("newton-xpbd", "solid"): 1 / 600,
         ("newton-semi", "solid"): 2e-5, ("newton-vbd", "rope"): 1 / 600, ("newton-vbd", "solid"): 1 / 600}
ENGINES = {"mujoco": mujoco_flex, "chrono": chrono, **{f"newton-{s}": (lambda ir, dt, s=s: newton_engine(ir, dt, s)) for s in ("xpbd", "semi", "vbd")}}


def run(ir, engine):
    h = ir["dt"]
    inner = INNER[(engine, ir["kind"])]
    sub = max(1, round(h / inner))
    e = ENGINES[engine](ir, h / sub)
    frames, ms = [e["nodes"]().round(6).tolist()], []
    for _ in range(round(ir["duration"] / h)):
        t0 = time.perf_counter()
        for _ in range(sub):
            e["step"](h / sub)
        ms.append((time.perf_counter() - t0) * 1000)
        frames.append(e["nodes"]().round(6).tolist())
    return {"engine": engine, "version": e["version"], "scene": ir["name"], "h": h, "substeps": sub, "notes": e["notes"],
            "stepMs": ms, "frames": frames}


if __name__ == "__main__":
    ir = json.load(open(sys.argv[1]))
    for eng in sys.argv[2].split(","):
        try:
            r = run(ir, eng)
            os.makedirs(f"runs/deform/{eng}", exist_ok=True)
            json.dump(r, open(f"runs/deform/{eng}/{ir['name']}__s1.json", "w"))
            ok = all(math.isfinite(x) for x in r["frames"][-1])
            print(f"RESULT {eng:12} {ir['name']:11} inner 1/{round(1 / (ir['dt'] / r['substeps']))} finite={ok} median={sorted(r['stepMs'])[len(r['stepMs']) // 2]:.2f}ms/frame", flush=True)
        except Exception as ex:   # noqa: BLE001
            print(f"RESULT {eng:12} {ir['name']:11} FAIL {type(ex).__name__}: {str(ex).splitlines()[0][:200] if str(ex) else ''}", flush=True)
