"""The Python half of the arena: MuJoCo, Project Chrono, Drake and NVIDIA Newton (several solvers), one contract.

  python py/arena_py.py runs/ir/<scene>.json <engine|all> [--substeps n]

Same output format as js/arena.mjs, so one scorer reads every engine. Y is up everywhere (gravity carries the
direction), quaternions are xyzw in the files, and each adapter converts at its own boundary.

Mappings worth reading (survey section 5.1, made concrete):
  * MuJoCo has no restitution coefficient. A contact is a damped spring with solref = (timeconst, dampratio).
    A bounce of e corresponds to the damped oscillator whose half-cycle keeps velocity ratio e:
        e = exp(-zeta*pi/sqrt(1-zeta^2))   =>   zeta = -ln e / sqrt(pi^2 + ln^2 e)
  * Reduced coordinates (MuJoCo, Featherstone): a hinge to a fixed body becomes the child's only joint; free
    bodies get a free joint. Maximal-coordinate solvers keep every body free and add the hinge as a constraint.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np


def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]


def qconj(q):
    return [-q[0], -q[1], -q[2], q[3]]


def qrot(q, v):
    r = qmul(qmul(q, [v[0], v[1], v[2], 0.0]), qconj(q))
    return r[:3]


def local(b, p):
    return qrot(qconj(b["orientation"]), [p[i] - b["position"][i] for i in range(3)])


def inertia(b):
    if b.get("inertia"):
        return b["inertia"]
    m, s = b["mass"], b["shape"]
    if s["kind"] == "box":
        x, y, z = s["size"]
        return [m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12]
    if s["kind"] == "sphere":
        r = s["size"][0]
        return [0.4 * m * r * r] * 3
    r, hh = s["size"]
    L = 2 * hh
    side = m * (3 * r * r + L * L) / 12
    return [side, 0.5 * m * r * r, side]


def zeta_for_restitution(e: float) -> float:
    if e <= 0:
        return 1.0
    if e >= 1:
        return 1e-4   # exactly 0 reads as a mixed-sign solref; MuJoCo then silently swaps in its default contact
    l = math.log(e)
    return -l / math.sqrt(math.pi ** 2 + l * l)


# ============================================================ MuJoCo (reduced coordinates, convex soft contacts)
def mujoco_engine(sc, h_inner, integrator="implicitfast"):
    import mujoco
    by = {b["name"]: b for b in sc["bodies"]}
    hinge_child = {j["body2"]: j for j in sc["joints"] if by[j["body1"]]["fixed"]}

    def geom(b, extra=""):
        s = b["shape"]
        e = b["restitution"]
        # The damped-oscillator mapping only holds when the contact is resolved in time: measured here, e = 0.815
        # for e = 0.8 at 240 Hz with a 0.08 s contact, but 1.2 to 10 (energy injected) when a contact spans 2-3
        # steps at 60 Hz. So bouncy contacts get a contact time of >= 5 steps (and >= 0.08 s); others stay stiff.
        tc = max(0.08, 5.0 * h_inner) if e > 0 else max(0.02, 2.5 * h_inner)
        sol = f'solref="{tc:.5g} {zeta_for_restitution(e):.5g}"'
        if sc.get("contact"):   # physical contact compliance: direct, mass-normalised form, impedance pinned near 1
            w = 2 * math.pi * sc["contact"]["f"]
            # impedance at MuJoCo's floor: rest sink = (1 - d) g / w^2 (see compliance.mujoco_solref)
            sol = f'solref="{-w * w:.9g} {-2 * sc["contact"]["zeta"] * w:.9g}" solimp="0.0001 0.0001 0.001 0.5 2" margin="0"'
        fr = f'friction="{b["friction"]:.5g} 0.005 0.0001"'
        if s["kind"] == "box":
            g = f'type="box" size="{" ".join(f"{x / 2:.6g}" for x in s["size"])}"'
        elif s["kind"] == "sphere":
            g = f'type="sphere" size="{s["size"][0]:.6g}"'
        else:   # MuJoCo capsules run along local z; the IR's run along y
            g = f'type="capsule" size="{s["size"][0]:.6g} {s["size"][1]:.6g}" quat="0.7071068 0.7071068 0 0"'
        return f'<geom name="{b["name"]}_g" {g} {fr} {sol} condim="3" {extra}/>'

    wq = lambda q: f"{q[3]:.9g} {q[0]:.9g} {q[1]:.9g} {q[2]:.9g}"
    parts = []
    for b in sc["bodies"]:
        if b["fixed"]:
            parts.append(f'<body name="{b["name"]}" pos="{" ".join(map(str, b["position"]))}" quat="{wq(b["orientation"])}">{geom(b)}</body>')
            continue
        I = inertia(b)
        inert = f'<inertial pos="0 0 0" mass="{b["mass"]:.9g}" diaginertia="{I[0]:.9g} {I[1]:.9g} {I[2]:.9g}"/>'
        if b["name"] in hinge_child and hinge_child[b["name"]]["kind"] == "slider":
            j = hinge_child[b["name"]]
            if not j.get("spring"):
                raise ValueError("MuJoCo has no ERP/CFM: a legacy soft stop is not expressible")
            ax = qrot(qconj(b["orientation"]), j["axis"])
            ref = sum((j["anchor"][i] - b["position"][i]) * j["axis"][i] for i in range(3))   # qpos 0 = initial pose
            jt = (f'<joint name="{j["name"]}" type="slide" axis="{ax[0]:.9g} {ax[1]:.9g} {ax[2]:.9g}" '
                  f'stiffness="{j["spring"]["k"]:.9g}" damping="{j["spring"]["c"]:.9g}" springref="{ref:.9g}"/>')
        elif b["name"] in hinge_child:
            j = hinge_child[b["name"]]
            a = local(b, j["anchor"])
            ax = qrot(qconj(b["orientation"]), j["axis"])
            jt = f'<joint name="{j["name"]}" type="{"hinge" if j["kind"] == "hinge" else "ball"}" pos="{a[0]:.9g} {a[1]:.9g} {a[2]:.9g}" axis="{ax[0]:.9g} {ax[1]:.9g} {ax[2]:.9g}" damping="0"/>'
        else:
            jt = f'<freejoint name="{b["name"]}_free"/>'
        parts.append(f'<body name="{b["name"]}" pos="{" ".join(map(str, b["position"]))}" quat="{wq(b["orientation"])}">{jt}{inert}{geom(b)}</body>')
    g = sc["gravity"]
    xml = (f'<mujoco model="{sc["name"]}"><option timestep="{h_inner:.9g}" gravity="{g[0]:.9g} {g[1]:.9g} {g[2]:.9g}" '
           f'integrator="{integrator}" iterations="{max(50, sc["iterations"])}" cone="elliptic" impratio="1"/>'
           f'<worldbody>{"".join(parts)}</worldbody></mujoco>')
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    # initial velocities: free joints take [v, w] in qvel (linear world, angular local); hinges take theta_dot
    for b in sc["bodies"]:
        if b["fixed"]:
            continue
        bid = model.body(b["name"]).id
        jid = model.body_jntadr[bid]
        if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            adr = model.jnt_dofadr[jid]
            data.qvel[adr:adr + 3] = b["linear_velocity"]
            data.qvel[adr + 3:adr + 6] = qrot(qconj(b["orientation"]), b["angular_velocity"])
    mujoco.mj_forward(model, data)
    v6 = np.zeros(6)

    def read(n):
        bid = model.body(n).id
        q = data.xquat[bid]
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, bid, v6, 0)   # world frame [w, v]
        return {"p": data.xpos[bid].tolist(), "q": [q[1], q[2], q[3], q[0]], "v": v6[3:].tolist(), "w": v6[:3].tolist()}

    return {
        "version": f"MuJoCo {mujoco.__version__}",
        "settings": {"solver": "Newton (convex optimisation), elliptic cones", "integrator": integrator,
                     "restitution": "mapped to solref dampratio: zeta = -ln e / sqrt(pi^2 + ln^2 e), with a contact time >= 5 steps (>= 0.08 s)",
                     "joints": "reduced coordinates (hinge to a fixed body is the child's own dof)", "ccd": "none (discrete)",
                     "mjcf": xml},
        "step": lambda h: mujoco.mj_step(model, data),
        "read": read,
        "fixed_dt": True,   # the model's timestep is h_inner already
    }


# ============================================================ Project Chrono (NSC complementarity, maximal coordinates)
def chrono_engine(sc, h_inner):
    import pychrono as ch
    con = sc.get("contact")
    sysm = ch.ChSystemSMC() if con else ch.ChSystemNSC()
    if con:   # penalty contact, linear (Hooke): kn = k; Chrono multiplies gn by the pair's effective mass, so gn = c / m
        sysm.SetContactForceModel(ch.ChSystemSMC.Hooke)
        sysm.UseMaterialProperties(False)
    sysm.SetCollisionSystemType(ch.ChCollisionSystem.Type_BULLET)
    sysm.SetGravitationalAcceleration(ch.ChVector3d(*sc["gravity"]))
    sysm.SetSolverType(ch.ChSolver.Type_BARZILAIBORWEIN)
    sysm.GetSolver().AsIterative().SetMaxIterations(max(50, sc["iterations"] * 5))
    sysm.SetMaxPenetrationRecoverySpeed(1.0)
    V = lambda v: ch.ChVector3d(*v)
    Q = lambda q: ch.ChQuaterniond(q[3], q[0], q[1], q[2])
    by_name = {b["name"]: b for b in sc["bodies"]}
    H = {}
    for b in sc["bodies"]:
        mat = ch.ChContactMaterialSMC() if con else ch.ChContactMaterialNSC()
        mat.SetFriction(b["friction"])
        mat.SetRestitution(b["restitution"])
        if con:
            mat.SetKn(con["k"]); mat.SetGn(con["c"] / con["m_eff"]); mat.SetKt(0.0); mat.SetGt(0.0)
        s = b["shape"]
        if s["kind"] == "box":
            body = ch.ChBodyEasyBox(*s["size"], 1000, False, True, mat)
        elif s["kind"] == "sphere":
            body = ch.ChBodyEasySphere(s["size"][0], 1000, False, True, mat)
        else:
            body = ch.ChBodyEasyCylinder(ch.ChAxis_Y, s["size"][0], 2 * s["size"][1], 1000, False, True, mat)
        body.SetPos(V(b["position"]))
        body.SetRot(Q(b["orientation"]))
        if b["fixed"]:
            body.SetFixed(True)
        else:
            body.SetMass(b["mass"])
            body.SetInertiaXX(V(inertia(b)))
            body.SetPosDt(V(b["linear_velocity"]))
            body.SetAngVelParent(V(b["angular_velocity"]))
            body.SetSleepingAllowed(False) if hasattr(body, "SetSleepingAllowed") else None
        sysm.Add(body)
        H[b["name"]] = body
    for j in sc["joints"]:
        if j["kind"] == "slider":   # translational spring-damper, rest length 0.5 m so its direction never degenerates
            if not j.get("spring"):
                raise ValueError("Chrono has no ERP/CFM: a legacy soft stop is not expressible")
            ax = np.array(j["axis"], float) / np.linalg.norm(j["axis"])
            p1 = np.array(j["anchor"]) - 0.5 * ax
            sp = ch.ChLinkTSDA()
            sp.Initialize(H[j["body1"]], H[j["body2"]], False, V(p1.tolist()), V(by_name[j["body2"]]["position"]))
            sp.SetRestLength(0.5); sp.SetSpringCoefficient(j["spring"]["k"]); sp.SetDampingCoefficient(j["spring"]["c"])
            sysm.Add(sp)
            continue
        # Chrono's revolute joint turns about the Z axis of its frame: align Z with the X3D hinge axis
        ax = np.array(j["axis"], float); ax /= np.linalg.norm(ax)
        z = np.array([0.0, 0.0, 1.0]); c = np.cross(z, ax); d = float(z @ ax)
        q = [c[0], c[1], c[2], 1 + d] if d > -0.999999 else [1.0, 0.0, 0.0, 0.0]
        n = math.sqrt(sum(x * x for x in q)); q = [x / n for x in q]
        link = ch.ChLinkLockRevolute() if j["kind"] == "hinge" else ch.ChLinkLockSpherical()
        link.Initialize(H[j["body1"]], H[j["body2"]], ch.ChFramed(V(j["anchor"]), Q(q)))
        sysm.Add(link)

    def read(n):
        b = H[n]
        p, r, v, w = b.GetPos(), b.GetRot(), b.GetPosDt(), b.GetAngVelParent()
        return {"p": [p.x, p.y, p.z], "q": [r.e1, r.e2, r.e3, r.e0], "v": [v.x, v.y, v.z], "w": [w.x, w.y, w.z]}

    return {
        "version": f"Project Chrono {getattr(ch, 'CHRONO_VERSION', '')} (pychrono, conda-forge)".replace("  ", " "),
        "settings": {"system": "SMC (penalty, Hooke)" if con else "NSC (non-smooth, complementarity)", "solver": "Barzilai-Borwein", "collision": "Bullet-based",
                     "ccd": "none", "joints": "ChLinkLock (maximal coordinates)"},
        "step": lambda h: sysm.DoStepDynamics(h),
        "read": read,
    }


# ============================================================ NVIDIA Newton (Warp; one model, several solvers)
def newton_engine(sc, h_inner, solver_name):
    import newton
    import warp as wp
    wp.config.quiet = True
    by = {b["name"]: b for b in sc["bodies"]}
    B = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=tuple(sc["gravity"]))
    idx = {}
    tf = lambda p, q: wp.transform(tuple(p), wp.quat(*q))

    con = sc.get("contact")
    kek = {"ke": con["k"], "kd": con["c"]} if con else {}   # penalty contact per point (semi-implicit, Featherstone)

    def shape(body, b):
        s = b["shape"]
        cfg = newton.ModelBuilder.ShapeConfig(mu=b["friction"], restitution=b["restitution"], density=0.0, **kek)
        if s["kind"] == "box":
            B.add_shape_box(body, hx=s["size"][0] / 2, hy=s["size"][1] / 2, hz=s["size"][2] / 2, cfg=cfg)
        elif s["kind"] == "sphere":
            B.add_shape_sphere(body, radius=s["size"][0], cfg=cfg)
        else:
            B.add_shape_capsule(body, radius=s["size"][0], half_height=s["size"][1], cfg=cfg)

    hinge_child = {j["body2"]: j for j in sc["joints"] if by[j["body1"]]["fixed"]}
    for b in sc["bodies"]:
        if b["fixed"]:   # static geometry on the world body, placed by the shape transform
            s = b["shape"]
            cfg = newton.ModelBuilder.ShapeConfig(mu=b["friction"], restitution=b["restitution"], **kek)
            x = tf(b["position"], b["orientation"])
            if s["kind"] == "box":
                B.add_shape_box(-1, xform=x, hx=s["size"][0] / 2, hy=s["size"][1] / 2, hz=s["size"][2] / 2, cfg=cfg)
            else:
                B.add_shape_sphere(-1, xform=x, radius=s["size"][0], cfg=cfg)
            continue
        I = inertia(b)
        imat = wp.mat33(I[0], 0, 0, 0, I[1], 0, 0, 0, I[2])
        if b["name"] in hinge_child and hinge_child[b["name"]]["kind"] == "slider":
            j = hinge_child[b["name"]]
            if not j.get("spring"):
                raise ValueError("Newton has no ERP/CFM: a legacy soft stop is not expressible")
            link = B.add_link(xform=tf(b["position"], b["orientation"]), mass=b["mass"], inertia=imat, lock_inertia=True)
            shape(link, b)
            jid = B.add_joint_prismatic(-1, link, parent_xform=wp.transform(tuple(j["anchor"]), wp.quat_identity()),
                                        child_xform=wp.transform((0.0, 0.0, 0.0), wp.quat(*qconj(b["orientation"]))),
                                        axis=tuple(j["axis"]), stiffness=j["spring"]["k"], damping=j["spring"]["c"], rest_q=0.0)
            B.add_articulation([jid])
            idx[b["name"]] = link
        elif b["name"] in hinge_child:
            j = hinge_child[b["name"]]
            link = B.add_link(xform=tf(b["position"], b["orientation"]), mass=b["mass"], inertia=imat, lock_inertia=True)
            shape(link, b)
            a = local(b, j["anchor"])
            jid = B.add_joint_revolute(-1, link, parent_xform=wp.transform(tuple(j["anchor"]), wp.quat_identity()),
                                       child_xform=wp.transform(tuple(a), wp.quat(*qconj(b["orientation"]))),
                                       axis=tuple(j["axis"]))
            B.add_articulation([jid])
            idx[b["name"]] = link
        else:
            body = B.add_body(xform=tf(b["position"], b["orientation"]), mass=b["mass"], inertia=imat, lock_inertia=True)
            shape(body, b)
            idx[b["name"]] = body
    model = B.finalize(device="cpu")
    s0, s1, ctl = model.state(), model.state(), model.control()
    qd = s0.body_qd.numpy()
    for n, i in idx.items():   # Newton body velocities: [linear, angular], world frame
        qd[i, :3] = by[n]["linear_velocity"]
        qd[i, 3:] = by[n]["angular_velocity"]
    s0.body_qd.assign(qd)
    newton.eval_ik(model, s0, s0.joint_q, s0.joint_qd)
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    pipe = newton.CollisionPipeline(model)
    contacts = pipe.contacts()
    S = newton.solvers
    solver = {
        "xpbd": lambda: S.SolverXPBD(model, iterations=max(4, sc["iterations"] // 2), enable_restitution=True),
        "semi": lambda: S.SolverSemiImplicit(model),
        "featherstone": lambda: S.SolverFeatherstone(model),
        "mujoco": lambda: S.SolverMuJoCo(model),
        "kamino": lambda: S.SolverKamino(model),
        "steel": lambda: S.SolverSteel(model),
    }[solver_name]()
    state = {"a": s0, "b": s1}

    def step(h):
        a, b = state["a"], state["b"]
        a.clear_forces()
        pipe.collide(a, contacts)
        solver.step(a, b, ctl, contacts, h)
        state["a"], state["b"] = b, a

    def read(n):
        i = idx[n]
        q = state["a"].body_q.numpy()[i]
        v = state["a"].body_qd.numpy()[i]
        return {"p": q[:3].tolist(), "q": q[3:].tolist(), "v": v[:3].tolist(), "w": v[3:].tolist()}

    return {
        "version": f"Newton {newton.__version__} / Warp {wp.__version__} (CPU)",
        "settings": {"solver": solver_name, "device": "cpu (no CUDA on this Mac)", "ccd": "none"},
        "step": step,
        "read": read,
    }


ENGINES = {
    "mujoco": mujoco_engine,
    "mujoco-rk4": lambda sc, h: mujoco_engine(sc, h, "RK4"),
    "chrono": chrono_engine,
    **{f"newton-{s}": (lambda sc, h, s=s: newton_engine(sc, h, s)) for s in ("xpbd", "semi", "featherstone", "mujoco", "kamino", "steel")},
}


def run(sc, engine, substeps=1):
    h = sc["authored_dt"]
    t0 = time.perf_counter()
    e = ENGINES[engine](sc, h / substeps)
    build_ms = (time.perf_counter() - t0) * 1000
    n = round(sc["duration"] / h)
    dyn = [b["name"] for b in sc["bodies"] if not b["fixed"]]
    snap = lambda t: {"t": t, "s": {nm: e["read"](nm) for nm in dyn}}
    frames, step_ms = [snap(0.0)], []
    for i in range(1, n + 1):
        a = time.perf_counter()
        for _ in range(substeps):
            e["step"](h / substeps)
        step_ms.append((time.perf_counter() - a) * 1000)
        frames.append(snap(i * h))
    finite = all(all(math.isfinite(x) for x in st["p"] + st["q"]) for f in frames for st in f["s"].values())
    return {"engine": engine, "version": e["version"], "scene": sc["name"], "h": h, "substeps": substeps,
            "settings": e["settings"], "buildMs": build_ms, "stepMs": step_ms, "finite": finite, "frames": frames}


if __name__ == "__main__":
    ir, which = sys.argv[1], sys.argv[2]
    sub = int(sys.argv[sys.argv.index("--substeps") + 1]) if "--substeps" in sys.argv else 1
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "runs"
    sc = json.load(open(ir))
    for eng in (list(ENGINES) if which == "all" else which.split(",")):
        try:
            r = run(sc, eng, sub)
            os.makedirs(os.path.join(out, eng), exist_ok=True)
            json.dump(r, open(os.path.join(out, eng, f"{sc['name']}__s{sub}.json"), "w"))
            ms = sorted(r["stepMs"])
            print(f"{eng:20} {sc['name']:14} s{sub} ok finite={r['finite']} median={ms[len(ms) // 2]:.3f}ms  {r['version']}", flush=True)
        except Exception as ex:   # one engine failing must not stop the others
            print(f"{eng:20} {sc['name']:14} s{sub} FAIL {type(ex).__name__}: {str(ex).splitlines()[0][:160] if str(ex) else ''}", flush=True)
