"""Solver-neutral compliance: one physical description of "how soft", mapped to every engine's own knob.

X3D 4.0 says how soft a contact or a joint stop is with ODE's two numbers, errorCorrection (ERP) and
constantForceMix (CFM). They are not physical quantities. For a step h they stand for a spring k and a damper c:

    ERP = h k / (h k + c)        CFM = 1 / (h k + c)
    k   = ERP / (h CFM)          c   = (1 - ERP) / CFM

so the same file means a different spring at a different step: authored at 60 Hz and run at 240 Hz, k is 4x
stiffer and the oscillation frequency doubles (c happens to survive). Most engines written since ~2015 dropped
ERP/CFM for a physical pair, and they converged on two equivalent forms:

    absolute      stiffness k [N/m or N m/rad], damping c [N s/m]       PhysX drives, Havok force springs,
                                                                         MuJoCo joints, Chrono, Newton, XPBD (1/k)
    normalised    frequency f [Hz], damping ratio zeta [-]                Box2D v3, Jolt, Rapier, Oimo, MuJoCo solref

They meet through the constraint's effective mass m:  w = 2 pi f,  k = m w^2,  c = 2 zeta m w.
The normalised form is the better default for authoring: it does not change when a body's mass does, it says
directly how a constraint will look (2 Hz wobble, 30% damped), and stability has one rule, w h < 2 for an
explicit integrator. This module is the arena's single source for all of those conversions.

The proposal it backs (PROPOSAL-compliance.md) adds the normalised pair to X3D joints and collision
collections, keeps ERP/CFM readable as legacy input at physics:authoredTimestep, and records which engines can
honour the request exactly, approximately, or not at all (EXPRESSIBILITY below, measured by the arena).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

TAU = 2 * math.pi


@dataclass
class Compliance:
    """A spring-damper in both forms. Build it with from_frequency or from_stiffness, never by hand."""
    f: float          # natural frequency, Hz (0 = rigid)
    zeta: float       # damping ratio
    k: float          # stiffness, N/m (N m/rad for angular)
    c: float          # damping, N s/m (N m s/rad)
    m_eff: float      # effective mass (kg, or kg m^2 for angular) the two forms were related through

    @property
    def omega(self) -> float:
        return TAU * self.f

    def to_dict(self) -> dict:
        return asdict(self)


def from_frequency(f: float, zeta: float, m_eff: float) -> Compliance:
    w = TAU * f
    return Compliance(f, zeta, m_eff * w * w, 2 * zeta * m_eff * w, m_eff)


def from_stiffness(k: float, c: float, m_eff: float) -> Compliance:
    w = math.sqrt(k / m_eff)
    return Compliance(w / TAU, c / (2 * m_eff * w) if w > 0 else 0.0, k, c, m_eff)


def effective_mass(m1: float | None, m2: float | None) -> float:
    """Reduced mass of a two-body constraint; None or 0 means fixed (infinite mass)."""
    inv = sum(1 / m for m in (m1, m2) if m)
    return 1 / inv if inv > 0 else math.inf


# ------------------------------------------------------------------ ODE / X3D 4.0 (h-dependent by construction)

def to_erp_cfm(c: Compliance, h: float) -> tuple[float, float]:
    d = h * c.k + c.c
    return h * c.k / d, 1 / d


def from_erp_cfm(erp: float, cfm: float, h: float, m_eff: float) -> Compliance:
    return from_stiffness(erp / (h * cfm), (1 - erp) / cfm, m_eff)


def legacy_drift(erp: float, cfm: float, h_authored: float, h_run: float, m_eff: float) -> dict:
    """What an ODE-style runtime makes of a soft stop when it steps at h_run instead of h_authored."""
    a, r = from_erp_cfm(erp, cfm, h_authored, m_eff), from_erp_cfm(erp, cfm, h_run, m_eff)
    return {"authored": a.to_dict(), "run": r.to_dict(), "k_ratio": r.k / a.k, "f_ratio": r.f / a.f,
            "zeta_ratio": r.zeta / a.zeta if a.zeta else math.nan}


# ------------------------------------------------------------------ per-engine native parameters

def mujoco_solref(c: Compliance) -> dict:
    """MuJoCo's soft constraints obey  a1 + d (b v + k r) = (1 - d) a0  (MuJoCo docs, 'Soft constraints'), and in
    the direct form solref = (-stiffness, -damping) the engine divides k and b by the impedance d itself. The
    upshot, measured in the arena: a contact oscillates at sqrt(stiffness) for any d, but rests at a penetration
    of (1 - d) g / stiffness. d is not a spring parameter: it is the fraction of the external load the constraint
    takes instantly. MuJoCo's default solimp (d = 0.9..0.95) therefore sinks 5-10% as deep as a Hooke spring of
    the same frequency. A Hooke contact needs d at MuJoCo's floor (mjMINIMP = 1e-4) and solref (-w^2, -2 zeta w)."""
    w = c.omega
    return {"solref": (-w * w, -2 * c.zeta * w), "solimp": (1e-4, 1e-4, 0.001, 0.5, 2)}


def xpbd(c: Compliance) -> dict:
    """XPBD (Macklin et al. 2016): compliance alpha = 1/k, damping beta (gamma = alpha beta / h); time-step free."""
    return {"compliance": 1 / c.k if c.k else 0.0, "damping": c.c}


def spook(c: Compliance, h: float) -> dict:
    """SPOOK (Lacoursiere 2007), cannon.js's solver: stiffness k plus a relaxation d in TIME STEPS. Holding a
    physical damper c needs d = c / (k h): the same file run at a finer step needs a larger d."""
    return {"stiffness": c.k, "relaxation": c.c / (c.k * h) if c.k else 0.0}


def bullet2_spring(c: Compliance) -> dict:
    """Bullet 2's btGeneric6DofSpringConstraint (the one ammo.js binds) applies k as an explicit force through a
    velocity motor, and its 'damping' is a 0..1 factor divided by the solver iteration count, not N s/m. There is
    no mapping for c; 1 means 'no extra damping'. btGeneric6DofSpring2Constraint fixes this but ammo.js does not
    bind it."""
    return {"stiffness": c.k, "damping": 1.0, "lost": "damping c has no physical counterpart"}


# For each engine: what it accepts for a joint spring and for contact softness, and how faithful that is.
#   exact      the engine takes physical units (k, c or f, zeta) and the result should not depend on h
#   h-bound    the engine's own parameters are tied to the step (ERP/CFM, SPOOK relaxation in steps)
#   partial    some of the pair maps; the rest is lost or reinterpreted
#   none       not expressible
EXPRESSIBILITY = {
    "mujoco":        {"joint": ("exact", "joint stiffness/damping (implicit damping in implicitfast)"),
                      "contact": ("exact", "solref (-w^2, -2 zeta w) with solimp d = 1e-4; the default d = 0.9 sinks 10% as deep")},
    "mujoco-rk4":    {"joint": ("exact", "joint stiffness/damping, RK4"), "contact": ("exact", "solref direct form, solimp d = 1e-4")},
    "rapier":        {"joint": ("exact", "prismatic motor, MotorModel.ForceBased (k, c)"),
                      "contact": ("partial", "one global contact_natural_frequency + damping ratio, plus allowed penetration")},
    "rapier-native": {"joint": ("exact", "prismatic motor, force-based"), "contact": ("partial", "global contact softness")},
    "havok":         {"joint": ("exact", "axis motor SPRING_FORCE (k, c)"), "contact": ("none", "contacts are rigid")},
    "physx":         {"joint": ("exact", "D6 drive (k, c), force drive"),
                      "contact": ("partial", "compliant contact: restitution = -k per contact point; physx-js-webidl does not bind PxMaterial::setDamping, so c is lost")},
    "jolt":          {"joint": ("exact", "slider limits SpringSettings, frequency mode (f, zeta)"), "contact": ("none", "contacts are rigid")},
    "bullet":        {"joint": ("partial", "6DoF spring: k as explicit force; damping is unitless (no c)"),
                      "contact": ("none", "setContactStiffnessAndDamping exists in Bullet >= 2.85 but ammo.js does not bind it")},
    "cannon":        {"joint": ("partial", "Spring: explicit force (k, c), unstable for w h > 2"),
                      "contact": ("h-bound", "SPOOK stiffness + relaxation in steps")},
    "oimo":          {"joint": ("exact", "prismatic limit SpringDamper (f, zeta)"), "contact": ("none", "contacts are rigid")},
    "chrono":        {"joint": ("exact", "ChLinkTSDA (k, c)"), "contact": ("exact", "SMC system, Hooke model, kn/gn per material")},
    "newton-semi":   {"joint": ("exact", "prismatic joint target_ke/target_kd"), "contact": ("exact", "shape ke/kd")},
    "newton-xpbd":   {"joint": ("exact", "prismatic joint target_ke/target_kd"), "contact": ("partial", "contact relaxation, not k/c")},
    "newton-featherstone": {"joint": ("exact", "joint target_ke/target_kd"), "contact": ("exact", "shape ke/kd")},
    "newton-mujoco": {"joint": ("exact", "joint target_ke/kd through MuJoCo actuators"), "contact": ("partial", "MuJoCo default solref")},
}


def resolve(spec: dict, m_eff: float, h_authored: float) -> Compliance | None:
    """One physics:compliance block -> a Compliance, whichever form the author used.

    Precedence when a file carries more than one description of the same constraint (for example a 4.0 file
    upgraded by hand, keeping its ERP/CFM next to a new frequency): physical units win, frequency over stiffness,
    and ERP/CFM is read only when nothing else is there, always at the AUTHORED step, never the runtime's.
    """
    if not spec:
        return None
    if "frequency" in spec:
        return from_frequency(float(spec["frequency"]), float(spec.get("dampingRatio", 0.0)), m_eff)
    if "stiffness" in spec:
        return from_stiffness(float(spec["stiffness"]), float(spec.get("damping", 0.0)), m_eff)
    if "errorCorrection" in spec and "constantForceMix" in spec:
        return from_erp_cfm(float(spec["errorCorrection"]), float(spec["constantForceMix"]), h_authored, m_eff)
    return None


if __name__ == "__main__":   # self-check: round trips and the drift table
    c = from_frequency(2.0, 0.1, 1.0)
    assert abs(from_stiffness(c.k, c.c, 1.0).f - 2.0) < 1e-12 and abs(from_stiffness(c.k, c.c, 1.0).zeta - 0.1) < 1e-12
    for h in (1 / 60, 1 / 240):
        e, m = to_erp_cfm(c, h)
        back = from_erp_cfm(e, m, h, 1.0)
        assert abs(back.k - c.k) < 1e-9 and abs(back.c - c.c) < 1e-9
    e, m = to_erp_cfm(c, 1 / 60)
    print(f"2 Hz, zeta 0.1, 1 kg authored at 60 Hz: ERP={e:.4f} CFM={m:.4g}")
    for hz in (30, 60, 120, 240, 1000):
        d = legacy_drift(e, m, 1 / 60, 1 / hz, 1.0)
        print(f"  run at {hz:4d} Hz -> f = {d['run']['f']:.3f} Hz  zeta = {d['run']['zeta']:.4f}  (k x{d['k_ratio']:.2f})")
