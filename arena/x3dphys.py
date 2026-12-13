"""X3D RigidBodyPhysics <-> one engine-neutral scene description (the "IR"), in SI units, Y up.

Every engine in the arena is driven from the same X3D file. The X3D side is ISO 19775-1 Rigid Body Physics
(RigidBodyCollection, RigidBody, CollidableShape, CollisionCollection, SingleAxisHingeJoint, BallJoint). What
X3D cannot say yet rides in MetadataSet name="physics:*" blocks, which any X3D browser loads and ignores:

  physics:authoredTimestep   the step the scene was authored at (ERP and CFM only mean something at a given h)
  physics:material           per-body friction and restitution (X3D's are per collection)
  physics:ccd                ask for continuous collision detection on a body
  physics:expect             the analytic answer the scorer checks against

The IR keeps X3D's ODE-shaped knobs and also their physical meaning (survey, section 5.1):
  ERP = hk/(hk+c), CFM = 1/(hk+c)   =>   k = ERP/(h CFM),  c = (1-ERP)/CFM
from which each adapter derives what its solver wants (XPBD compliance 1/k, MuJoCo solref (timeconst, dampratio),
Box2D/Jolt frequency and damping ratio).
"""
from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET

try:   # X3D from elsewhere is untrusted: refuse entity expansion (billion laughs) and external entities
    from defusedxml.ElementTree import parse as _parse
except ImportError:   # pragma: no cover - the venv installs defusedxml; plain ET does not resolve external entities
    _parse = ET.parse
from dataclasses import asdict, dataclass, field


@dataclass
class Shape:
    kind: str                      # box | sphere | capsule
    size: list[float]              # box: full extents; sphere: [r]; capsule: [r, half_height]


@dataclass
class Body:
    name: str
    shape: Shape
    mass: float = 1.0
    fixed: bool = False
    position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    orientation: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 1.0])   # quaternion xyzw
    linear_velocity: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    angular_velocity: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    friction: float = 0.5
    restitution: float = 0.0
    ccd: bool = False
    inertia: list[float] | None = None    # diagonal, body frame; None = from the shape


@dataclass
class Joint:
    name: str
    kind: str                      # hinge | ball | slider
    body1: str
    body2: str
    anchor: list[float]            # world, at bind time (X3D convention); slider: where body2's centre rests
    axis: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])
    spring: dict | None = None     # slider spring, compliance.Compliance as a dict (f, zeta, k, c, m_eff)
    legacy: dict | None = None     # slider soft stop authored the X3D 4.0 way: {"erp", "cfm"}


@dataclass
class Scene:
    name: str
    gravity: list[float]
    duration: float
    authored_dt: float
    iterations: int
    erp: float
    cfm: float
    bodies: list[Body]
    joints: list[Joint]
    expect: dict
    contact: dict | None = None    # contact compliance for the collection (compliance.Compliance as a dict)

    # the survey's section 5.1: ODE knobs back to physics
    def spring(self, h: float | None = None) -> dict:
        h = h or self.authored_dt
        if self.cfm <= 0:
            return {"k": math.inf, "c": 0.0, "note": "CFM 0: rigid constraint"}
        return {"k": self.erp / (h * self.cfm), "c": (1 - self.erp) / self.cfm}

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)


def inertia_of(shape: Shape, m: float) -> list[float]:
    if shape.kind == "box":
        x, y, z = shape.size
        return [m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12]
    if shape.kind == "sphere":
        r = shape.size[0]
        return [0.4 * m * r * r] * 3
    if shape.kind == "capsule":   # approximate as a cylinder along Y
        r, hh = shape.size
        L = 2 * hh
        side = m * (3 * r * r + L * L) / 12
        return [side, 0.5 * m * r * r, side]
    raise ValueError(shape.kind)


# ---------------------------------------------------------------- X3D -> IR

def _vec(s: str | None, n: int, default: list[float]) -> list[float]:
    if not s:
        return list(default)
    v = [float(t) for t in s.replace(",", " ").split()]
    return v[:n]


def _axis_angle_to_quat(r: list[float]) -> list[float]:
    x, y, z, a = r
    n = math.sqrt(x * x + y * y + z * z) or 1.0
    s = math.sin(a / 2)
    return [x / n * s, y / n * s, z / n * s, math.cos(a / 2)]


def _meta(el: ET.Element) -> dict:
    out = {}
    for ms in el.iter("MetadataSet"):
        name = ms.get("name", "")
        if not name.startswith("physics:"):
            continue
        vals = {}
        for m in ms:
            v = m.get("value", "")
            if m.tag in ("MetadataDouble", "MetadataFloat", "MetadataInteger"):
                nums = [float(t) for t in v.split()]
                vals[m.get("name")] = nums[0] if len(nums) == 1 else nums
            elif m.tag == "MetadataBoolean":
                vals[m.get("name")] = v.strip().lower() == "true"
            else:
                vals[m.get("name")] = v.strip().strip('"')
        out[name] = vals
    return out


def parse_x3d(path: str) -> Scene:
    root = _parse(path).getroot()
    col = root.find(".//RigidBodyCollection")
    if col is None:
        raise ValueError(f"{path}: no RigidBodyCollection")
    meta = _meta(root.find(".//Scene"))
    head = meta.get("physics:scene", {})
    bodies: list[Body] = []
    for rb in col.iter("RigidBody"):
        if rb.get("USE"):   # a joint's reference to a body declared elsewhere
            continue
        # names travel into MJCF, X3D replays and pages: identifier characters only
        name = re.sub(r"[^A-Za-z0-9_]", "_", rb.get("DEF") or f"B{len(bodies)}")[:64]
        shape_el = rb.find(".//CollidableShape/Shape")
        g = next((c for c in shape_el if c.tag in ("Box", "Sphere", "Capsule")), None)
        if g is None:
            raise ValueError(f"{path}: {name} has no Box, Sphere or Capsule")
        if g.tag == "Box":
            shape = Shape("box", _vec(g.get("size"), 3, [2, 2, 2]))
        elif g.tag == "Sphere":
            shape = Shape("sphere", [float(g.get("radius", "1"))])
        else:   # X3D 4.1 draft Capsule: radius + height (cylinder part)
            shape = Shape("capsule", [float(g.get("radius", "0.5")), float(g.get("height", "1")) / 2])
        bm = _meta(rb)
        mat = bm.get("physics:material", {})
        b = Body(
            name=name,
            shape=shape,
            mass=float(rb.get("mass", "1")),
            fixed=rb.get("fixed", "false") == "true",
            position=_vec(rb.get("position"), 3, [0, 0, 0]),
            orientation=_axis_angle_to_quat(_vec(rb.get("orientation"), 4, [0, 0, 1, 0])),
            linear_velocity=_vec(rb.get("linearVelocity"), 3, [0, 0, 0]),
            angular_velocity=_vec(rb.get("angularVelocity"), 3, [0, 0, 0]),
            friction=float(mat.get("friction", 0.5)),
            restitution=float(mat.get("restitution", 0.0)),
            ccd=bool(bm.get("physics:ccd", {}).get("enabled", False)),
        )
        if rb.get("inertia"):   # X3D: SFMatrix3f, body frame; the arena uses the diagonal
            m9 = _vec(rb.get("inertia"), 9, [1, 0, 0, 0, 1, 0, 0, 0, 1])
            b.inertia = [m9[0], m9[4], m9[8]]
        bodies.append(b)
    from . import compliance as cp
    authored_dt = float(head.get("authoredTimestep", 1 / 60))
    erp, cfm = float(col.get("errorCorrection", "0.8")), float(col.get("constantForceMix", "0.0001"))
    bodies_by = {b.name: b for b in bodies}
    mass_of = lambda n: None if bodies_by[n].fixed else bodies_by[n].mass
    joints: list[Joint] = []
    for j in col.iter("SliderJoint"):
        b1 = re.sub(r"[^A-Za-z0-9_]", "_", j.find("./RigidBody[@containerField='body1']").get("USE") or "")[:64]
        b2 = re.sub(r"[^A-Za-z0-9_]", "_", j.find("./RigidBody[@containerField='body2']").get("USE") or "")[:64]
        axis = _vec(j.get("axis"), 3, [0, 1, 0])
        n = math.sqrt(sum(a * a for a in axis)) or 1.0
        axis = [a / n for a in axis]
        jm = _meta(j).get("physics:compliance", {})
        lo, hi = float(j.get("minSeparation", "0")), float(j.get("maxSeparation", "1"))
        rest = float(jm.get("restSeparation", lo if lo == hi else 0.5 * (lo + hi)))
        p1 = bodies_by[b1].position
        m_eff = cp.effective_mass(mass_of(b1), mass_of(b2))
        spring = cp.resolve(jm, m_eff, authored_dt)
        legacy = None
        if spring is None and lo == hi:   # X3D 4.0 soft stop: stopErrorCorrection + the collection's CFM
            legacy = {"erp": float(j.get("stopErrorCorrection", "1")), "cfm": cfm}
        joints.append(Joint(name=re.sub(r"[^A-Za-z0-9_]", "_", j.get("DEF", f"slider{len(joints)}"))[:64], kind="slider",
                            body1=b1, body2=b2, anchor=[p1[i] + axis[i] * rest for i in range(3)], axis=axis,
                            spring=spring.to_dict() if spring else None, legacy=legacy))
    for tag, kind in (("SingleAxisHingeJoint", "hinge"), ("BallJoint", "ball")):
        for j in col.iter(tag):
            b1 = j.find("./RigidBody[@containerField='body1']")
            b2 = j.find("./RigidBody[@containerField='body2']")
            joints.append(Joint(
                name=j.get("DEF", f"{kind}{len(joints)}"), kind=kind,
                body1=re.sub(r"[^A-Za-z0-9_]", "_", b1.get("USE") or "")[:64], body2=re.sub(r"[^A-Za-z0-9_]", "_", b2.get("USE") or "")[:64],
                anchor=_vec(j.get("anchorPoint"), 3, [0, 0, 0]),
                axis=_vec(j.get("axis"), 3, [0, 0, 1]),
            ))
    return Scene(
        name=re.sub(r"[^A-Za-z0-9_-]", "_", str(head.get("name", path.rsplit("/", 1)[-1].removesuffix(".x3d"))))[:64],
        gravity=_vec(col.get("gravity"), 3, [0, -9.8, 0]),
        duration=float(head.get("duration", 3.0)),
        authored_dt=authored_dt,
        iterations=int(col.get("iterations", "10")),
        erp=erp,
        cfm=cfm,
        bodies=bodies,
        joints=joints,
        expect=meta.get("physics:expect", {}),
        contact=_contact(root, bodies, authored_dt),
    )


def _contact(root, bodies, h):
    """Contact compliance on the CollisionCollection: physics:compliance, mass taken as the lightest dynamic body
    (the one whose rest penetration the author is describing)."""
    from . import compliance as cp
    cc = root.find(".//CollisionCollection")
    spec = _meta(cc).get("physics:compliance", {}) if cc is not None else {}
    dyn = [b.mass for b in bodies if not b.fixed]
    c = cp.resolve(spec, min(dyn) if dyn else 1.0, h)
    return c.to_dict() if c else None


# ---------------------------------------------------------------- IR -> X3D (authoring and replay)

def _f(v) -> str:
    return " ".join(f"{x:.6g}" for x in v)


def _quat_to_axis_angle(q: list[float]) -> list[float]:
    x, y, z, w = q
    w = max(-1.0, min(1.0, w))
    a = 2 * math.acos(w)
    s = math.sqrt(max(1e-12, 1 - w * w))
    return [x / s, y / s, z / s, a] if a > 1e-9 else [0, 0, 1, 0]


def _mfstring(v: str) -> str:
    """One X3D MFString item, safe inside a single-quoted XML attribute."""
    v = v.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', '\\"').replace("'", "&apos;")
    return f'\'"{v}"\''


def _geom(s: Shape) -> str:
    if s.kind == "box":
        return f'<Box size="{_f(s.size)}"/>'
    if s.kind == "sphere":
        return f'<Sphere radius="{s.size[0]:.6g}"/>'
    return f'<Capsule radius="{s.size[0]:.6g}" height="{2 * s.size[1]:.6g}"/>'


def scene_to_x3d(sc: Scene) -> str:
    """Author the conformance scene as standard X3D 4.0 Rigid Body Physics plus physics:* metadata."""
    def _md(k, v):
        if isinstance(v, bool):
            return f'<MetadataBoolean name="{k}" value="{str(v).lower()}"/>'
        if isinstance(v, str):
            return f'<MetadataString name="{k}" value={_mfstring(v)}/>'
        return f'<MetadataDouble name="{k}" value="{_f(v) if isinstance(v, list) else v}"/>'
    exp = "".join(_md(k, v) for k, v in sc.expect.items())
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!DOCTYPE X3D PUBLIC "ISO//Web3D//DTD X3D 4.0//EN" "https://www.web3d.org/specifications/x3d-4.0.dtd">',
        '<X3D profile="Full" version="4.0">',
        f'<head><component name="RigidBodyPhysics" level="2"/><meta name="title" content="{sc.name}"/></head>',
        '<Scene>',
        '<MetadataSet name="physics:scene">'
        f'<MetadataString name="name" value={_mfstring(sc.name)}/>'
        f'<MetadataDouble name="authoredTimestep" value="{sc.authored_dt:.9g}"/>'
        f'<MetadataDouble name="duration" value="{sc.duration:.6g}"/></MetadataSet>',
        f'<MetadataSet name="physics:expect">{exp}</MetadataSet>',
        f'<RigidBodyCollection DEF="WORLD" gravity="{_f(sc.gravity)}" iterations="{sc.iterations}" '
        f'errorCorrection="{sc.erp:.6g}" constantForceMix="{sc.cfm:.6g}" autoDisable="false">',
    ]
    for b in sc.bodies:
        aa = _quat_to_axis_angle(b.orientation)
        extra = f' inertia="{b.inertia[0]:.6g} 0 0 0 {b.inertia[1]:.6g} 0 0 0 {b.inertia[2]:.6g}"' if b.inertia else ""
        meta = (f'<MetadataSet name="physics:material" containerField="metadata"><MetadataDouble name="friction" value="{b.friction:.6g}"/>'
                f'<MetadataDouble name="restitution" value="{b.restitution:.6g}"/></MetadataSet>')
        out.append(
            f'<RigidBody DEF="{b.name}" mass="{b.mass:.6g}" fixed="{str(b.fixed).lower()}" position="{_f(b.position)}" '
            f'orientation="{_f(aa)}" linearVelocity="{_f(b.linear_velocity)}" angularVelocity="{_f(b.angular_velocity)}"{extra}>'
            + meta
            + (('<MetadataSet name="physics:ccd"><MetadataBoolean name="enabled" value="true"/></MetadataSet>') if b.ccd else "")
            + f'<CollidableShape containerField="geometry" DEF="{b.name}_COL"><Shape containerField="shape">{_geom(b.shape)}</Shape></CollidableShape>'
            + '</RigidBody>')
    by = {b.name: b for b in sc.bodies}
    for j in sc.joints:
        if j.kind == "slider":
            p1 = by[j.body1].position
            rest = sum((j.anchor[i] - p1[i]) * j.axis[i] for i in range(3))
            if j.legacy:   # the X3D 4.0 way: a stop at the rest separation, softened by ERP and the collection's CFM
                fields = f'minSeparation="{rest:.6g}" maxSeparation="{rest:.6g}" stopErrorCorrection="{j.legacy["erp"]:.6g}"'
                md = ""
            else:          # the proposal: physical units, loose stops
                fields = f'minSeparation="{rest - 10:.6g}" maxSeparation="{rest + 10:.6g}"'
                md = ('<MetadataSet name="physics:compliance" containerField="metadata">'
                      f'<MetadataDouble name="frequency" value="{j.spring["f"]:.9g}"/>'
                      f'<MetadataDouble name="dampingRatio" value="{j.spring["zeta"]:.9g}"/>'
                      f'<MetadataDouble name="restSeparation" value="{rest:.9g}"/></MetadataSet>') if j.spring else ""
            out.append(f'<SliderJoint DEF="{j.name}" containerField="joints" axis="{_f(j.axis)}" {fields}>{md}'
                       f'<RigidBody USE="{j.body1}" containerField="body1"/><RigidBody USE="{j.body2}" containerField="body2"/></SliderJoint>')
            continue
        tag = {"hinge": "SingleAxisHingeJoint", "ball": "BallJoint"}[j.kind]
        axis = f' axis="{_f(j.axis)}"' if j.kind == "hinge" else ""
        out.append(f'<{tag} DEF="{j.name}" containerField="joints" anchorPoint="{_f(j.anchor)}"{axis}>'
                   f'<RigidBody USE="{j.body1}" containerField="body1"/><RigidBody USE="{j.body2}" containerField="body2"/></{tag}>')
    cmd = ""
    if sc.contact:
        cmd = ('<MetadataSet name="physics:compliance" containerField="metadata">'
               f'<MetadataDouble name="frequency" value="{sc.contact["f"]:.9g}"/>'
               f'<MetadataDouble name="dampingRatio" value="{sc.contact["zeta"]:.9g}"/></MetadataSet>')
    out.append('<CollisionCollection containerField="collider" appliedParameters=\'"BOUNCE" "FRICTION_COEFFICIENT-2"\'>' + cmd
               + "".join(f'<CollidableShape USE="{b.name}_COL"/>' for b in sc.bodies) + '</CollisionCollection>')
    out += ['</RigidBodyCollection>', '</Scene>', '</X3D>']
    return "\n".join(out) + "\n"
