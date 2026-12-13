"""The conformance suite: nine X3D scenes, each with an analytic answer (survey sections 7 and 8).

  python -m arena.suite          # writes scenes/*.x3d

Each scene isolates one thing engines disagree about. X3D's CollisionCollection carries one bounce and one
friction value for the whole collection, so every pair here sets the same value on both bodies: an engine
that combines by product (mu^2, e^2) instead of average/geometric/max shows up as a measured deviation, not
a hidden setting.
"""
from __future__ import annotations

import math
import os

from .x3dphys import Body, Joint, Scene, Shape, inertia_of, scene_to_x3d

G = 9.81
H = 1 / 60


def ground(mu=0.5, e=0.0):
    return Body("GROUND", Shape("box", [20, 1, 20]), mass=0, fixed=True, position=[0, -0.5, 0], friction=mu, restitution=e)


def base(name, bodies, joints=(), duration=3.0, gravity=(0, -G, 0), expect=None):
    return Scene(name=name, gravity=list(gravity), duration=duration, authored_dt=H, iterations=10,
                 erp=0.2, cfm=1e-5, bodies=list(bodies), joints=list(joints), expect=expect or {})


def bounce():
    e, h0 = 0.8, 0.9
    ball = Body("BALL", Shape("sphere", [0.1]), mass=1, position=[0, 0.1 + h0, 0], restitution=e, friction=0.3)
    return base("bounce", [ground(0.3, e), ball], duration=2.5,
                expect={"what": "first rebound apex = e^2 * drop height", "e": e, "drop": h0, "apex": e * e * h0})


def pendulum():
    L, w, m, th0 = 1.0, 0.05, 1.0, math.radians(10)
    d = L / 2
    I_c = m * (L * L + w * w) / 12
    I_p = I_c + m * d * d
    T0 = 2 * math.pi * math.sqrt(I_p / (m * G * d))
    T = T0 * (1 + th0 ** 2 / 16 + 11 * th0 ** 4 / 3072)   # finite-amplitude series
    pivot = [0.0, 2.0, 0.0]
    cx, cy = d * math.sin(th0), pivot[1] - d * math.cos(th0)
    rod = Body("ROD", Shape("box", [w, L, w]), mass=m, position=[cx, cy, 0],
               orientation=[0, 0, math.sin(th0 / 2), math.cos(th0 / 2)], friction=0)
    anchor = Body("ANCHOR", Shape("sphere", [0.01]), mass=0, fixed=True, position=[0, 2.5, 0])
    return base("pendulum", [anchor, rod], [Joint("HINGE", "hinge", "ANCHOR", "ROD", pivot, [0, 0, 1])], duration=10,
                expect={"what": "physical-pendulum period, 10 degree amplitude", "period": T, "theta0": th0,
                        "pivot": pivot, "d": d, "I_pivot": I_p})


def incline(mu, name):
    th = math.radians(30)
    g = [G * math.sin(th), -G * math.cos(th), 0]
    box = Body("BLOCK", Shape("box", [0.2, 0.2, 0.2]), mass=1, position=[0, 0.1, 0], friction=mu)
    slides = mu < math.tan(th)
    a = G * (math.sin(th) - mu * math.cos(th)) if slides else 0.0
    return base(name, [ground(mu), box], duration=1.5, gravity=g,
                expect={"what": "30 degree incline (tilted gravity): a = g(sin - mu cos), or stick", "mu": mu,
                        "accel": a, "slides": slides})


def stack10():
    s = 0.4
    boxes = [Body(f"B{i}", Shape("box", [s, s, s]), mass=1, position=[0, s / 2 + i * s, 0], friction=0.6) for i in range(10)]
    return base("stack10", [ground(0.6)] + boxes, duration=4,
                expect={"what": "ten 0.4 m boxes stay stacked", "top_y": s / 2 + 9 * s, "max_drift": 0.02})


def mass_ratio():
    s = 0.5
    ms = [1, 100, 1000]
    boxes = [Body(f"M{i}", Shape("box", [s, s, s]), mass=m, position=[0, s / 2 + i * s, 0], friction=0.6) for i, m in enumerate(ms)]
    return base("mass_ratio", [ground(0.6)] + boxes, duration=4,
                expect={"what": "1 : 100 : 1000 kg stack, heaviest on top", "top_y": s / 2 + 2 * s, "max_drift": 0.02})


def cradle():
    r, gap = 0.1, 0.001   # real cradles hang with hairline gaps: collisions are sequential, as the textbook answer assumes
    balls = [Body(f"C{i}", Shape("sphere", [r]), mass=1, position=[i * (2 * r + gap), 1, 0], restitution=1.0, friction=0.0) for i in range(1, 5)]
    striker = Body("C0", Shape("sphere", [r]), mass=1, position=[-0.1, 1, 0], linear_velocity=[1, 0, 0], restitution=1.0, friction=0.0)
    return base("cradle", [striker] + balls, duration=1.5, gravity=(0, 0, 0),
                expect={"what": "Newton's cradle, e = 1, zero g: the striker's momentum ends in the last ball",
                        "final_vx": [0, 0, 0, 0, 1.0]})


def dzhanibekov():
    m, size = 1.0, [0.2, 0.6, 1.0]
    sh = Shape("box", size)
    I = inertia_of(sh, m)
    w = [0.01, 5.0, 0.01]
    L = math.sqrt(sum((I[i] * w[i]) ** 2 for i in range(3)))
    E = 0.5 * sum(I[i] * w[i] ** 2 for i in range(3))
    body = Body("T", sh, mass=m, position=[0, 2, 0], angular_velocity=w, friction=0)
    return base("dzhanibekov", [body], duration=10, gravity=(0, 0, 0),
                expect={"what": "torque-free spin about the intermediate axis: flips; |L| and E conserved",
                        "L": L, "E": E, "inertia": I})


def tunnel():
    ball = Body("BULLET", Shape("sphere", [0.05]), mass=0.1, position=[-2, 1, 0], linear_velocity=[60, 0, 0],
                restitution=0.5, friction=0, ccd=True)
    wall = Body("WALL", Shape("box", [0.02, 2, 2]), mass=0, fixed=True, position=[0, 1, 0], restitution=0.5, friction=0)
    return base("tunnel", [wall, ball], duration=0.25, gravity=(0, 0, 0),
                expect={"what": "60 m/s ball vs 2 cm wall (1 m per step at 60 Hz): CCD must stop it", "wall_x": 0.0})


SUITE = [bounce, pendulum, lambda: incline(0.3, "incline_slide"), lambda: incline(0.7, "incline_stick"),
         stack10, mass_ratio, cradle, dzhanibekov, tunnel]


def build(out="scenes"):
    os.makedirs(out, exist_ok=True)
    names = []
    for make in SUITE:
        sc = make()
        with open(os.path.join(out, sc.name + ".x3d"), "w") as f:
            f.write(scene_to_x3d(sc))
        names.append(sc.name)
    return names


if __name__ == "__main__":
    print(build())
