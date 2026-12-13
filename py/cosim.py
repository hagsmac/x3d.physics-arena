"""Co-simulation: a fast, loosely-disciplined engine keeps time; MuJoCo (RK4) shadows it as the authority.

  python py/cosim.py runs/ir/<scene>.json <js-engine> [--policy free|shadow|dr] [--tol-mm 5] [--tol-deg 1] [--every 1]

The pattern is DIS dead reckoning applied to physics. In DIS an entity's owner re-sends its true state only when
the receivers' extrapolation drifts past a threshold. Here the fast engine (Havok, Rapier, Bullet, Jolt: game
engines, cheap per step, free with physics: no gyroscopic torque, product-combined friction, soft stacks) is
the "receiver"; MuJoCo-RK4 is the "owner". Every `--every` outer steps the coordinator compares them:

  free    MuJoCo is not consulted (the fast engine alone)
  shadow  MuJoCo runs alongside and the divergence is measured, never corrected
  dr      dead reckoning: when position error > tol-mm or orientation error > tol-deg, the fast engine is
          snapped to MuJoCo's state (an "entity state update"), and the count of updates is the cost

The two engines live in different runtimes (Node and Python); they meet over a line-delimited JSON pipe, the shape
of an FMI co-simulation master and slave. Output: runs/cosim-<engine>-<policy>/<scene>__s1.json in the arena's run
format (scored by arena.score like any engine) plus a sync log.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from arena_py import mujoco_engine  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Worker:
    def __init__(self, engine, scene):
        self.p = subprocess.Popen(["node", os.path.join(ROOT, "js", "worker.mjs")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.init = self.call({"op": "init", "engine": engine, "scene": scene})

    def call(self, m):
        self.p.stdin.write(json.dumps(m) + "\n")
        self.p.stdin.flush()
        r = json.loads(self.p.stdout.readline())
        if not r.get("ok"):
            raise RuntimeError(r.get("error"))
        return r

    def close(self):   # "quit" gets no reply: the worker just exits
        try:
            self.p.stdin.write(json.dumps({"op": "quit"}) + "\n")
            self.p.stdin.close()
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


def qangle(a, b):
    d = abs(sum(x * y for x, y in zip(a, b)))
    return math.degrees(2 * math.acos(min(1.0, d)))


def run(scene_path, engine, policy="dr", tol_mm=5.0, tol_deg=1.0, every=1):
    sc = json.load(open(scene_path))
    h, n = sc["authored_dt"], round(sc["duration"] / sc["authored_dt"])
    dyn = [b["name"] for b in sc["bodies"] if not b["fixed"]]
    w = Worker(engine, sc)
    ref = mujoco_engine(sc, h, "RK4") if policy != "free" else None
    frames, step_ms, log = [], [], []
    updates, fast_ms, ref_ms = 0, 0.0, 0.0

    def snap(t, s):
        frames.append({"t": t, "s": s})

    snap(0.0, w.call({"op": "read"})["s"])
    for i in range(1, n + 1):
        a = time.perf_counter()
        fast_ms += w.call({"op": "step", "n": 1})["ms"]
        if ref:
            b = time.perf_counter()
            ref["step"](h)
            ref_ms += (time.perf_counter() - b) * 1000
        s = w.call({"op": "read"})["s"]
        if ref and i % every == 0:
            truth = {nm: ref["read"](nm) for nm in dyn}
            ep = max(math.dist(s[nm]["p"], truth[nm]["p"]) for nm in dyn) * 1000
            ea = max(qangle(s[nm]["q"], truth[nm]["q"]) for nm in dyn)
            fix = policy == "dr" and (ep > tol_mm or ea > tol_deg)
            if fix:
                w.call({"op": "write", "s": truth})
                s = truth
                updates += 1
            log.append({"t": round(i * h, 4), "err_mm": round(ep, 3), "err_deg": round(ea, 3), "update": fix})
        step_ms.append((time.perf_counter() - a) * 1000)
        snap(i * h, s)
    w.close()
    name = f"cosim-{engine}-{policy}"
    result = {
        "engine": name, "version": f"{w.init['version']} + MuJoCo RK4 authority" if ref else w.init["version"],
        "scene": sc["name"], "h": h, "substeps": 1,
        "settings": {"policy": policy, "tol_mm": tol_mm, "tol_deg": tol_deg, "every": every, "fast": w.init["settings"],
                     "updates": updates, "update_rate": round(updates / n, 4), "fast_ms": round(fast_ms, 2), "authority_ms": round(ref_ms, 2),
                     "max_err_mm": max((x["err_mm"] for x in log), default=0), "max_err_deg": max((x["err_deg"] for x in log), default=0)},
        "buildMs": 0, "stepMs": step_ms, "finite": all(math.isfinite(x) for f in frames for st in f["s"].values() for x in st["p"] + st["q"]),
        "frames": frames, "sync": log,
    }
    os.makedirs(os.path.join(ROOT, "runs", name), exist_ok=True)
    json.dump(result, open(os.path.join(ROOT, "runs", name, f"{sc['name']}__s1.json"), "w"))
    st = result["settings"]
    print(f"{name:28} {sc['name']:14} updates={updates}/{n} ({100 * updates / n:.1f}%)  max err {st['max_err_mm']:.1f} mm / {st['max_err_deg']:.2f} deg  "
          f"fast {st['fast_ms']:.0f} ms, authority {st['authority_ms']:.0f} ms", flush=True)
    return result


if __name__ == "__main__":
    a = sys.argv
    opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d
    run(a[1], a[2], opt("--policy", "dr"), opt("--tol-mm", 5.0), opt("--tol-deg", 1.0), opt("--every", 1))
