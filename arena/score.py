"""Score every run against the analytic answer carried in its X3D scene (physics:expect).

  python -m arena.score            # reads runs/<engine>/<scene>__s<n>.json, writes runs/results.json + results.md

Verdicts use the referee's vocabulary: PASS (within tolerance), NEAR (within 3x), FAR, and BLEW UP for a run
that produced non-finite numbers. Every metric is a physical quantity with its unit, never an opaque score.
"""
from __future__ import annotations

import glob
import json
import math
import os
import statistics

import numpy as np


def qrot(q, v):
    x, y, z, w = q
    # rotation matrix from a unit quaternion (xyzw)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R @ np.asarray(v, float), R


def track(run, body):
    t = np.array([f["t"] for f in run["frames"]])
    P = np.array([f["s"][body]["p"] for f in run["frames"]], float)
    Q = np.array([f["s"][body]["q"] for f in run["frames"]], float)
    V = np.array([f["s"][body]["v"] for f in run["frames"]], float)
    W = np.array([f["s"][body]["w"] for f in run["frames"]], float)
    return t, P, Q, V, W


def verdict(err, tol):
    if err is None or not math.isfinite(err):
        return "FAR"
    return "PASS" if err <= tol else "NEAR" if err <= 3 * tol else "FAR"


# ------------------------------------------------------------------ per-scene metrics
def bounce(run, sc):
    t, P, Q, V, W = track(run, "BALL")
    r, drop, e = 0.1, sc["expect"]["drop"], sc["expect"]["e"]
    up = np.where((V[:-1, 1] < 0) & (V[1:, 1] >= 0))[0]
    if not len(up):
        return {"e_eff": None, "err": None, "verdict": "FAR", "note": "never rebounded"}
    i0 = up[0] + 1
    down = np.where(V[i0:, 1] < 0)[0]
    i1 = i0 + (down[0] if len(down) else len(V) - i0 - 1)
    apex = float(P[i0:i1 + 1, 1].max() - r)
    e_eff = math.sqrt(max(apex, 0) / drop)
    err = abs(e_eff - e)
    return {"e_eff": round(e_eff, 4), "expected": e, "err": round(err, 4), "verdict": verdict(err, 0.03),
            "headline": f"e = {e_eff:.3f} (X3D bounce {e})"}


def pendulum(run, sc):
    t, P, Q, V, W = track(run, "ROD")
    ex = sc["expect"]
    pivot = np.array(ex["pivot"])
    rod = next(b for b in sc["bodies"] if b["name"] == "ROD")
    # the pivot expressed in the rod's own frame at t=0, carried along by each pose: joint separation
    _, R0 = qrot(rod["orientation"], [0, 0, 0])
    pl = R0.T @ (pivot - np.array(rod["position"]))
    sep = np.array([np.linalg.norm(P[i] + qrot(Q[i], pl)[0] - pivot) for i in range(len(t))])
    theta = np.arctan2(P[:, 0] - pivot[0], pivot[1] - P[:, 1])
    cross = np.where((theta[:-1] > 0) & (theta[1:] <= 0))[0]
    # sub-step zero crossings by linear interpolation
    tc = [t[i] + (t[i + 1] - t[i]) * theta[i] / (theta[i] - theta[i + 1]) for i in cross]
    period = float(np.mean(np.diff(tc))) if len(tc) >= 2 else None
    m, d, I = rod["mass"], ex["d"], ex["I_pivot"]
    g = 9.81
    E = 0.5 * I * W[:, 2] ** 2 + m * g * (P[:, 1] - (pivot[1] - d))
    amp = m * g * d * (1 - math.cos(ex["theta0"]))
    drift = float((E[-1] - E[0]) / amp)
    err = abs(period - ex["period"]) / ex["period"] if period else None
    v = verdict(err, 0.005)
    if v == "PASS" and abs(drift) > 0.05:
        v = "NEAR"
    return {"period": period and round(period, 5), "expected": round(ex["period"], 5), "period_err_pct": err and round(100 * err, 3),
            "energy_drift_pct": round(100 * drift, 2), "joint_sep_mm": round(1000 * float(sep.max()), 3), "verdict": v,
            "headline": f"T = {period:.4f} s vs {ex['period']:.4f} s, energy {100 * drift:+.1f} %" if period else "did not swing"}


def incline(run, sc):
    t, P, Q, V, W = track(run, "BLOCK")
    ex = sc["expect"]
    T = t[-1]
    x = float(P[-1, 0] - P[0, 0])
    if ex["slides"]:
        a_eff = 2 * x / (T * T)
        err = abs(a_eff - ex["accel"]) / ex["accel"]
        return {"accel": round(a_eff, 4), "expected": round(ex["accel"], 4), "err_pct": round(100 * err, 2), "verdict": verdict(err, 0.03),
                "headline": f"a = {a_eff:.3f} m/s² vs {ex['accel']:.3f} (mu {ex['mu']})"}
    return {"slip_mm": round(1000 * abs(x), 2), "verdict": verdict(abs(x), 0.005), "headline": f"slipped {1000 * abs(x):.1f} mm (should stick, mu {ex['mu']})"}


def stack(run, sc, names):
    tops, drift = [], 0.0
    for n in names:
        t, P, Q, V, W = track(run, n)
        b = next(x for x in sc["bodies"] if x["name"] == n)
        drift = max(drift, float(np.max(np.linalg.norm(P[:, [0, 2]] - np.array(b["position"])[[0, 2]], axis=1))))
        tops.append(P[-1, 1])
    top_err = abs(tops[-1] - sc["expect"]["top_y"])
    v = verdict(max(top_err, drift), 0.02)
    return {"top_err_mm": round(1000 * top_err, 2), "max_drift_mm": round(1000 * drift, 2), "verdict": v,
            "headline": f"top {1000 * top_err:.1f} mm off, drift {1000 * drift:.1f} mm"}


def cradle(run, sc):
    vx = np.array([run["frames"][-1]["s"][f"C{i}"]["v"][0] for i in range(5)])
    want = np.array(sc["expect"]["final_vx"])
    err = float(np.linalg.norm(vx - want))
    p, E = float(vx.sum()), float(0.5 * (vx ** 2).sum())
    conserved = abs(p - 1) < 0.02 and abs(E - 0.5) < 0.02
    v = verdict(err, 0.05)
    if v == "FAR" and conserved:
        v = "NEAR"   # momentum and energy kept, the impulse just spread (simultaneous-contact solve)
    if not abs(p - 1) < 0.02:
        v = "FAR"
    return {"final_vx": [round(float(x), 3) for x in vx], "err": round(err, 3), "momentum": round(p, 4), "energy": round(E, 4),
            "verdict": v, "headline": f"last ball {vx[-1]:.2f} m/s, others |{np.abs(vx[:-1]).max():.2f}|, momentum {p:.3f}"}


def dzhanibekov(run, sc):
    t, P, Q, V, W = track(run, "T")
    I = np.diag(sc["expect"]["inertia"])
    Ls, Es, wy = [], [], []
    for q, w in zip(Q, W):
        _, R = qrot(q, [0, 0, 0])
        wb = R.T @ w
        Ls.append(np.linalg.norm(I @ wb))
        Es.append(0.5 * wb @ I @ wb)
        wy.append(wb[1])
    L0, E0 = sc["expect"]["L"], sc["expect"]["E"]
    dL = (Ls[-1] - L0) / L0
    dE = (Es[-1] - E0) / E0
    flips = int(np.sum(np.diff(np.sign(wy)) != 0))
    err = max(abs(dL), abs(dE))
    v = verdict(err, 0.01)
    if flips == 0:
        v = "FAR"
    return {"flips": flips, "L_drift_pct": round(100 * dL, 2), "E_drift_pct": round(100 * dE, 2), "verdict": v,
            "headline": f"{flips} flips, |L| {100 * dL:+.1f} %, E {100 * dE:+.1f} %"}


def tunnel(run, sc):
    t, P, Q, V, W = track(run, "BULLET")
    x = float(P[:, 0].max())
    ok = x < -0.05 + 0.03   # the ball's surface may touch the wall face, never cross it
    return {"max_x": round(x, 3), "verdict": "PASS" if ok else "FAR", "headline": "stopped at the wall" if ok else f"tunnelled to x = {P[-1, 0]:.2f} m"}


SCORERS = {
    "bounce": bounce, "pendulum": pendulum, "incline_slide": incline, "incline_stick": incline,
    "stack10": lambda r, s: stack(r, s, [f"B{i}" for i in range(10)]),
    "mass_ratio": lambda r, s: stack(r, s, ["M0", "M1", "M2"]),
    "cradle": cradle, "dzhanibekov": dzhanibekov, "tunnel": tunnel,
}


def main(root="runs"):
    scenes = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(f"{root}/ir/*.json")}
    rows = []
    for f in sorted(glob.glob(f"{root}/*/*__s*.json")):
        run = json.load(open(f))
        sc = scenes[run["scene"]]
        ms = sorted(run["stepMs"])
        base = {"engine": run["engine"], "version": run["version"], "scene": run["scene"], "substeps": run["substeps"],
                "median_ms": round(ms[len(ms) // 2], 4), "p99_ms": round(ms[min(len(ms) - 1, int(0.99 * len(ms)))], 4),
                "settings": run["settings"]}
        if not run["finite"]:
            rows.append({**base, "verdict": "BLEW UP", "headline": "non-finite state"})
            continue
        try:
            rows.append({**base, **SCORERS[run["scene"]](run, sc)})
        except Exception as ex:   # a scorer crash is a finding about the run, not a reason to stop
            rows.append({**base, "verdict": "FAR", "headline": f"unscorable: {type(ex).__name__}: {ex}"})
    for r in rows:
        r.get("settings", {}).pop("mjcf", None)
    json.dump(rows, open(f"{root}/results.json", "w"), indent=1)
    engines = sorted({r["engine"] for r in rows})
    order = list(SCORERS)
    lines = ["| engine | " + " | ".join(order) + " | pass (s1) |", "|---|" + "---|" * (len(order) + 1)]
    for e in engines:
        cells, npass = [], 0
        for s in order:
            r1 = next((r for r in rows if r["engine"] == e and r["scene"] == s and r["substeps"] == 1), None)
            r4 = next((r for r in rows if r["engine"] == e and r["scene"] == s and r["substeps"] == 4), None)
            c = (r1["verdict"] if r1 else "-") + (" → " + r4["verdict"] if r4 and r1 and r4["verdict"] != r1["verdict"] else "")
            npass += bool(r1 and r1["verdict"] == "PASS")
            cells.append(c)
        lines.append(f"| {e} | " + " | ".join(cells) + f" | {npass}/{len(order)} |")
    open(f"{root}/results.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return rows


if __name__ == "__main__":
    main()
