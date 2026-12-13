"""Score the compliance scenes: did each engine produce the spring or soft contact the X3D file asked for?

  python -m arena.score_compliance [runs/compliance]     # -> runs/compliance/results.json, results.md

Springs (spring_soft, spring_stiff, spring_legacy): least-squares fit of x(t) = A e^(-s t) cos(w_d t + phi) to the
block's displacement from the rest point, then f = sqrt(s^2 + w_d^2) / 2 pi and zeta = s / sqrt(s^2 + w_d^2).
The fit is seeded from a zero-padded FFT so it does not lock onto an alias. Verdicts: PASS within 2% on f and
0.02 on zeta, NEAR within 3x that, FAR beyond, BLEW UP when non-finite or the amplitude grew past 10 x0.

spring_legacy is also judged against what an ODE-faithful runtime should do at its actual step:
k = ERP / (h_run CFM), so f_run = f sqrt(h_authored / h_run).

Soft contact (soft_rest, soft_rest_box): mean penetration over the last 0.5 s against g / w^2, and the deepest
penetration against g / w^2 (1 + overshoot). Engines that cannot express contact compliance are reported as
"not expressible" with what they did instead.
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

import numpy as np

from . import compliance as cp

TOL_F, TOL_Z = 0.02, 0.02


def verdict(ok: bool, near: bool, blew: bool) -> str:
    return "BLEW UP" if blew else "PASS" if ok else "NEAR" if near else "FAR"


def fit_oscillation(t: np.ndarray, x: np.ndarray, f_hint: float) -> dict:
    from scipy.optimize import curve_fit
    dt = t[1] - t[0]
    n = len(x)
    spec = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(n), 16 * n))
    freqs = np.fft.rfftfreq(16 * n, dt)
    f0 = freqs[1 + np.argmax(spec[1:])] if spec[1:].max() > 0 else f_hint
    model = lambda t, A, s, w, ph, off: A * np.exp(-s * t) * np.cos(w * t + ph) + off
    best = None
    for fs in {f0, f_hint}:
        for s0 in (0.1, 1.0, 5.0):
            try:
                p, _ = curve_fit(model, t, x, p0=[x[0], s0, 2 * math.pi * fs, 0.0, 0.0], maxfev=20000)
            except Exception:   # noqa: BLE001 - a failed seed is not an error, the next one may converge
                continue
            r = float(np.sqrt(np.mean((model(t, *p) - x) ** 2)))
            if best is None or r < best[1]:
                best = (p, r)
    if best is None:
        return {"ok": False}
    A, s, w, ph, off = best[0]
    w = abs(w)
    wn = math.sqrt(s * s + w * w)
    return {"ok": True, "f": wn / (2 * math.pi), "zeta": s / wn if wn else 0.0, "f_damped": w / (2 * math.pi),
            "rms": best[1], "rms_rel": best[1] / max(1e-12, abs(x).max()), "offset": float(off)}


def score_spring(run: dict, exp: dict, axis_idx=0) -> dict:
    fr = run["frames"]
    t = np.array([f["t"] for f in fr])
    num = lambda v: math.nan if v is None else v   # JSON has no NaN: a blown-up JS run writes null
    x = np.array([num(f["s"]["BLOCK"]["p"][axis_idx]) for f in fr], dtype=float) - exp["rest"]
    h_run = run["h"] / run["substeps"]
    blew = (not run["finite"]) or (not np.all(np.isfinite(x))) or np.nanmax(np.abs(x)) > 10 * exp["x0"]
    out = {"h_run": h_run, "w_h": 2 * math.pi * exp["f"] * h_run, "max_abs_x": float(np.nanmax(np.abs(x))) if np.any(np.isfinite(x)) else None}
    if blew:
        return {**out, "verdict": "BLEW UP"}
    fit = fit_oscillation(t, x, exp["f"])
    if not fit["ok"]:
        return {**out, "verdict": "FAR", "note": "no oscillation could be fitted"}
    target_f = exp["f"]
    if "erp" in exp:   # an ODE-faithful runtime reinterprets ERP/CFM at its own step
        lit = cp.from_erp_cfm(exp["erp"], exp["cfm"], h_run, 1.0)
        out["literal_f"], out["literal_zeta"] = lit.f, lit.zeta
    ef, ez = abs(fit["f"] - target_f) / target_f, abs(fit["zeta"] - exp["zeta"])
    out.update(fit=fit, f=fit["f"], zeta=fit["zeta"], f_err=ef, zeta_err=ez,
               verdict=verdict(ef <= TOL_F and ez <= TOL_Z, ef <= 3 * TOL_F and ez <= 3 * TOL_Z, False))
    return out


def score_rest(run: dict, exp: dict) -> dict:
    fr = run["frames"]
    y0 = fr[0]["s"]["BODY"]["p"][1]
    pen = np.array([math.nan if f["s"]["BODY"]["p"][1] is None or y0 is None else y0 - f["s"]["BODY"]["p"][1] for f in fr], dtype=float)
    t = np.array([f["t"] for f in fr])
    blew = (not run["finite"]) or not np.all(np.isfinite(pen)) or np.abs(pen).max() > 1.0
    if blew:
        return {"verdict": "BLEW UP"}
    final = float(pen[t >= t[-1] - 0.5].mean())
    peak = float(pen.max())
    e_final = abs(final - exp["penetration"]) / exp["penetration"]
    e_peak = abs(peak - exp["peak"]) / exp["peak"]
    return {"penetration": final, "peak": peak, "pen_err": e_final, "peak_err": e_peak,
            "stiffness_ratio": exp["penetration"] / final if final > 1e-9 else math.inf,
            "verdict": verdict(e_final <= 0.05 and e_peak <= 0.10, e_final <= 0.15 and e_peak <= 0.30, False)}


def main(root="runs/compliance"):
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "*", "*__s*.json"))):
        run = json.load(open(path))
        scene = run["scene"]
        ir = json.load(open(os.path.join("runs", "ir", scene + ".json")))
        exp = ir["expect"]
        if scene.startswith("spring"):
            res = score_spring(run, exp)
        elif scene.startswith("soft_rest"):
            res = score_rest(run, exp)
        else:
            continue
        eng = run["engine"]
        kind = "joint" if scene.startswith("spring") else "contact"
        expr = cp.EXPRESSIBILITY.get(eng, {}).get(kind, ("?", ""))
        rows.append({"engine": eng, "scene": scene, "substeps": run["substeps"], "version": run["version"],
                     "expressible": expr[0], "how": expr[1], "notes": run.get("notes", []), **res})
    json.dump(rows, open(os.path.join(root, "results.json"), "w"), indent=1, default=float)
    md = ["| scene | engine | s | expressible | verdict | measured | target |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        ir = json.load(open(os.path.join("runs", "ir", r["scene"] + ".json")))["expect"]
        if r["scene"].startswith("spring"):
            meas = f'f {r["f"]:.3f} Hz, zeta {r["zeta"]:.3f}' if "f" in r else (r.get("note") or "-")
            tgt = f'f {ir["f"]} Hz, zeta {ir["zeta"]}' + (f' (ODE-literal at this h: {r["literal_f"]:.3f} Hz)' if "literal_f" in r else "")
        else:
            meas = f'sink {1000 * r["penetration"]:.2f} mm, peak {1000 * r["peak"]:.2f} mm' if "penetration" in r else "-"
            tgt = f'sink {1000 * ir["penetration"]:.2f} mm, peak {1000 * ir["peak"]:.2f} mm'
        md.append(f'| {r["scene"]} | {r["engine"]} | {r["substeps"]} | {r["expressible"]} | {r["verdict"]} | {meas} | {tgt} |')
    open(os.path.join(root, "results.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:])
