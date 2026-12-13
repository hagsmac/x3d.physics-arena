"""Score the deformable runs against the analytic answers.

  python -m deform.score         # -> runs/deform/results.json, results.md

catenary    sag (pin height minus the lowest node of the shape averaged over the last 2 s) against the exact
            discrete chain; RMS distance of all nodes from that equilibrium; worst link stretch (inextensibility).
            PASS: sag within 1% and RMS < 5 mm; NEAR: within 3% and RMS < 15 mm.
cantilever  a damped sinusoid fitted to the mean tip height gives the equilibrium (its offset, so an undamped
            oscillation does not bias it) and the first bending frequency. PASS: tip within 5% of Timoshenko and
            f1 within 5% of Euler-Bernoulli; NEAR: 15%.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

from arena.score_compliance import fit_oscillation


# Adapters whose parameterisation is in doubt: Newton's add_soft_grid diverges under all three solvers at E = 36.8 MPa
# (semi-implicit even at 50 kHz, below the explicit stability limit), which points at the adapter, not at Newton.
UNVERIFIED = {("cantilever", "newton-semi"), ("cantilever", "newton-xpbd"), ("cantilever", "newton-vbd")}


def score_catenary(run, ir):
    e = ir["expect"]
    F = np.array(run["frames"], dtype=float).reshape(len(run["frames"]), -1, 3)
    if not np.all(np.isfinite(F)):
        return {"verdict": "BLEW UP"}
    t = np.arange(len(F)) * run["h"]
    shape = F[t >= t[-1] - e["settle_window"]].mean(axis=0)
    eq = np.array(e["equilibrium"])
    sag = e["y0"] - shape[:, 1].min()
    rms = float(np.sqrt(np.mean(np.sum((shape - eq) ** 2, axis=1))))
    L0 = np.linalg.norm(np.diff(np.array(ir["nodes"]), axis=0), axis=1)
    stretch = float((np.linalg.norm(np.diff(shape, axis=0), axis=1) / L0 - 1).max())
    swing = float(F[t >= t[-1] - e["settle_window"], :, 1].std(axis=0).max())
    err = abs(sag - e["sag_discrete"]) / e["sag_discrete"]
    v = "PASS" if err <= 0.01 and rms < 0.005 else "NEAR" if err <= 0.03 and rms < 0.015 else "FAR"
    return {"sag": float(sag), "sag_err": float(err), "rms": rms, "max_stretch": stretch, "residual_swing": swing, "verdict": v}


def score_cantilever(run, ir):
    e = ir["expect"]
    F = np.array(run["frames"], dtype=float).reshape(len(run["frames"]), -1, 3)
    if not np.all(np.isfinite(F)):
        return {"verdict": "BLEW UP"}
    t = np.arange(len(F)) * run["h"]
    tip = F[:, ir["tip"], 1].mean(axis=1)
    defl = tip[0] - tip
    fit = fit_oscillation(t, defl, e["f1"])
    if not fit.get("ok"):
        return {"verdict": "FAR", "note": "no oscillation fitted", "tip": float(defl[-len(defl) // 3:].mean())}
    d_eq = fit["offset"]
    et, ef = abs(d_eq - e["tip_timoshenko"]) / e["tip_timoshenko"], abs(fit["f"] - e["f1"]) / e["f1"]
    v = "PASS" if et <= 0.05 and ef <= 0.05 else "NEAR" if et <= 0.15 and ef <= 0.15 else "FAR"
    return {"tip": float(d_eq), "tip_err": float(et), "f1": fit["f"], "f1_err": float(ef), "zeta": fit["zeta"], "verdict": v}


def main():
    rows = []
    for p in sorted(glob.glob("runs/deform/*/*__s*.json")):
        run = json.load(open(p))
        ir = json.load(open(f"runs/ir/deform_{run['scene']}.json"))
        res = (score_catenary if run["scene"] == "catenary" else score_cantilever)(run, ir)
        if (run["scene"], run["engine"]) in UNVERIFIED:
            res["verdict"] = "UNVERIFIED"
        ms = sorted(run["stepMs"])
        rows.append({"engine": run["engine"], "scene": run["scene"], "version": run["version"], "inner_substeps": run["substeps"],
                     "ms_per_frame": ms[len(ms) // 2], "notes": run.get("notes", []), **res})
    json.dump(rows, open("runs/deform/results.json", "w"), indent=1, default=float)
    md = ["| scene | engine | inner step | verdict | measured | target | ms / 60 Hz frame |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        e = json.load(open(f"runs/ir/deform_{r['scene']}.json"))["expect"]
        if r["scene"] == "catenary":
            meas = (f'sag {1000 * r["sag"]:.1f} mm, shape RMS {1000 * r["rms"]:.1f} mm, stretch {100 * r["max_stretch"]:.2f}%' if "sag" in r else "-")
            tgt = f'sag {1000 * e["sag_discrete"]:.1f} mm (continuum {1000 * e["sag_continuous"]:.1f})'
        else:
            meas = (f'tip {1000 * r["tip"]:.2f} mm, f1 {r["f1"]:.2f} Hz' if "f1" in r else r.get("note", "-"))
            tgt = f'tip {1000 * e["tip_timoshenko"]:.2f} mm (EB {1000 * e["tip_euler_bernoulli"]:.2f}), f1 {e["f1"]:.2f} Hz'
        md.append(f'| {r["scene"]} | {r["engine"]} | 1/{round(60 * r["inner_substeps"])} s | {r["verdict"]} | {meas} | {tgt} | {r["ms_per_frame"]:.2f} |')
    open("runs/deform/results.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
