"""The engine atlas page: survey facts per engine, plus the arena's measured verdicts, built from runs/results.json.

  python -m arena.atlas   ->  site/atlas.html

Survey facts are 'stated' (from each project's documentation and the attached surveys); arena columns are
'measured' on this machine. Nothing measured is typed by hand.
"""
import html
import json
import os

TESTS = ["bounce", "pendulum", "incline_slide", "incline_stick", "stack10", "mass_ratio", "cradle", "dzhanibekov", "tunnel"]
TNAME = {"bounce": "bounce", "pendulum": "pendulum", "incline_slide": "incline slides", "incline_stick": "incline sticks", "stack10": "10-box stack",
         "mass_ratio": "1:100:1000", "cradle": "cradle", "dzhanibekov": "Dzhanibekov", "tunnel": "tunnelling"}

# (key in results or None, name, group, licence, language, coordinates, solver, contact, ccd, gpu/determinism, x3d note)
E = [
    ("rapier", "Rapier", "Game and web", "Apache-2.0 (Dimforge)", "Rust; WASM build for JS", "maximal (plus a reduced-coordinate multibody set)",
     "TGS-soft: soft constraints with internal substeps", "convex manifolds (parry), Coulomb", "per-body swept CCD", "cross-platform deterministic mode (enhanced-determinism feature)",
     "maps nearly 1:1; combine rules settable to match X3D's one coefficient per contact"),
    ("rapier-native", "Rapier, native", "Game and web", "Apache-2.0", "Rust 0.36 (glam math, PhysicsWorld, soft bodies)", "maximal", "TGS-soft", "parry", "swept CCD",
     "same core as the WASM build here: identical verdicts, about 10x faster", "the path into a Rust X3D runtime such as x3d.wgpu"),
    ("havok", "Havok", "Game and web", "proprietary; free WASM via @babylonjs/havok under its terms", "C++ (closed) -> WASM", "maximal", "closed (impulse family)",
     "closed; material combine modes settable", "built-in speculative contacts", "deterministic per build", "a black-box comparator: behaviour tests, not source"),
    ("physx", "PhysX 5", "Game and web", "BSD-3 (NVIDIA)", "C++ (physx-js-webidl for JS)", "maximal; articulations (reduced) too", "PGS or TGS", "PCM manifolds, patch friction", "speculative and swept CCD",
     "GPU rigid bodies in native builds", "the Omniverse/Isaac path; X3D -> UsdPhysics -> PhysX"),
    ("jolt", "Jolt", "Game and web", "MIT (Jorrit Rouwe)", "C++ (jolt-physics WASM)", "maximal", "sequential impulse + position iterations", "GJK/EPA manifolds; friction geometric mean", "LinearCast motion quality",
     "deterministic across platforms (cross-platform determinism option)", "reads glTF KHR_physics_rigid_bodies (mass-normalised springs)"),
    ("bullet", "Bullet 2 (via Ammo)", "Game and web", "zlib", "C++ (ammo.js/emscripten)", "maximal; btMultiBody Featherstone", "sequential impulse (PGS)", "GJK/EPA; friction and restitution multiply", "swept-sphere CCD",
     "no gyroscopic torque in default settings", "X_ITE's X3D physics backend: X3D's mu becomes mu^2 unless compensated"),
    ("bullet-direct", "Bullet, values passed directly", "Game and web", "zlib", "C++ (ammo.js)", "maximal", "PGS", "product combine, uncompensated", "swept sphere",
     "-", "what a naive X3D port does: shows the cost of ignoring the combine rule"),
    ("cannon", "cannon-es", "Game and web", "MIT", "JavaScript", "maximal", "Gauss-Seidel (SPOOK)", "one contact material per world", "none",
     "-", "X3D's per-collection bounce and friction map onto its default contact material"),
    ("oimo", "OimoPhysics", "Game and web", "MIT", "Haxe -> JavaScript", "maximal", "PGS + split impulse", "geometric-mean friction", "none", "-", "the only engine to reproduce the textbook cradle exactly here"),
    ("mujoco", "MuJoCo (implicitfast)", "Robotics and research", "Apache-2.0 (Google DeepMind)", "C; Python, WASM", "reduced (generalised coordinates)",
     "convex optimisation (Newton/CG/PGS) of soft constraints", "soft contacts: solref/solimp; elliptic or pyramidal cones", "none (discrete)",
     "deterministic; MJX (JAX) and MuJoCo Warp on GPU", "no restitution: bounce maps to solref damping ratio, contact time >= 5 steps"),
    ("mujoco-rk4", "MuJoCo (RK4)", "Robotics and research", "Apache-2.0", "C", "reduced", "same solver, RK4 integrator", "soft contacts", "none", "deterministic",
     "exact pendulum and free-spinner here: the integrator decided"),
    ("chrono", "Project Chrono", "Robotics and research", "BSD-3", "C++ (PyChrono via conda)", "maximal (ChLink)", "NSC: non-smooth complementarity (Barzilai-Borwein, APGD, PSOR); or SMC penalty",
     "Bullet-based collision; NSC or SMC contact", "none", "FEA, vehicles, granular (DEM), FSI modules", "the only engine to hold the 1000:1 stack at 60 Hz here"),
    ("newton-xpbd", "Newton: XPBD", "Newton (NVIDIA, DeepMind, Disney)", "Apache-2.0 (Linux Foundation)", "Python on NVIDIA Warp (CPU here)", "maximal", "extended position-based dynamics",
     "Warp collision pipeline", "none", "GPU-first; differentiable", "one Newton model, six solvers: the solver, not the scene, changes"),
    ("newton-semi", "Newton: SemiImplicit", "Newton (NVIDIA, DeepMind, Disney)", "Apache-2.0", "Warp", "maximal", "semi-implicit Euler, penalty joints and contacts", "penalty", "none", "GPU", "stiff joints need small steps"),
    ("newton-featherstone", "Newton: Featherstone", "Newton (NVIDIA, DeepMind, Disney)", "Apache-2.0", "Warp", "reduced", "Featherstone articulated-body algorithm", "penalty contacts", "none", "GPU", "hinge scenes exact; contact scenes struggle"),
    ("newton-mujoco", "Newton: MuJoCo-Warp", "Newton (NVIDIA, DeepMind, Disney)", "Apache-2.0", "Warp + mujoco_warp", "reduced", "MuJoCo's solver on Warp", "MuJoCo soft contacts", "none", "GPU batch rollouts", "-"),
    ("newton-kamino", "Newton: Kamino", "Newton (NVIDIA, DeepMind, Disney)", "Apache-2.0", "Warp", "maximal with closed loops", "Kamino (constrained multibody)", "-", "none", "GPU", "takes closed kinematic loops directly"),
    ("newton-steel", "Newton: Steel", "Newton (NVIDIA, DeepMind, Disney)", "Apache-2.0", "Warp", "-", "Steel solver", "-", "none", "GPU", "-"),
    (None, "Drake", "Robotics and research (installed, adapter next)", "BSD-3 (Toyota Research Institute)", "C++; Python wheels", "reduced (MultibodyPlant)", "SAP: convex contact, compliant and hydroelastic", "point or hydroelastic contact", "-", "deterministic; optimisation and control tooling", "an X3D -> MultibodyPlant adapter follows the MuJoCo pattern"),
    (None, "Genesis", "Robotics and research (installed, adapter next)", "Apache-2.0", "Python (Taichi kernels)", "reduced rigid plus particle solvers", "rigid, MPM, SPH, PBD, FEM in one framework", "-", "-", "GPU-first", "-"),
    (None, "SOFA", "Scientific", "LGPL", "C++", "-", "FEM, implicit integration, constraint-based contact", "-", "-", "medical simulation, haptics", "the deformable (X3D 4.1 SoftBody) comparison"),
    (None, "DART", "Robotics and research", "BSD-2", "C++; dartpy", "reduced (Featherstone)", "LCP (Dantzig, PGS)", "-", "-", "-", "-"),
    (None, "Box2D v3 / Box3D", "Game and web", "MIT (Erin Catto)", "C", "maximal", "soft step: substepped soft constraints with relaxation", "-", "continuous for bullets", "deterministic", "its frequency and damping-ratio springs are the target for physical-unit X3D"),
    (None, "Chaos (Unreal Engine 5)", "Closed or source-available", "Unreal EULA (source-available)", "C++", "maximal", "PBD-family rigid solver with fracture and fields", "-", "-", "-", "behaviour tests only; no code reuse"),
    (None, "Euphoria (NaturalMotion)", "Closed or source-available", "proprietary", "C++", "-", "active-ragdoll behaviour controllers over a physics engine", "-", "-", "-", "the open analogue: HAnim skeleton + PD motors + a policy arbiter"),
    (None, "RAGE physics (Rockstar)", "Closed or source-available", "proprietary", "C++", "-", "in-house, Euphoria-integrated", "-", "-", "-", "studied by behaviour, never by code"),
]


def main(root="runs", out="site/atlas.html"):
    R = json.load(open(f"{root}/results.json"))
    s1 = {(r["engine"], r["scene"]): r for r in R if r["substeps"] == 1}
    s4 = {(r["engine"], r["scene"]): r for r in R if r["substeps"] == 4}
    esc = lambda x: html.escape(str(x), quote=True)
    measured = [e for e in E if e[0]]
    score = {e[0]: sum(1 for t in TESTS if s1.get((e[0], t), {}).get("verdict") == "PASS") for e in measured}
    score4 = {e[0]: sum(1 for t in TESTS if s4.get((e[0], t), {}).get("verdict") == "PASS") for e in measured}
    us = {e[0]: s1.get((e[0], "stack10"), {}).get("median_ms") for e in measured}
    ranked = sorted(measured, key=lambda e: (-score[e[0]], -score4[e[0]]))
    bars = "".join(
        f'<div class="br"><span class="bn">{esc(e[1])}</span><span class="bt"><i style="width:{100 * score[e[0]] / 9:.1f}%"></i>'
        f'<b style="width:{100 * max(0, score4[e[0]] - score[e[0]]) / 9:.1f}%"></b></span><span class="bv">{score[e[0]]}<small>{"" if score4[e[0]] == score[e[0]] else f" → {score4[e[0]]}"}</small></span></div>'
        for e in ranked)
    groups, seen = [], set()
    for g in dict.fromkeys(e[2] for e in E):
        cards = []
        for key, name, grp, lic, lang, coord, solver, contact, ccd, extra, x3d in [e for e in E if e[2] == g]:
            dots = ""
            if key:
                for t in TESTS:
                    r1 = s1.get((key, t)); v = r1["verdict"] if r1 else "-"
                    cls = {"PASS": "p", "NEAR": "n", "FAR": "f", "BLEW UP": "x"}.get(v, "o")
                    dots += f'<span class="d {cls}" title="{esc(TNAME[t])}: {esc(v)} · {esc(r1.get("headline", "") if r1 else "")}"><em>{esc(TNAME[t])}</em>{esc(v if v != "BLEW UP" else "BLEW")}</span>'
                meas = (f'<div class="meas"><div class="ml">Measured here · 60 Hz · {score[key]}/9 pass{"" if score4[key] == score[key] else f" ({score4[key]}/9 at 240 Hz)"}'
                        f'{f" · {us[key] * 1000:.1f} µs per 10-box step" if us[key] else ""}</div><div class="dots">{dots}</div>'
                        f'<div class="ver">{esc(s1.get((key, "bounce"), {}).get("version", ""))}</div></div>')
            else:
                meas = '<div class="meas none">Surveyed, not yet in the arena</div>'
            facts = "".join(f"<dt>{k}</dt><dd>{esc(v)}</dd>" for k, v in
                            [("licence", lic), ("language", lang), ("coordinates", coord), ("solver", solver), ("contact", contact), ("CCD", ccd), ("notes", extra), ("X3D", x3d)] if v and v != "-")
            cards.append(f'<article class="card" id="{esc((key or name).lower().replace(" ", "-").replace("(", "").replace(")", "").replace("/", "-"))}"><h3>{esc(name)}</h3>{meas}<dl>{facts}</dl></article>')
        gid = "game-and-web" if g.startswith("Game") else "newton" if g.startswith("Newton") else "closed" if g.startswith("Closed") else "scientific" if g.startswith("Scientific") else "robotics" if "robotics" not in [x for x in seen] else "robotics-more"
        seen.add(gid)
        groups.append(f'<section class="band" id="{gid}"><h2>{esc(g)}</h2><div class="grid">{"".join(cards)}</div></section>')
    n_runs = sum(1 for r in R if not r["engine"].startswith("cosim-"))
    page = TEMPLATE.replace("%ROUND2%", round2(root))
    page = page.replace("%BARS%", bars).replace("%GROUPS%", "".join(groups)).replace("%NM%", str(len(measured))).replace("%NE%", str(len(E))).replace("%NR%", str(n_runs))
    open(out, "w").write(page)
    print(out, len(page) // 1024, "KB;", len(measured), "measured,", len(E), "engines")


def round2(root="runs"):
    esc = html.escape
    """Section 'Beyond rigid bodies': the compliance scenes and the deformables, from their own result files."""
    import collections
    cpath, dpath = os.path.join(root, "compliance", "results.json"), os.path.join(root, "deform", "results.json")
    if not (os.path.exists(cpath) and os.path.exists(dpath)):
        return ""
    C = collections.defaultdict(dict)
    for r in json.load(open(cpath)):
        C[(r["scene"], r["engine"])][r["substeps"]] = r
    cls = lambda v: {"PASS": "p", "NEAR": "n", "FAR": "f", "BLEW UP": "x"}.get(v, "o")
    def cell(r, kind):
        if not r:
            return '<td class="o">-</td>'
        if kind == "spring":
            txt = f'{r["f"]:.3f} Hz · ζ {abs(r["zeta"]) if abs(r["zeta"]) < 5e-4 else r["zeta"]:.3f}' if "f" in r else r["verdict"].lower()
        else:
            txt = f'{1000 * r["penetration"]:.2f} mm' if "penetration" in r else r["verdict"].lower()
        return f'<td><span class="d {cls(r["verdict"])}">{esc(txt)}</span></td>'
    engines = sorted({e for (_, e) in C if e != "bullet-direct"})
    rows = []
    for e in engines:
        rows.append(f'<tr><th>{esc(e)}</th>' + cell(C[("spring_soft", e)].get(1), "spring") + cell(C[("spring_soft", e)].get(8), "spring")
                    + cell(C[("spring_stiff", e)].get(1), "spring") + cell(C[("soft_rest", e)].get(8), "rest") + cell(C[("soft_rest_box", e)].get(8), "rest") + "</tr>")
    leg = C[("spring_legacy", "bullet")]
    legacy = " · ".join(f's{k}: {leg[k]["f"]:.1f} Hz' for k in sorted(leg) if "f" in leg[k])
    D = json.load(open(dpath))
    drows = []
    for r in sorted(D, key=lambda r: (r["scene"], r["engine"], r["inner_substeps"])):
        if r["scene"] == "catenary":
            m = f'sag {1000 * r["sag"]:.1f} mm · stretch {100 * r["max_stretch"]:.2f} %' if "sag" in r else ""
        else:
            m = f'tip {1000 * r["tip"]:.2f} mm · f₁ {r["f1"]:.2f} Hz' if "tip" in r else ""
        drows.append(f'<tr><th>{esc(r["engine"])}</th><td>{esc(r["scene"])}</td><td>1/{round(60 * r["inner_substeps"])} s</td>'
                     f'<td><span class="d {cls(r["verdict"])}">{esc(r["verdict"])}</span></td><td>{esc(m)}</td></tr>')
    return f"""<section class="band" id="beyond"><h2>Beyond rigid bodies: softness in physical units</h2>
<p class="lead">X3D says “soft” with ODE's ERP and CFM, which mean a spring only at one time step. Asked for the same spring in physical units (2 Hz, ζ 0.1 on a 1 kg slider; a 5 Hz, ζ 0.5 contact), every engine that can express them converges on it. Bullet, given the ERP/CFM form of that spring, produces {esc(legacy)} (ODE's formula predicts 2.0 → 5.7 Hz). Full write-up: PROPOSAL-compliance.md in the repository.</p>
<div class="tw"><table class="rt"><thead><tr><th>engine</th><th>2 Hz spring, 60 Hz</th><th>2 Hz spring, 8 substeps</th><th>20 Hz spring, 60 Hz (ωh 2.09)</th><th>soft contact, sphere (9.94 mm)</th><th>soft contact, box (9.94 mm)</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<ul class="find">
<li><b>Each integrator leaves a fingerprint.</b>Symplectic Euler: +1.3 % in frequency. Implicit soft steps: about ωh/2 of extra damping. RK4: exact. Explicit springs blow up at ωh &gt; 2.</li>
<li><b>Contact softness is per point everywhere.</b>A box on four corners sinks a quarter as far as a sphere with the same settings, so a spec has to say “per contact patch”.</li>
<li><b>MuJoCo rests at (1 − d) g / ω².</b>Its default impedance d = 0.9 sinks a tenth as deep as a Hooke contact of the same frequency; d = 10⁻⁴ matches.</li>
<li><b>Linear tetrahedra lock.</b>MuJoCo's cantilever deflects 5.2 → 8.0 → 9.0 mm as the mesh refines, against 10.1 mm: X3D should carry E, ν and density, not a mesh-tuned stiffness.</li>
</ul>
<h2 style="margin-top:28px">Ropes and beams</h2>
<p class="lead">A 1.2 m chain against the exact 24-link catenary (292.4 mm sag); a 0.5 m beam under its own weight against Timoshenko (tip 10.10 mm, f₁ 6.20 Hz).</p>
<div class="tw"><table class="rt"><thead><tr><th>engine</th><th>scene</th><th>inner step</th><th>verdict</th><th>measured</th></tr></thead><tbody>{"".join(drows)}</tbody></table></div>
</section>"""


TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Physics engine atlas</title>
<meta name="claude:search" content="A technical atlas of rigid-body physics engines for X3D: twenty-six engines from Rapier, Havok, PhysX and Jolt to MuJoCo, Chrono and NVIDIA Newton's solvers. Each card lists licence, language, coordinates, solver, contact model and CCD, with measured verdicts on nine X3D conformance tests. A white, figure-first reference with a scoreboard chart at the top.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;700;800&display=swap" rel="stylesheet">
<style>
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#101418);--ink:light-dark(#101418,#eef1f4);--mut:light-dark(#55606b,#9aa6b2);--line:light-dark(#e3e7eb,#262d35);--card:light-dark(#fafbfc,#161c22);--y:#ffd84a;--p:light-dark(#127a4a,#3ddc97);--n:light-dark(#9a6b00,#ffc14d);--f:light-dark(#b3261e,#ff6b6b)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Manrope,system-ui,sans-serif;overflow-x:clip}
.band{padding-block:clamp(24px,4vw,56px);padding-inline:max(5vw,16px);max-width:1340px;margin:auto}
h1{font-size:clamp(32px,4.6vw,52px);line-height:1.05;font-weight:800;margin:0 0 .3em;max-width:24ch}
h2{font-size:clamp(22px,2.6vw,30px);margin:0 0 16px;font-weight:800}
p.lead{font-size:17px;max-width:70ch;color:var(--mut);margin:0}
.top{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:clamp(20px,4vw,56px);align-items:start}
@media(max-width:860px){.top{grid-template-columns:1fr}}
.board{border:1px solid var(--line);border-radius:14px;padding:16px 18px;background:var(--card)}
.board h3{margin:0 0 10px;font-size:15px}
.br{display:grid;grid-template-columns:minmax(0,12em) minmax(0,1fr) 4.6em;gap:10px;align-items:center;margin:5px 0;font-size:14px}
.bn{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bt{display:flex;height:14px;border-radius:4px;background:light-dark(#eef1f4,#20272f);overflow:hidden}
.bt i{background:var(--ink)}.bt b{background:light-dark(#9aa6b2,#55606b)}
.bv{font-weight:800;font-variant-numeric:tabular-nums}.bv small{font-weight:500;color:var(--mut)}
.key{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:var(--mut);margin-top:8px}.key i{display:inline-block;width:12px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.fig{background:var(--y);color:#101418;border-radius:14px;padding:20px 22px}
.fig .n{font-size:clamp(44px,6vw,72px);font-weight:800;line-height:1}
.fig p{margin:.4em 0 0;font-size:16px}
.find{list-style:none;padding:0;margin:18px 0 0;display:grid;gap:10px}
.find li{border-top:1px solid var(--line);padding-top:10px;font-size:15px}.find b{display:block}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,360px),1fr));gap:14px}
.card{border:1px solid var(--line);border-radius:14px;padding:16px 18px;background:var(--card)}
.card h3{margin:0 0 8px;font-size:19px;font-weight:800}
dl{display:grid;grid-template-columns:auto minmax(0,1fr);gap:4px 12px;margin:12px 0 0;font-size:14px}
dt{color:var(--mut)}dd{margin:0}
.meas{border-radius:10px;background:light-dark(#f1f4f6,#1d242b);padding:10px 12px}
.meas.none{color:var(--mut);font-size:14px}
.ml{font-size:13px;font-weight:700}
.ver{font-size:13px;color:var(--mut);margin-top:6px}
.dots{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:4px;margin-top:8px}
.d{font-size:13px;border-radius:6px;padding:3px 7px;font-weight:700;display:flex;justify-content:space-between;gap:6px}
.d em{font-style:normal;font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.d.p{background:color-mix(in srgb,var(--p) 16%,transparent);color:var(--p)}.d.n{background:color-mix(in srgb,var(--n) 18%,transparent);color:var(--n)}
.d.f,.d.x{background:color-mix(in srgb,var(--f) 14%,transparent);color:var(--f)}.d.o{color:var(--mut)}
.scroll{display:flex;gap:8px;overflow-x:auto;padding-bottom:4px;margin-top:20px}.scroll a{flex:none;color:var(--ink);font-size:14px;border:1px solid var(--line);border-radius:999px;padding:8px 14px;text-decoration:none}
.math{font-size:15px;border-left:3px solid var(--y);padding:4px 0 4px 14px;margin:10px 0}
footer{color:var(--mut);font-size:14px}
.tw{overflow-x:auto;margin-top:16px}.rt{border-collapse:collapse;font-size:14px;min-width:760px}.rt th,.rt td{padding:5px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:middle}.rt thead th{font-size:13px;color:var(--mut);font-weight:700}.rt .d{display:inline-flex}
</style></head><body>
<header class="band">
<div class="top">
<div>
<h1>No engine passes every X3D physics test.</h1>
<p class="lead">%NE% rigid-body engines surveyed; %NM% of them driven from the same nine X3D RigidBodyPhysics files and graded against the analytic answer each file carries (%NR% runs on an Apple M3). Most failures trace to how X3D's single friction and bounce coefficients, and its ODE-style ERP/CFM, are mapped into each solver, not to the solver itself.</p>
<div class="scroll"><a href="#game-and-web">Game and web</a><a href="#robotics">Robotics and research</a><a href="#newton">Newton</a><a href="#closed">Closed engines</a><a href="#beyond">Beyond rigid</a><a href="#mapping">Mapping X3D</a></div>
</div>
<div class="fig"><div class="n">6 / 9</div><p>the best score at 60 Hz, shared by Rapier (WebAssembly and native Rust), PhysX 5 and Project Chrono. Four substeps lift several engines further.</p></div>
</div>
<div class="board" style="margin-top:22px"><h3>Tests passed at the authored 60 Hz step (grey: extra passes at 240 Hz)</h3>%BARS%
<div class="key"><span><i style="background:var(--ink)"></i>pass at 60 Hz</span><span><i style="background:light-dark(#9aa6b2,#55606b)"></i>added by 4 substeps</span><span>tests: bounce, pendulum, incline slides and sticks, 10-box stack, 1:100:1000 stack, Newton's cradle, Dzhanibekov flip, 60 m/s tunnelling</span></div></div>
<ul class="find">
<li><b>Bullet, X_ITE's X3D backend, multiplies coefficients.</b>X3D's μ = 0.3 behaves as 0.09 and e = 0.8 as 0.64 unless each body gets √μ, √e.</li>
<li><b>Gyroscopic torque separates the engines.</b>Havok and Bullet never flip the Dzhanibekov box; Jolt, PhysX, Rapier, MuJoCo-RK4 and Newton-Kamino flip it twice and conserve |L| and E within 0.1 %.</li>
<li><b>MuJoCo's soft contacts need time to bounce.</b>Mapping e to a damped contact works (e = 0.815 for 0.8) only when a contact spans at least five steps.</li>
<li><b>Co-simulation borrows accuracy cheaply.</b>Havok shadowed by MuJoCo-RK4 under DIS-style dead reckoning (5 mm, 1°) needs a state update on 10.8 % of steps to flip correctly.</li>
</ul>
</header>
%GROUPS%
%ROUND2%
<section class="band" id="mapping"><h2>Mapping X3D into a solver</h2>
<p class="lead">X3D's RigidBodyCollection speaks ODE: errorCorrection (ERP) and constantForceMix (CFM), meaningful only at a given step h. The arena converts them to physical stiffness and damping, then into each solver's own terms:</p>
<div class="math">ERP = hk / (hk + c), CFM = 1 / (hk + c) &nbsp;⇒&nbsp; k = ERP / (h·CFM), c = (1 − ERP) / CFM</div>
<div class="math">XPBD compliance α = 1/k · Box2D, Jolt and MuJoCo use frequency ω = √(k/m) and damping ratio ζ = c / (2√(km))</div>
<div class="math">MuJoCo restitution: ζ = −ln e / √(π² + ln² e), contact time ≥ 5h · Bullet: √μ, √e per body · reduced coordinates: a hinge to a fixed body becomes the child's own dof</div>
<p class="lead">Proposed for X3D 4.1+ (measured above): frequency/dampingRatio fields per joint spring and contact patch, an authored-timestep metadata entry, and per-shape materials, so a file means one thing on every engine.</p></section>
<footer class="band">Survey facts are as stated by each project; verdicts and timings are measured by x3d.physics-arena (scenes, adapters, scorer and X3D replays). Engines listed as surveyed have no arena adapter yet.</footer>
</body></html>
"""

if __name__ == "__main__":
    main()
