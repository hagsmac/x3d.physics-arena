# x3d.physics-arena

Eighteen rigid-body engines driven from the same X3D files, scored against physics, and replayed as X3D.

```
X3D 4.0 RigidBodyCollection + physics:* metadata      scenes/*.x3d          (arena/suite.py writes them)
        │  arena/x3dphys.py (defusedxml)
        ▼
engine-neutral scene, SI units, Y up                    runs/ir/*.json
        │
        ├─ js/arena.mjs     Rapier · Havok · PhysX 5 · Jolt · Bullet (√μ / direct) · cannon-es · Oimo
        ├─ py/arena_py.py   MuJoCo (implicitfast / RK4) · Chrono · Newton (XPBD, SemiImplicit, Featherstone,
        │                   MuJoCo-Warp, Kamino, Steel)
        └─ rust/rapier-native   native Rust Rapier 0.36
        ▼
runs/<engine>/<scene>__s<n>.json ──► arena/score.py (analytic verdicts) ──► arena/replay.py (X3D replays)
                                                                        └─► site/ (the demo page)
py/cosim.py + js/worker.mjs: MuJoCo-RK4 as authority, a fast engine as client, DIS-style dead reckoning
```

## Run it

```bash
npm ci
python3.11 -m venv .venv && .venv/bin/pip install numpy mujoco newton warp-lang mujoco-warp defusedxml
micromamba create -p .mamba/chrono -c conda-forge -c projectchrono python=3.11 pychrono numpy   # Chrono
(cd rust/rapier-native && cargo build --release)

.venv/bin/python -m arena.suite                       # scenes/*.x3d
.venv/bin/python -c "from arena.x3dphys import parse_x3d; import glob
for f in glob.glob('scenes/*.x3d'): s=parse_x3d(f); open(f'runs/ir/{s.name}.json','w').write(s.to_json())"
node js/arena.mjs runs/ir/bounce.json all --substeps 1
.venv/bin/python py/arena_py.py runs/ir/bounce.json mujoco,mujoco-rk4,newton-xpbd --substeps 1
.mamba/chrono/bin/python py/arena_py.py runs/ir/bounce.json chrono
rust/rapier-native/target/release/rapier-native runs/ir/bounce.json --substeps 1
.venv/bin/python py/cosim.py runs/ir/dzhanibekov.json havok --policy dr
.venv/bin/python -m arena.score && .venv/bin/python -m arena.replay runs site/data && .venv/bin/python -m arena.site_data
```

## The mappings (X3D's ODE vocabulary → each solver)

- ERP = hk/(hk+c), CFM = 1/(hk+c) ⇒ k = ERP/(h·CFM), c = (1−ERP)/CFM
- MuJoCo restitution: solref damping ratio ζ = −ln e / √(π² + ln² e), contact time ≥ 5 h and ≥ 0.08 s (below
  that the integrator injects energy: measured e = 1.2–10 at 60 Hz, 0.815 for 0.8 at 240 Hz)
- MuJoCo cannot represent e = 1: with ζ → 0 its soft contacts inject energy (cradle balls reach 1e5–1e6 m/s while
  momentum stays 1.000), and a ζ of exactly 0 is silently replaced by MuJoCo's default contact ("mixed solref format")
- Bullet combines by product: X3D's one coefficient per contact ↦ √μ, √e on each body
- Reduced coordinates (MuJoCo, Featherstone): a hinge to a fixed body is the child's own dof

## Fairness

Same outer step for all (the scene's authored 1/60 s); substeps split it evenly; damping zeroed and
gyroscopic torque on wherever an engine exposes the knob; every changed setting is recorded in the run file.

## Bugs found on the way (ours and theirs)

- physx-js-webidl only collides shapes whose filter data share bits; replacing PhysX's default scene flags
  drops PCM contact generation (box-box fell through). Both are adapter fixes, documented in js/arena.mjs.
- The Havok teaching wrapper this started from passed half-extents to `HP_Shape_CreateBox`, which takes full
  extents (as Babylon's plugin does).
- X_ITE rejects `Text` under `profile="Interchange"`: replays declare `Immersive`.
