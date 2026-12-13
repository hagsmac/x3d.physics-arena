# Proposal: physical units for softness in X3D, and a first step past rigid bodies

Status: draft for the Web3D X3D working group, with the X3D Physics Arena as its evidence base.
Every number below was measured on 2026-12-13 by the scripts in this repository and can be reproduced with
the commands in [Reproduce](#reproduce). Nothing here is part of ISO/IEC 19775 today. The `physics:*`
MetadataSets are this repository's carrier for the proposal, loadable by any X3D 4.0 browser (which ignores
them).

## 1. The problem: X3D says "soft" in ODE's private units

X3D 4.0 Rigid Body Physics describes soft contacts and soft joint stops with two numbers inherited from the
Open Dynamics Engine: `errorCorrection` (ERP) and `constantForceMix` (CFM), on `RigidBodyCollection`, on
`CollisionCollection` (`softnessErrorCorrection`, `softnessConstantForceMix`) and on joint stops
(`stopErrorCorrection`). For a time step h they stand for a spring k and a damper c:

    ERP = h k / (h k + c)      CFM = 1 / (h k + c)      =>      k = ERP / (h CFM),   c = (1 - ERP) / CFM

Two consequences follow, and the arena measures both.

**The same file means a different spring at a different step.** k scales with 1/h. A spring authored at 60 Hz
as 2 Hz with damping ratio 0.1 becomes, in an ODE-faithful runtime:

| runtime step | 30 Hz | 60 Hz | 120 Hz | 240 Hz | 1000 Hz |
|---|---|---|---|---|---|
| natural frequency | 1.41 Hz | **2.00 Hz** | 2.83 Hz | 4.00 Hz | 8.17 Hz |
| damping ratio | 0.141 | **0.100** | 0.071 | 0.050 | 0.024 |

**Engines do not even agree on the formula.** Bullet 2 (via ammo.js, the engine X_ITE runs X3D physics on)
takes `STOP_ERP` and `STOP_CFM` on a 6-DoF axis. Given exactly the ERP/CFM above (scene `spring_legacy`), it
produced:

| substeps of 1/60 s | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Bullet, measured | 9.58 Hz, zeta 0.905 | 19.16 Hz | 38.33 Hz | 74.59 Hz |
| ODE formula, predicted | 2.00 Hz, zeta 0.100 | 2.83 Hz | 4.00 Hz | 5.66 Hz |

Bullet's frequency is 4.8x ODE's at the authored step and grows as 1/h rather than 1/sqrt(h). An X3D file
that uses ERP/CFM is portable neither across steps nor across the two engines whose vocabulary it borrows.

## 2. What engines converged on instead

Every engine written or redesigned in the last decade describes softness physically, in one of two
equivalent forms:

| form | parameters | engines (as measured here) |
|---|---|---|
| normalised | frequency f [Hz], damping ratio zeta | Jolt `SpringSettings`, Rapier soft bodies and contacts, Oimo `SpringDamper`, Box2D v3, MuJoCo `solref` |
| absolute | stiffness k [N/m, N m/rad], damping c [N s/m] | PhysX D6 drives, Havok `SPRING_FORCE`, MuJoCo joint `stiffness`/`damping`, Chrono `ChLinkTSDA`, Newton `ke`/`kd`, XPBD (compliance 1/k) |

They meet through the constraint's effective mass m: w = 2 pi f, k = m w^2, c = 2 zeta m w
([arena/compliance.py](arena/compliance.py)). The normalised form is the better default for authors: it does
not change when a body's mass does, it says how the motion will look, and its stability rule is one number
(w h < 2 for an explicit integrator).

## 3. Proposal

### 3.1 Joint springs and soft stops

Add to `SliderJoint`, `SingleAxisHingeJoint`, `DoubleAxisHingeJoint`, `UniversalJoint` and `MotorJoint`
(per driven axis):

    SFFloat [in,out] springFrequency     0     [0, inf)   Hz; 0 = no spring (or a rigid stop)
    SFFloat [in,out] springDampingRatio  0     [0, inf)
    SFFloat [in,out] springRestPosition  0     (-inf, inf) m or rad, in the joint's own coordinate

`springFrequency` is relative to the joint's effective mass, so it is invariant under mass changes. Browsers
that integrate with absolute parameters convert with k = m w^2, c = 2 zeta m w. Soft stops use the same pair
(`stopFrequency`, `stopDampingRatio`) in place of `stopErrorCorrection`.

Carrier in this repository (a 4.0 file that any browser loads):

```xml
<SliderJoint DEF="SPRING" axis="1 0 0" minSeparation="-9.5" maxSeparation="10.5">
  <MetadataSet name="physics:compliance" containerField="metadata">
    <MetadataDouble name="frequency" value="2"/>
    <MetadataDouble name="dampingRatio" value="0.1"/>
    <MetadataDouble name="restSeparation" value="0.5"/>
  </MetadataSet>
  <RigidBody USE="ANCHOR" containerField="body1"/><RigidBody USE="BLOCK" containerField="body2"/>
</SliderJoint>
```

### 3.2 Contact softness

Add to `CollisionCollection` and `Contact`:

    SFFloat [in,out] contactFrequency     0   [0, inf)   Hz; 0 = rigid contact
    SFFloat [in,out] contactDampingRatio  1   [0, inf)

replacing `softnessErrorCorrection` and `softnessConstantForceMix`. **The frequency is per contact patch, not
per contact point** (section 4.4 shows why this has to be written down). A body of mass m resting on a soft
contact sinks g / w^2.

### 3.3 Legacy files

ERP and CFM stay readable. A browser that finds them and no physical parameter converts them **once, at the
authored step** (`physics:authoredTimestep`, default 1/60 s), never at its own:

    k = ERP / (h_authored CFM)     c = (1 - ERP) / CFM

Precedence when a file carries both: frequency over stiffness over ERP/CFM ([`compliance.resolve`](arena/compliance.py)).

### 3.4 Deformable bodies (first step)

X3D has no deformable node. Proposed `physics:deformable` MetadataSet on a `Shape` whose geometry is an
`IndexedLineSet` (rope), `IndexedFaceSet` (cloth, or the surface of a solid) with a `Coordinate`:

| field | meaning |
|---|---|
| `model` | `rope`, `cloth`, `solid` |
| `mass` or `density` | kg, or kg/m^3 for solids |
| `youngsModulus`, `poissonRatio` | Pa and dimensionless (solids, and bending of ropes and cloth) |
| `stretchCompliance` | m/N per unit length; 0 = inextensible |
| `pinned` | MFInt32 vertex indices held in place |

**The file carries the material, never a stiffness tuned to a mesh.** Section 4.6 measures why. The engine
builds its own simulation mesh (Rapier's `SoftBodyDesc.volumetric(…, cellSize)` already works this way).
Replays need nothing new: a `CoordinateInterpolator` drives the same `Coordinate`
([deform/replay.py](deform/replay.py), [site/deform.html](site/deform.html)).

## 4. Evidence

Scenes, all analytic ([arena/suite.py](arena/suite.py) `COMPLIANCE`, [deform/scenes.py](deform/scenes.py)):

| scene | what it asks for | analytic answer |
|---|---|---|
| `spring_soft` | 1 kg on a slider, 2 Hz, zeta 0.1, released 0.1 m off rest | damped cosine, f = 2, zeta = 0.1 |
| `spring_stiff` | the same at 20 Hz (w h = 2.09 at 60 Hz) | f = 20, zeta = 0.1 |
| `spring_legacy` | `spring_soft` authored as ERP/CFM at 60 Hz | ODE: 2 Hz at 60 Hz, 4 Hz at 240 Hz |
| `soft_rest` | 1 kg sphere on a 5 Hz, zeta 0.5 contact | sinks 9.94 mm, peaks 11.56 mm |
| `soft_rest_box` | the same with a 1 kg box (4 contact points) | the same, if softness is per patch |
| `catenary` | 1.2 m chain, 25 nodes, pinned 1.0 m apart | sag 292.4 mm (exact discrete chain) |
| `cantilever` | 0.5 m beam, E 36.8 MPa, under its own weight | tip 10.1 mm (Timoshenko), f1 6.20 Hz |

### 4.1 Physical units converge; each integrator leaves a signature

`spring_soft`, measured f [Hz] / zeta at 1 and 8 substeps of 1/60 s:

| engine | how it takes the spring | s1 | s8 |
|---|---|---|---|
| MuJoCo RK4 | joint stiffness, damping | 2.000 / 0.100 | 2.000 / 0.100 |
| MuJoCo implicitfast | joint stiffness, damping (implicit damping) | 1.983 / 0.099 | 1.997 / 0.100 |
| Rapier | prismatic motor, force-based (k, c) | 1.998 / 0.110 | 2.000 / 0.101 |
| Havok | axis motor `SPRING_FORCE` (k, c) | 2.001 / 0.108 | 1.998 / 0.107 |
| PhysX 5 | D6 drive (k, c) | 1.994 / 0.126 | 1.999 / 0.103 |
| Chrono, cannon-es, Newton semi-implicit and Featherstone | explicit spring force | 2.025 / 0.101 | 2.003 / 0.100 |
| Jolt, Oimo | soft limit in (f, zeta) | 1.962 / 0.200 | 1.997 / 0.113 |
| Newton XPBD | joint stiffness, damping | 1.896 / 0.069 | 1.896 / 0.069 |
| Bullet 2 (ammo.js) | 6-DoF spring: k only | 2.004 / 0.000 | 2.000 / 0.000 |

Three things to read off it. Every engine that takes physical units converges on the request as the step
shrinks, except Newton XPBD, whose error does not depend on h. The residue at 60 Hz is the integrator's
fingerprint, and it is predictable:

- symplectic Euler raises f by 1.3% (the discrete map's eigenvalues give 2.026 Hz);
- implicit "soft step" constraints add about w h / 2 of damping (0.105 at 60 Hz, halving with each halving of h);
- RK4 is exact.

Bullet loses the damper entirely: `btGeneric6DofSpringConstraint` takes damping as a unitless factor divided by
the iteration count, and ammo.js does not bind `btGeneric6DofSpring2Constraint`.

### 4.2 The stability rule is real and one number

`spring_stiff` at 60 Hz has w h = 2.09. Every explicit-spring engine (Chrono, cannon-es, Newton semi-implicit
and Featherstone, Bullet) **blew up**, exactly as w h < 2 predicts. All of them pass at 8 substeps. The
implicit engines stay finite but change the spring at 1 substep: Jolt and Oimo turn 20 Hz / 0.1 into
13.0 Hz / 0.64, PhysX into 18.6 Hz / 0.33, MuJoCo implicitfast into 24.3 Hz / 0.07. An authoring tool can warn
from the file alone: frequency times step, against 2 / (2 pi).

### 4.3 MuJoCo: solref is not the whole spring

With solref = (-w^2, -2 zeta w), MuJoCo contacts **oscillate** at w for any impedance d, but **rest** at
(1 - d) g / w^2. Its default solimp (d = 0.9 to 0.95) therefore sinks 5 to 10% as deep as a Hooke spring of
the same frequency. A Hooke contact needs d at MuJoCo's floor, 1e-4. Measured sink at d = 0.9, 0.5, 0.1, 0.01
and 0.0001: 0.99, 4.97, 8.95, 9.84 and 9.94 mm (target 9.94).

### 4.4 Contact softness is per contact point everywhere, so a spec must say "per patch"

`soft_rest` (sphere, 1 contact) against `soft_rest_box` (box, 4 contacts), identical parameters, 8 substeps:

| engine | sphere sink | box sink |
|---|---|---|
| MuJoCo (d = 1e-4) | 9.94 mm | 2.48 mm |
| Chrono SMC (Hooke) | 9.94 mm | 2.48 mm |
| Newton semi-implicit, Featherstone | 9.94 mm | 2.48 mm |
| cannon-es (SPOOK) | 9.94 mm | 2.48 mm |
| PhysX (compliant contact, k only) | 9.76 mm | 2.49 mm |

Every engine that can express contact compliance applies it per point: the box is 4x stiffer. Even MuJoCo's
mass-normalised form, which one might expect to be count-invariant, is not. A frequency-based spec must say
per patch (an engine divides by the manifold's point count). The physically better route is a pressure field
(hydroelastic contact: Drake, and Newton 1.9's `is_hydroelastic` / `kh`), which is resolution-independent by
construction.

Not expressible: Havok, Jolt and Oimo contacts are rigid. Rapier has one global contact frequency and no
damping-ratio setter in rapier.js; it is used for error correction, so a resting body sinks only its 0.07 mm
allowed error. Bullet has `setContactStiffnessAndDamping`, but ammo.js does not bind it. PhysX's JS binding
lacks `PxMaterial::setDamping`, so its contacts sink correctly but overshoot to 2x the depth.

### 4.5 Ropes: the solver's iteration budget shows up as stretch

`catenary`, released on the continuum catenary, scored against the exact 24-link chain (292.4 mm sag):

| engine | sag | worst link stretch | verdict |
|---|---|---|---|
| Chrono (point masses + `ChLinkDistance`) | 292.4 mm | 0.00% | PASS |
| Jolt soft body (XPBD, compliance 0, 20 iterations) | 293.8 mm | 0.19% | PASS |
| Newton XPBD, semi-implicit (particles + springs) | 293.4 / 292.9 mm | 0.11 / 0.07% | PASS |
| MuJoCo flex (dim 1, equality edges) | 296.1 mm | 0.48% | NEAR |
| Newton VBD | 299.7 mm | 0.10% | NEAR |
| Rapier soft body (edges at 1e4 Hz; default edges stretch 16%) | 301.3 mm | 2.27% | FAR |
| Bullet `btSoftBody` rope (kLST 1, 20 iterations) | 316.6 mm | 3.02% | FAR |
| cannon-es (`DistanceConstraint`, 40 iterations) | 338.3 mm | 5.68% | FAR |

"Inextensible" is a request that Gauss-Seidel-type solvers satisfy only as far as their iterations reach along
the chain. That is why `stretchCompliance` belongs in the file: the author says 0, and the engine reports how
close it came.

### 4.6 Solids: the mesh, not the solver, sets the stiffness

`cantilever` (Timoshenko tip 10.10 mm, f1 6.20 Hz):

| engine | discretisation | tip | f1 |
|---|---|---|---|
| Chrono | 20 Euler-Bernoulli beam elements | 10.00 mm | 6.08 Hz (PASS) |
| MuJoCo flex | 400 linear tets (21x3x3) | 5.16 mm | 7.78 Hz |
| MuJoCo flex | 3 200 tets (41x5x5) | 7.99 mm | 6.77 Hz |
| MuJoCo flex | 10 800 tets (61x7x7) | 8.98 mm | 6.46 Hz |
| Rapier FEM (corotational), 400 tets | at 60 / 240 / 960 Hz | 104.5 / 7.75 / 6.77 mm | 2.09 / 7.15 / 7.50 Hz |

Linear tetrahedra lock in bending: with two or three elements through the thickness they are about 2x too
stiff, and they converge only as the mesh is refined (MuJoCo, [deform/refine.py](deform/refine.py)). Rapier's
FEM converges to the same locked answer with substeps, but at 60 Hz it is 10x too soft and barely responds to
E (120 mm to 106 mm over a 100x range). So a deformable in X3D must carry E, nu and density, and leave the
simulation mesh to the engine. Newton's `add_soft_grid` is marked UNVERIFIED: it diverged under all three of
its solvers at this stiffness, which more likely points at this adapter's parameterisation than at Newton.

## 5. What the proposal does not settle yet

- Angular springs: the scenes test linear sliders only. Hinge springs map the same way with I in place of m.
- Friction in physical terms: still a coefficient. Anisotropic, torsional and rolling friction need their own
  scenes. The rigid suite's `incline_*` scenes already show product-versus-average combine rules.
- Fluids and particles (SPH, MPM): next round. Newton 1.9 ships implicit MPM, and Genesis 1.4.5 (SPH, MPM, PBD)
  is installed here without an adapter.
- Per-patch normalisation is specified but not implemented in any adapter; section 4.4 measures the gap.

## Reproduce

```
.venv/bin/python -m arena.suite                         # writes scenes/*.x3d, including the compliance scenes
.venv/bin/python -m arena.compliance                    # conversions self-check and the drift table
node js/arena.mjs runs/ir/spring_soft.json all --substeps 1 --out runs/compliance
.venv/bin/python py/arena_py.py runs/ir/spring_soft.json mujoco,mujoco-rk4,newton-semi --out runs/compliance
.mamba/chrono/bin/python py/arena_py.py runs/ir/spring_soft.json chrono --out runs/compliance
.venv/bin/python -m arena.score_compliance              # runs/compliance/results.md
.venv/bin/python -m deform.scenes && node deform/deform.mjs runs/ir/deform_catenary.json all
.venv/bin/python deform/deform_py.py runs/ir/deform_catenary.json mujoco,newton-xpbd
.venv/bin/python -m deform.score && .venv/bin/python -m deform.replay && .venv/bin/python -m deform.refine
```
