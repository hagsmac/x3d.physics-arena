// The JS/WASM half of the arena: seven engines, one contract, the same X3D-derived scene for all.
//
//   node js/arena.mjs <scene.ir.json> <engine|all> [--substeps n] [--out runs]
//
// Contract per engine: build(scene) -> { step(h), read(name) -> {p,q,v,w}, settings, notes }.
// Fairness: every engine takes the same outer step (the scene's authored 1/60 s). Substepping splits it into
// n inner steps of h/n, so accuracy can be bought with work on every engine the same way. Where an engine has
// a knob that departs from physics (default damping, gyroscopic torque off), it is set to the physical value
// and the change is recorded in `settings`, so the report says exactly what ran.
import { createRequire } from "node:module";
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const NM = join(dirname(fileURLToPath(import.meta.url)), "..", "node_modules");

// ---------- small quaternion kit (xyzw) ----------
const qmul = (a, b) => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
const qconj = (q) => [-q[0], -q[1], -q[2], q[3]];
const qrot = (q, v) => { const r = qmul(qmul(q, [v[0], v[1], v[2], 0]), qconj(q)); return [r[0], r[1], r[2]]; };
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const norm = (v) => { const n = Math.hypot(...v) || 1; return v.map((x) => x / n); };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const perp = (a) => norm(Math.abs(a[0]) < 0.9 ? cross(a, [1, 0, 0]) : cross(a, [0, 1, 0]));
const qFromTo = (u, v) => {   // shortest arc taking unit u to unit v
  const d = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  if (d < -0.999999) { const p = perp(u); return [p[0], p[1], p[2], 0]; }
  const c = cross(u, v); return norm4([c[0], c[1], c[2], 1 + d]);
};
const norm4 = (q) => { const n = Math.hypot(...q) || 1; return q.map((x) => x / n); };
const local = (b, worldPoint) => qrot(qconj(b.orientation), sub(worldPoint, b.position));
const localDir = (b, worldDir) => qrot(qconj(b.orientation), worldDir);
const half = (s) => s.size.map((x) => x / 2);
const inertia = (b) => {
  if (b.inertia) return b.inertia;
  const m = b.mass, s = b.shape;
  if (s.kind === "box") { const [x, y, z] = s.size; return [m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12]; }
  if (s.kind === "sphere") { const r = s.size[0]; return [0.4 * m * r * r, 0.4 * m * r * r, 0.4 * m * r * r]; }
  const [r, hh] = s.size, L = 2 * hh, side = m * (3 * r * r + L * L) / 12; return [side, 0.5 * m * r * r, side];
};
const bin = (p) => readFileSync(join(NM, p));

// ============================================================ Rapier (Rust -> WASM)
async function rapier(sc) {
  const R = (await import("@dimforge/rapier3d-compat")).default;
  await R.init();
  const world = new R.World({ x: sc.gravity[0], y: sc.gravity[1], z: sc.gravity[2] });
  world.integrationParameters.numSolverIterations = sc.iterations;
  const H = {};
  for (const b of sc.bodies) {
    const d = (b.fixed ? R.RigidBodyDesc.fixed() : R.RigidBodyDesc.dynamic())
      .setTranslation(...b.position).setRotation({ x: b.orientation[0], y: b.orientation[1], z: b.orientation[2], w: b.orientation[3] })
      .setLinvel(...b.linear_velocity).setAngvel({ x: b.angular_velocity[0], y: b.angular_velocity[1], z: b.angular_velocity[2] })
      .setCcdEnabled(!!b.ccd).setCanSleep(false);
    const body = world.createRigidBody(d);
    const s = b.shape, hx = half(s);
    const c = (s.kind === "box" ? R.ColliderDesc.cuboid(...hx) : s.kind === "sphere" ? R.ColliderDesc.ball(s.size[0]) : R.ColliderDesc.capsule(s.size[1], s.size[0]))
      .setFriction(b.friction).setRestitution(b.restitution)
      .setFrictionCombineRule(R.CoefficientCombineRule.Average).setRestitutionCombineRule(R.CoefficientCombineRule.Average);
    if (!b.fixed) c.setMass(b.mass);
    world.createCollider(c, body);
    H[b.name] = body;
  }
  const by = Object.fromEntries(sc.bodies.map((b) => [b.name, b]));
  if (sc.contact) world.integrationParameters.contact_natural_frequency = sc.contact.f;   // no damping-ratio setter in rapier.js
  for (const j of sc.joints) {
    const b1 = by[j.body1], b2 = by[j.body2];
    const v = (x) => ({ x: x[0], y: x[1], z: x[2] });
    if (j.kind === "slider") {   // frame 1 at the rest point, frame 2 at body 2's centre: coordinate 0 = rest
      if (!j.spring) throw new Error("rapier has no ERP/CFM: a legacy soft stop is not expressible");
      const jt = world.createImpulseJoint(R.JointData.prismatic(v(local(b1, j.anchor)), v([0, 0, 0]), v(localDir(b1, j.axis))), H[j.body1], H[j.body2], true);
      jt.configureMotorModel(R.MotorModel.ForceBased);
      jt.configureMotorPosition(0, j.spring.k, j.spring.c);
      continue;
    }
    const a1 = local(b1, j.anchor), a2 = local(b2, j.anchor);
    const data = j.kind === "hinge" ? R.JointData.revolute(v(a1), v(a2), v(localDir(b1, j.axis))) : R.JointData.spherical(v(a1), v(a2));
    world.createImpulseJoint(data, H[j.body1], H[j.body2], true);
  }
  return {
    version: R.version(),
    settings: { solver: "TGS-soft (soft constraints, substepped internally)", iterations: sc.iterations, combine: "average", ccd: "per-body swept", sleeping: "off" },
    step(h) { world.timestep = h; world.step(); },
    read(n) { const b = H[n], p = b.translation(), q = b.rotation(), v = b.linvel(), w = b.angvel(); return { p: [p.x, p.y, p.z], q: [q.x, q.y, q.z, q.w], v: [v.x, v.y, v.z], w: [w.x, w.y, w.z] }; },
    write(n, st) { const b = H[n], V = (a) => ({ x: a[0], y: a[1], z: a[2] }); b.setTranslation(V(st.p), true); b.setRotation({ x: st.q[0], y: st.q[1], z: st.q[2], w: st.q[3] }, true); b.setLinvel(V(st.v), true); b.setAngvel(V(st.w), true); },
  };
}

// ============================================================ Havok (closed source, WASM)
async function havok(sc) {
  const notes = [];
  const HavokPhysics = (await import("@babylonjs/havok")).default;
  const hk = await HavokPhysics({ wasmBinary: bin("@babylonjs/havok/lib/esm/HavokPhysics.wasm") });
  const [, world] = hk.HP_World_Create();
  hk.HP_World_SetGravity(world, sc.gravity);
  const H = {};
  for (const b of sc.bodies) {
    const s = b.shape;
    // HP_Shape_CreateBox takes FULL extents (as Babylon's HavokPlugin passes them); the zip's wrapper passed
    // half-extents, which builds a collider half the visual size. The stack test checks which is right.
    const [, shape] = s.kind === "box" ? hk.HP_Shape_CreateBox([0, 0, 0], [0, 0, 0, 1], s.size)
      : s.kind === "sphere" ? hk.HP_Shape_CreateSphere([0, 0, 0], s.size[0])
      : hk.HP_Shape_CreateCapsule([0, -s.size[1], 0], [0, s.size[1], 0], s.size[0]);
    hk.HP_Shape_SetMaterial(shape, [b.friction, b.friction, b.restitution, hk.MaterialCombine.ARITHMETIC_MEAN, hk.MaterialCombine.ARITHMETIC_MEAN]);
    const [, body] = hk.HP_Body_Create();
    hk.HP_Body_SetShape(body, shape);
    hk.HP_Body_SetQTransform(body, [b.position, b.orientation]);
    hk.HP_Body_SetMotionType(body, b.fixed ? hk.MotionType.STATIC : hk.MotionType.DYNAMIC);
    if (!b.fixed) {
      hk.HP_Body_SetMassProperties(body, [[0, 0, 0], b.mass, inertia(b), [0, 0, 0, 1]]);
      hk.HP_Body_SetLinearDamping?.(body, 0); hk.HP_Body_SetAngularDamping?.(body, 0);
      hk.HP_Body_SetLinearVelocity(body, b.linear_velocity);
      hk.HP_Body_SetAngularVelocity(body, b.angular_velocity);
      hk.HP_Body_SetActivationControl?.(body, hk.ActivationControl.ALWAYS_ACTIVE);
    }
    hk.HP_World_AddBody(world, body, false);
    H[b.name] = body;
  }
  const by = Object.fromEntries(sc.bodies.map((b) => [b.name, b]));
  if (sc.contact) notes.push("contact compliance not expressible: Havok contacts are rigid");
  for (const j of sc.joints) {
    const [, c] = hk.HP_Constraint_Create();
    const b1 = by[j.body1], b2 = by[j.body2];
    const ax1 = norm(localDir(b1, j.axis)), ax2 = norm(localDir(b2, j.axis));
    hk.HP_Constraint_SetParentBody(c, H[j.body1]); hk.HP_Constraint_SetChildBody(c, H[j.body2]);
    hk.HP_Constraint_SetAnchorInParent(c, local(b1, j.anchor), ax1, perp(ax1));
    hk.HP_Constraint_SetAnchorInChild(c, j.kind === "slider" ? [0, 0, 0] : local(b2, j.anchor), ax2, perp(ax2));
    const A = hk.ConstraintAxis, M = hk.ConstraintAxisLimitMode;
    if (j.kind === "slider") {   // the constraint frame's X is the slide axis: free, driven by a force spring to 0
      if (!j.spring) throw new Error("havok has no ERP/CFM: a legacy soft stop is not expressible");
      for (const a of [A.LINEAR_Y, A.LINEAR_Z, A.ANGULAR_X, A.ANGULAR_Y, A.ANGULAR_Z]) hk.HP_Constraint_SetAxisMode(c, a, M.LOCKED);
      hk.HP_Constraint_SetAxisMode(c, A.LINEAR_X, M.FREE);
      hk.HP_Constraint_SetAxisMotorType(c, A.LINEAR_X, hk.ConstraintMotorType.SPRING_FORCE);
      hk.HP_Constraint_SetAxisMotorPositionTarget(c, A.LINEAR_X, 0);
      hk.HP_Constraint_SetAxisMotorStiffness(c, A.LINEAR_X, j.spring.k);
      hk.HP_Constraint_SetAxisMotorDamping(c, A.LINEAR_X, j.spring.c);
      hk.HP_Constraint_SetAxisMotorMaxForce(c, A.LINEAR_X, 1e9);
      hk.HP_Constraint_SetCollisionsEnabled(c, 0); hk.HP_Constraint_SetEnabled(c, 1);
      continue;
    }
    for (const a of [A.LINEAR_X, A.LINEAR_Y, A.LINEAR_Z]) hk.HP_Constraint_SetAxisMode(c, a, M.LOCKED);
    if (j.kind === "hinge") { hk.HP_Constraint_SetAxisMode(c, A.ANGULAR_Y, M.LOCKED); hk.HP_Constraint_SetAxisMode(c, A.ANGULAR_Z, M.LOCKED); }
    hk.HP_Constraint_SetCollisionsEnabled(c, 0);
    hk.HP_Constraint_SetEnabled(c, 1);
  }
  return {
    version: "@babylonjs/havok " + JSON.parse(bin("@babylonjs/havok/package.json")).version,
    settings: { solver: "Havok (closed; sequential impulse family)", combine: "arithmetic mean", ccd: "built-in speculative contacts", damping: "0", sleeping: "always active" }, notes,
    step(h) { hk.HP_World_Step(world, h); },
    read(n) { const b = H[n], [, [p, q]] = hk.HP_Body_GetQTransform(b); return { p, q, v: hk.HP_Body_GetLinearVelocity(b)[1], w: hk.HP_Body_GetAngularVelocity(b)[1] }; },
    write(n, st) { const b = H[n]; hk.HP_Body_SetQTransform(b, [st.p, st.q]); hk.HP_Body_SetLinearVelocity(b, st.v); hk.HP_Body_SetAngularVelocity(b, st.w); },
  };
}

// ============================================================ PhysX 5 (physx-js-webidl)
let PX = null;
async function physx(sc) {
  if (!PX) {
    // physx-js-webidl is built for browsers only (ENVIRONMENT=web): its factory refuses to start when it sees
    // process.versions.node, and later wants a window. Given the wasm bytes directly it never fetches or touches
    // the DOM. So: `process` is hidden only for the factory's synchronous start (where the check runs) and
    // restored before anything can await; a bare `window` stays for the async part.
    const factory = (await import("physx-js-webidl")).default;
    const hadWindow = "window" in globalThis, proc = globalThis.process;
    if (!hadWindow) globalThis.window = globalThis;
    let pending;
    try { globalThis.process = undefined; pending = factory({ wasmBinary: bin("physx-js-webidl/physx-js-webidl.wasm") }); }
    finally { globalThis.process = proc; }
    try { PX = await pending; } finally { if (!hadWindow) delete globalThis.window; }
  }
  const P = PX, T = P.PxTopLevelFunctions.prototype;   // WebIDL binds the C++ statics on the prototype
  const VER = T.get_PHYSICS_VERSION ? T.get_PHYSICS_VERSION() : (T.PHYSICS_VERSION ?? P.PHYSICS_VERSION);
  const fnd = T.CreateFoundation(VER, new P.PxDefaultAllocator(), new P.PxDefaultErrorCallback());
  const tol = new P.PxTolerancesScale();
  const physics = T.CreatePhysics(VER, fnd, tol);
  T.InitExtensions(physics);
  const sd = new P.PxSceneDesc(tol);
  sd.set_gravity(new P.PxVec3(...sc.gravity));
  sd.set_cpuDispatcher(T.DefaultCpuDispatcherCreate(0));
  sd.set_filterShader(T.DefaultFilterShader());
  sd.set_solverType(P.PxSolverTypeEnum.eTGS);
  // add CCD to PhysX's default scene flags (replacing them dropped PCM contact generation: box-box fell through)
  sd.get_flags().raise(P.PxSceneFlagEnum.eENABLE_CCD);
  const scene = physics.createScene(sd);
  const sf = new P.PxShapeFlags(P.PxShapeFlagEnum.eSCENE_QUERY_SHAPE | P.PxShapeFlagEnum.eSIMULATION_SHAPE);
  const H = {};
  for (const b of sc.bodies) {
    // compliant contact (PhysX 5): a negative restitution is read as a spring stiffness k, damping as c, per contact point
    const mat = physics.createMaterial(b.friction, b.friction, sc.contact ? -sc.contact.k : b.restitution);
    mat.setFrictionCombineMode(P.PxCombineModeEnum.eAVERAGE); mat.setRestitutionCombineMode(P.PxCombineModeEnum.eAVERAGE);
    if (sc.contact && mat.setDamping) mat.setDamping(sc.contact.c);   // physx-js-webidl 2.9 does not bind setDamping: k only
    const s = b.shape;
    const geom = s.kind === "box" ? new P.PxBoxGeometry(...half(s)) : s.kind === "sphere" ? new P.PxSphereGeometry(s.size[0]) : new P.PxCapsuleGeometry(s.size[0], s.size[1]);
    const shape = physics.createShape(geom, mat, true, sf);
    // physx-js-webidl's DefaultFilterShader collides a pair only when (word0 & other.word1) is non-zero both ways
    shape.setSimulationFilterData(new P.PxFilterData(1, 0xffffffff, 0, 0));
    const pose = new P.PxTransform(new P.PxVec3(...b.position), new P.PxQuat(...b.orientation));
    const actor = b.fixed ? physics.createRigidStatic(pose) : physics.createRigidDynamic(pose);
    actor.attachShape(shape);
    if (!b.fixed) {
      actor.setMass(b.mass); actor.setMassSpaceInertiaTensor(new P.PxVec3(...inertia(b)));
      actor.setLinearDamping(0); actor.setAngularDamping(0); actor.setMaxAngularVelocity(1e4);
      actor.setRigidBodyFlag(P.PxRigidBodyFlagEnum.eENABLE_GYROSCOPIC_FORCES, true);
      if (b.ccd) actor.setRigidBodyFlag(P.PxRigidBodyFlagEnum.eENABLE_SPECULATIVE_CCD, true);
      actor.setLinearVelocity(new P.PxVec3(...b.linear_velocity), true);
      actor.setAngularVelocity(new P.PxVec3(...b.angular_velocity), true);
      actor.setSleepThreshold(0);
    }
    scene.addActor(actor);
    H[b.name] = actor;
  }
  const by = Object.fromEntries(sc.bodies.map((b) => [b.name, b]));
  for (const j of sc.joints) {
    const b1 = by[j.body1], b2 = by[j.body2];
    if (j.kind === "slider") {   // D6: X free along the slide axis, everything else locked, X driven by a force spring
      if (!j.spring) throw new Error("physx has no ERP/CFM: a legacy soft stop is not expressible");
      const rot = (b) => new P.PxQuat(...qFromTo([1, 0, 0], norm(localDir(b, j.axis))));
      const d6 = T.D6JointCreate(physics, H[j.body1], new P.PxTransform(new P.PxVec3(...local(b1, j.anchor)), rot(b1)), H[j.body2], new P.PxTransform(new P.PxVec3(0, 0, 0), rot(b2)));
      d6.setMotion(P.PxD6AxisEnum.eX, P.PxD6MotionEnum.eFREE);
      d6.setDrive(P.PxD6DriveEnum.eX, new P.PxD6JointDrive(j.spring.k, j.spring.c, 1e30, false));
      continue;
    }
    // PhysX revolute joints turn about the joint frame's X axis
    const f = (b) => new P.PxTransform(new P.PxVec3(...local(b, j.anchor)), new P.PxQuat(...qFromTo([1, 0, 0], norm(localDir(b, j.axis)))));
    const jt = j.kind === "hinge" ? T.RevoluteJointCreate(physics, H[j.body1], f(b1), H[j.body2], f(b2)) : T.SphericalJointCreate(physics, H[j.body1], f(b1), H[j.body2], f(b2));
    void jt;
  }
  return {
    version: "PhysX " + ((VER >> 24) & 255) + "." + ((VER >> 16) & 255) + "." + ((VER >> 8) & 255) + " (physx-js-webidl " + JSON.parse(bin("physx-js-webidl/package.json")).version + ")",
    settings: { solver: "TGS", combine: "average", ccd: "speculative (per body)", gyroscopic: "on (eENABLE_GYROSCOPIC_FORCES)", damping: "0 (default angular 0.05)", sleeping: "off" },
    step(h) { scene.simulate(h); scene.fetchResults(true); },
    write(n, st) { const a = H[n]; a.setGlobalPose(new P.PxTransform(new P.PxVec3(...st.p), new P.PxQuat(...st.q)), true); a.setLinearVelocity(new P.PxVec3(...st.v), true); a.setAngularVelocity(new P.PxVec3(...st.w), true); },
    read(n) { const a = H[n], t = a.getGlobalPose(), v = a.getLinearVelocity?.(), w = a.getAngularVelocity?.(); return { p: [t.p.x, t.p.y, t.p.z], q: [t.q.x, t.q.y, t.q.z, t.q.w], v: v ? [v.x, v.y, v.z] : [0, 0, 0], w: w ? [w.x, w.y, w.z] : [0, 0, 0] }; },
  };
}

// ============================================================ Jolt (C++ -> WASM)
let JOLT = null;
async function jolt(sc) {
  if (!JOLT) JOLT = await (await import("jolt-physics/wasm-compat")).default();
  const J = JOLT;
  const settings = new J.JoltSettings();
  const NON_MOVING = 0, MOVING = 1;
  const olp = new J.ObjectLayerPairFilterTable(2);
  olp.EnableCollision(NON_MOVING, MOVING); olp.EnableCollision(MOVING, MOVING);
  const bpNon = new J.BroadPhaseLayer(0), bpMov = new J.BroadPhaseLayer(1);
  const bpi = new J.BroadPhaseLayerInterfaceTable(2, 2);
  bpi.MapObjectToBroadPhaseLayer(NON_MOVING, bpNon); bpi.MapObjectToBroadPhaseLayer(MOVING, bpMov);
  settings.mObjectLayerPairFilter = olp;
  settings.mBroadPhaseLayerInterface = bpi;
  settings.mObjectVsBroadPhaseLayerFilter = new J.ObjectVsBroadPhaseLayerFilterTable(settings.mBroadPhaseLayerInterface, 2, settings.mObjectLayerPairFilter, 2);
  const iface = new J.JoltInterface(settings);
  const sys = iface.GetPhysicsSystem(), bi = sys.GetBodyInterface();
  sys.SetGravity(new J.Vec3(...sc.gravity));
  const H = {}, bodies = {};
  for (const b of sc.bodies) {
    const s = b.shape;
    const shape = s.kind === "box" ? new J.BoxShape(new J.Vec3(...half(s)), Math.min(0.05, Math.min(...half(s)) * 0.5))
      : s.kind === "sphere" ? new J.SphereShape(s.size[0]) : new J.CapsuleShape(s.size[1], s.size[0]);
    const cs = new J.BodyCreationSettings(shape, new J.RVec3(...b.position), new J.Quat(...b.orientation),
      b.fixed ? J.EMotionType_Static : J.EMotionType_Dynamic, b.fixed ? NON_MOVING : MOVING);
    cs.mFriction = b.friction; cs.mRestitution = b.restitution;
    if (!b.fixed) {
      cs.mOverrideMassProperties = J.EOverrideMassProperties_CalculateInertia;
      cs.mMassPropertiesOverride.mMass = b.mass;
      cs.mLinearDamping = 0; cs.mAngularDamping = 0; cs.mMaxAngularVelocity = 1e4;
      cs.mAllowSleeping = false;
      if ("mApplyGyroscopicForce" in cs) cs.mApplyGyroscopicForce = true;
      if (b.ccd) cs.mMotionQuality = J.EMotionQuality_LinearCast;
    }
    const body = bi.CreateBody(cs);
    bi.AddBody(body.GetID(), J.EActivation_Activate);
    if (!b.fixed) { bi.SetLinearVelocity(body.GetID(), new J.Vec3(...b.linear_velocity)); bi.SetAngularVelocity(body.GetID(), new J.Vec3(...b.angular_velocity)); }
    H[b.name] = body.GetID(); bodies[b.name] = body;
  }
  const notes = [];
  if (sc.contact) notes.push("contact compliance not expressible: Jolt contacts are rigid (soft bodies aside)");
  for (const j of sc.joints) {
    let st;
    if (j.kind === "slider") {   // soft limit at 0: Jolt's SpringSettings take (frequency, damping ratio) natively
      if (!j.spring) throw new Error("jolt has no ERP/CFM: a legacy soft stop is not expressible");
      st = new J.SliderConstraintSettings();
      st.mPoint1 = new J.RVec3(...j.anchor); st.mPoint2 = new J.RVec3(...sc.bodies.find((b) => b.name === j.body2).position);
      st.mSliderAxis1 = st.mSliderAxis2 = new J.Vec3(...norm(j.axis));
      st.mNormalAxis1 = st.mNormalAxis2 = new J.Vec3(...perp(norm(j.axis)));
      st.mLimitsMin = 0; st.mLimitsMax = 0;
      const sp = st.mLimitsSpringSettings;
      sp.mMode = J.ESpringMode_FrequencyAndDamping; sp.mFrequency = j.spring.f; sp.mDamping = j.spring.zeta;
      sys.AddConstraint(st.Create(bodies[j.body1], bodies[j.body2]));
      continue;
    }
    if (j.kind === "hinge") {
      st = new J.HingeConstraintSettings();
      st.mPoint1 = st.mPoint2 = new J.RVec3(...j.anchor);
      st.mHingeAxis1 = st.mHingeAxis2 = new J.Vec3(...norm(j.axis));
      st.mNormalAxis1 = st.mNormalAxis2 = new J.Vec3(...perp(norm(j.axis)));
    } else { st = new J.PointConstraintSettings(); st.mPoint1 = st.mPoint2 = new J.RVec3(...j.anchor); }
    sys.AddConstraint(st.Create(bodies[j.body1], bodies[j.body2]));
  }
  return {
    version: "jolt-physics " + JSON.parse(bin("jolt-physics/package.json")).version,
    settings: { solver: "sequential impulse + position (soft) iterations", combine: "friction geometric mean, restitution max (Jolt defaults)", ccd: "LinearCast motion quality", damping: "0 (default 0.05)", gyroscopic: "on if exposed", sleeping: "off" }, notes,
    step(h) { iface.Step(h, 1); },
    write(n, st) { const id = H[n]; bi.SetPositionAndRotation(id, new J.RVec3(...st.p), new J.Quat(...st.q), J.EActivation_Activate); bi.SetLinearVelocity(id, new J.Vec3(...st.v)); bi.SetAngularVelocity(id, new J.Vec3(...st.w)); },
    read(n) { const id = H[n], p = bi.GetPosition(id), q = bi.GetRotation(id), v = bi.GetLinearVelocity(id), w = bi.GetAngularVelocity(id); return { p: [p.GetX(), p.GetY(), p.GetZ()], q: [q.GetX(), q.GetY(), q.GetZ(), q.GetW()], v: [v.GetX(), v.GetY(), v.GetZ()], w: [w.GetX(), w.GetY(), w.GetZ()] }; },
  };
}

// ============================================================ Bullet 2 (ammo.js: what X_ITE runs X3D physics on)
let AMMO = null;
async function bullet(sc, direct = false) {
  if (!AMMO) { const Ammo = require(join(NM, "ammojs-typed/ammo/ammo.wasm.js")); AMMO = await Ammo({ wasmBinary: bin("ammojs-typed/ammo/ammo.wasm.wasm") }); }
  const A = AMMO;
  const cfg = new A.btDefaultCollisionConfiguration(), disp = new A.btCollisionDispatcher(cfg);
  const world = new A.btDiscreteDynamicsWorld(disp, new A.btDbvtBroadphase(), new A.btSequentialImpulseConstraintSolver(), cfg);
  world.setGravity(new A.btVector3(...sc.gravity));
  world.getSolverInfo().set_m_numIterations(sc.iterations);
  const H = {};
  for (const b of sc.bodies) {
    const s = b.shape;
    const shape = s.kind === "box" ? new A.btBoxShape(new A.btVector3(...half(s))) : s.kind === "sphere" ? new A.btSphereShape(s.size[0]) : new A.btCapsuleShape(s.size[0], 2 * s.size[1]);
    const tr = new A.btTransform(); tr.setIdentity();
    tr.setOrigin(new A.btVector3(...b.position)); tr.setRotation(new A.btQuaternion(...b.orientation));
    const m = b.fixed ? 0 : b.mass, I = new A.btVector3(...(b.fixed ? [0, 0, 0] : inertia(b)));
    const info = new A.btRigidBodyConstructionInfo(m, new A.btDefaultMotionState(tr), shape, I);
    const body = new A.btRigidBody(info);
    // Bullet combines by product (mu1*mu2, e1*e2). X3D means one coefficient per contact, so the faithful mapping
    // gives each body sqrt(value); `bullet-direct` passes values straight through, as a naive port would.
    body.setFriction(direct ? b.friction : Math.sqrt(b.friction)); body.setRestitution(direct ? b.restitution : Math.sqrt(b.restitution));
    if (!b.fixed) {
      body.setActivationState(4);   // DISABLE_DEACTIVATION
      body.setDamping(0, 0);
      body.setLinearVelocity(new A.btVector3(...b.linear_velocity)); body.setAngularVelocity(new A.btVector3(...b.angular_velocity));
      if (b.ccd && s.kind === "sphere") { body.setCcdMotionThreshold(s.size[0] * 0.5); body.setCcdSweptSphereRadius(s.size[0] * 0.8); }
    }
    world.addRigidBody(body);
    H[b.name] = body;
  }
  const by = Object.fromEntries(sc.bodies.map((b) => [b.name, b]));
  const notes = [];
  if (sc.contact) notes.push("contact compliance not expressible: btCollisionObject::setContactStiffnessAndDamping is not bound by ammo.js");
  for (const j of sc.joints) {
    const b1 = by[j.body1], b2 = by[j.body2], V = (v) => new A.btVector3(...v);
    if (j.kind === "slider") {
      const frame = (b, origin) => { const t = new A.btTransform(); t.setIdentity(); t.setOrigin(V(origin)); t.setRotation(new A.btQuaternion(...qFromTo([1, 0, 0], norm(localDir(b, j.axis))))); return t; };
      const fa = frame(b1, local(b1, j.anchor)), fb = frame(b2, [0, 0, 0]);
      let c;
      if (j.spring) {   // explicit spring force through a velocity motor; Bullet 2's 'damping' is not N s/m
        c = new A.btGeneric6DofSpringConstraint(H[j.body1], H[j.body2], fa, fb, true);
        c.setLinearLowerLimit(V([1, 0, 0])); c.setLinearUpperLimit(V([-1, 0, 0]));   // lower > upper: X free
        c.setAngularLowerLimit(V([0, 0, 0])); c.setAngularUpperLimit(V([0, 0, 0]));
        c.enableSpring(0, true); c.setStiffness(0, j.spring.k); c.setDamping(0, 1); c.setEquilibriumPoint(0, 0);
        notes.push("spring damping c dropped: btGeneric6DofSpringConstraint damping is a unitless factor (1 = none)");
      } else {          // the X3D 4.0 way, literally: X locked at 0, its stop softened by ERP and CFM (ODE semantics)
        c = new A.btGeneric6DofConstraint(H[j.body1], H[j.body2], fa, fb, true);
        c.setLinearLowerLimit(V([0, 0, 0])); c.setLinearUpperLimit(V([0, 0, 0]));
        c.setAngularLowerLimit(V([0, 0, 0])); c.setAngularUpperLimit(V([0, 0, 0]));
        c.setParam(2, j.legacy.erp, 0);   // BT_CONSTRAINT_STOP_ERP on linear X
        c.setParam(4, j.legacy.cfm, 0);   // BT_CONSTRAINT_STOP_CFM on linear X
        notes.push(`legacy soft stop: STOP_ERP ${j.legacy.erp.toFixed(4)}, STOP_CFM ${j.legacy.cfm.toFixed(4)} as authored`);
      }
      world.addConstraint(c, true);
      continue;
    }
    const c = j.kind === "hinge"
      ? new A.btHingeConstraint(H[j.body1], H[j.body2], V(local(b1, j.anchor)), V(local(b2, j.anchor)), V(localDir(b1, j.axis)), V(localDir(b2, j.axis)), false)
      : new A.btPoint2PointConstraint(H[j.body1], H[j.body2], V(local(b1, j.anchor)), V(local(b2, j.anchor)));
    world.addConstraint(c, true);
  }
  const tr = new A.btTransform(), tw = new A.btTransform();
  return {
    write(n, st) { const b = H[n]; tw.setIdentity(); tw.setOrigin(new A.btVector3(...st.p)); tw.setRotation(new A.btQuaternion(...st.q)); b.setWorldTransform(tw); b.getMotionState().setWorldTransform(tw); b.setLinearVelocity(new A.btVector3(...st.v)); b.setAngularVelocity(new A.btVector3(...st.w)); },
    version: "Bullet 2.x via ammo.js (ammojs-typed " + JSON.parse(bin("ammojs-typed/package.json")).version + ")",
    notes,
    settings: { solver: "sequential impulse (PGS)", iterations: sc.iterations, combine: direct ? "product, values passed directly (mu becomes mu^2)" : "product, compensated: each body gets sqrt(mu), sqrt(e)", ccd: "swept sphere (spheres)", gyroscopic: "off (Bullet default; not exposed in ammo)", sleeping: "off" },
    step(h) { world.stepSimulation(h, 0); },
    read(n) {
      const b = H[n]; b.getMotionState().getWorldTransform(tr);
      const o = tr.getOrigin(), q = tr.getRotation(), v = b.getLinearVelocity(), w = b.getAngularVelocity();
      return { p: [o.x(), o.y(), o.z()], q: [q.x(), q.y(), q.z(), q.w()], v: [v.x(), v.y(), v.z()], w: [w.x(), w.y(), w.z()] };
    },
  };
}

// ============================================================ cannon-es (pure JS)
async function cannon(sc) {
  const C = await import("cannon-es");
  const world = new C.World({ gravity: new C.Vec3(...sc.gravity) });
  world.solver.iterations = sc.iterations;
  // X3D: one friction and one bounce per collision collection; cannon's default contact material is exactly that
  const dyn = sc.bodies.find((b) => !b.fixed) || sc.bodies[0];
  world.defaultContactMaterial.friction = dyn.friction;
  world.defaultContactMaterial.restitution = dyn.restitution;
  world.allowSleep = false;
  const notes = [];
  let spookSet = !sc.contact;   // SPOOK's relaxation is counted in steps: set once the step is known
  const H = {};
  for (const b of sc.bodies) {
    const s = b.shape;
    const shape = s.kind === "box" ? new C.Box(new C.Vec3(...half(s))) : s.kind === "sphere" ? new C.Sphere(s.size[0]) : new C.Cylinder(s.size[0], s.size[0], 2 * s.size[1], 12);
    const body = new C.Body({ mass: b.fixed ? 0 : b.mass, shape, position: new C.Vec3(...b.position), quaternion: new C.Quaternion(...b.orientation),
      linearDamping: 0, angularDamping: 0, type: b.fixed ? C.Body.STATIC : C.Body.DYNAMIC });
    if (!b.fixed) { body.velocity.set(...b.linear_velocity); body.angularVelocity.set(...b.angular_velocity); }
    world.addBody(body);
    H[b.name] = body;
  }
  const by = Object.fromEntries(sc.bodies.map((b) => [b.name, b]));
  const springs = [];
  for (const j of sc.joints) {
    const b1 = by[j.body1], b2 = by[j.body2], V = (v) => new C.Vec3(...v);
    if (j.kind === "slider") {   // no slider in cannon: an explicit Spring (rest length 0 at the rest point); motion stays 1-D
      if (!j.spring) throw new Error("cannon has no ERP/CFM joint stop: a legacy soft stop is not expressible");
      springs.push(new C.Spring(H[j.body1], H[j.body2], { localAnchorA: V(local(b1, j.anchor)), localAnchorB: V([0, 0, 0]), restLength: 0, stiffness: j.spring.k, damping: j.spring.c }));
      continue;
    }
    const opts = { pivotA: V(local(b1, j.anchor)), pivotB: V(local(b2, j.anchor)), axisA: V(localDir(b1, j.axis)), axisB: V(localDir(b2, j.axis)), collideConnected: false };
    world.addConstraint(j.kind === "hinge" ? new C.HingeConstraint(H[j.body1], H[j.body2], opts) : new C.PointToPointConstraint(H[j.body1], opts.pivotA, H[j.body2], opts.pivotB));
  }
  return {
    version: "cannon-es " + JSON.parse(bin("cannon-es/package.json")).version,
    settings: { solver: "Gauss-Seidel (SPOOK)", iterations: sc.iterations, combine: "one contact material per world", ccd: "none", damping: "0 (default 0.01)", sleeping: "off" },
    notes,
    step(h) {
      if (!spookSet) {   // SPOOK: stiffness k, relaxation d = c / (k h) steps
        const d = sc.contact.c / (sc.contact.k * h);
        world.defaultContactMaterial.contactEquationStiffness = sc.contact.k;
        world.defaultContactMaterial.contactEquationRelaxation = d;
        notes.push(`contact SPOOK stiffness ${sc.contact.k.toFixed(1)}, relaxation ${d.toFixed(3)} steps at h = ${h.toFixed(5)}`);
        spookSet = true;
      }
      for (const sp of springs) sp.applyForce();
      world.step(h);
    },
    write(n, st) { const b = H[n]; b.position.set(...st.p); b.quaternion.set(...st.q); b.velocity.set(...st.v); b.angularVelocity.set(...st.w); b.previousPosition?.set(...st.p); },
    read(n) { const b = H[n]; return { p: [b.position.x, b.position.y, b.position.z], q: [b.quaternion.x, b.quaternion.y, b.quaternion.z, b.quaternion.w], v: [b.velocity.x, b.velocity.y, b.velocity.z], w: [b.angularVelocity.x, b.angularVelocity.y, b.angularVelocity.z] }; },
  };
}

// ============================================================ OimoPhysics (Haxe -> JS)
async function oimo(sc) {
  const O = (await import("oimophysics")).oimo;
  const D = O.dynamics, Cm = O.common, Cg = O.collision.geometry;
  const world = new D.World(undefined, new Cm.Vec3(...sc.gravity));
  world.setNumVelocityIterations?.(sc.iterations);
  const H = {};
  for (const b of sc.bodies) {
    const s = b.shape;
    const geom = s.kind === "box" ? new Cg.BoxGeometry(new Cm.Vec3(...half(s))) : s.kind === "sphere" ? new Cg.SphereGeometry(s.size[0]) : new Cg.CapsuleGeometry(s.size[0], s.size[1]);
    const rc = new D.rigidbody.RigidBodyConfig();
    rc.position = new Cm.Vec3(...b.position);
    rc.rotation = new Cm.Quat(...b.orientation).toMat3();
    rc.type = b.fixed ? D.rigidbody.RigidBodyType.STATIC : D.rigidbody.RigidBodyType.DYNAMIC;
    rc.linearVelocity = new Cm.Vec3(...b.linear_velocity);
    rc.angularVelocity = new Cm.Vec3(...b.angular_velocity);
    rc.autoSleep = false; rc.linearDamping = 0; rc.angularDamping = 0;
    const body = new D.rigidbody.RigidBody(rc);
    const shc = new D.rigidbody.ShapeConfig();
    shc.geometry = geom; shc.friction = b.friction; shc.restitution = b.restitution;
    const vol = s.kind === "box" ? s.size[0] * s.size[1] * s.size[2] : s.kind === "sphere" ? 4 / 3 * Math.PI * s.size[0] ** 3 : Math.PI * s.size[0] ** 2 * (2 * s.size[1] + 4 / 3 * s.size[0]);
    shc.density = b.fixed ? 1 : b.mass / vol;
    body.addShape(new D.rigidbody.Shape(shc));
    world.addRigidBody(body);
    H[b.name] = body;
  }
  const notes = [];
  if (sc.contact) notes.push("contact compliance not expressible: Oimo contacts are rigid");
  for (const j of sc.joints) {
    const C = D.constraint.joint;
    if (j.kind === "slider") {   // prismatic, limits [0, 0] softened by a SpringDamper in (frequency, damping ratio)
      if (!j.spring) throw new Error("oimo has no ERP/CFM: a legacy soft stop is not expressible");
      const jc = new C.PrismaticJointConfig().init(H[j.body1], H[j.body2], new Cm.Vec3(...j.anchor), new Cm.Vec3(...j.axis));
      jc.localAnchor2 = new Cm.Vec3(0, 0, 0);   // coordinate 0 = body 2's centre at the rest point
      jc.limitMotor = new C.TranslationalLimitMotor().setLimits(0, 0);
      jc.springDamper = new C.SpringDamper().setSpring(j.spring.f, j.spring.zeta);
      world.addJoint(new C.PrismaticJoint(jc));
      continue;
    }
    const jc = j.kind === "hinge" ? new C.RevoluteJointConfig().init(H[j.body1], H[j.body2], new Cm.Vec3(...j.anchor), new Cm.Vec3(...j.axis))
      : new C.SphericalJointConfig().init(H[j.body1], H[j.body2], new Cm.Vec3(...j.anchor));
    world.addJoint(j.kind === "hinge" ? new C.RevoluteJoint(jc) : new C.SphericalJoint(jc));
  }
  return {
    version: "oimophysics " + JSON.parse(bin("oimophysics/package.json")).version,
    notes,
    settings: { solver: "PGS + split impulse", combine: "geometric mean (sqrt) friction, max restitution? (Oimo default)", ccd: "none", damping: "0", sleeping: "off" },
    step(h) { world.step(h); },
    write(n, st) { const b = H[n]; b.setPosition(new Cm.Vec3(...st.p)); b.setOrientation(new Cm.Quat(...st.q)); b.setLinearVelocity(new Cm.Vec3(...st.v)); b.setAngularVelocity(new Cm.Vec3(...st.w)); },
    read(n) { const b = H[n], p = b.getPosition(), q = b.getOrientation(), v = b.getLinearVelocity(), w = b.getAngularVelocity(); return { p: [p.x, p.y, p.z], q: [q.x, q.y, q.z, q.w], v: [v.x, v.y, v.z], w: [w.x, w.y, w.z] }; },
  };
}

export const ENGINES = { rapier, havok, physx, jolt, bullet, "bullet-direct": (sc) => bullet(sc, true), cannon, oimo };

// ---------- the run loop: same for every engine ----------
export async function run(sc, engine, substeps = 1) {
  const t0 = performance.now();
  const e = await ENGINES[engine](sc);
  const buildMs = performance.now() - t0;
  const h = sc.authored_dt, n = Math.round(sc.duration / h), dyn = sc.bodies.filter((b) => !b.fixed).map((b) => b.name);
  const frames = [], stepMs = [];
  const snap = (t) => ({ t, s: Object.fromEntries(dyn.map((nm) => [nm, e.read(nm)])) });
  frames.push(snap(0));
  for (let i = 1; i <= n; i++) {
    const a = performance.now();
    for (let k = 0; k < substeps; k++) e.step(h / substeps);
    stepMs.push(performance.now() - a);
    frames.push(snap(i * h));
  }
  const bad = frames.some((f) => Object.values(f.s).some((st) => [...st.p, ...st.q].some((x) => !Number.isFinite(x))));
  return { engine, version: e.version, scene: sc.name, h, substeps, settings: e.settings, notes: e.notes || [], buildMs, stepMs, finite: !bad, frames };
}

if (process.argv[1] && process.argv[1].endsWith("arena.mjs")) {
  const [irPath, which = "all"] = process.argv.slice(2);
  const sub = Number(process.argv[process.argv.indexOf("--substeps") + 1]) || 1;
  const out = process.argv.includes("--out") ? process.argv[process.argv.indexOf("--out") + 1] : "runs";
  const sc = JSON.parse(readFileSync(irPath, "utf8"));
  for (const eng of which === "all" ? Object.keys(ENGINES) : which.split(",")) {
    try {
      const r = await run(sc, eng, sub);
      mkdirSync(join(out, eng), { recursive: true });
      writeFileSync(join(out, eng, `${sc.name}__s${sub}.json`), JSON.stringify(r));
      const ms = [...r.stepMs].sort((a, b) => a - b);
      console.log(`${eng.padEnd(7)} ${sc.name.padEnd(14)} s${sub} ok finite=${r.finite} median=${ms[ms.length >> 1].toFixed(3)}ms  ${r.version}`);
    } catch (err) {
      console.log(`${eng.padEnd(7)} ${sc.name.padEnd(14)} s${sub} FAIL ${String(err && err.stack || err).split("\n").slice(0, 2).join(" | ")}`);
    }
  }
}
