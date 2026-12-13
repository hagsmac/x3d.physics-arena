// Deformable adapters (JS engines). Same contract as js/arena.mjs, for particles instead of rigid bodies:
//   build(ir) -> { step(h), nodes() -> Float64Array xyz..., version, settings, notes }
// node deform/deform.mjs runs/ir/deform_catenary.json rapier,jolt,bullet,cannon [--substeps n]
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const NM = join(dirname(fileURLToPath(import.meta.url)), "..", "node_modules");
const bin = (p) => readFileSync(join(NM, p));
const flat = (nodes) => Float32Array.from(nodes.flat());

// Hexahedral grid -> 5 tetrahedra per cell, alternating so faces match (standard parity split).
export function gridTets(nx, ny, nz) {
  const id = (i, j, k) => (i * ny + j) * nz + k, out = [];
  for (let i = 0; i < nx - 1; i++) for (let j = 0; j < ny - 1; j++) for (let k = 0; k < nz - 1; k++) {
    const v = [id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k), id(i, j, k + 1), id(i + 1, j, k + 1), id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1)];
    const T = (i + j + k) % 2 === 0
      ? [[0, 1, 3, 4], [1, 2, 3, 6], [1, 4, 5, 6], [3, 4, 6, 7], [1, 3, 4, 6]]
      : [[1, 2, 0, 5], [2, 3, 0, 7], [2, 5, 6, 7], [0, 5, 7, 4], [2, 0, 5, 7]];
    for (const t of T) out.push(t.map((x) => v[x]));
  }
  return out;
}
const tetVol = (P, t) => { const [a, b, c, d] = t.map((i) => P[i]); const u = [0, 1, 2].map((k) => b[k] - a[k]), v = [0, 1, 2].map((k) => c[k] - a[k]), w = [0, 1, 2].map((k) => d[k] - a[k]); return (u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0]) + u[2] * (v[0] * w[1] - v[1] * w[0])) / 6; };
export function lumpedMasses(ir, tets) {
  const m = new Float64Array(ir.nodes.length), rho = ir.material.density;
  for (const t of tets) { const q = Math.abs(tetVol(ir.nodes, t)) * rho / 4; for (const i of t) m[i] += q; }
  return m;
}

// ============================================================ Rapier soft bodies (rope: constraints; solid: FEM)
async function rapier(ir) {
  const R = (await import("@dimforge/rapier3d-compat")).default;
  await R.init();
  const world = new R.World({ x: ir.gravity[0], y: ir.gravity[1], z: ir.gravity[2] });
  let desc, notes = [];
  if (ir.kind === "rope") {
    // compliance 0 (inextensible) -> the stiffest softness Rapier takes; its default edges stretch 16% under this load
    desc = new R.SoftBodyDesc(flat(ir.nodes)).setEdges(ir.edges.flat()).setMasses(ir.masses).setPinnedParticles(ir.pinned).setNoSurfaceCollider().setSoftness(1e4, 1);
    notes.push("edges as soft constraints at 1e4 Hz, damping ratio 1 (stiffest; saturates on iterations)");
  } else {
    const tets = gridTets(...ir.grid);
    const mat = new R.SoftBodyMaterial();
    mat.youngModulus = ir.material.youngsModulus; mat.poissonRatio = ir.material.poissonRatio; mat.elasticDampingRatio = 0.0;
    desc = new R.SoftBodyDesc(flat(ir.nodes)).setCells(tets.flat()).setMaterial(mat).setCellModel(R.SoftBodyCellModel.Corotational)
      .setSolver(R.SoftBodySolver.Fem).setMasses(Array.from(lumpedMasses(ir, tets))).setPinnedParticles(ir.pinned).setNoSurfaceCollider();
    notes.push(`FEM, corotational linear tets (${tets.length}), E ${ir.material.youngsModulus}, nu ${ir.material.poissonRatio}, lumped masses`);
  }
  const sb = world.createSoftBody(desc);
  return {
    version: "rapier3d-compat " + R.version(), notes,
    settings: { solver: ir.kind === "rope" ? "soft constraints" : "FEM (global linear solve per substep)" },
    step(h) { world.timestep = h; world.step(); },
    nodes() { return Float64Array.from(sb.particlePositions()); },
  };
}

// ============================================================ Jolt soft body (XPBD-style edge constraints)
async function jolt(ir) {
  if (ir.kind !== "rope") throw new Error("Jolt soft bodies take per-edge compliance, not a continuum material (E, nu): not expressible");
  const J = await (await import("jolt-physics/wasm-compat")).default();
  const settings = new J.JoltSettings();
  const olp = new J.ObjectLayerPairFilterTable(2); olp.EnableCollision(1, 1);
  const bpi = new J.BroadPhaseLayerInterfaceTable(2, 2);
  bpi.MapObjectToBroadPhaseLayer(0, new J.BroadPhaseLayer(0)); bpi.MapObjectToBroadPhaseLayer(1, new J.BroadPhaseLayer(1));
  settings.mObjectLayerPairFilter = olp; settings.mBroadPhaseLayerInterface = bpi;
  settings.mObjectVsBroadPhaseLayerFilter = new J.ObjectVsBroadPhaseLayerFilterTable(bpi, 2, olp, 2);
  const iface = new J.JoltInterface(settings), sys = iface.GetPhysicsSystem(), bi = sys.GetBodyInterface();
  sys.SetGravity(new J.Vec3(...ir.gravity));
  const ss = new J.SoftBodySharedSettings();
  ir.nodes.forEach((p, i) => {
    const v = new J.SoftBodySharedSettingsVertex();
    v.mPosition = new J.Float3(...p); v.mInvMass = ir.pinned.includes(i) ? 0 : 1 / ir.masses[i];
    ss.mVertices.push_back(v);
  });
  const comp = ir.material.stretchCompliance;   // XPBD compliance = 1/k; 0 = inextensible
  for (const [a, b] of ir.edges) ss.mEdgeConstraints.push_back(new J.SoftBodySharedSettingsEdge(a, b, comp));
  ss.CalculateEdgeLengths(); ss.Optimize();
  const cs = new J.SoftBodyCreationSettings(ss, new J.RVec3(0, 0, 0), new J.Quat(0, 0, 0, 1), 1);
  cs.mLinearDamping = 0; cs.mAllowSleeping = false; cs.mUpdatePosition = false; cs.mNumIterations = 20;   // same budget as Bullet
  const body = bi.CreateSoftBody(cs);
  bi.AddBody(body.GetID(), J.EActivation_Activate);
  const mp = J.castObject(body.GetMotionProperties(), J.SoftBodyMotionProperties);
  // Optimize() may reorder vertices: map back through positions at build time
  const n = ir.nodes.length, order = new Array(n);
  for (let i = 0; i < n; i++) {
    const p = mp.GetVertex(i).mPosition, P = [p.GetX(), p.GetY(), p.GetZ()];
    let best = 0, bd = Infinity;
    ir.nodes.forEach((q, k) => { const d = (q[0] - P[0]) ** 2 + (q[1] - P[1]) ** 2 + (q[2] - P[2]) ** 2; if (d < bd) { bd = d; best = k; } });
    order[best] = i;
  }
  return {
    version: "jolt-physics " + JSON.parse(bin("jolt-physics/package.json")).version, notes: [`edge compliance ${comp} (XPBD), ${cs.mNumIterations} iterations`],
    settings: { solver: "XPBD soft body" },
    step(h) { iface.Step(h, 1); },
    nodes() { const o = new Float64Array(3 * n); for (let k = 0; k < n; k++) { const p = mp.GetVertex(order[k]).mPosition; o[3 * k] = p.GetX(); o[3 * k + 1] = p.GetY(); o[3 * k + 2] = p.GetZ(); } return o; },
  };
}

// ============================================================ Bullet 2 soft body (ammo.js)
async function bullet(ir) {
  if (ir.kind !== "rope") throw new Error("ammo.js binds btSoftBody (mass-spring, linear stiffness kLST 0..1), not a continuum material: not expressible");
  const Ammo = require(join(NM, "ammojs-typed/ammo/ammo.wasm.js"));
  const A = await Ammo({ wasmBinary: bin("ammojs-typed/ammo/ammo.wasm.wasm") });
  const cfg = new A.btSoftBodyRigidBodyCollisionConfiguration(), disp = new A.btCollisionDispatcher(cfg);
  const world = new A.btSoftRigidDynamicsWorld(disp, new A.btDbvtBroadphase(), new A.btSequentialImpulseConstraintSolver(), cfg, new A.btDefaultSoftBodySolver());
  world.setGravity(new A.btVector3(...ir.gravity));
  const wi = world.getWorldInfo(); wi.set_m_gravity(new A.btVector3(...ir.gravity));
  const n = ir.nodes.length, first = ir.nodes[0], last = ir.nodes[n - 1];
  // CreateRope makes a straight rope; build it at its true length, then move the two pinned ends into place
  const S = ir.edges.reduce((s, [a, b]) => s + Math.hypot(...[0, 1, 2].map((k) => ir.nodes[b][k] - ir.nodes[a][k])), 0);
  const y = first[1], cx = (first[0] + last[0]) / 2;
  const rope = new A.btSoftBodyHelpers().CreateRope(wi, new A.btVector3(cx - S / 2, y, 0), new A.btVector3(cx + S / 2, y, 0), n - 2, 0);
  const nodes = rope.get_m_nodes();
  for (let i = 0; i < n; i++) nodes.at(i).set_m_x(new A.btVector3(...ir.nodes[i]));   // the V start, link rest lengths kept
  rope.setTotalMass(ir.masses.reduce((a, b) => a + b, 0), false);
  rope.setMass(0, 0); rope.setMass(n - 1, 0);   // pins
  rope.get_m_materials().at(0).set_m_kLST(1.0);
  rope.get_m_cfg().set_piterations(20);
  world.addSoftBody(rope, 1, -1);
  return {
    version: "Bullet 2.x btSoftBody via ammo.js", notes: ["CreateRope, kLST 1 (stiffest), 20 position iterations"],
    settings: { solver: "position-based soft body (Bullet 2)" },
    step(h) { world.stepSimulation(h, 0); },
    nodes() { const o = new Float64Array(3 * n); for (let i = 0; i < n; i++) { const p = nodes.at(i).get_m_x(); o[3 * i] = p.x(); o[3 * i + 1] = p.y(); o[3 * i + 2] = p.z(); } return o; },
  };
}

// ============================================================ cannon-es: particles + distance constraints
async function cannon(ir) {
  if (ir.kind !== "rope") throw new Error("cannon-es has no deformable solids: not expressible");
  const C = await import("cannon-es");
  const world = new C.World({ gravity: new C.Vec3(...ir.gravity) });
  world.solver.iterations = 40;
  const P = ir.nodes.map((p, i) => {
    const b = new C.Body({ mass: ir.pinned.includes(i) ? 0 : ir.masses[i], position: new C.Vec3(...p), shape: new C.Particle(), linearDamping: 0 });
    b.collisionResponse = false; world.addBody(b); return b;
  });
  for (const [a, b] of ir.edges) world.addConstraint(new C.DistanceConstraint(P[a], P[b]));
  return {
    version: "cannon-es " + JSON.parse(bin("cannon-es/package.json")).version, notes: ["DistanceConstraint per link (SPOOK, default stiffness 1e6)", "40 iterations"],
    settings: { solver: "Gauss-Seidel (SPOOK)" },
    step(h) { world.step(h); },
    nodes() { return Float64Array.from(P.flatMap((b) => [b.position.x, b.position.y, b.position.z])); },
  };
}

export const ENGINES = { rapier, jolt, bullet, cannon };

export async function run(ir, engine, substeps = 1) {
  const e = await ENGINES[engine](ir);
  const h = ir.dt, n = Math.round(ir.duration / h), frames = [], stepMs = [];
  frames.push(Array.from(e.nodes()));
  for (let i = 1; i <= n; i++) {
    const a = performance.now();
    for (let k = 0; k < substeps; k++) e.step(h / substeps);
    stepMs.push(performance.now() - a);
    frames.push(Array.from(e.nodes(), (x) => Math.round(x * 1e6) / 1e6));
  }
  return { engine, version: e.version, scene: ir.name, h, substeps, settings: e.settings, notes: e.notes, stepMs, frames };
}

if (process.argv[1] && process.argv[1].endsWith("deform.mjs")) {
  const [irPath, which = "all"] = process.argv.slice(2);
  const sub = Number(process.argv[process.argv.indexOf("--substeps") + 1]) || 1;
  const ir = JSON.parse(readFileSync(irPath, "utf8"));
  for (const eng of which === "all" ? Object.keys(ENGINES) : which.split(",")) {
    try {
      const r = await run(ir, eng, sub);
      mkdirSync(join("runs/deform", eng), { recursive: true });
      writeFileSync(join("runs/deform", eng, `${ir.name}__s${sub}.json`), JSON.stringify(r));
      const ms = [...r.stepMs].sort((a, b) => a - b);
      console.log(`${eng.padEnd(8)} ${ir.name.padEnd(11)} s${sub} ok median=${ms[ms.length >> 1].toFixed(3)}ms  ${r.version}`);
    } catch (err) {
      console.log(`${eng.padEnd(8)} ${ir.name.padEnd(11)} s${sub} FAIL ${String(err && err.message || err).slice(0, 170)}`);
    }
  }
}
