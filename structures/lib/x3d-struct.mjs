// x3d-struct: a small, dependency-free structural analysis kernel for X3D scenes (Node and browser).
//
// Elements   3-D Euler-Bernoulli frame (12 dof), truss (axial only), cable (truss, tension-only, prestress)
// Analyses   linear static (+ cable slackening iterations), geometric stiffness (P-delta), natural modes
//            (subspace iteration), linear buckling (subspace iteration on K_E^-1 (-K_G)), self-stress and
//            mechanisms of a pin-jointed system (SVD of the equilibrium matrix)
// Solver     skyline LDL^T (Bathe's COLSOL) on a reverse Cuthill-McKee node order; the count of negative
//            pivots is a Sturm check (how many eigenvalues lie below a shift)
//
// Units: SI throughout (m, N, Pa, kg). Model:
//   nodes    Float64Array xyz (3 per node)
//   members  [{ i, j, type: "frame"|"truss"|"cable", E, G, A, Iy, Iz, J, rho, T0 (prestress, N), ref:[x,y,z]? }]
//   fixed    Uint8Array of 6 per node (1 = restrained)
//   mass     optional Float64Array, extra translational mass per node (kg)

// ------------------------------------------------------------------ small linear algebra
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const n = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / n, a[1] / n, a[2] / n]; };
const P = (nodes, i) => [nodes[3 * i], nodes[3 * i + 1], nodes[3 * i + 2]];

// local axes: x along the member; y from a reference vector (global Y, or X for near-vertical members)
export function axes(nodes, m) {
  const a = P(nodes, m.i), b = P(nodes, m.j), d = sub(b, a), L = Math.hypot(...d);
  const ex = [d[0] / L, d[1] / L, d[2] / L];
  let ref = m.ref || (Math.abs(ex[1]) > 0.95 ? [1, 0, 0] : [0, 1, 0]);
  let ez = cross(ex, ref);
  if (Math.hypot(...ez) < 1e-6) ez = cross(ex, [0, 0, 1]);
  ez = norm(ez);
  const ey = cross(ez, ex);
  return { L, ex, ey, ez };
}

// 12x12 local stiffness of a 3-D frame (dofs u1 v1 w1 rx1 ry1 rz1 u2 ...), plus geometric stiffness for axial N
function frameLocal(m, L, N) {
  const K = new Float64Array(144), s = (i, j, v) => { K[i * 12 + j] += v; if (i !== j) K[j * 12 + i] += v; };
  const EA = m.E * m.A / L, GJ = m.G * m.J / L;
  const EIz = m.E * m.Iz, EIy = m.E * m.Iy, L2 = L * L, L3 = L2 * L;
  s(0, 0, EA); s(6, 6, EA); s(0, 6, -EA);
  s(3, 3, GJ); s(9, 9, GJ); s(3, 9, -GJ);
  // bending in the local x-y plane (v, rz)
  s(1, 1, 12 * EIz / L3); s(7, 7, 12 * EIz / L3); s(1, 7, -12 * EIz / L3);
  s(1, 5, 6 * EIz / L2); s(1, 11, 6 * EIz / L2); s(7, 5, -6 * EIz / L2); s(7, 11, -6 * EIz / L2);
  s(5, 5, 4 * EIz / L); s(11, 11, 4 * EIz / L); s(5, 11, 2 * EIz / L);
  // bending in the local x-z plane (w, ry)
  s(2, 2, 12 * EIy / L3); s(8, 8, 12 * EIy / L3); s(2, 8, -12 * EIy / L3);
  s(2, 4, -6 * EIy / L2); s(2, 10, -6 * EIy / L2); s(8, 4, 6 * EIy / L2); s(8, 10, 6 * EIy / L2);
  s(4, 4, 4 * EIy / L); s(10, 10, 4 * EIy / L); s(4, 10, 2 * EIy / L);
  if (N) {   // consistent geometric stiffness (N > 0 tension), bending terms only
    const g = N / (30 * L);
    s(1, 1, 36 * g); s(7, 7, 36 * g); s(1, 7, -36 * g);
    s(1, 5, 3 * L * g); s(1, 11, 3 * L * g); s(7, 5, -3 * L * g); s(7, 11, -3 * L * g);
    s(5, 5, 4 * L2 * g); s(11, 11, 4 * L2 * g); s(5, 11, -L2 * g);
    s(2, 2, 36 * g); s(8, 8, 36 * g); s(2, 8, -36 * g);
    s(2, 4, -3 * L * g); s(2, 10, -3 * L * g); s(8, 4, 3 * L * g); s(8, 10, 3 * L * g);
    s(4, 4, 4 * L2 * g); s(10, 10, 4 * L2 * g); s(4, 10, -L2 * g);
  }
  return K;
}

// element matrix in global coordinates; returns { dofs, K (flattened n x n) }
function elementGlobal(nodes, m, N, geomOnly = false) {
  const { L, ex, ey, ez } = axes(nodes, m);
  if (m.type === "frame") {
    const KL = geomOnly ? frameLocal({ ...m, E: 0, G: 0 }, L, N) : frameLocal(m, L, N);
    const R = [ex, ey, ez];   // rows: local axes in global
    const KG = new Float64Array(144);
    // K_global = T^T K_local T, T block-diagonal with R
    for (let bi = 0; bi < 4; bi++) for (let bj = 0; bj < 4; bj++) {
      for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) {
        let v = 0;
        for (let p = 0; p < 3; p++) for (let q = 0; q < 3; q++) v += R[p][a] * KL[(bi * 3 + p) * 12 + bj * 3 + q] * R[q][b];
        KG[(bi * 3 + a) * 12 + bj * 3 + b] = v;
      }
    }
    const d = [];
    for (const n of [m.i, m.j]) for (let k = 0; k < 6; k++) d.push(6 * n + k);
    return { dofs: d, K: KG, n: 12 };
  }
  // truss / cable: translational dofs only
  const k = geomOnly ? 0 : m.E * m.A / L, g = (N || 0) / L;
  const K = new Float64Array(36);
  for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) {
    const v = k * ex[a] * ex[b] + g * ((a === b ? 1 : 0) - ex[a] * ex[b]);
    K[a * 6 + b] = v; K[(a + 3) * 6 + b + 3] = v; K[a * 6 + b + 3] = -v; K[(a + 3) * 6 + b] = -v;
  }
  const d = [6 * m.i, 6 * m.i + 1, 6 * m.i + 2, 6 * m.j, 6 * m.j + 1, 6 * m.j + 2];
  return { dofs: d, K, n: 6 };
}

// ------------------------------------------------------------------ ordering and skyline storage
function rcm(nn, members) {
  const adj = Array.from({ length: nn }, () => []);
  for (const m of members) { adj[m.i].push(m.j); adj[m.j].push(m.i); }
  const deg = adj.map((a) => a.length), seen = new Uint8Array(nn), order = [];
  const byDeg = [...Array(nn).keys()].sort((a, b) => deg[a] - deg[b]);
  for (const s of byDeg) {
    if (seen[s]) continue;
    seen[s] = 1; const q = [s];
    for (let h = 0; h < q.length; h++) {
      const v = q[h]; order.push(v);
      // duplicate edges (two members on one node pair) must not enqueue a node twice: that would number its
      // dofs twice and leave an orphan equation with no stiffness
      for (const w of adj[v].filter((w) => !seen[w]).sort((a, b) => deg[a] - deg[b])) if (!seen[w]) { seen[w] = 1; q.push(w); }
    }
  }
  return order.reverse();   // reverse Cuthill-McKee
}

export class System {
  constructor(model) {
    this.model = model;
    const nn = model.nodes.length / 3;
    this.nn = nn;
    const order = rcm(nn, model.members);
    const pos = new Int32Array(nn); order.forEach((n, k) => { pos[n] = k; });
    this.eq = new Int32Array(6 * nn).fill(-1);   // global dof -> equation number
    let ne = 0;
    // dofs never touched by an element (rotations at truss-only nodes) are dropped like supports
    const used = new Uint8Array(6 * nn);
    for (const m of model.members) {
      const nd = m.type === "frame" ? 6 : 3;
      for (const n of [m.i, m.j]) for (let k = 0; k < nd; k++) used[6 * n + k] = 1;
    }
    for (const n of order) for (let k = 0; k < 6; k++) {
      const d = 6 * n + k;
      if (used[d] && !(model.fixed && model.fixed[d])) this.eq[d] = ne++;
    }
    this.ne = ne;
    const top = new Int32Array(ne); for (let i = 0; i < ne; i++) top[i] = i;
    for (const m of model.members) {
      const nd = m.type === "frame" ? 6 : 3, eqs = [];
      for (const n of [m.i, m.j]) for (let k = 0; k < nd; k++) { const e = this.eq[6 * n + k]; if (e >= 0) eqs.push(e); }
      const mn = Math.min(...eqs);
      for (const e of eqs) if (mn < top[e]) top[e] = mn;
    }
    this.maxa = new Int32Array(ne + 1);
    for (let i = 0; i < ne; i++) this.maxa[i + 1] = this.maxa[i] + (i - top[i] + 1);
    this.top = top;
  }

  // assemble a skyline matrix: kind "K" (elastic + geometric from forces N[] if given) or "G" (geometric only)
  assemble(N = null, geomOnly = false, active = null) {
    const A = new Float64Array(this.maxa[this.ne]), { nodes, members } = this.model;
    members.forEach((m, k) => {
      // a slack cable keeps 1e-6 of its stiffness: a mechanism then shows as a huge displacement, not a crash
      const scale = active && !active[k] ? 1e-6 : 1;
      const { dofs, K, n } = elementGlobal(nodes, m, N ? N[k] * scale : 0, geomOnly);
      if (scale !== 1) for (let q = 0; q < K.length; q++) K[q] *= scale;
      for (let a = 0; a < n; a++) {
        const ea = this.eq[dofs[a]]; if (ea < 0) continue;
        for (let b = 0; b < n; b++) {
          const eb = this.eq[dofs[b]]; if (eb < 0 || eb > ea) continue;
          A[this.maxa[ea] + (ea - eb)] += K[a * n + b];   // column ea, row eb <= ea
        }
      }
    });
    return A;
  }

  // in-place LDL^T (COLSOL); returns the number of negative pivots (Sturm count)
  factor(A) {
    const maxa = this.maxa; let neg = 0;
    this.diag0 = new Float64Array(this.ne); for (let n = 0; n < this.ne; n++) this.diag0[n] = A[maxa[n]] || 1;
    for (let n = 0; n < this.ne; n++) {
      const kn = maxa[n], kl = kn + 1, ku = maxa[n + 1] - 1, kh = ku - kl;
      if (kh > 0) {
        let k = n - kh, ic = 0, klt = ku;
        for (let j = 0; j < kh; j++) {
          ic++; klt--;
          const ki = maxa[k], nd = maxa[k + 1] - ki - 1;
          if (nd > 0) { const kk = Math.min(ic, nd); let c = 0; for (let l = 1; l <= kk; l++) c += A[ki + l] * A[klt + l]; A[klt] -= c; }
          k++;
        }
      }
      if (kh >= 0) {
        let k = n, b = 0;
        for (let kk = kl; kk <= ku; kk++) { k--; const c = A[kk] / A[maxa[k]]; b += c * A[kk]; A[kk] = c; }
        A[kn] -= b;
      }
      if (!(Math.abs(A[kn]) > 1e-13 * Math.abs(this.diag0 ? this.diag0[n] : 1))) {
        const d = this.eq.indexOf(n), err = new Error(`singular stiffness (equation ${n}, pivot ${A[kn].toExponential(2)}, diagonal ${this.diag0[n].toExponential(2)}) at node ${Math.floor(d / 6)} dof ${"xyz"[d % 6] ?? "r" + "xyz"[d % 6 - 3]} (a mechanism or an unsupported body)`);
        err.node = Math.floor(d / 6); err.dof = d % 6; throw err;
      }
      if (A[kn] < 0) neg++;
    }
    return neg;
  }

  solve(F, V) {   // F already factored; V overwritten (equation space)
    const maxa = this.maxa;
    for (let n = 0; n < this.ne; n++) {
      const kl = maxa[n] + 1, ku = maxa[n + 1] - 1;
      if (ku >= kl) { let k = n, c = 0; for (let kk = kl; kk <= ku; kk++) { k--; c += F[kk] * V[k]; } V[n] -= c; }
    }
    for (let n = 0; n < this.ne; n++) V[n] /= F[maxa[n]];
    for (let n = this.ne - 1; n > 0; n--) {
      const kl = maxa[n] + 1, ku = maxa[n + 1] - 1;
      if (ku >= kl) { let k = n; for (let kk = kl; kk <= ku; kk++) { k--; V[k] -= F[kk] * V[n]; } }
    }
    return V;
  }

  mulSky(A, x, y) {   // y = A x for an unfactored symmetric skyline matrix
    y.fill(0);
    for (let j = 0; j < this.ne; j++) {
      const d = this.maxa[j];
      y[j] += A[d] * x[j];
      for (let r = 1; r < this.maxa[j + 1] - d; r++) { const i = j - r, v = A[d + r]; y[i] += v * x[j]; y[j] += v * x[i]; }
    }
    return y;
  }

  toEq(Fg) { const v = new Float64Array(this.ne); for (let d = 0; d < this.eq.length; d++) if (this.eq[d] >= 0) v[this.eq[d]] = Fg[d]; return v; }
  toGlobal(v) { const u = new Float64Array(this.eq.length); for (let d = 0; d < this.eq.length; d++) if (this.eq[d] >= 0) u[d] = v[this.eq[d]]; return u; }
}

// ------------------------------------------------------------------ member forces and loads
export function memberForces(model, u, N0 = null) {
  // axial force N (tension +) and end moments, local frame; prestress T0 adds to axial
  const { nodes, members } = model, out = new Array(members.length);
  members.forEach((m, k) => {
    const { L, ex, ey, ez } = axes(nodes, m);
    const ui = [u[6 * m.i], u[6 * m.i + 1], u[6 * m.i + 2]], uj = [u[6 * m.j], u[6 * m.j + 1], u[6 * m.j + 2]];
    const ext = dot(sub(uj, ui), ex);
    let N = m.E * m.A / L * ext + (m.T0 || 0);
    let My = 0, Mz = 0, T = 0;
    if (m.type === "frame") {
      const R = [ex, ey, ez], d = new Float64Array(12);
      const g = [...ui, u[6 * m.i + 3], u[6 * m.i + 4], u[6 * m.i + 5], ...uj, u[6 * m.j + 3], u[6 * m.j + 4], u[6 * m.j + 5]];
      for (let b = 0; b < 4; b++) for (let p = 0; p < 3; p++) d[b * 3 + p] = dot(R[p], [g[b * 3], g[b * 3 + 1], g[b * 3 + 2]]);
      const KL = frameLocal(m, L, 0), f = new Float64Array(12);
      for (let a = 0; a < 12; a++) { let s = 0; for (let b = 0; b < 12; b++) s += KL[a * 12 + b] * d[b]; f[a] = s; }
      T = Math.max(Math.abs(f[3]), Math.abs(f[9]));
      My = Math.max(Math.abs(f[4]), Math.abs(f[10]));
      Mz = Math.max(Math.abs(f[5]), Math.abs(f[11]));
    }
    out[k] = { N, My, Mz, T, L };
  });
  return out;
}

export function selfWeight(model, g = [0, -9.81, 0]) {
  const F = new Float64Array(6 * model.nodes.length / 3);
  model.members.forEach((m) => {
    const L = axes(model.nodes, m).L, w = (m.rho || 0) * m.A * L / 2;
    for (const n of [m.i, m.j]) for (let a = 0; a < 3; a++) F[6 * n + a] += w * g[a];
  });
  if (model.mass) for (let n = 0; n < model.mass.length; n++) for (let a = 0; a < 3; a++) F[6 * n + a] += model.mass[n] * g[a];
  return F;
}

export function prestressLoads(model) {   // a member pre-tensioned by T0 pulls its ends together
  const F = new Float64Array(6 * model.nodes.length / 3);
  model.members.forEach((m) => {
    if (!m.T0) return;
    const { ex } = axes(model.nodes, m);
    for (let a = 0; a < 3; a++) { F[6 * m.i + a] += m.T0 * ex[a]; F[6 * m.j + a] -= m.T0 * ex[a]; }
  });
  return F;
}

// ------------------------------------------------------------------ analyses
// Linear static with tension-only cables: cables whose force drops below zero are switched off and the
// system re-solved, until the set of slack cables stops changing. Prestress enters as equivalent loads.
export function staticSolve(model, Fext, { geometric = false, maxIter = 30, N0 = null } = {}) {
  const sys = model._sys || (model._sys = new System(model));
  const nm = model.members.length, active = new Uint8Array(nm).fill(1);
  const F = Fext.slice();
  let res, iters = 0;
  for (; iters < maxIter; iters++) {
    const Fl = F.slice();
    const Fa = new Float64Array(F.length);
    model.members.forEach((m, k) => {
      if (!active[k] || !m.T0) return;
      const { ex } = axes(model.nodes, m);
      for (let a = 0; a < 3; a++) { Fa[6 * m.i + a] += m.T0 * ex[a]; Fa[6 * m.j + a] -= m.T0 * ex[a]; }
    });
    for (let d = 0; d < Fl.length; d++) Fl[d] += Fa[d];
    const K = sys.assemble(geometric ? (N0 || model.members.map((m) => m.T0 || 0)) : null, false, active);
    sys.factor(K);
    const u = sys.toGlobal(sys.solve(K, sys.toEq(Fl)));
    const f = memberForces(model, u);
    model.members.forEach((m, k) => { if (!active[k]) f[k].N = 0; });
    let changed = false;
    model.members.forEach((m, k) => {
      if (m.type !== "cable") return;
      if (active[k] && f[k].N < 0) { active[k] = 0; changed = true; }
    });
    res = { u, forces: f, slack: model.members.reduce((s, m, k) => s + (m.type === "cable" && !active[k] ? 1 : 0), 0) };
    if (!changed) break;
  }
  // reactions: sum of reactions balances the applied loads (the equilibrium receipt)
  const applied = [0, 0, 0];
  for (let n = 0; n < Fext.length / 6; n++) for (let a = 0; a < 3; a++) applied[a] += Fext[6 * n + a];
  res.iterations = iters + 1;
  res.reactions = reactions(model, res.u, Fext);
  res.applied = applied;
  return res;
}

export function reactions(model, u, Fext) {
  // R = K u - F at restrained dofs, computed element by element (resultant per axis and per support node)
  const nn = model.nodes.length / 3, Ku = new Float64Array(6 * nn);
  model.members.forEach((m, k) => {
    const { dofs, K, n } = elementGlobal(model.nodes, m, 0);
    for (let a = 0; a < n; a++) { let s = 0; for (let b = 0; b < n; b++) s += K[a * n + b] * u[dofs[b]]; Ku[dofs[a]] += s; }
  });
  const pre = prestressLoads(model);
  const total = [0, 0, 0], perNode = {};
  for (let n = 0; n < nn; n++) for (let a = 0; a < 3; a++) {
    const d = 6 * n + a;
    if (model.fixed && model.fixed[d]) {
      const r = Ku[d] - Fext[d] - pre[d];
      total[a] += r; (perNode[n] ||= [0, 0, 0])[a] = r;
    }
  }
  return { total, perNode };
}

export function lumpedMass(model) {
  const nn = model.nodes.length / 3, M = new Float64Array(6 * nn);
  model.members.forEach((m) => {
    const w = (m.rho || 0) * m.A * axes(model.nodes, m).L / 2;
    for (const n of [m.i, m.j]) for (let a = 0; a < 3; a++) M[6 * n + a] += w;
  });
  if (model.mass) for (let n = 0; n < nn; n++) for (let a = 0; a < 3; a++) M[6 * n + a] += model.mass[n];
  return M;
}

// dense symmetric eigen (Jacobi), returns { values, vectors (column-major n x n) }
function jacobiEig(A, n) {
  const V = new Float64Array(n * n); for (let i = 0; i < n; i++) V[i * n + i] = 1;
  const a = A.slice();
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p * n + q] ** 2;
    if (off < 1e-22) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      const apq = a[p * n + q]; if (Math.abs(apq) < 1e-300) continue;
      const th = (a[q * n + q] - a[p * n + p]) / (2 * apq);
      const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) {
        const akp = a[k * n + p], akq = a[k * n + q];
        a[k * n + p] = c * akp - s * akq; a[k * n + q] = s * akp + c * akq;
      }
      for (let k = 0; k < n; k++) {
        const apk = a[p * n + k], aqk = a[q * n + k];
        a[p * n + k] = c * apk - s * aqk; a[q * n + k] = s * apk + c * aqk;
      }
      for (let k = 0; k < n; k++) {
        const vkp = V[k * n + p], vkq = V[k * n + q];
        V[k * n + p] = c * vkp - s * vkq; V[k * n + q] = s * vkp + c * vkq;
      }
    }
  }
  return { values: Array.from({ length: n }, (_, i) => a[i * n + i]), V };
}

// generalized small problem K q = l M q with M SPD: Cholesky reduction + Jacobi
function genEig(Kb, Mb, q) {
  const L = new Float64Array(q * q);
  for (let i = 0; i < q; i++) for (let j = 0; j <= i; j++) {
    let s = Mb[i * q + j]; for (let k = 0; k < j; k++) s -= L[i * q + k] * L[j * q + k];
    L[i * q + j] = i === j ? Math.sqrt(Math.max(s, 1e-300)) : s / L[j * q + j];
  }
  const Li = new Float64Array(q * q);   // inverse of lower triangular L
  for (let i = 0; i < q; i++) { Li[i * q + i] = 1 / L[i * q + i]; for (let j = 0; j < i; j++) { let s = 0; for (let k = j; k < i; k++) s -= L[i * q + k] * Li[k * q + j]; Li[i * q + j] = s / L[i * q + i]; } }
  const C = new Float64Array(q * q);   // C = Li K Li^T
  for (let i = 0; i < q; i++) for (let j = 0; j < q; j++) { let s = 0; for (let a = 0; a <= i; a++) for (let b = 0; b <= j; b++) s += Li[i * q + a] * Kb[a * q + b] * Li[j * q + b]; C[i * q + j] = s; }
  const { values, V } = jacobiEig(C, q);
  const Q = new Float64Array(q * q);   // Q = Li^T V
  for (let i = 0; i < q; i++) for (let j = 0; j < q; j++) { let s = 0; for (let k = i; k < q; k++) s += Li[k * q + i] * V[k * q + j]; Q[i * q + j] = s; }
  return { values, Q };
}

// Subspace iteration for the p smallest eigenpairs of K x = l B x (B given as an operator on equation vectors).
function subspace(sys, Kf, Kmul, Bmul, p, { iters = 40, tol = 1e-8, pickPositive = false } = {}) {
  const ne = sys.ne, q = Math.min(ne, Math.max(2 * p, p + 8));
  let X = Array.from({ length: q }, (_, c) => { const v = new Float64Array(ne); for (let i = 0; i < ne; i++) v[i] = c === 0 ? 1 : Math.sin(1.7 * (i + 1) * (c + 1)) + (i % (c + 2) === 0 ? 1 : 0); return v; });
  let lam = new Array(q).fill(0), prev = null;
  for (let it = 0; it < iters; it++) {
    const Y = X.map((x) => Bmul(x));
    const Xb = Y.map((y) => sys.solve(Kf, y.slice()));
    const KX = Xb.map((x) => Kmul(x)), BX = Xb.map((x) => Bmul(x));
    const Kb = new Float64Array(q * q), Bb = new Float64Array(q * q);
    for (let i = 0; i < q; i++) for (let j = i; j < q; j++) {
      let sk = 0, sb = 0; for (let k = 0; k < ne; k++) { sk += Xb[i][k] * KX[j][k]; sb += Xb[i][k] * BX[j][k]; }
      Kb[i * q + j] = Kb[j * q + i] = sk; Bb[i * q + j] = Bb[j * q + i] = sb;
    }
    // K is SPD: reduce with K as the metric, eigenvalues mu = 1/lambda of B q = mu K q
    const { values, Q } = genEig(Bb, Kb, q);
    const order = [...values.keys()].sort((a, b) => pickPositive ? values[b] - values[a] : Math.abs(values[b]) - Math.abs(values[a]));
    lam = order.map((k) => 1 / values[k]);
    X = order.map((k) => { const v = new Float64Array(ne); for (let c = 0; c < q; c++) { const w = Q[c * q + k]; if (w) for (let i = 0; i < ne; i++) v[i] += w * Xb[c][i]; } return v; });
    if (prev && lam.slice(0, p).every((l, i) => Math.abs(l - prev[i]) <= tol * Math.abs(l))) break;
    prev = lam.slice();
  }
  return { values: lam.slice(0, p), vectors: X.slice(0, p) };
}

export function modes(model, p = 6, { N = null } = {}) {
  const sys = model._sys || (model._sys = new System(model));
  const K = sys.assemble(N), Kf = K.slice(); sys.factor(Kf);
  const Mg = lumpedMass(model), M = sys.toEq(Mg);
  const r = subspace(sys, Kf, (x) => sys.mulSky(K, x, new Float64Array(sys.ne)), (x) => x.map((v, i) => v * M[i]), p);
  return r.values.map((w2, k) => {
    const phi = sys.toGlobal(r.vectors[k]);
    // mass-normalise, and report participation per direction (effective mass fraction)
    let mm = 0; for (let d = 0; d < phi.length; d++) mm += Mg[d] * phi[d] * phi[d];
    const s = 1 / Math.sqrt(mm || 1); for (let d = 0; d < phi.length; d++) phi[d] *= s;
    const part = [0, 1, 2].map((a) => { let g = 0, mt = 0; for (let n = 0; n < phi.length / 6; n++) { g += Mg[6 * n + a] * phi[6 * n + a]; mt += Mg[6 * n + a]; } return g * g / (mt || 1); });
    return { f: Math.sqrt(Math.max(w2, 0)) / (2 * Math.PI), omega2: w2, phi, participation: part };
  });
}

// Linear buckling: (K_E + lambda K_G(N_ref)) phi = 0. Returns the smallest positive load factors.
export function buckling(model, Nref, p = 4) {
  const sys = model._sys || (model._sys = new System(model));
  const K = sys.assemble(null), Kf = K.slice(); sys.factor(Kf);
  const G = sys.assemble(Nref, true);
  const r = subspace(sys, Kf, (x) => sys.mulSky(K, x, new Float64Array(sys.ne)),
    (x) => { const y = sys.mulSky(G, x, new Float64Array(sys.ne)); for (let i = 0; i < y.length; i++) y[i] = -y[i]; return y; }, p, { pickPositive: true });
  return r.values.map((lam, k) => ({ factor: lam, phi: sys.toGlobal(r.vectors[k]) })).filter((b) => b.factor > 0 && Number.isFinite(b.factor));
}

// ------------------------------------------------------------------ pin-jointed systems: self-stress and mechanisms
// One-sided Jacobi SVD of a dense m x n matrix (row-major). Returns singular values and right vectors.
export function svd(A, m, n) {
  const U = A.slice(), V = new Float64Array(n * n); for (let i = 0; i < n; i++) V[i * n + i] = 1;
  for (let sweep = 0; sweep < 60; sweep++) {
    let rot = 0;
    for (let p = 0; p < n - 1; p++) for (let q = p + 1; q < n; q++) {
      let a = 0, b = 0, c = 0;
      for (let i = 0; i < m; i++) { const up = U[i * n + p], uq = U[i * n + q]; a += up * up; b += uq * uq; c += up * uq; }
      if (Math.abs(c) <= 1e-15 * Math.sqrt(a * b)) continue;
      rot++;
      const z = (b - a) / (2 * c), t = Math.sign(z || 1) / (Math.abs(z) + Math.sqrt(1 + z * z)), cs = 1 / Math.sqrt(1 + t * t), sn = cs * t;
      for (let i = 0; i < m; i++) { const up = U[i * n + p], uq = U[i * n + q]; U[i * n + p] = cs * up - sn * uq; U[i * n + q] = sn * up + cs * uq; }
      for (let i = 0; i < n; i++) { const vp = V[i * n + p], vq = V[i * n + q]; V[i * n + p] = cs * vp - sn * vq; V[i * n + q] = sn * vp + cs * vq; }
    }
    if (!rot) break;
  }
  const s = Array.from({ length: n }, (_, j) => { let t = 0; for (let i = 0; i < m; i++) t += U[i * n + j] ** 2; return Math.sqrt(t); });
  return { s, V };
}

// Equilibrium matrix of a pin-jointed system (free dofs x members), its rank, self-stress states s = b - r and
// mechanisms m = d - r (Pellegrino and Calladine 1986). Returns the self-stress basis (member force vectors).
export function selfStress(model, { tol = 1e-8 } = {}) {
  const { nodes, members, fixed } = model, nn = nodes.length / 3;
  const rows = [];
  for (let n = 0; n < nn; n++) for (let a = 0; a < 3; a++) if (!(fixed && fixed[6 * n + a])) rows.push(6 * n + a);
  const rowOf = new Map(rows.map((d, r) => [d, r])), mR = rows.length, nC = members.length;
  const A = new Float64Array(mR * nC);
  members.forEach((m, k) => {
    const { ex } = axes(nodes, m);
    for (let a = 0; a < 3; a++) {
      const ri = rowOf.get(6 * m.i + a), rj = rowOf.get(6 * m.j + a);
      if (ri !== undefined) A[ri * nC + k] += -ex[a];
      if (rj !== undefined) A[rj * nC + k] += ex[a];
    }
  });
  const { s, V } = svd(A, mR, nC);
  const smax = Math.max(...s), rank = s.filter((x) => x > tol * smax).length;
  const basis = [];
  s.forEach((x, j) => { if (x <= tol * smax) basis.push(Array.from({ length: nC }, (_, k) => V[k * nC + j])); });
  // residual of the first state, ||A t||_inf
  let resid = 0;
  if (basis.length) for (let r = 0; r < mR; r++) { let v = 0; for (let k = 0; k < nC; k++) v += A[r * nC + k] * basis[0][k]; resid = Math.max(resid, Math.abs(v)); }
  return { rank, states: nC - rank, mechanisms: mR - rank, dofs: mR, members: nC, basis, residual: resid };
}

// ------------------------------------------------------------------ section helpers
export const tube = (r, t) => { const ri = Math.max(0, r - t), A = Math.PI * (r * r - ri * ri), I = Math.PI / 4 * (r ** 4 - ri ** 4); return { A, Iy: I, Iz: I, J: 2 * I, c: r }; };
export const rod = (r) => tube(r, r);
export const eulerLoad = (E, I, L, K = 1) => Math.PI * Math.PI * E * I / ((K * L) ** 2);

// Linear buckling factor by bisection on the Sturm count: the smallest lambda at which K_E + lambda K_G(N) acquires a
// negative pivot. Robust where subspace iteration struggles (many tension-stiffened modes); returns Infinity if none
// up to lamMax, and 0 if K_E + K_G(0) is already indefinite.
export function bucklingSturm(model, N, { lamMax = 100, tol = 1e-3 } = {}) {
  const sys = model._sys || (model._sys = new System(model));
  const KE = sys.assemble(null), KG = sys.assemble(N, true);
  const neg = (lam) => { const K = new Float64Array(KE.length); for (let i = 0; i < K.length; i++) K[i] = KE[i] + lam * KG[i]; try { return sys.factor(K); } catch { return 1; } };
  if (neg(0) > 0) return 0;
  let lo = 0, hi = 1;
  while (neg(hi) === 0) { lo = hi; hi *= 2; if (hi > lamMax) return Infinity; }
  while (hi - lo > tol * hi) { const mid = 0.5 * (lo + hi); if (neg(mid) === 0) lo = mid; else hi = mid; }
  return 0.5 * (lo + hi);
}
