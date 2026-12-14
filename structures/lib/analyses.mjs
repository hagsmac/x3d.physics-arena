// Structure-specific analyses on top of x3d-struct. Pure functions of (expanded model, params): the same code runs
// in Node (analyze.mjs writes receipts) and in the browser's worker (live sliders).
import { System, staticSolve, memberForces, selfWeight, modes, buckling, bucklingSturm, selfStress, axes, lumpedMass, eulerLoad } from "./x3d-struct.mjs";
import { subModel } from "./model.mjs";

const G = 9.81;
const q3 = (a, s = 1e3) => Array.from(a, (x) => Math.round(x * s) / s);

// ------------------------------------------------------------------ shared engineering helpers
// EN 1991-1-4 peak velocity pressure, terrain category III (z0 0.3 m, zmin 5 m), c_dir = c_season = c0 = 1
export function peakPressure(z, vb, z0 = 0.3, zmin = 5) {
  const zz = Math.max(z, zmin), kr = 0.19 * (z0 / 0.05) ** 0.07, cr = kr * Math.log(zz / z0), Iv = 1 / Math.log(zz / z0);
  return (1 + 7 * Iv) * 0.5 * 1.25 * (cr * vb) ** 2;
}

// cross-flow wind on members: F = qp(z) cf d L |v_n| v_n, with v_n the wind direction's component normal to the member
export function windLoads(model, dirDeg, vb, { cf = 1.6, z0y = 0, extra = null } = {}) {
  const F = new Float64Array(6 * model.nodes.length / 3), w = [Math.cos(dirDeg * Math.PI / 180), 0, Math.sin(dirDeg * Math.PI / 180)];
  model.members.forEach((m) => {
    if (m.g !== undefined && model.groups[m.g].draw === false) return;
    const { L, ex } = axes(model.nodes, m);
    const d = 2 * (m.r || 0.1), zc = (model.nodes[3 * m.i + 1] + model.nodes[3 * m.j + 1]) / 2 - z0y;
    const wn = [w[0] - (w[0] * ex[0] + w[2] * ex[2]) * ex[0], -(w[0] * ex[0] + w[2] * ex[2]) * ex[1], w[2] - (w[0] * ex[0] + w[2] * ex[2]) * ex[2]];
    const mag = Math.hypot(...wn), f = peakPressure(zc, vb) * cf * d * L * mag;
    for (const n of [m.i, m.j]) for (let a = 0; a < 3; a++) F[6 * n + a] += 0.5 * f * wn[a];
  });
  if (extra) extra(F, w);
  return F;
}

export function utilization(model, forces) {
  // sigma = |N|/A + (My + Mz) c / I against fy; compression members also against Euler (K = 1 on member length)
  return model.members.map((m, k) => {
    const f = forces[k];
    if (!m.fy) return { u: 0, ub: 0 };
    const I = Math.max(m.Iy || 0, 1e-12), sig = Math.abs(f.N) / m.A + (m.type === "frame" ? (f.My + f.Mz) * (m.c || m.r || 0.1) / I : 0);
    const ub = f.N < 0 && m.type !== "cable" ? -f.N / eulerLoad(m.E, Math.min(m.Iy || I, m.Iz || I), f.L) : 0;
    return { u: sig / m.fy, ub, sigma: sig };
  });
}

const addScaled = (a, b, s) => { const o = a.slice(); for (let i = 0; i < o.length; i++) o[i] += s * b[i]; return o; };
function nodeDisp(u) { const nn = u.length / 6, o = new Float32Array(3 * nn); for (let n = 0; n < nn; n++) for (let a = 0; a < 3; a++) o[3 * n + a] = u[6 * n + a]; return o; }
const maxDisp = (u) => { let m = 0, at = 0; for (let n = 0; n < u.length / 6; n++) { const d = Math.hypot(u[6 * n], u[6 * n + 1], u[6 * n + 2]); if (d > m) { m = d; at = n; } } return { max: m, node: at }; };
const packModes = (ms) => ms.map((m) => ({ f: m.f, participation: m.participation, phi: q3(nodeDisp(m.phi), 1e5) }));

// ================================================================== Eiffel
export function runEiffel(model, { vb = 24, dir = 45, combos = true, nModes = 6 } = {}) {
  const t0 = Date.now(), out = { name: "eiffel", params: { vb, dir } };
  const DL = selfWeight(model);
  const W = windLoads(model, dir, vb, { cf: 1.6 });
  const dl = staticSolve(model, DL), w = staticSolve(model, W);
  const tot = (F) => { const s = [0, 0, 0]; for (let n = 0; n < F.length / 6; n++) for (let a = 0; a < 3; a++) s[a] += F[6 * n + a]; return s; };
  const mass = -tot(DL)[1] / G, windF = tot(W);
  // combinations by superposition (linear frame): SLS = DL + W, ULS = 1.35 DL + 1.5 W, EQU (uplift) = 0.9 DL + 1.5 W
  const comb = (a, b) => ({ u: addScaled(dl.u.map((x) => a * x), w.u, b), forces: dl.forces.map((f, k) => ({ N: a * f.N + b * w.forces[k].N, My: Math.abs(a * f.My) + Math.abs(b * w.forces[k].My), Mz: Math.abs(a * f.Mz) + Math.abs(b * w.forces[k].Mz), L: f.L })) });
  const sls = comb(1, 1), uls = comb(1.35, 1.5);
  const ut = utilization(model, uls.forces);
  // leg reactions (vertical) per quadrant under DL and wind
  const legR = (scaleD, scaleW) => { const q = {}; for (const [n, r] of Object.entries(dl.reactions.perNode)) { const x = model.nodes[3 * n], z = model.nodes[3 * n + 2], key = `${x > 0 ? "E" : "W"}${z > 0 ? "S" : "N"}`; q[key] = (q[key] || 0) + scaleD * r[1] + scaleW * (w.reactions.perNode[n]?.[1] || 0); } return q; };
  // top sway: highest node
  let top = 0; for (let n = 0; n < model.nodes.length / 3; n++) if (model.nodes[3 * n + 1] > model.nodes[3 * top + 1]) top = n;
  const sway = Math.hypot(sls.u[6 * top], sls.u[6 * top + 2]);
  // Koechlin's principle: at each height, the tangents of the outer profile meet the axis where the resultant of the
  // wind above acts. Resultant height from the wind loads; tangent intercept from the drawn profile.
  const prof = (y) => y <= 57.63 ? 62.5 + (35.4 - 62.5) * y / 57.63 : [[57.63, 30], [115.73, 17], [190, 10.2], [240, 7.4], [276.13, 5.7], [300, 3.1]].reduce((acc, p, i, arr) => (i && y <= p[0] && y >= arr[i - 1][0]) ? arr[i - 1][1] + (p[1] - arr[i - 1][1]) * (y - arr[i - 1][0]) / (p[0] - arr[i - 1][0]) : acc, 3.1);
  const kc = [];
  for (let z = 5; z <= 270; z += 5) {
    let F = 0, Fy = 0;
    for (let n = 0; n < model.nodes.length / 3; n++) { const y = model.nodes[3 * n + 1]; if (y > z) { const f = Math.hypot(W[6 * n], W[6 * n + 2]); F += f; Fy += f * y; } }
    const hR = F > 0 ? Fy / F : null, dw = (prof(z + 1) - prof(z - 1)) / 2, hT = dw < 0 ? z + prof(z) / -dw : null;
    kc.push({ z, resultant: hR, tangent: hT, half: prof(z) });
  }
  out.summary = {
    mass_t: mass / 1000, wind_kN: Math.hypot(windF[0], windF[2]) / 1000, qp_top_kPa: peakPressure(300, vb) / 1000, qp_10_kPa: peakPressure(10, vb) / 1000,
    sway_top_mm: sway * 1000, sway_ratio: model.nodes[3 * top + 1] / sway, max_util_uls: Math.max(...ut.map((x) => x.u)), max_buckle_util: Math.max(...ut.map((x) => x.ub)),
    legs_DL_kN: Object.fromEntries(Object.entries(legR(1, 0)).map(([k, v]) => [k, v / 1000])), legs_EQU_kN: Object.fromEntries(Object.entries(legR(0.9, 1.5)).map(([k, v]) => [k, v / 1000])),
    base_moment_MNm: (() => { let M = 0; for (let n = 0; n < model.nodes.length / 3; n++) M += Math.hypot(W[6 * n], W[6 * n + 2]) * model.nodes[3 * n + 1]; return M / 1e6; })(),
    equilibrium_residual_N: Math.hypot(...dl.reactions.total.map((r, a) => r + tot(DL)[a])),
  };
  out.koechlin = kc;
  out.cases = { DL: { u: q3(nodeDisp(dl.u), 1e5), N: q3(dl.forces.map((f) => f.N), 1) }, SLS: { u: q3(nodeDisp(sls.u), 1e5) }, ULS: { util: q3(ut.map((x) => Math.max(x.u, x.ub)), 1e3), N: q3(uls.forces.map((f) => f.N), 1) } };
  out.top = top;
  if (combos) {
    out.modes = packModes(modes(model, nModes));
    const b = buckling(model, uls.forces.map((f) => f.N), 2);
    out.buckling = b.map((x) => ({ factor: x.factor, phi: q3(nodeDisp(x.phi), 1e4) }));
    out.summary.buckling_factor = b[0]?.factor ?? null;
    out.summary.f1_Hz = out.modes[0]?.f;
  }
  out.ms = Date.now() - t0;
  return out;
}

// ================================================================== cable-stayed bridge
export function runBridge(model, { tune = true, size = true, influence = true, nModes = 10, anchorPiers = false } = {}) {
  const t0 = Date.now(), out = { name: "bridge", params: { anchorPiers } }, meta = model.meta;
  if (anchorPiers) {   // what-if: an auxiliary pier under each side span (vertical support at x = +/-295 m)
    for (const x of [-295, 295]) { let best = meta.spine[0]; for (const n of meta.spine) if (Math.abs(model.nodes[3 * n] - x) < Math.abs(model.nodes[3 * best] - x)) best = n; model.fixed[6 * best + 1] = 1; }
  }
  const stays = model.members.map((m, k) => k).filter((k) => model.groups[model.members[k].g].name === "stay");
  const spine = meta.spine, spineX = meta.spine_x;
  const xIdx = new Map(spineX.map((x, i) => [Math.round(x * 1000), i]));
  const anchorSpine = stays.map((k) => { const m = model.members[k], lo = model.nodes[3 * m.i + 1] < model.nodes[3 * m.j + 1] ? m.i : m.j; return spine[xIdx.get(Math.round(model.nodes[3 * lo] * 1000))]; });
  // pair stays by mirror (same deck x, opposite z) so the tuning keeps the deck untwisted
  const pairOf = new Map();
  stays.forEach((k, a) => { const key = `${anchorSpine[a]}`; (pairOf.get(key) || pairOf.set(key, []).get(key)).push(a); });
  const pairs = [...pairOf.values()];
  const mastTop = meta.towers.map((tx) => { let best = 0, by = -1; for (let n = 0; n < model.nodes.length / 3; n++) if (Math.abs(model.nodes[3 * n] - tx) < 0.5 && Math.abs(model.nodes[3 * n + 2]) < 0.01 && model.nodes[3 * n + 1] > by) { by = model.nodes[3 * n + 1]; best = n; } return best; });
  const DL = selfWeight(model);
  const controls = [...new Set(anchorSpine)].map((n) => 6 * n + 1).concat(mastTop.map((n) => 6 * n));
  // Initial stay forces by the continuous-beam method: the deck as a continuous beam on rigid supports at every
  // anchor; each stay pair takes its support reaction (T = R / sum sin a). Then a damped relaxation corrects each pair
  // by its own vertical stiffness (2 EA sin^2 a / L) until the deck sits within a few millimetres of its profile.
  const sinA = stays.map((k) => { const m = model.members[k], { ex } = axes(model.nodes, m); return Math.abs(ex[1]); });
  const solveT = () => {
    stays.forEach((k) => { model.members[k].T0 = 0; });
    const deckNodes = new Set(spine);
    const D = subModel(model, deckNodes), loc = new Map(D.nodeMap.map((n, i) => [n, i]));
    D.members = D.members.filter((m) => model.groups[m.g].name === "deck");
    D.mass = new Float64Array(D.nodes.length / 3);
    const anchorsSet = new Set(anchorSpine);
    for (const n of [...anchorsSet, ...meta.towers.map((tx) => spine[xIdx.get(Math.round(tx * 1000))])]) D.fixed[6 * loc.get(n) + 1] = 1;
    D.fixed[6 * loc.get(spine[0]) + 2] = 1;
    const cb = staticSolve(D, selfWeight(D));
    const T = pairs.map((p) => { const R = cb.reactions.perNode[loc.get(anchorSpine[p[0]])]?.[1] || 0; return R / p.reduce((s, a) => s + sinA[a], 0); });
    const assign = () => pairs.forEach((p, i) => { for (const a of p) model.members[stays[a]].T0 = Math.max(T[i], 0); });
    assign();
    // side-span (back-stay) pairs per tower, trimmed so each mast top stands plumb
    const sideOf = pairs.map((p) => { const x = model.nodes[3 * anchorSpine[p[0]]]; const t = meta.towers.findIndex((tx) => Math.sign(x) === Math.sign(tx)); return Math.abs(x) > Math.abs(meta.towers[t]) ? t : -1; });
    // Plumb masts exactly: the back-stays of tower t carry lambda_t times their continuous-beam distribution. Prestress
    // acts linearly (all stays taut), so three solves give the 2x2 influence of lambda on mast-top sway; solve it.
    const Tcb = T.slice();
    const plumb = () => {
      // probes treat the stays as two-way bars: superposition needs linearity, and the final state keeps them taut anyway
      const uxWith = (lams) => { pairs.forEach((p, i) => { if (sideOf[i] >= 0) T[i] = lams[sideOf[i]] * Tcb[i]; }); assign(); stays.forEach((k) => { model.members[k].type = "truss"; }); model._sys = null; const r = staticSolve(model, DL); stays.forEach((k) => { model.members[k].type = "cable"; }); return mastTop.map((n) => r.u[6 * n]); };
      const u0 = uxWith([0, 0]), u1 = uxWith([1, 0]), u2 = uxWith([0, 1]);
      const g = [[u1[0] - u0[0], u2[0] - u0[0]], [u1[1] - u0[1], u2[1] - u0[1]]], det = g[0][0] * g[1][1] - g[0][1] * g[1][0];
      const lam = [(-u0[0] * g[1][1] + u0[1] * g[0][1]) / det, (-u0[1] * g[0][0] + u0[0] * g[1][0]) / det].map((x) => Math.max(0, x));
      uxWith(lam);
      out.backstayScale = lam;
    };
    plumb();
    for (let it = 0; it < 12; it++) {
      model._sys = null;
      const r = staticSolve(model, DL);
      let worst = 0;
      pairs.forEach((p, i) => {
        if (sideOf[i] >= 0) return;   // back-stays: their level is set by mast plumbness, not deck flatness
        const uy = r.u[6 * anchorSpine[p[0]] + 1];
        const kv = p.reduce((s, a) => { const m = model.members[stays[a]]; return s + m.E * m.A * sinA[a] ** 2 / r.forces[stays[a]].L; }, 0);
        const sa = p.reduce((s, a) => s + sinA[a], 0) / p.length;
        T[i] = Math.max(0.25 * Tcb[i], T[i] - 0.6 * uy * kv / (sa * p.length));   // floor: a quarter of the continuous-beam force
        worst = Math.max(worst, Math.abs(uy));
      });
      assign();
      plumb();
      if (worst < 0.005) break;
    }
    plumb();
    return T;
  };
  let T = tune ? solveT() : null;
  if (tune && size) {   // size each stay to 45% of GUTS under its tuned dead-load force, then retune once
    stays.forEach((k) => { const m = model.members[k]; m.A = Math.max(0.004, m.T0 / (0.45 * 1860e6)); });
    T = solveT();
  }
  model._sys = null;
  const dl = staticSolve(model, DL);
  const stayN = stays.map((k) => dl.forces[k].N);
  // deck moment along the spine (max end moment of each deck element) and vertical deflection
  const deckEls = model.members.map((m, k) => k).filter((k) => model.groups[model.members[k].g].name === "deck");
  out.deck = { x: spineX, uy: spine.map((n) => dl.u[6 * n + 1] * 1000), M: deckEls.map((k) => dl.forces[k].Mz / 1e6) };
  out.stays = stays.map((k, a) => {
    const m = model.members[k], L = dl.forces[k].L, N = stayN[a], mu = m.A * 7850 * 1.15;   // +15% sheath and wax
    const f1 = N > 0 ? Math.sqrt(N / mu) / (2 * L) : 0;
    return { k, N: N / 1e3, A_mm2: m.A * 1e6, sigma_MPa: N / m.A / 1e6, L, f1, vortex_ms: f1 * 0.32 / 0.2 };
  });
  out.summary = {
    stays: stays.length, sum_stay_kN: stayN.reduce((a, b) => a + b, 0) / 1e3, stay_steel_t: stays.reduce((s, k) => s + model.members[k].A * dl.forces[k].L * 7850, 0) / 1000,
    max_deck_uy_mm: Math.max(...out.deck.uy.map(Math.abs)), mast_top_ux_mm: mastTop.map((n) => dl.u[6 * n] * 1000),
    min_stay_kN: Math.min(...stayN) / 1e3, max_stay_kN: Math.max(...stayN) / 1e3, slack: dl.slack,
    deck_Mmax_MNm: Math.max(...out.deck.M), side_uplift_mm: Math.max(0, ...spine.filter((n) => Math.abs(model.nodes[3 * n]) > Math.abs(meta.towers[1]) + 1).map((n) => dl.u[6 * n + 1] * 1000)), equilibrium_residual_N: Math.hypot(...dl.reactions.total.map((r, a) => r + [0, 1, 2].reduce((s) => s, 0) + sum3(DL)[a])),
  };
  out.cases = { DL: { u: q3(nodeDisp(dl.u), 1e5), N: q3(dl.forces.map((f) => f.N), 1) } };
  if (influence) {   // influence lines for a unit downward load moving along the spine (and a unit torque for lane eccentricity)
    const sys = model._sys, K = sys.assemble(); sys.factor(K);   // stays all taut: linear about the tuned state
    const mid = spine[Math.floor(spine.length / 2)], side = spine[xIdx.get(Math.round(-295 * 1000))] ?? spine[8];
    const midEl = deckEls[Math.floor(deckEls.length / 2)];
    const il = { x: spineX, uy_mid: [], uy_side: [], M_mid: [], mast_ux: [], stays: stays.map(() => []), torque_stays: stays.map(() => []) };
    for (const n of spine) {
      for (const kind of ["P", "T"]) {
        const F = new Float64Array(DL.length); if (kind === "P") F[6 * n + 1] = -1; else F[6 * n + 3] = 1;
        const u = sys.toGlobal(sys.solve(K, sys.toEq(F)));
        const f = memberForces({ ...model, members: stays.map((k) => ({ ...model.members[k], T0: 0 })) }, u);
        if (kind === "P") {
          il.uy_mid.push(u[6 * mid + 1]); il.uy_side.push(u[6 * side + 1]); il.mast_ux.push(u[6 * mastTop[0]]);
          il.M_mid.push(memberForces({ ...model, members: [{ ...model.members[midEl], T0: 0 }] }, u)[0].Mz);
          f.forEach((x, a) => il.stays[a].push(x.N));
        } else f.forEach((x, a) => il.torque_stays[a].push(x.N));
      }
    }
    for (const k of Object.keys(il)) if (Array.isArray(il[k]) && typeof il[k][0] === "number") il[k] = q3(il[k], 1e9);
    il.stays = il.stays.map((a) => q3(a, 1e5)); il.torque_stays = il.torque_stays.map((a) => q3(a, 1e5));
    out.influence = il; out.mid = mid; out.mastTop = mastTop;
  }
  if (nModes) {
    const ms = modes(model, nModes, { N: dl.forces.map((f) => f.N) });
    out.modes = packModes(ms);
    out.modes.forEach((m, i) => {   // classify by participation, and vortex onset for the deck (D = 4 m, St = 0.11)
      const p = ms[i].participation, tot = p[0] + p[1] + p[2] || 1;
      let deckV = 0, deckL = 0, tw = 0;
      for (const n of spine) { deckV += Math.abs(ms[i].phi[6 * n + 1]); deckL += Math.abs(ms[i].phi[6 * n + 2]); tw += Math.abs(ms[i].phi[6 * n + 3]) * 12; }
      m.kind = tw > deckV && tw > deckL ? "torsion" : deckV >= deckL ? "vertical" : "lateral";
      m.vortex_ms = m.f * meta.deck_depth / 0.11;
      void tot;
    });
    const fv = out.modes.find((m) => m.kind === "vertical"), ft = out.modes.find((m) => m.kind === "torsion");
    out.summary.f_vertical = fv?.f; out.summary.f_torsion = ft?.f; out.summary.torsion_ratio = ft && fv ? ft.f / fv.f : null;
  }
  const b = buckling(model, dl.forces.map((f) => f.N), 2);
  out.summary.buckling_factor = b[0]?.factor ?? null;
  out.buckling = b.map((x) => ({ factor: x.factor, phi: q3(nodeDisp(x.phi), 1e4) }));
  out.stayA = stays.map((k) => model.members[k].A); out.stayT0 = stays.map((k) => model.members[k].T0);
  out.stayIdx = stays;
  out.ms = Date.now() - t0;
  return out;
}
const sum3 = (F) => { const s = [0, 0, 0]; for (let n = 0; n < F.length / 6; n++) for (let a = 0; a < 3; a++) s[a] += F[6 * n + a]; return s; };

function gauss(A, b, n) {   // dense solve with partial pivoting
  const M = A.slice(), x = b.slice();
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r * n + c]) > Math.abs(M[p * n + c])) p = r;
    if (p !== c) { for (let k = 0; k < n; k++) [M[c * n + k], M[p * n + k]] = [M[p * n + k], M[c * n + k]]; [x[c], x[p]] = [x[p], x[c]]; }
    for (let r = c + 1; r < n; r++) { const f = M[r * n + c] / M[c * n + c]; if (!f) continue; for (let k = c; k < n; k++) M[r * n + k] -= f * M[c * n + k]; x[r] -= f * x[c]; }
  }
  for (let c = n - 1; c >= 0; c--) { let s = x[c]; for (let k = c + 1; k < n; k++) s -= M[c * n + k] * x[k]; x[c] = s / M[c * n + c]; }
  return x;
}

// ================================================================== Ferris wheel
export function runFerris(model, { vb = 24, nModes = 12, prestressFactor = 1.25, window = true } = {}) {
  const t0 = Date.now(), out = { name: "ferris" }, meta = model.meta, HUB = meta.hub_y;
  const spokes = model.members.map((m, k) => k).filter((k) => model.members[k].g === meta.spoke_group);
  // order spokes by the angle of their rim end, then by z: sector s holds spokes 4s .. 4s+3
  const rimEnd = (k) => { const m = model.members[k], a = model.nodes.slice(3 * m.i, 3 * m.i + 3), b = model.nodes.slice(3 * m.j, 3 * m.j + 3); return Math.hypot(a[0], a[1] - HUB) > Math.hypot(b[0], b[1] - HUB) ? a : b; };
  spokes.sort((p, q) => { const a = rimEnd(p), b = rimEnd(q), ta = (Math.atan2(a[1] - HUB, a[0]) + 2 * Math.PI) % (2 * Math.PI), tb = (Math.atan2(b[1] - HUB, b[0]) + 2 * Math.PI) % (2 * Math.PI); return Math.abs(ta - tb) > 1e-3 ? ta - tb : a[2] - b[2]; });
  // rotor-only model: the rotor and spindle, held at the bearings (translations and out-of-plane rotations) and the drive
  const rotorNodes = new Set([...meta.rotor, ...meta.axis]);
  const R = subModel(model, rotorNodes);
  const local = new Map(R.nodeMap.map((n, i) => [n, i]));
  for (const zb of [-19.5, 19.5]) { const n = local.get(meta.axis[meta.axis_z.indexOf(zb)]); for (const a of [0, 1, 2, 3, 4]) R.fixed[6 * n + a] = 1; if (zb > 0) R.fixed[6 * n + 5] = 1; }
  const rSpokes = R.members.map((m, k) => k).filter((k) => R.members[k].g === meta.spoke_group);
  const kOf = new Map(R.members.map((m, k) => [m.k, k]));
  const gravityAt = (deg) => { const t = -deg * Math.PI / 180; return [-G * Math.sin(t), -G * Math.cos(t), 0]; };   // gravity seen from a rotor turned by deg
  // 1. prestress design: spokes as two-way bars under gravity; prestress = factor x worst compression
  rSpokes.forEach((k) => { R.members[k].type = "truss"; R.members[k].T0 = 0; });
  R._sys = null;
  const g0 = staticSolve(R, selfWeight(R, gravityAt(0)));
  const worstC = Math.min(...rSpokes.map((k) => g0.forces[k].N));
  let T0 = Math.max(0, -worstC) * prestressFactor;
  // 2. spoke tension at 0, 2.5, 5, 7.5 degrees; 36-fold symmetry fills the revolution (a 10 degree turn maps sector s to s+1).
  // The rim shortens under prestress and gives some of it back, so the prestress is raised (10% steps) until no spoke
  // goes slack at any angle.
  const angles = [0, 2.5, 5, 7.5];
  let byAngle, raises = 0;
  for (; raises < 10; raises++) {
    rSpokes.forEach((k) => { R.members[k].type = "cable"; R.members[k].T0 = T0; });
    R._sys = null;
    byAngle = angles.map((d) => staticSolve(R, selfWeight(R, gravityAt(d)), { geometric: true }));
    const minN = Math.min(...byAngle.flatMap((b) => rSpokes.map((k) => b.forces[k].N)));
    if (minN > 0.02 * T0) break;
    T0 *= 1.1;
  }
  out.prestressRaises = raises;
  const nS = spokes.length, history = [];   // tension of spoke 0 (and its 3 sector mates) through a full turn
  for (let step = 0; step < 144; step++) {
    const deg = step * 2.5, k = Math.floor(deg / 10), sub = Math.round((deg - 10 * k) / 2.5);
    const row = [];
    for (let s = 0; s < 4; s++) { const idx = ((s - 4 * k) % nS + nS) % nS; row.push(byAngle[sub].forces[kOf.get(spokes[idx])].N); }
    history.push({ deg, N: row });
  }
  const all = history.flatMap((h) => h.N), A = model.members[spokes[0]].A;
  const range = Math.max(...all) - Math.min(...all);
  // 3. rim buckling under spoke prestress alone (the compression a tension wheel lives with)
  const pre = staticSolve(R, new Float64Array(6 * R.nodes.length / 3), { geometric: true });
  R._sys = null;
  const rimLam = bucklingSturm(R, pre.forces.map((f) => f.N), { tol: 0.01 });
  const rb = [];
  // 4. full model: self-weight + prestress, wind across the wheel (out of plane) and along it
  model.members.forEach((m) => { if (m.g === meta.spoke_group) m.T0 = T0; });
  model._sys = null;
  const DL = selfWeight(model), capW = (F, w) => { for (const n of meta.capsule_nodes) { const y = model.nodes[3 * n + 1], f = peakPressure(y, vb) * 1.0 * (Math.abs(w[2]) > 0.5 ? 9.4 * 4.6 : 4.6 * 4.6); for (let a = 0; a < 3; a++) F[6 * n + a] += f * w[a]; } };
  const dl = staticSolve(model, DL, { geometric: true });
  const wOut = staticSolve(model, addScaled(DL, windLoads(model, 90, vb, { cf: 1.2, extra: capW }), 1), { geometric: true });
  const wIn = staticSolve(model, addScaled(DL, windLoads(model, 0, vb, { cf: 1.2, extra: capW }), 1), { geometric: true });
  const hubN = meta.axis[meta.axis_z.indexOf(0)];
  const ut = utilization(model, wOut.forces);
  out.summary = {
    spoke_prestress_kN: T0 / 1e3, gravity_worst_compression_kN: -worstC / 1e3, spoke_min_kN: Math.min(...all) / 1e3, spoke_max_kN: Math.max(...all) / 1e3,
    spoke_range_MPa: range / A / 1e6, spoke_max_MPa: Math.max(...all) / A / 1e6, cycles_per_year: 2 * 12 * 365,
    rim_buckling_factor: rimLam, hub_drop_mm: -dl.u[6 * hubN + 1] * 1000,
    hub_wind_out_mm: Math.abs(wOut.u[6 * hubN + 2] - dl.u[6 * hubN + 2]) * 1000, hub_wind_in_mm: Math.abs(wIn.u[6 * hubN] - dl.u[6 * hubN]) * 1000,
    max_util_wind_out: Math.max(...ut.map((x) => Math.max(x.u, x.ub))), slack_in_wind: wOut.slack, qp_hub_kPa: peakPressure(HUB, vb) / 1000,
    total_mass_t: -sum3(DL)[1] / G / 1000,
  };
  out.history = history.map((h) => ({ deg: h.deg, N: h.N.map((x) => Math.round(x / 10) / 100) }));
  out.spokes = spokes;
  out.cases = { DL: { u: q3(nodeDisp(dl.u), 1e5), N: q3(dl.forces.map((f) => f.N), 1) }, WIND_OUT: { u: q3(nodeDisp(wOut.u), 1e5), util: q3(ut.map((x) => Math.max(x.u, x.ub)), 1e3) } };
  out.spokeAt = angles.map((d, i) => ({ deg: d, N: spokes.map((k) => Math.round(byAngle[i].forces[kOf.get(k)].N / 100) / 10) }));
  // stability of the whole wheel in service (dead load + prestress): Sturm bisection on K_E + lambda K_G
  model._sys = null;
  out.summary.stability_factor = bucklingSturm(model, dl.forces.map((f) => f.N), { tol: 0.01 });
  model._sys = null;
  if (nModes && out.summary.stability_factor > 1) {
    out.modes = packModes(modes(model, nModes, { N: dl.forces.map((f) => f.N) }));
    out.modes.forEach((m) => { m.global = Math.max(...m.participation) > 0.01; });
  }
  const g1 = out.modes?.find((m) => m.global);
  out.summary.f1_Hz = out.modes?.[0]?.f; out.summary.f1_global_Hz = g1?.f;
  if (window) {   // the prestress window: slack spokes (wheel at rest) and stability factor against spoke prestress
    out.window = [];
    for (const r of [0.3, 0.5, 0.7, 0.85, 1, 1.2, 1.5, 2]) {
      model.members.forEach((m) => { if (m.g === meta.spoke_group) m.T0 = T0 * r; });
      model._sys = null;
      const s = staticSolve(model, selfWeight(model), { geometric: true });
      model._sys = null;
      out.window.push({ T0_kN: T0 * r / 1e3, slack: s.slack, lambda: bucklingSturm(model, s.forces.map((f) => f.N), { tol: 0.02, lamMax: 20 }) });
    }
    model.members.forEach((m) => { if (m.g === meta.spoke_group) m.T0 = T0; });
    model._sys = null;
  }
  out.rimBuckling = rb.map((x) => ({ factor: x.factor, phi: q3(nodeDisp(x.phi), 1e4), nodeMap: R.nodeMap }));
  out.ms = Date.now() - t0;
  return out;
}

// ================================================================== tensegrity
export function runTensegrity(model, { stressRatio = 0.25, strutSF = 3, nModes = 6, levels = [0.25, 0.5, 1, 2], strutWall = null } = {}) {
  const t0 = Date.now(), out = { name: "tensegrity", systems: {}, params: { strutWall } };
  if (strutWall) model.members.forEach((m) => {   // what-if: strut tube wall as a fraction of the drawn radius
    if (!model.groups[m.g].name.endsWith("_strut")) return;
    const ri = m.r * (1 - strutWall), I = Math.PI / 4 * (m.r ** 4 - ri ** 4);
    Object.assign(m, { A: Math.PI * (m.r * m.r - ri * ri), Iy: I, Iz: I, J: 2 * I });
  });
  for (const [key, nodes] of Object.entries(model.meta.systems)) {
    const S = subModel(model, new Set(nodes)), r = {};
    // equilibrium matrix: rank, self-stress states, mechanisms (Pellegrino & Calladine)
    const ss = selfStress(S);
    r.rank = ss.rank; r.states = ss.states; r.mechanisms = ss.mechanisms; r.members = ss.members; r.dofs = ss.dofs;
    // a prestress in the self-stress space: project the target (tendons +1, struts -1) onto it
    // Feasible prestress: alternate projections between the self-stress space (P = B B^T) and the sign cone
    // (tendons pull, struts push, with a margin). Converges when a feasible prestress exists (POCS).
    const proj = (v) => { const o = new Array(v.length).fill(0); for (const b of ss.basis) { const c = b.reduce((s, x, k) => s + x * v[k], 0); b.forEach((x, k) => { o[k] += c * x; }); } return o; };
    // members that no self-stress state reaches cannot be pre-tensioned in this geometry: a tendon there would hang
    // slack (the helix crown, where four tendons all pull one way). They become rods, and are reported.
    const reach = S.members.map((_, k) => Math.sqrt(ss.basis.reduce((s, b) => s + b[k] * b[k], 0)));
    r.unprestressable = [];
    S.members.forEach((m, k) => { if (reach[k] < 1e-6 && m.type === "cable") { m.type = "truss"; r.unprestressable.push(m.k); } });
    const sign = S.members.map((m, k) => reach[k] < 1e-6 ? 0 : m.type === "cable" ? 1 : -1);
    let t, it = 0;
    // tendons the search cannot keep in tension (they would need compression in every self-stress) become rods too;
    // repeat until the rest is feasible
    for (let round = 0; round < 6; round++) {
      t = proj(sign);
      if (t.reduce((s, x, k) => s + x * sign[k], 0) < 0) t = t.map((x) => -x);
      for (it = 0; it < 1500; it++) {
        const mean = t.reduce((s, x) => s + Math.abs(x), 0) / t.length, margin = 0.15 * mean;
        if (t.every((x, k) => !sign[k] || x * sign[k] >= 0.999 * margin)) break;
        t = proj(t.map((x, k) => sign[k] > 0 ? Math.max(x, margin) : sign[k] < 0 ? Math.min(x, -margin) : x));
      }
      const bad = S.members.map((m, k) => k).filter((k) => sign[k] > 0 && t[k] <= 0);
      if (!bad.length) break;
      for (const k of bad) { S.members[k].type = "truss"; sign[k] = 0; r.unprestressable.push(S.members[k].k); }
    }
    r.prestressIterations = it;
    r.rods = r.unprestressable.length;
    r.wrongSign = S.members.reduce((s, m, k) => s + (sign[k] && t[k] * sign[k] <= 0 ? 1 : 0), 0);
    // scale: the lower of (most-stressed tendon at stressRatio of its ultimate strength) and (weakest strut keeps an
    // Euler buckling factor of strutSF); which one governs is reported
    const lenOf = (m) => Math.hypot(S.nodes[3 * m.j] - S.nodes[3 * m.i], S.nodes[3 * m.j + 1] - S.nodes[3 * m.i + 1], S.nodes[3 * m.j + 2] - S.nodes[3 * m.i + 2]);
    const sTendon = Math.min(...S.members.map((m, k) => m.type === "cable" && t[k] > 0 ? stressRatio * m.fy * m.A / t[k] : Infinity));
    const sStrut = Math.min(...S.members.map((m, k) => m.type !== "cable" && t[k] < 0 && sign[k] < 0 ? eulerLoad(m.E, m.Iy, lenOf(m)) / (strutSF * -t[k]) : Infinity));
    const scale = Math.min(sTendon, sStrut);
    r.prestressGovernedBy = sStrut < sTendon ? `strut buckling (factor ${strutSF})` : `tendon stress (${100 * stressRatio}% of ultimate)`;
    S.members.forEach((m, k) => { m.T0 = t[k] * scale; });
    r.residual = ss.residual * scale;
    // stability under prestress: Sturm count of K_E + K_G (0 negative pivots = prestress-stable)
    const sys = S._sys = new System(S);
    let neg = null;
    try { const K = sys.assemble(S.members.map((m) => m.T0)); neg = sys.factor(K); } catch { neg = "singular"; }
    r.negativePivots = neg; r.prestressStable = neg === 0;
    // self-weight with prestress
    const sw = staticSolve(S, selfWeight(S), { geometric: true });
    r.slackUnderSelfWeight = sw.slack;
    r.maxTendon_kN = Math.max(...S.members.map((m, k) => m.type === "cable" ? sw.forces[k].N : 0)) / 1e3;
    r.maxStrut_kN = -Math.min(...S.members.map((m, k) => m.type !== "cable" ? sw.forces[k].N : 0)) / 1e3;
    // true struts and the tendons that had to become rods are reported apart: a rod keeps its slender strand section
    const isStrut = (m) => model.groups[m.g].name.endsWith("_strut");
    const sfOf = (m, k) => sw.forces[k].N < 0 ? eulerLoad(m.E, m.Iy, sw.forces[k].L) / -sw.forces[k].N : Infinity;
    r.strutBucklingSF = Math.min(...S.members.map((m, k) => isStrut(m) ? sfOf(m, k) : Infinity));
    r.rodBucklingSF = Math.min(...S.members.map((m, k) => !isStrut(m) && m.type !== "cable" ? sfOf(m, k) : Infinity));
    r.rodsInCompression = S.members.filter((m, k) => !isStrut(m) && m.type !== "cable" && sw.forces[k].N < 0).length;
    r.mass_t = S.members.reduce((s, m, k) => s + m.rho * m.A * sw.forces[k].L, 0) / 1000;
    // probe load: 10 kN down at the extreme node (crown of the helix, tip of the cantilever, top of the T-icosahedron)
    let probe = 0;
    for (let n = 0; n < S.nodes.length / 3; n++) {
      const free = !S.fixed[6 * n] || !S.fixed[6 * n + 1] || !S.fixed[6 * n + 2];
      const score = key === "Cantilever" ? -S.nodes[3 * n + 2] : S.nodes[3 * n + 1];
      if (free && score > (key === "Cantilever" ? -S.nodes[3 * probe + 2] : S.nodes[3 * probe + 1])) probe = n;
    }
    const F = new Float64Array(6 * S.nodes.length / 3); F[6 * probe + 1] = -1e4;
    const pl = staticSolve(S, F, { geometric: true });
    r.probe = { node: S.nodeMap[probe], deflection_mm_per_10kN: -pl.u[6 * probe + 1] * 1000 };
    // first slack: N_k(P) = N_k(prestress) + P n_k  -> smallest P that zeroes a tendon
    const p0 = staticSolve(S, new Float64Array(F.length), { geometric: true });
    let Pslack = Infinity;
    S.members.forEach((m, k) => { if (m.type !== "cable") return; const dn = (pl.forces[k].N - p0.forces[k].N) / 1e4; if (dn < 0) Pslack = Math.min(Pslack, p0.forces[k].N / -dn); });
    r.firstSlack_kN = Pslack / 1e3;
    // frequencies against prestress level: mechanisms are stiffened by K_G only, so they scale as sqrt(prestress)
    const base = S.members.map((m) => m.T0);
    r.prestressSweep = levels.map((lv) => {
      S.members.forEach((m, k) => { m.T0 = base[k] * lv; });
      try { return { level: lv, f: modes(S, Math.min(nModes, 4), { N: S.members.map((m) => m.T0) }).map((x) => x.f) }; } catch { return { level: lv, f: null }; }
    });
    S.members.forEach((m, k) => { m.T0 = base[k]; });
    const md = modes(S, nModes, { N: base });
    r.modes = md.map((x) => ({ f: x.f, phi: q3(nodeDisp(x.phi), 1e5) }));
    r.nodeMap = S.nodeMap;
    r.memberK = S.members.map((m) => m.k);
    r.N = q3(sw.forces.map((f) => f.N), 1);
    r.T0 = q3(base, 1);
    out.systems[key] = r;
  }
  out.ms = Date.now() - t0;
  return out;
}
