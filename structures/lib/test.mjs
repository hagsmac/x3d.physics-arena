// node lib/test.mjs -- x3d-struct against closed-form answers
import { staticSolve, modes, buckling, selfStress, tube, selfWeight } from "./x3d-struct.mjs";

let fails = 0;
const check = (name, got, want, tol) => {
  const err = Math.abs(got - want) / Math.abs(want);
  const ok = err <= tol;
  if (!ok) fails++;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name.padEnd(46)} got ${got.toPrecision(6).padStart(12)}  want ${want.toPrecision(6).padStart(12)}  (${(100 * err).toFixed(3)} %)`);
};

const E = 210e9, G = 81e9, sec = tube(0.1, 0.01), rho = 7850;
function beam(n, L, fixA, fixB, extra = {}) {
  const nodes = new Float64Array(3 * (n + 1)); for (let k = 0; k <= n; k++) nodes[3 * k] = L * k / n;
  const members = []; for (let k = 0; k < n; k++) members.push({ i: k, j: k + 1, type: "frame", E, G, ...sec, rho, ...extra });
  const fixed = new Uint8Array(6 * (n + 1));
  fixA.forEach((f, a) => { fixed[a] = f; }); fixB.forEach((f, a) => { fixed[6 * n + a] = f; });
  return { nodes, members, fixed };
}

// 1. cantilever, tip loads in y and z, tip torque
{
  const n = 10, L = 4, Pl = 1000, m = beam(n, L, [1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]);
  const F = new Float64Array(6 * (n + 1)); F[6 * n + 1] = -Pl; F[6 * n + 2] = Pl; F[6 * n + 3] = 500;
  const r = staticSolve(m, F);
  check("cantilever tip deflection y = PL^3/3EI", -r.u[6 * n + 1], Pl * L ** 3 / (3 * E * sec.Iz), 1e-9);
  check("cantilever tip deflection z = PL^3/3EI", r.u[6 * n + 2], Pl * L ** 3 / (3 * E * sec.Iy), 1e-9);
  check("cantilever tip twist = TL/GJ", r.u[6 * n + 3], 500 * L / (G * sec.J), 1e-9);
  check("cantilever root moment = PL", Math.max(r.forces[0].Mz, r.forces[0].My), Pl * L, 1e-9);
  check("reaction balances load (y)", r.reactions.total[1], Pl, 1e-9);
}
// 2. simply supported beam under self-weight: midspan 5 w L^4 / 384 EI (lumped load, 20 elements)
{
  const n = 20, L = 10, m = beam(n, L, [1, 1, 1, 1, 0, 0], [0, 1, 1, 0, 0, 0]);
  const r = staticSolve(m, selfWeight(m));
  const w = rho * sec.A * 9.81;
  check("simply supported self-weight midspan", -r.u[6 * (n / 2) + 1], 5 * w * L ** 4 / (384 * E * sec.Iz), 5e-3);
}
// 3. Euler buckling, pinned-pinned column
{
  const n = 16, L = 8, m = beam(n, L, [1, 1, 1, 1, 0, 0], [0, 1, 1, 0, 0, 0]);
  const b = buckling(m, m.members.map(() => -1), 2);
  check("Euler buckling pinned-pinned pi^2 EI / L^2", b[0].factor, Math.PI ** 2 * E * sec.Iz / L ** 2, 2e-3);
}
// 4. cantilever first natural frequency (lumped mass, 40 elements)
{
  const n = 40, L = 6, m = beam(n, L, [1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]);
  const md = modes(m, 3);
  const f1 = 1.8751 ** 2 / (2 * Math.PI) * Math.sqrt(E * sec.Iz / (rho * sec.A * L ** 4));
  check("cantilever f1 (lumped mass, 40 elements)", md[0].f, f1, 5e-3);
}
// 5. two-bar truss: symmetric V, load P down at apex -> N = -P / (2 sin a)
{
  const a = Math.PI / 6, nodes = new Float64Array([-Math.cos(a), 0, 0, Math.cos(a), 0, 0, 0, Math.sin(a), 0]);
  const members = [{ i: 0, j: 2, type: "truss", E, A: 1e-3 }, { i: 1, j: 2, type: "truss", E, A: 1e-3 }];
  const fixed = new Uint8Array(18); for (let k = 0; k < 6; k++) { fixed[k] = 1; fixed[6 + k] = 1; } fixed[12 + 2] = 1;
  const F = new Float64Array(18); F[12 + 1] = -1000;
  const r = staticSolve({ nodes, members, fixed }, F);
  check("two-bar truss member force -P/(2 sin a)", r.forces[0].N, -1000 / (2 * Math.sin(a)), 1e-9);
}
// 6. tension-only cable goes slack: two cables hold a node; a load pushes it toward one anchor
{
  const nodes = new Float64Array([0, 0, 0, 2, 0, 0, 1, 0, 0]);
  const members = [{ i: 0, j: 2, type: "cable", E, A: 1e-4 }, { i: 2, j: 1, type: "cable", E, A: 1e-4 }];
  const fixed = new Uint8Array(18); fixed.fill(1, 0, 12); fixed[12 + 1] = 1; fixed[12 + 2] = 1;
  const F = new Float64Array(18); F[12] = 1000;
  const r = staticSolve({ nodes, members, fixed }, F);
  check("slack cable carries nothing; the other takes P", r.forces[0].N, 1000, 1e-5);
  console.log(`      slack cables: ${r.slack} (want 1), iterations ${r.iterations}`);
  if (r.slack !== 1) fails++;
}
// 7. pin-jointed: two collinear bars between fixed ends -> 1 self-stress state, 2 mechanisms
{
  const nodes = new Float64Array([0, 0, 0, 1, 0, 0, 2, 0, 0]);
  const members = [{ i: 0, j: 1, type: "truss", E, A: 1 }, { i: 1, j: 2, type: "truss", E, A: 1 }];
  const fixed = new Uint8Array(18); fixed.fill(1, 0, 6); fixed.fill(1, 12, 18);
  const s = selfStress({ nodes, members, fixed });
  console.log(`${s.states === 1 && s.mechanisms === 2 ? "PASS" : "FAIL"}  collinear bars: states ${s.states} (1), mechanisms ${s.mechanisms} (2), rank ${s.rank}`);
  if (!(s.states === 1 && s.mechanisms === 2)) fails++;
}
console.log(fails ? `${fails} FAILED` : "all passed");
process.exit(fails ? 1 : 0);
