// Expand a compact models/<name>.json into an x3d-struct model (shared by Node and the browser).
export function section(sec, r) {
  if (sec.tube !== undefined) {
    const k = sec.tube, ri = r * (1 - k);
    const A = Math.PI * (r * r - ri * ri), I = Math.PI / 4 * (r ** 4 - ri ** 4);
    return { A, Iy: I, Iz: I, J: 2 * I, c: r };
  }
  if (sec.rodFill !== undefined) { const A = sec.rodFill * Math.PI * r * r; return { A, Iy: A * r * r / 4, Iz: A * r * r / 4, J: A * r * r / 2, c: r }; }
  return { A: sec.A, Iy: sec.Iy ?? 0, Iz: sec.Iz ?? 0, J: sec.J ?? 0, c: sec.c ?? Math.sqrt((sec.A || 1) / Math.PI) * 1.5 };
}

export function expand(json, { only = null } = {}) {
  const nn = json.nodes.length, nodes = new Float64Array(3 * nn);
  json.nodes.forEach((p, i) => { nodes[3 * i] = p[0]; nodes[3 * i + 1] = p[1]; nodes[3 * i + 2] = p[2]; });
  const members = [];
  json.members.forEach(([i, j, g, r, T0], k) => {
    if (only && !only(k)) return;
    const gr = json.groups[g], s = section(gr.section, r);
    members.push({ i, j, type: gr.type, E: gr.E, G: gr.G, rho: gr.rho, fy: gr.fy, ...s, r, T0: T0 || 0, g, k });
  });
  const fixed = new Uint8Array(6 * nn);
  for (const [n, d] of Object.entries(json.fixed)) for (let a = 0; a < 6; a++) fixed[6 * n + a] = d[a] === "1" ? 1 : 0;
  const mass = new Float64Array(nn);
  for (const [n, m] of Object.entries(json.mass || {})) mass[n] = m;
  return { nodes, members, fixed, mass, groups: json.groups, meta: json.meta, name: json.name };
}

// a sub-model on a subset of nodes (renumbered), keeping member records' original index k
export function subModel(model, nodeSet) {
  const map = new Map(), keep = [...nodeSet].sort((a, b) => a - b);
  keep.forEach((n, i) => map.set(n, i));
  const nodes = new Float64Array(3 * keep.length), fixed = new Uint8Array(6 * keep.length), mass = new Float64Array(keep.length);
  keep.forEach((n, i) => {
    for (let a = 0; a < 3; a++) nodes[3 * i + a] = model.nodes[3 * n + a];
    for (let a = 0; a < 6; a++) fixed[6 * i + a] = model.fixed[6 * n + a];
    mass[i] = model.mass[n];
  });
  const members = model.members.filter((m) => map.has(m.i) && map.has(m.j)).map((m) => ({ ...m, i: map.get(m.i), j: map.get(m.j) }));
  // never inherit the parent's cached System (_sys): it numbers and factors a different set of nodes
  return { ...model, _sys: null, nodes, fixed, mass, members, nodeMap: keep };
}
