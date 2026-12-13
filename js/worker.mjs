// A co-simulation worker: one JS engine behind a line-delimited JSON pipe (stdin -> stdout).
//   {"op":"init","engine":"havok","scene":{...},"substeps":1}  -> {"ok":true,"version":...}
//   {"op":"step","n":k}                                         -> {"ok":true,"ms":...}   (k outer steps of the scene's h)
//   {"op":"read"}                                               -> {"ok":true,"s":{name:{p,q,v,w}}}
//   {"op":"write","s":{name:{p,q,v,w}}}                         -> {"ok":true}
// The coordinator (py/cosim.py) owns time; the worker only does what it is told, like an FMI slave.
import { createInterface } from "node:readline";
import { ENGINES } from "./arena.mjs";

let e = null, sc = null, sub = 1, dyn = [];
const out = (o) => process.stdout.write(JSON.stringify(o) + "\n");
for await (const line of createInterface({ input: process.stdin })) {
  if (!line.trim()) continue;
  const m = JSON.parse(line);
  try {
    if (m.op === "init") {
      sc = m.scene; sub = m.substeps || 1; e = await ENGINES[m.engine](sc);
      dyn = sc.bodies.filter((b) => !b.fixed).map((b) => b.name);
      out({ ok: true, version: e.version, settings: e.settings });
    } else if (m.op === "step") {
      const a = performance.now();
      for (let i = 0; i < m.n; i++) for (let k = 0; k < sub; k++) e.step(sc.authored_dt / sub);
      out({ ok: true, ms: performance.now() - a });
    } else if (m.op === "read") out({ ok: true, s: Object.fromEntries(dyn.map((n) => [n, e.read(n)])) });
    else if (m.op === "write") { for (const [n, st] of Object.entries(m.s)) e.write(n, st); out({ ok: true }); }
    else if (m.op === "quit") break;
  } catch (err) { out({ ok: false, error: String(err && err.message || err) }); }
}
