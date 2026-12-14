// node analyze.mjs [name...] -> results/<name>.json (receipts: the same analyses the pages run live)
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { expand } from "./lib/model.mjs";
import * as A from "./lib/analyses.mjs";
const run = { eiffel: A.runEiffel, bridge: A.runBridge, ferris: A.runFerris, tensegrity: A.runTensegrity };
mkdirSync("results", { recursive: true });
for (const name of process.argv.slice(2).length ? process.argv.slice(2) : Object.keys(run)) {
  const m = expand(JSON.parse(readFileSync(`models/${name}.json`)));
  const t0 = Date.now();
  try {
    const r = run[name](m);
    writeFileSync(`results/${name}.json`, JSON.stringify(r));
    console.log(`== ${name} (${Date.now() - t0} ms)`);
    console.log(JSON.stringify(r.summary ?? Object.fromEntries(Object.entries(r.systems).map(([k, v]) => [k, Object.fromEntries(Object.entries(v).filter(([kk, vv]) => typeof vv !== "object" || kk === "probe" || kk === "prestressSweep"))])), (k, v) => typeof v === "number" ? Math.round(v * 1000) / 1000 : v));
  } catch (e) { console.log(`== ${name} FAILED: ${e.stack.split("\n").slice(0, 3).join(" | ")}`); }
}
