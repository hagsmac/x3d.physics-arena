"""The page bundle for the demo: trimmed results, co-simulation logs, engine versions (python -m arena.site_data)."""
import glob, json, os

def main(root="runs", out="site/data"):
    R = json.load(open(f"{root}/results.json"))
    keep = ("engine", "scene", "substeps", "verdict", "headline", "median_ms", "p99_ms", "version")
    rows = [{k: r[k] for k in keep if k in r} | {"settings": {k: v for k, v in r.get("settings", {}).items() if k not in ("mjcf", "fast")}} for r in R]
    cos = []
    for f in sorted(glob.glob(f"{root}/cosim-*/*.json")):
        r = json.load(open(f))
        st = r["settings"]
        cos.append({"engine": r["engine"], "scene": r["scene"], "policy": st["policy"], "updates": st["updates"], "rate": st["update_rate"],
                    "max_err_mm": st["max_err_mm"], "max_err_deg": st["max_err_deg"], "fast_ms": st["fast_ms"], "authority_ms": st["authority_ms"],
                    "sync": [[x["t"], x["err_mm"], x["err_deg"], int(x["update"])] for x in r.get("sync", [])][::2]})
    json.dump({"results": rows, "cosim": cos}, open(f"{out}/arena.json", "w"), separators=(",", ":"))
    print(len(rows), "results,", len(cos), "co-sim runs ->", f"{out}/arena.json", os.path.getsize(f"{out}/arena.json") // 1024, "KB")

if __name__ == "__main__":
    main()
