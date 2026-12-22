#!/usr/bin/env python3
"""Turn the raw vLLM benchmark files into result.json (for the web page) and summary.md (for people)."""
import argparse, csv, datetime, json, pathlib, re

p = argparse.ArgumentParser()
p.add_argument("folder")
for a in ("label", "model", "image", "gpu", "driver"):
    p.add_argument("--" + a, default="")
p.add_argument("--gpus", type=int, default=1)
p.add_argument("--price", type=float, default=0)
p.add_argument("--wsl", type=int, default=0)
p.add_argument("--quick", type=int, default=0)
p.add_argument("--load-seconds", type=int, default=0)
p.add_argument("--download-seconds", type=int, default=0)
a = p.parse_args()
out = pathlib.Path(a.folder)


def gpu_stats(path):
    """Peak memory (all cards added up), hottest card, average total power."""
    cards = {}
    if path.exists():
        for row in csv.reader(path.open()):
            try:
                i, mem, temp, watts, _util = [x.strip() for x in row]
                c = cards.setdefault(i, {"mem": [], "temp": [], "w": []})
                c["mem"].append(float(mem)); c["temp"].append(float(temp)); c["w"].append(float(watts))
            except ValueError:      # half-written last line, or [N/A] on some cards
                continue
    if not any(c["w"] for c in cards.values()):
        return {}
    cards = [c for c in cards.values() if c["w"]]
    return {"peak_mem_gb": round(sum(max(c["mem"]) for c in cards) / 1024, 1),
            "max_temp_c": max(max(c["temp"]) for c in cards),
            "avg_watts": round(sum(sum(c["w"]) / len(c["w"]) for c in cards))}


runs = []
for f in (out / "raw").glob("*.json"):
    m = re.fullmatch(r"(chat|agent)-(\d+)", f.stem)
    if not m:
        continue
    d = json.loads(f.read_text())
    tps = d["output_throughput"]
    run = {"profile": m[1], "users": int(m[2]), "completed": d["completed"], "failed": d.get("failed", 0),
           "seconds": round(d["duration"], 1),
           "tokens_per_s": round(tps, 1),
           "tokens_per_s_per_user": round(1000 / d["median_tpot_ms"], 1) if d.get("median_tpot_ms") else None,
           "ttft_ms_p50": round(d["median_ttft_ms"]), "ttft_ms_p95": round(d["p95_ttft_ms"]),
           "e2e_ms_p50": round(d["median_e2el_ms"]), "e2e_ms_p95": round(d["p95_e2el_ms"]),
           **gpu_stats(out / "raw" / f"gpu-{f.stem}.csv")}
    if a.price and tps:
        run["usd_per_million_output_tokens"] = round(a.price / 3600 / tps * 1e6, 2)
    runs.append(run)
runs.sort(key=lambda r: (r["profile"] != "chat", r["users"]))

result = {"schema": 1, "label": a.label, "date": datetime.date.today().isoformat(), "gpu": a.gpu, "gpus": a.gpus,
          "driver": a.driver, "wsl": bool(a.wsl), "model": a.model, "image": a.image, "quick": bool(a.quick),
          "usd_per_hour": a.price or None, "load_seconds": a.load_seconds, "download_seconds": a.download_seconds,
          "runs": runs}
(out / "result.json").write_text(json.dumps(result, indent=1) + "\n")

L = [f"# {a.label}", "", f"{a.gpus}x {a.gpu}, driver {a.driver}{', WSL2' if a.wsl else ''}. Model `{a.model}`. {result['date']}."]
if a.quick:
    L += ["", "**Quick check only. Don't publish these numbers.**"]
L += ["", "| Load | Users | Tokens/s, all | Tokens/s, each | First token (median) | First token (95%) | Peak memory | Hottest | $ per 1M output tokens | Failed |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for r in runs:
    usd = r.get("usd_per_million_output_tokens")
    L.append(f"| {r['profile']} | {r['users']} | {r['tokens_per_s']:,} | {r['tokens_per_s_per_user'] or '-'} | {r['ttft_ms_p50']:,} ms | "
             f"{r['ttft_ms_p95']:,} ms | {r.get('peak_mem_gb', '-')} GB | {r.get('max_temp_c', '-')} C | {'$%.2f' % usd if usd else '-'} | {r['failed']} |")
(out / "summary.md").write_text("\n".join(L) + "\n")
