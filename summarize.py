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
p.add_argument("--retries", type=int, default=0)
p.add_argument("--load-seconds", type=int, default=0)
p.add_argument("--download-seconds", type=int, default=0)
a = p.parse_args()
out = pathlib.Path(a.folder)


def gpu_stats(path):
    """Memory in use (all cards added up), hottest card, average total power. Each value stands on its own:
    a card that doesn't report its power still gives memory and temperature."""
    cards = {}
    if path.exists():
        for row in csv.reader(path.open()):
            if len(row) != 5:       # half-written last line
                continue
            card = cards.setdefault(row[0].strip(), {"mem": [], "temp": [], "w": []})
            for key, text in zip(("mem", "temp", "w"), row[1:4]):
                try:
                    card[key].append(float(text))
                except ValueError:  # [N/A] on some cards
                    pass
    cards, stats = list(cards.values()), {}
    # a total only counts if every card reported
    if cards and all(c["mem"] for c in cards):
        stats["peak_mem_gb"] = round(sum(max(c["mem"]) for c in cards) / 1024, 1)
    if any(c["temp"] for c in cards):
        stats["max_temp_c"] = max(max(c["temp"]) for c in cards if c["temp"])
    if cards and all(c["w"] for c in cards):
        stats["avg_watts"] = round(sum(sum(c["w"]) / len(c["w"]) for c in cards))
    return stats


# vLLM kernels that calculate in 4 bits on the card itself. From the source of vLLM 0.35.0 and of the image in
# bench.sh. The "W4A16" ones are left out on purpose: they store 4 bits but calculate in 16.
NATIVE = {"FlashInferCuteDslNvFp4LinearKernel", "FlashInferCutlassNvFp4LinearKernel", "FlashInferB12xNvFp4LinearKernel",
          "CutlassNvFp4LinearKernel", "FlashInferTrtllmNvFp4LinearKernel", "FlashInferCudnnNvFp4LinearKernel",
          "B12xNvFp4LinearKernel", "TorchNvFp4LinearKernel"}


def math_path(log):
    """How the 4-bit layers were calculated, from the "Backends selected" table in vLLM's own log.
    Returns (path, kernel names). The path is None when the log doesn't settle it. Never a guess."""
    text = log.read_text(errors="replace") if log.exists() else ""
    kernels = sorted(set(re.findall(r"linear\s*\|\s*\d+\s*\|\s*(\w*NvFp4\w*Kernel)\b", text.rpartition("Backends selected")[2])))
    if not kernels:
        return None, []
    if all(k in NATIVE for k in kernels):
        return "native", kernels
    # Humming is what vLLM picked on the H100. Its log says it runs the 4-bit activations "as unquantized", so it isn't native.
    return {("MarlinNvFp4LinearKernel",): "marlin", ("HummingNvFp4LinearKernel",): "humming",
            ("EmulationNvFp4LinearKernel",): "emulation"}.get(tuple(kernels)), kernels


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

path, kernels = math_path(out / "server.log")
result = {"schema": 1, "label": a.label, "date": datetime.date.today().isoformat(), "gpu": a.gpu, "gpus": a.gpus,
          "driver": a.driver, "wsl": bool(a.wsl), "model": a.model, "image": a.image, "quick": bool(a.quick),
          "math_path": path, "math_kernels": kernels, "gpu_lost_retries": a.retries,
          "usd_per_hour": a.price or None, "load_seconds": a.load_seconds, "download_seconds": a.download_seconds,
          "runs": runs}
(out / "result.json").write_text(json.dumps(result, indent=1) + "\n")

L = [f"# {a.label}", "", f"{a.gpus}x {a.gpu}, driver {a.driver}{', WSL2' if a.wsl else ''}. Model `{a.model}`. {result['date']}.",
     "", "4-bit math: " + {"native": "native (stored and calculated in 4 bits)", "marlin": "Marlin (stored in 4 bits, calculated in 16)",
                           "humming": "Humming (stored in 4 bits, activations run as unquantized)",
                           "emulation": "emulation (slow)"}.get(path, "not known") + (f" ({', '.join(kernels)})." if kernels else ".")]
if a.retries:
    L += ["", "The container lost sight of the GPU while starting, so the server was started again in a new container before measuring."]
if a.quick:
    L += ["", "**Quick check only. Don't publish these numbers.**"]
L += ["", "| Load | Users | Tokens/s, all | Tokens/s, each | First token (median) | First token (95%) | Memory reserved | Hottest | $ per 1M output tokens | Failed |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for r in runs:
    usd = r.get("usd_per_million_output_tokens")
    L.append(f"| {r['profile']} | {r['users']} | {r['tokens_per_s']:,} | {r['tokens_per_s_per_user'] or '-'} | {r['ttft_ms_p50']:,} ms | "
             f"{r['ttft_ms_p95']:,} ms | {r.get('peak_mem_gb', '-')} GB | {r.get('max_temp_c', '-')} C | {'$%.2f' % usd if usd else '-'} | {r['failed']} |")
(out / "summary.md").write_text("\n".join(L) + "\n")
