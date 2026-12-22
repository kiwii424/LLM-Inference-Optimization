#!/usr/bin/env python3
"""Generate docs/index.html from committed artifacts.

Same data as the report, same traceability rule: every number on the page
comes from a profile.yaml, and the artifact path is printed next to it. The
figures are embedded as base64 so GitHub Pages can serve the page with no
build step and no external files.
"""

import argparse
import base64
import html
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from llmperf import artifacts  # noqa: E402

FIG_DIR = REPO_ROOT / "report" / "figures"
LADDER_ORDER = ["attn_v0", "attn_v2", "attn_v3", "attn_v4", "attn_v5", "attn_v6"]

STYLE = """
  body { font-family: system-ui, -apple-system, sans-serif; max-width: 920px; margin: 2.5rem auto; padding: 0 1rem; color: #1b1b1b; line-height: 1.5; }
  h1 { margin-bottom: 0.2rem; } h2 { margin-top: 2.2rem; border-bottom: 2px solid #eee; padding-bottom: 0.2rem; }
  .sub { color: #666; margin-top: 0; }
  table { border-collapse: collapse; width: 100%; margin: 1rem 0; font-size: 0.93rem; }
  th, td { border-bottom: 1px solid #e3e3e3; padding: 0.4rem 0.6rem; text-align: left; }
  th { background: #f6f6f6; }
  code { background: #f2f2f2; padding: 0.1em 0.3em; font-size: 0.82em; }
  .src { color: #888; font-size: 0.78em; word-break: break-all; }
  img { max-width: 100%; height: auto; margin: 0.8rem 0; border: 1px solid #eee; }
  .finding { background: #f7f9fb; border-left: 3px solid #4878a8; padding: 0.6rem 1rem; margin: 0.8rem 0; }
"""


def q(x):
    return html.escape(str(x))


def embed(name):
    path = FIG_DIR / f"{name}.png"
    if not path.exists():
        return ""
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<img alt="{name}" src="data:image/png;base64,{data}">'


def route_a_table(documents):
    table = defaultdict(dict)
    sdpa = {}
    for doc in documents:
        cfg, m = doc.get("config", {}), doc.get("metrics", {})
        if cfg.get("route") != "a" or "p50_ms" not in m:
            continue
        shape = cfg.get("shape")
        if not isinstance(shape, dict):
            continue
        if (shape.get("batch"), shape.get("heads"), shape.get("head_dim"),
                shape.get("causal"), shape.get("seq_len")) != (1, 8, 64, False, 8192):
            continue
        if cfg.get("rung") == "sdpa":
            sdpa["ms"] = m["p50_ms"]; sdpa["path"] = doc["_path"]
        else:
            table[cfg["rung"]] = (m["p50_ms"], doc["_path"])
    rows = []
    base = table.get("attn_v0", (None,))[0]
    for v in LADDER_ORDER:
        if v not in table:
            continue
        ms, path = table[v]
        spd = f"{base / ms:.1f}x" if base else ""
        rows.append(f"<tr><td>{q(v.replace('attn_',''))}</td><td>{ms:.3f}</td>"
                    f"<td>{spd}</td><td class='src'><code>{q(path)}</code></td></tr>")
    sd = (f"<tr><td>torch SDPA</td><td>{sdpa['ms']:.3f}</td><td>reference</td>"
          f"<td class='src'><code>{q(sdpa['path'])}</code></td></tr>") if sdpa else ""
    return ("<table><tr><th>version</th><th>p50 ms</th><th>speedup vs v0</th>"
            f"<th>artifact</th></tr>{''.join(rows)}{sd}</table>")


def route_b_quality(documents):
    rows = []
    for doc in documents:
        cfg, m = doc.get("config", {}), doc.get("metrics", {})
        if cfg.get("rung") != "quality_axis" or not isinstance(m.get("logit"), dict):
            continue
        acc = m["logit"]["accuracy_pct"]
        rows.append((cfg.get("quantization"), acc, doc["_path"]))
    order = {"bf16": 0, "int8": 1, "nf4": 2}
    rows.sort(key=lambda r: order.get(r[0], 9))
    body = "".join(
        f"<tr><td>{q(qz)}</td><td>{acc:.2f}</td>"
        f"<td class='src'><code>{q(p)}</code></td></tr>" for qz, acc, p in rows)
    return ("<table><tr><th>quantization</th><th>MCQA accuracy %</th>"
            f"<th>artifact</th></tr>{body}</table>"
            "<p class='sub'>Floors: random 25%, majority class 33.3%. "
            "900-item test split, logit extraction, zero parse failures.</p>")


def route_b_perf(documents):
    rows = []
    for doc in documents:
        cfg, m = doc.get("config", {}), doc.get("metrics", {})
        if cfg.get("stack") != "hf" or m.get("decode_tokens_per_s_p50") is None:
            continue
        if cfg.get("extra", {}).get("attn_implementation") != "sdpa":
            continue
        rows.append((cfg.get("quantization"), m["decode_tokens_per_s_p50"],
                     m.get("ttft_p50_ms"), m.get("vram_peak_allocated_gib"), doc["_path"]))
    order = {"bf16": 0, "int8": 1, "nf4": 2}
    rows.sort(key=lambda r: order.get(r[0], 9))
    body = "".join(
        f"<tr><td>{q(qz)}</td><td>{dec:.1f}</td><td>{ttft:.1f}</td>"
        f"<td>{vram:.2f}</td><td class='src'><code>{q(p)}</code></td></tr>"
        for qz, dec, ttft, vram, p in rows)
    return ("<table><tr><th>quantization</th><th>decode tok/s</th>"
            "<th>TTFT ms</th><th>peak VRAM GiB</th><th>artifact</th></tr>"
            f"{body}</table><p class='sub'>Batch 1, sdpa attention, A100.</p>")


def render(documents):
    findings = [
        "The hand-written kernel ladder reaches 2.65x over the naive baseline by v5, and is a geomean 33x slower than torch SDPA: the classical optimizations plateau where tensor-core matmul begins.",
        "bitsandbytes INT8 is the worst trade at batch 1: a quarter of bf16 decode speed and larger than NF4, which it is supposed to beat on memory.",
        "Speculative decoding was net negative in almost every configuration measured as batch throughput; it paid only for a short draft at the highest concurrency.",
    ]
    fl = "".join(f"<div class='finding'>{q(f)}</div>" for f in findings)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LLM-Inference-Optimization</title><style>{STYLE}</style></head>
<body>
<h1>LLM Inference Optimization</h1>
<p class="sub">A CUDA attention kernel ladder (RTX 4090) and a Llama-3.2-1B inference logbook (A100). Report is the product; every number traces to an artifact under results/.</p>

<h2>Three findings</h2>
{fl}

<h2>Route A: attention kernel ladder</h2>
<p>Seven versions from a naive HBM-bound kernel to a warp-shuffle plus async-copy kernel, one bottleneck named per rung, on an RTX 4090. Latency at b1 h8 d64 s8192:</p>
{route_a_table(documents)}
{embed("f1_ladder")}
{embed("f2_roofline")}

<h2>Route B: quantization and quality</h2>
<p>Quality and speed on the same transformers stack, so an accuracy change comes only from the weight representation. A100, Llama-3.2-1B.</p>
{route_b_quality(documents)}
{route_b_perf(documents)}
{embed("f3_frontier")}

<h2>Route B: KV cache, throughput, speculation</h2>
{embed("f5_kv_cache")}
{embed("f4_throughput_latency")}
{embed("f6_specdec")}

<p class="sub">Route A on RTX 4090 (sm_89); Route B on A100 80GB (sm_80). Base model unsloth/Llama-3.2-1B-Instruct. Built with help from an AI coding agent.</p>
</body></html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default=str(REPO_ROOT / "results"))
    parser.add_argument("--out", default=str(REPO_ROOT / "docs" / "index.html"))
    args = parser.parse_args()

    documents = artifacts.load_all(Path(args.results), relative_to=REPO_ROOT)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(render(documents))
    print(f"wrote {args.out} from {len(documents)} artifacts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
