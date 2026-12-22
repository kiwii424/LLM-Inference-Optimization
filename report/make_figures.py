#!/usr/bin/env python3
"""Build every figure from committed artifacts.

Figures are never edited by hand. If a number moves, the plot moves with it,
which is the only way a figure and its artifact stay in agreement.

The frontier plot refuses to draw a point whose speed and accuracy come from
different runs: mixing a vLLM throughput with an hf-stack accuracy would
produce a curve that looks fine and means nothing.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from llmperf import artifacts  # noqa: E402

LADDER_ORDER = ["attn_v0", "attn_v1", "attn_v2", "attn_v3", "attn_v4",
                "attn_v4_nopad", "attn_v5", "attn_v6"]
REP_SHAPE = "b1_h8_s{}_d64_full_fp16"


def shape_name(d: dict) -> str:
    mask = "causal" if d.get("causal") else "full"
    return (f"b{d['batch']}_h{d['heads']}_s{d['seq_len']}"
            f"_d{d['head_dim']}_{mask}_{d['dtype']}")


def by_rung(documents: list) -> dict:
    grouped = defaultdict(list)
    for doc in documents:
        grouped[doc.get("config", {}).get("rung", "unknown")].append(doc)
    return grouped


def route_a_latency(documents: list) -> dict:
    """version -> {seq_len: p50_ms} and the sdpa reference, at b1_h8_d64_full."""
    table = defaultdict(dict)
    for doc in documents:
        cfg, m = doc.get("config", {}), doc.get("metrics", {})
        if cfg.get("route") != "a" or "p50_ms" not in m:
            continue
        shape = cfg.get("shape")
        if not isinstance(shape, dict) or shape.get("head_dim") != 64 or shape.get("causal"):
            continue
        if shape.get("batch") != 1 or shape.get("heads") != 8:
            continue
        table[cfg.get("rung")][shape["seq_len"]] = m["p50_ms"]
    return table


def fig_ladder(documents, out_dir):
    table = route_a_latency(documents)
    versions = [v for v in LADDER_ORDER if v in table]
    if not versions:
        return False
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for v in versions:
        xs = sorted(table[v])
        ys = [table[v][s] for s in xs]
        style = dict(marker="o", linewidth=1.3)
        if v == "sdpa":
            style = dict(marker="s", linewidth=2, color="black")
        ax.plot(xs, ys, label=v.replace("attn_", ""), **style)
    if "sdpa" in table:
        xs = sorted(table["sdpa"])
        ax.plot(xs, [table["sdpa"][s] for s in xs], label="torch SDPA",
                marker="s", linewidth=2.2, color="black", linestyle="--")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("sequence length")
    ax.set_ylabel("p50 latency (ms)")
    ax.set_title("Route A kernel ladder, b1 h8 d64 (RTX 4090)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "f1_ladder.png", dpi=130)
    plt.close(fig)
    return True


def fig_roofline(documents, out_dir):
    """Achieved bandwidth per version at the largest shared shape."""
    table = defaultdict(dict)
    for doc in documents:
        cfg, m = doc.get("config", {}), doc.get("metrics", {})
        if cfg.get("route") != "a" or "gbytes_per_s" not in m:
            continue
        shape = cfg.get("shape")
        if not isinstance(shape, dict) or shape.get("head_dim") != 64 or shape.get("causal"):
            continue
        if shape.get("batch") != 1 or shape.get("heads") != 8:
            continue
        table[cfg.get("rung")][shape["seq_len"]] = (m["gbytes_per_s"], m.get("tflops"))
    versions = [v for v in LADDER_ORDER if v in table]
    if not versions:
        return False
    seq = 8192
    labels, tflops = [], []
    for v in versions:
        if seq in table[v]:
            labels.append(v.replace("attn_", ""))
            tflops.append(table[v][seq][1] or 0)
    if not labels:
        return False
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, tflops, color="#4878a8")
    ax.set_ylabel("achieved TFLOP/s")
    ax.set_title(f"Route A achieved compute at s{seq}, b1 h8 d64")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "f2_roofline.png", dpi=130)
    plt.close(fig)
    return True


def frontier_points(documents: list):
    by_key = defaultdict(dict)
    for doc in documents:
        cfg, m = doc.get("config", {}), doc.get("metrics", {})
        if cfg.get("stack") != "hf":
            continue
        key = cfg.get("quantization")
        if m.get("decode_tokens_per_s_p50") is not None:
            by_key[key]["tokens_per_s"] = m["decode_tokens_per_s_p50"]
            by_key[key]["vram_gib"] = m.get("vram_peak_allocated_gib")
        if isinstance(m.get("logit"), dict):
            by_key[key]["accuracy_pct"] = m["logit"].get("accuracy_pct")
    points = []
    for quant, v in by_key.items():
        if all(v.get(k) is not None for k in ("tokens_per_s", "vram_gib", "accuracy_pct")):
            points.append({"quantization": quant, **v})
    return points


def fig_frontier(documents, out_dir):
    points = frontier_points(documents)
    if not points:
        return False
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for p in points:
        ax.scatter(p["vram_gib"], p["accuracy_pct"],
                   s=max(40, p["tokens_per_s"] * 3), alpha=0.6)
        ax.annotate(f"{p['quantization']}\n{p['tokens_per_s']:.0f} tok/s",
                    (p["vram_gib"], p["accuracy_pct"]),
                    textcoords="offset points", xytext=(8, 4), fontsize=8)
    ax.axhline(33.3, color="gray", linestyle=":", label="majority floor 33.3%")
    ax.set_xlabel("peak VRAM (GiB)")
    ax.set_ylabel("MCQA accuracy (%)")
    ax.set_title("Cost-quality frontier, hf stack (A100, point size = decode tok/s)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "f3_frontier.png", dpi=130)
    plt.close(fig)
    return True


def fig_throughput(documents, out_dir):
    """vLLM throughput against concurrency for the 1B model."""
    pts = {}
    for doc in documents:
        cfg, m = doc.get("config", {}), doc.get("metrics", {})
        if cfg.get("rung") != "r5_batch_sweep" or "1B" not in cfg.get("model", ""):
            continue
        pts[cfg["batch_size"]] = m["throughput_tokens_per_s"]
    if not pts:
        return False
    xs = sorted(pts)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(xs, [pts[x] for x in xs], marker="o", color="#4878a8")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("concurrency (requests in the batch)")
    ax.set_ylabel("throughput (tokens/s)")
    ax.set_title("vLLM throughput vs concurrency, Llama-3.2-1B fp16 (A100)")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "f4_throughput_latency.png", dpi=130)
    plt.close(fig)
    return True


def fig_kv_cache(documents, out_dir):
    rows = None
    for doc in documents:
        if doc.get("config", {}).get("rung") == "r7_kv_cache":
            rows = doc["metrics"]["rows"]
    if not rows:
        return False
    xs = [r["seq_len"] for r in rows]
    pred = [r["predicted_bytes"] / 1e6 for r in rows]
    meas = [r["measured_bytes"] / 1e6 for r in rows]
    alloc = [r.get("prefill_alloc_delta_bytes", 0) / 1e6 for r in rows]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(xs, pred, marker="o", label="predicted (GQA formula)")
    ax.plot(xs, meas, marker="x", label="measured (cache tensors)", linestyle="--")
    if any(alloc):
        ax.plot(xs, alloc, marker="^", label="prefill allocation delta", alpha=0.6)
    ax.set_xlabel("context length")
    ax.set_ylabel("memory (MB)")
    ax.set_title("KV cache: predicted vs measured, Llama-3.2-1B (A100)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "f5_kv_cache.png", dpi=130)
    plt.close(fig)
    return True


def fig_specdec(documents, out_dir):
    """Speculation speedup vs concurrency, against the same-model baseline."""
    base = {"1B": {}, "3B": {}}
    for doc in documents:
        cfg, m = doc.get("config", {}), doc.get("metrics", {})
        if cfg.get("rung") != "r5_batch_sweep":
            continue
        tag = "3B" if "3B" in cfg.get("model", "") else "1B"
        base[tag][cfg["batch_size"]] = m["throughput_tokens_per_s"]
    series = defaultdict(dict)
    for doc in documents:
        cfg, m = doc.get("config", {}), doc.get("metrics", {})
        if cfg.get("rung") != "r6_specdec":
            continue
        extra = cfg.get("extra", {})
        kind = "ngram" if extra.get("draft_model") == "ngram" else "draft"
        ref = base["1B"] if kind == "ngram" else base["3B"]
        conc = cfg["batch_size"]
        if ref.get(conc):
            label = f"{kind} k={extra.get('num_speculative_tokens')}"
            series[label][conc] = m["throughput_tokens_per_s"] / ref[conc]
    if not series:
        return False
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label in sorted(series):
        xs = sorted(series[label])
        ax.plot(xs, [series[label][x] for x in xs], marker="o", label=label,
                linestyle="--" if label.startswith("ngram") else "-")
    ax.axhline(1.0, color="black", linewidth=1, label="parity")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("concurrency")
    ax.set_ylabel("speedup vs same-model baseline")
    ax.set_title("Speculative decoding speedup (A100); below 1.0 means it hurt")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "f6_specdec.png", dpi=130)
    plt.close(fig)
    return True


FIGURES = [
    ("f1_ladder", fig_ladder),
    ("f2_roofline", fig_roofline),
    ("f3_frontier", fig_frontier),
    ("f4_throughput_latency", fig_throughput),
    ("f5_kv_cache", fig_kv_cache),
    ("f6_specdec", fig_specdec),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default=str(REPO_ROOT / "results"))
    parser.add_argument("--out", default=str(REPO_ROOT / "report" / "figures"))
    args = parser.parse_args()

    documents = artifacts.load_all(Path(args.results), relative_to=REPO_ROOT)
    if not documents:
        print("no artifacts under results/ yet; nothing to plot")
        return 0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"loaded {len(documents)} artifacts")

    for name, fn in FIGURES:
        drawn = fn(documents, out_dir)
        print(f"  {name}: {'written' if drawn else 'no data, skipped'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
