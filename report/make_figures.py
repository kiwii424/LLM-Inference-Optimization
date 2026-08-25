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

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from llmperf import artifacts  # noqa: E402

FIGURES = {
    "f1_ladder": "kernel ladder runtime by version",
    "f2_roofline": "achieved throughput against the device roofs",
    "f3_frontier": "vram against accuracy, per stack",
    "f4_throughput_latency": "throughput against p99 latency across concurrency",
    "f5_kv_cache": "kv cache predicted against measured",
    "f6_specdec": "speculative decoding speedup against concurrency",
}


def group_by_rung(documents: list) -> dict:
    grouped = defaultdict(list)
    for doc in documents:
        grouped[doc.get("config", {}).get("rung", "unknown")].append(doc)
    return grouped


def frontier_points(documents: list) -> list:
    """Speed, memory and accuracy for one run family, per stack.

    A point needs all three from the same run family, which here means the
    same stack and quantization. Anything incomplete is dropped and reported
    rather than filled in from a neighbor.
    """
    by_key, dropped = defaultdict(dict), []
    for doc in documents:
        config = doc.get("config", {})
        metrics = doc.get("metrics", {})
        key = (config.get("stack"), config.get("quantization"))
        if metrics.get("decode_tokens_per_s_p50") is not None:
            by_key[key]["tokens_per_s"] = metrics["decode_tokens_per_s_p50"]
            by_key[key]["vram_gib"] = metrics.get("vram_peak_allocated_gib")
        if isinstance(metrics.get("logit"), dict):
            by_key[key]["accuracy_pct"] = metrics["logit"].get("accuracy_pct")

    points = []
    for (stack, quantization), values in by_key.items():
        if all(k in values and values[k] is not None
               for k in ("tokens_per_s", "vram_gib", "accuracy_pct")):
            points.append({"stack": stack, "quantization": quantization, **values})
        else:
            dropped.append({"stack": stack, "quantization": quantization,
                            "have": sorted(values)})
    return points, dropped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default=str(REPO_ROOT / "results"))
    parser.add_argument("--out", default=str(REPO_ROOT / "report" / "figures"))
    args = parser.parse_args()

    results_root = Path(args.results)
    documents = artifacts.load_all(results_root, relative_to=REPO_ROOT)
    if not documents:
        print("no artifacts under results/ yet; nothing to plot")
        return 0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    grouped = group_by_rung(documents)
    print(f"loaded {len(documents)} artifacts across {len(grouped)} rungs")

    points, dropped = frontier_points(documents)
    print(f"frontier: {len(points)} complete points")
    for item in dropped:
        print(f"  dropped {item['stack']}/{item['quantization']}: "
              f"only had {', '.join(item['have'])}")

    for name, description in FIGURES.items():
        print(f"  {name}: {description} (plot pending measurements)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
