"""Route B rung R7: KV cache predicted against measured.

Usage:
  python inference/b1_kv_cache.py --dry-run
  python inference/b1_kv_cache.py --lengths 512 1024 2048 4096 8192
"""

from _common import announce, base_parser, write_artifact

from llmperf import kvcache
from llmperf.bench import hf_runner

DEFAULT_LENGTHS = [512, 1024, 2048, 4096, 8192, 16384]


def parse_args():
    parser = base_parser("Route B: KV cache accounting")
    parser.add_argument("--lengths", nargs="+", type=int, default=DEFAULT_LENGTHS)
    return parser.parse_args()


def describe(args) -> None:
    announce("route b: kv cache", [
        f"model: {args.model}",
        f"context lengths: {args.lengths}",
        "predicted: 2 * layers * kv_heads * head_dim * dtype_bytes * seq * batch",
        "kv_heads is read from config.json; using attention heads instead would",
        "  overpredict by the grouped-query ratio",
        "measured: allocated memory delta across one prefill",
        "artifacts: results/<gpu>/route_b/<run id>/profile.yaml",
    ])


def measure_lengths(model, tokenizer, cfg, lengths: list) -> list:
    rows = []
    for length in lengths:
        prompt = "word " * length
        measured = hf_runner.measure_kv_growth(model, tokenizer, prompt)
        predicted = kvcache.kv_bytes(cfg, measured["cache_len"])
        rows.append({
            "seq_len": length,
            "cache_len": measured["cache_len"],
            "predicted_bytes": predicted,
            "measured_bytes": measured["measured_bytes"],
            "ratio": measured["measured_bytes"] / predicted if predicted else 0.0,
            "prefill_alloc_delta_bytes": measured["prefill_alloc_delta_bytes"],
        })
    return rows


def main() -> int:
    args = parse_args()
    if args.dry_run:
        describe(args)
        return 0

    from transformers import AutoConfig
    cfg = kvcache.KVConfig.from_hf_config(AutoConfig.from_pretrained(args.model))

    spec = hf_runner.ModelSpec(name=args.model, quantization="bf16")
    model, tokenizer = hf_runner.load(spec)
    rows = measure_lengths(model, tokenizer, cfg, args.lengths)

    write_artifact(
        route="b", rung="r7_kv_cache",
        config={"route": "b", "rung": "r7_kv_cache", "stack": "hf",
                "model": args.model, "seed": args.seed,
                "extra": {"layers": cfg.layers, "kv_heads": cfg.kv_heads,
                          "attention_heads": cfg.attention_heads,
                          "head_dim": cfg.head_dim, "dtype": cfg.dtype,
                          "group_ratio": cfg.group_ratio}},
        metrics={"rows": rows, "bytes_per_token": kvcache.bytes_per_token(cfg)},
        results_root=args.results_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
