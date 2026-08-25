"""Route B rungs R0 to R2 on the hf stack: baseline, attention impl, quantization ladder.

Usage:
  python inference/b0_hf_baseline.py --dry-run
  python inference/b0_hf_baseline.py --quantizations bf16 int8 nf4
"""

from _common import announce, base_parser, write_artifact, with_clock_samples

from llmperf.bench import hf_runner, metrics as metrics_mod

PROMPT = ("Summarize the mechanism of action of the following drug class in "
          "detail, covering absorption, distribution, and clearance: ")


def parse_args():
    parser = base_parser("Route B: hf-stack baseline and quantization ladder")
    parser.add_argument("--quantizations", nargs="+", default=["bf16", "int8", "nf4"])
    parser.add_argument("--attn-impls", nargs="+", default=["sdpa"])
    parser.add_argument("--requests", type=int, default=10)
    return parser.parse_args()


def describe(args) -> None:
    announce("route b: hf stack", [
        f"model: {args.model}",
        f"quantizations: {', '.join(args.quantizations)}",
        f"attention implementations: {', '.join(args.attn_impls)}",
        f"{args.requests} requests, {args.max_new_tokens} new tokens each, greedy",
        "eos suppressed and min_new_tokens pinned so every level decodes the same count",
        "reports: ttft p50 and p99, decode tokens/s, inter-token latency, peak vram",
        "artifacts: results/<gpu>/route_b/<run id>/profile.yaml",
    ])


def measure(quantization: str, attn_impl: str, args) -> None:
    spec = hf_runner.ModelSpec(name=args.model, quantization=quantization,
                               attn_implementation=attn_impl)
    model, tokenizer = hf_runner.load(spec)
    metrics_mod.reset_vram_stats()

    def generate_all():
        return [hf_runner.generate_trace(model, tokenizer, PROMPT,
                                         max_new_tokens=args.max_new_tokens)
                for _ in range(args.requests)]

    traces, env = with_clock_samples(generate_all)
    summary = metrics_mod.summarize(traces)
    summary.update(metrics_mod.vram_block())

    write_artifact(
        route="b", rung=f"hf-{quantization}-{attn_impl}",
        config={"route": "b", "rung": "r0_baseline", "stack": "hf",
                "model": args.model, "quantization": quantization,
                "batch_size": 1, "max_new_tokens": args.max_new_tokens,
                "seed": args.seed,
                "extra": {"attn_implementation": attn_impl,
                          "requests": args.requests}},
        metrics=summary, results_root=args.results_root, extra_env=env,
    )
    del model


def main() -> int:
    args = parse_args()
    if args.dry_run:
        describe(args)
        return 0

    for quantization in args.quantizations:
        for attn_impl in args.attn_impls:
            measure(quantization, attn_impl, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
