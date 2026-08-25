"""Route B rungs R3 to R6 on the vLLM stack: serving perf, batching, speculation.

Runs only from the vllm venv. Usage:
  python inference/b2_vllm.py --dry-run
  python inference/b2_vllm.py --mode batch-sweep --concurrencies 1 4 16 32
"""

from _common import announce, base_parser, write_artifact, with_clock_samples

from llmperf.bench import metrics as metrics_mod, specdec, vllm_runner

PROMPT = ("Summarize the mechanism of action of the following drug class in "
          "detail, covering absorption, distribution, and clearance: ")


def parse_args():
    parser = base_parser("Route B: vLLM serving performance")
    parser.add_argument("--mode", choices=("single", "batch-sweep", "specdec"),
                        default="batch-sweep")
    parser.add_argument("--concurrencies", nargs="+", type=int,
                        default=list(specdec.CONCURRENCIES))
    parser.add_argument("--quantization", default=None,
                        help="awq or gptq; omit for fp16")
    parser.add_argument("--draft-model", default=None,
                        help="draft model id; omit to use n-gram lookup")
    parser.add_argument("--target-model", default=None,
                        help="target model for speculative decoding")
    return parser.parse_args()


def describe(args) -> None:
    plan = [
        f"model: {args.model}",
        f"quantization: {args.quantization or 'fp16'}",
        f"mode: {args.mode}",
    ]
    if args.mode == "batch-sweep":
        plan.append(f"concurrencies: {args.concurrencies}")
        plan.append("looking for the knee where throughput stops rising and p99 climbs")
    if args.mode == "specdec":
        plan += [
            f"draft lengths: {list(specdec.DRAFT_LENGTHS)}",
            f"concurrencies: {args.concurrencies}",
            f"prompt families: {', '.join(specdec.prompt_families())}",
            "goal: measure where speculation turns net negative, not just where it helps",
        ]
    plan.append("requires the vllm venv; refuses to run from the hf venv")
    plan.append("artifacts: results/<gpu>/route_b/<run id>/profile.yaml")
    announce("route b: vllm stack", plan)


def measure_concurrency(engine, concurrency: int, rung: str, config: dict,
                        args) -> None:
    prompts = [PROMPT] * concurrency
    metrics_mod.reset_vram_stats()
    traces, env = with_clock_samples(
        lambda: vllm_runner.run_batch(engine, prompts, args.max_new_tokens))
    summary = metrics_mod.summarize(traces, batch_size=concurrency)
    summary.update(metrics_mod.vram_block())
    write_artifact(route="b", rung=rung, config=config, metrics=summary,
                   results_root=args.results_root, extra_env=env)


def run_serving(args) -> int:
    spec = vllm_runner.VLLMSpec(model=args.model, quantization=args.quantization)
    engine = vllm_runner.build_engine(spec)
    concurrencies = [1] if args.mode == "single" else args.concurrencies

    for concurrency in concurrencies:
        measure_concurrency(
            engine, concurrency, rung=f"vllm-c{concurrency}",
            config={"route": "b", "rung": "r5_batch_sweep", "stack": "vllm",
                    "model": args.model, "batch_size": concurrency,
                    "quantization": args.quantization or "fp16",
                    "max_new_tokens": args.max_new_tokens, "seed": args.seed},
            args=args)
    return 0


def run_specdec(args) -> int:
    """Sweep draft length against concurrency until speculation stops paying."""
    target = args.target_model or args.model
    configs = (specdec.draft_model_configs(target, args.draft_model)
               if args.draft_model else specdec.ngram_configs(target))

    for config in configs:
        spec = vllm_runner.VLLMSpec(model=target, speculative=config.vllm_kwargs())
        engine = vllm_runner.build_engine(spec)
        for concurrency in args.concurrencies:
            measure_concurrency(
                engine, concurrency,
                rung=f"specdec-{config.label}-c{concurrency}",
                config={"route": "b", "rung": "r6_specdec", "stack": "vllm",
                        "model": target, "batch_size": concurrency,
                        "max_new_tokens": args.max_new_tokens, "seed": args.seed,
                        "extra": {"draft_model": config.draft_model or "ngram",
                                  "num_speculative_tokens": config.num_speculative_tokens}},
                args=args)
        del engine
    return 0


def main() -> int:
    args = parse_args()
    if args.dry_run:
        describe(args)
        return 0

    vllm_runner.require_vllm_venv()
    return run_specdec(args) if args.mode == "specdec" else run_serving(args)


if __name__ == "__main__":
    raise SystemExit(main())
