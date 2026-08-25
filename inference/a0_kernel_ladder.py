"""Route A: correctness and timing for the kernel ladder.

Usage:
  python inference/a0_kernel_ladder.py --dry-run
  python inference/a0_kernel_ladder.py --versions attn_v3 attn_v4 --mode both
"""

from _common import (announce, base_parser, lock_clocks_once, write_artifact,
                     with_clock_samples)

from llmperf import shapes as shapes_mod
from llmperf.bench import kernel_runner
from llmperf.tolerance import DEFAULT_K


def parse_args():
    parser = base_parser("Route A kernel ladder")
    parser.add_argument("--versions", nargs="+", default=list(kernel_runner.VERSIONS))
    parser.add_argument("--mode", choices=("correctness", "timing", "both"),
                        default="both")
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--compare-sdpa", action="store_true",
                        help="also time torch SDPA on the same shapes")
    return parser.parse_args()


def timing_shapes(max_seq_len: int) -> list:
    return [s for s in shapes_mod.performance_matrix() if s.seq_len <= max_seq_len]


def describe(args) -> None:
    correctness = list(shapes_mod.correctness_matrix())
    adversarial = list(shapes_mod.adversarial_matrix())
    announce("route a: kernel ladder", [
        f"versions: {', '.join(args.versions)}",
        f"mode: {args.mode}",
        f"correctness shapes: {len(correctness)} (includes {len(adversarial)} adversarial)",
        f"plus an overflow probe at input scale {kernel_runner.LARGE_MAGNITUDE_SCALE}",
        f"timing shapes: {len(timing_shapes(args.max_seq_len))} up to seq_len {args.max_seq_len}",
        f"tolerance: error <= {DEFAULT_K} x torch SDPA error on the same inputs",
        "compare against: torch SDPA" + (" (enabled)" if args.compare_sdpa else " (skipped)"),
        "artifacts: results/<gpu>/route_a/<run id>/profile.yaml",
    ])


def record_correctness(version: str, args) -> bool:
    report = kernel_runner.run_correctness(version, seed=args.seed)
    write_artifact(
        route="a", rung=f"{version}-correctness",
        config={"route": "a", "rung": f"{version}-correctness", "seed": args.seed,
                "stack": "none", "extra": {"skipped_shapes": report["skipped"]}},
        metrics={"checked": report["checked"], "failures": len(report["failures"]),
                 "results": report["results"]},
        results_root=args.results_root,
        status={"state": "ok" if report["passed"] else "failed",
                "reasons": [f["shape"] for f in report["failures"]]},
    )
    if not report["passed"]:
        print(f"{version} failed correctness; skipping timing")
    return report["passed"]


def record_timing(version: str, shape, args) -> None:
    timed, env = with_clock_samples(
        lambda: kernel_runner.time_shape(version, shape, seed=args.seed))
    metrics = dict(timed["metrics"])

    if args.compare_sdpa:
        sdpa = kernel_runner.compare_against_sdpa(shape, seed=args.seed)
        metrics["gap_to_sdpa"] = kernel_runner.gap_to_reference(
            metrics["p50_ms"], sdpa["metrics"]["p50_ms"])
        write_artifact(
            route="a", rung=f"sdpa-{shape.name}",
            config={"route": "a", "rung": "sdpa", "seed": args.seed,
                    "stack": "none", "shape": shape.__dict__},
            metrics=sdpa["metrics"], raw_trials=sdpa["trials_ms"],
            results_root=args.results_root,
        )

    write_artifact(
        route="a", rung=f"{version}-{shape.name}",
        config={"route": "a", "rung": version, "seed": args.seed,
                "stack": "none", "shape": shape.__dict__},
        metrics=metrics, raw_trials=timed["trials_ms"],
        results_root=args.results_root, extra_env=env,
    )


def main() -> int:
    args = parse_args()
    if args.dry_run:
        describe(args)
        return 0

    clock_lock = lock_clocks_once()
    shapes = timing_shapes(args.max_seq_len)

    for version in args.versions:
        if args.mode in ("correctness", "both") and not record_correctness(version, args):
            continue
        if args.mode in ("timing", "both"):
            for shape in shapes:
                if shapes_mod.supported(version, shape):
                    record_timing(version, shape, args)
    print(f"clock lock: {clock_lock}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
