"""The quality axis: MCQA accuracy at one quantization level.

Runs the same 900 questions at every level so the comparison is paired.
Logit extraction is the primary method because it is deterministic and needs
only a prefill; generative extraction runs alongside it to stay comparable
with the fine-tuning project and to expose parse failures.

Usage:
  python inference/eval_mcqa.py --dry-run
  python inference/eval_mcqa.py --quantization nf4 --limit 50
"""

from _common import announce, base_parser, write_artifact

from llmperf.bench import hf_runner
from llmperf.mcqa import data, extract, prompt as prompt_mod, score

ANSWER_TOKEN_BUDGET = 5  # matches the fine-tuning project's evaluation loop


def parse_args():
    parser = base_parser("MCQA quality evaluation")
    parser.add_argument("--quantization", default="bf16")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=0,
                        help="evaluate only the first N items (smoke runs)")
    parser.add_argument("--method", choices=("logit", "generative", "both"),
                        default="both")
    parser.add_argument("--csv", default=None, help="path to dataset.csv")
    return parser.parse_args()


def describe(args) -> None:
    announce("quality axis: mcqa", [
        f"model: {args.model} at {args.quantization}",
        f"split: {args.split} (expected {data.EXPECTED_SPLIT[args.split]} items)",
        f"extraction: {args.method}",
        f"prompt template hash: {prompt_mod.template_hash()}",
        "the six demonstrations are checked against the split before scoring",
        "reports accuracy with random and majority-class floors, plus parse-failure rate",
        "artifacts: results/<gpu>/route_b/<run id>/profile.yaml",
    ])


def evaluate(model, tokenizer, items: list, method: str) -> dict:
    """Predictions per item, by whichever extraction methods were asked for."""
    letter_ids = extract.letter_token_ids(tokenizer)
    truths = [item["answer"] for item in items]
    logit_preds, gen_preds, gen_records = [], [], []

    for item in items:
        text = prompt_mod.render(item)
        if method in ("logit", "both"):
            logits = hf_runner.answer_logits(model, tokenizer, text)
            logit_preds.append(extract.from_logits(logits, letter_ids)["letter"])
        if method in ("generative", "both"):
            output = hf_runner.generate_text(model, tokenizer, text,
                                             max_new_tokens=ANSWER_TOKEN_BUDGET)
            record = extract.from_text(output)
            gen_records.append(record)
            gen_preds.append(record["letter"])

    return {"truths": truths, "logit": logit_preds,
            "generative": gen_preds, "generative_records": gen_records}


def build_metrics(predictions: dict, floors: dict, item_count: int) -> dict:
    metrics = {
        "items": item_count,
        "random_floor_pct": floors["random_pct"],
        "majority_floor_pct": floors["majority_pct"],
        "answer_counts": floors["counts"],
    }
    truths = predictions["truths"]
    if predictions["logit"]:
        correct = score.correctness_vector(predictions["logit"], truths)
        metrics["logit"] = score.accuracy(correct).as_dict()
        metrics["logit"]["per_item_correct"] = correct
    if predictions["generative"]:
        correct = score.correctness_vector(predictions["generative"], truths)
        metrics["generative"] = score.accuracy(correct).as_dict()
        metrics["generative"]["per_item_correct"] = correct
        metrics["generative"]["parse_failure_rate"] = (
            extract.parse_failure_rate(predictions["generative_records"]))
    return metrics


def main() -> int:
    args = parse_args()
    if args.dry_run:
        describe(args)
        return 0

    frame = data.load_split(args.split, args.csv)
    items = data.to_items(frame)
    prompt_mod.assert_no_demo_leak(items)
    if args.limit:
        items = items[:args.limit]

    spec = hf_runner.ModelSpec(name=args.model, quantization=args.quantization)
    model, tokenizer = hf_runner.load(spec)
    predictions = evaluate(model, tokenizer, items, args.method)
    metrics = build_metrics(predictions, data.baseline_floors(frame), len(items))

    write_artifact(
        route="b", rung=f"mcqa-{args.quantization}",
        config={"route": "b", "rung": "quality_axis", "stack": "hf",
                "model": args.model, "quantization": args.quantization,
                "seed": args.seed,
                "prompt_template_hash": prompt_mod.template_hash(),
                "dataset_split_hash": data.split_hash(frame),
                "extra": {"split": args.split, "method": args.method,
                          "limit": args.limit}},
        metrics=metrics, results_root=args.results_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
