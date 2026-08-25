"""End-to-end smoke test for the Route B pipeline, on CPU.

A two-layer Llama is built from a config in code, so nothing downloads and
no GPU is needed. The point is not the accuracy, which is random; the point
is that prompt rendering, extraction, scoring, and artifact writing connect
before any pod time is spent finding out they do not.
"""

import pytest

from llmperf import artifacts
from llmperf.mcqa import extract, prompt, score

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


ITEMS = [
    {"question_id": i, "question": f"Question number {i}?",
     "opa": "first", "opb": "second", "opc": "third", "opd": "fourth",
     "answer": "ABCD"[i % 4]}
    for i in range(8)
]


@pytest.fixture(scope="module")
def tiny_model():
    """A randomly initialized two-layer Llama, built offline."""
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

    try:
        tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer")
    except Exception as exc:  # no network in this environment
        pytest.skip(f"tokenizer unavailable offline: {exc}")

    config = LlamaConfig(vocab_size=tokenizer.vocab_size, hidden_size=64,
                         intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=512)
    model = LlamaForCausalLM(config).eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def test_pipeline_produces_a_valid_artifact(tiny_model, tmp_path):
    model, tokenizer = tiny_model
    prompt.assert_no_demo_leak(ITEMS)
    letter_ids = extract.letter_token_ids(tokenizer)

    predictions, truths = [], []
    for item in ITEMS:
        text = prompt.render(item)
        inputs = tokenizer(text, return_tensors="pt")
        with torch.inference_mode():
            logits = model(**inputs).logits[0, -1, :]
        predictions.append(extract.from_logits(logits, letter_ids)["letter"])
        truths.append(item["answer"])

    correct = score.correctness_vector(predictions, truths)
    accuracy = score.accuracy(correct)
    assert accuracy.total == len(ITEMS)
    assert 0.0 <= accuracy.pct <= 100.0

    path = artifacts.Artifact(
        env={"gpu_name": "cpu-smoke", "torch": torch.__version__,
             "python": "3.x"},
        config={"route": "b", "rung": "smoke", "stack": "hf",
                "model": "tiny-llama-2layer",
                "prompt_template_hash": prompt.template_hash()},
        metrics=accuracy.as_dict(),
        provenance={"git_sha": "smoke", "argv": ["pytest"],
                    "started_utc": artifacts.utc_now()},
        status={"state": "ok"},
        raw_trials=correct,
    ).write(tmp_path / "smoke")

    assert path.exists()
    assert artifacts.read_metric(path, "metrics.total") == len(ITEMS)


def test_generation_path_runs(tiny_model):
    """The generative extraction path, including an unparseable output."""
    model, tokenizer = tiny_model
    inputs = tokenizer(prompt.render(ITEMS[0]), return_tensors="pt")
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=5, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                            skip_special_tokens=True)
    record = extract.from_text(text)
    assert record["letter"] in extract.LETTERS
    assert isinstance(record["parsed"], bool)
