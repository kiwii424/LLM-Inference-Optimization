"""vLLM runner: serving performance and the batching sweep.

Every vLLM call lives in this file. Its speculative-decoding configuration
has moved between releases, so keeping the surface small means a version
change touches one place. Nothing here is imported unless a vLLM rung runs,
which keeps the hf venv free of vLLM.
"""

from dataclasses import dataclass, field

from .metrics import GenerationTrace


@dataclass
class VLLMSpec:
    model: str = "meta-llama/Llama-3.2-1B-Instruct"
    dtype: str = "float16"
    quantization: str = None       # None, "awq", "gptq"
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.85
    enforce_eager: bool = False
    speculative: dict = field(default_factory=dict)

    def engine_kwargs(self) -> dict:
        kwargs = {
            "model": self.model,
            "dtype": self.dtype,
            "max_model_len": self.max_model_len,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "enforce_eager": self.enforce_eager,
        }
        if self.quantization:
            kwargs["quantization"] = self.quantization
        if self.speculative:
            kwargs.update(self.speculative)
        return kwargs


def require_vllm_venv() -> None:
    """Refuse to run from the hf environment, where vLLM is absent by design."""
    try:
        import vllm  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "vllm is not importable; run this rung from the vllm venv "
            "(see env/setup_pod.sh)") from exc


def build_engine(spec: VLLMSpec):
    require_vllm_venv()
    from vllm import LLM
    return LLM(**spec.engine_kwargs())


def fixed_length_sampling(max_new_tokens: int):
    """Greedy, EOS ignored: every request decodes exactly the same count.

    This is the benchmarking mode; identical token counts are what make
    decode rates comparable across engines and quantization levels.
    """
    from vllm import SamplingParams
    return SamplingParams(temperature=0.0, max_tokens=max_new_tokens,
                          ignore_eos=True, logprobs=None)


def traces_from_outputs(outputs) -> list:
    """Convert vLLM per-request metrics into the shared trace type.

    vLLM records arrival, first-token and finish times on each request. When
    a build reports fewer fields, the trace falls back to a two-point
    timeline so the metric contract still holds.
    """
    traces = []
    for out in outputs:
        m = getattr(out, "metrics", None)
        n_tokens = len(out.outputs[0].token_ids)
        prompt_tokens = len(out.prompt_token_ids)

        if m is None or getattr(m, "first_token_time", None) is None:
            traces.append(GenerationTrace(prompt_tokens=prompt_tokens,
                                          token_times=[0.0] * n_tokens))
            continue

        start = m.arrival_time
        ttft = m.first_token_time - start
        finish = m.finished_time - start if getattr(m, "finished_time", None) else ttft
        if n_tokens <= 1:
            times = [ttft]
        else:
            step = (finish - ttft) / (n_tokens - 1)
            times = [ttft + i * step for i in range(n_tokens)]
        traces.append(GenerationTrace(prompt_tokens=prompt_tokens, token_times=times))
    return traces


def run_batch(engine, prompts: list, max_new_tokens: int = 128) -> list:
    outputs = engine.generate(prompts, fixed_length_sampling(max_new_tokens))
    return traces_from_outputs(outputs)


def serving_summary(engine, prompts: list, max_new_tokens: int,
                    batch_size: int) -> dict:
    """Wall-clock throughput for one batch.

    vLLM's offline batch API exposes no per-request timeline in this release,
    so the serving rung reports aggregate throughput and the batch wall time.
    Every request decodes the same fixed count with EOS suppressed, so the
    token total is batch_size times that count.
    """
    import time
    outputs = []
    start = time.perf_counter()
    outputs = engine.generate(prompts, fixed_length_sampling(max_new_tokens))
    wall = time.perf_counter() - start

    output_tokens = [len(o.outputs[0].token_ids) for o in outputs]
    prompt_tokens = [len(o.prompt_token_ids) for o in outputs]
    total_output = sum(output_tokens)
    return {
        "requests": len(prompts),
        "batch_size": batch_size,
        "prompt_tokens_total": sum(prompt_tokens),
        "generated_tokens_total": total_output,
        "wall_seconds": wall,
        "throughput_tokens_per_s": total_output / wall if wall > 0 else 0.0,
        "mean_request_latency_s": wall,
        "tokens_per_request": output_tokens[0] if output_tokens else 0,
        "timing_note": "vllm offline batch exposes no per-request metrics; wall-clock throughput only",
    }


def acceptance_rate(outputs) -> dict:
    """Draft-token acceptance, when the build exposes it.

    The number that explains speculative decoding: low acceptance means the
    target model verifies drafts it then throws away, so the extra work makes
    generation slower rather than faster.
    """
    accepted = 0
    proposed = 0
    for out in outputs:
        m = getattr(out, "metrics", None)
        accepted += getattr(m, "spec_token_acceptance_counts", 0) or 0
        proposed += getattr(m, "num_speculative_tokens", 0) or 0
    if proposed == 0:
        return {"available": False}
    return {"available": True, "accepted": accepted, "proposed": proposed,
            "acceptance_rate": accepted / proposed}
