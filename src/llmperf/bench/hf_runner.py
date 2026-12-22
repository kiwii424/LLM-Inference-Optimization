"""transformers runner: the quantization ladder and the quality axis.

Everything that compares FP16, INT8 and NF4 runs here, on one engine, so a
quality difference can only come from the weight representation. Decoding is
greedy and the token budget is fixed with EOS suppressed, so every level
generates exactly the same number of tokens.
"""

import time
from dataclasses import dataclass

from .metrics import GenerationTrace

QUANTIZATIONS = ("fp16", "bf16", "int8", "nf4", "nf4-double")


@dataclass
class ModelSpec:
    name: str = "meta-llama/Llama-3.2-1B-Instruct"
    quantization: str = "bf16"
    attn_implementation: str = "sdpa"
    device: str = "cuda"

    def dtype(self):
        import torch
        return torch.float16 if self.quantization == "fp16" else torch.bfloat16


def quantization_kwargs(quantization: str) -> dict:
    """bitsandbytes settings per rung. Unknown names fail loudly."""
    import torch
    if quantization in ("fp16", "bf16"):
        return {}
    from transformers import BitsAndBytesConfig
    if quantization == "int8":
        return {"quantization_config": BitsAndBytesConfig(load_in_8bit=True)}
    if quantization in ("nf4", "nf4-double"):
        return {"quantization_config": BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=(quantization == "nf4-double"),
        )}
    raise ValueError(f"unknown quantization {quantization}; expected one of {QUANTIZATIONS}")


def load(spec: ModelSpec):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(spec.name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {"attn_implementation": spec.attn_implementation}
    kwargs.update(quantization_kwargs(spec.quantization))
    if not kwargs.get("quantization_config"):
        kwargs["torch_dtype"] = spec.dtype()
        kwargs["device_map"] = spec.device
    else:
        # bitsandbytes places the model itself
        kwargs["device_map"] = {"": 0}

    model = AutoModelForCausalLM.from_pretrained(spec.name, **kwargs)
    model.eval()
    return model, tokenizer


class _TimingStreamer:
    """Records a timestamp per generated token.

    transformers calls put() once with the prompt, then once per new token,
    which is what separates time to first token from the decode rate.
    """

    def __init__(self):
        self.token_times = []
        self._start = None
        self._saw_prompt = False

    def start(self):
        self._start = time.perf_counter()

    def put(self, value):
        if not self._saw_prompt:
            self._saw_prompt = True
            return
        self.token_times.append(time.perf_counter() - self._start)

    def end(self):
        pass


def generate_trace(model, tokenizer, prompt: str, max_new_tokens: int = 128,
                   device: str = "cuda") -> GenerationTrace:
    """One greedy generation with per-token timestamps.

    min_new_tokens equals max_new_tokens and EOS is suppressed, so the token
    count is identical across quantization levels and the rates compare.
    """
    import torch

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    streamer = _TimingStreamer()
    streamer.start()
    with torch.inference_mode():
        model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            min_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            suppress_tokens=[tokenizer.eos_token_id] if tokenizer.eos_token_id else None,
            pad_token_id=tokenizer.pad_token_id,
            streamer=streamer,
        )
    return GenerationTrace(prompt_tokens=int(inputs["input_ids"].shape[1]),
                           token_times=streamer.token_times)


def answer_logits(model, tokenizer, prompt: str, device: str = "cuda"):
    """Logits at the first generated position, for logit-based extraction.

    Only a prefill is needed, so this is far cheaper than generating.
    """
    import torch
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        out = model(**inputs)
    return out.logits[0, -1, :]


def generate_text(model, tokenizer, prompt: str, max_new_tokens: int = 5,
                  device: str = "cuda") -> str:
    """Greedy continuation, decoded without the prompt.

    Matches the original fine-tuning project's evaluation loop so the
    generative-extraction numbers stay comparable.
    """
    import torch
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             do_sample=False, pad_token_id=tokenizer.pad_token_id)
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def kv_cache_bytes(past) -> int:
    """Sum the key and value tensor bytes in a transformers cache.

    The allocation delta across a prefill is not the KV cache: the output
    logits over the full vocabulary dwarf it. Measuring the cache tensors
    isolates the quantity the analytic formula predicts.
    """
    total = 0
    layers = getattr(past, "layers", None)
    if layers is not None:
        for layer in layers:
            for name in ("keys", "values"):
                t = getattr(layer, name, None)
                if t is not None:
                    total += t.numel() * t.element_size()
        return total
    key_cache = getattr(past, "key_cache", None)
    value_cache = getattr(past, "value_cache", None)
    if key_cache is not None and value_cache is not None:
        for t in list(key_cache) + list(value_cache):
            if t is not None:
                total += t.numel() * t.element_size()
        return total
    try:
        for layer in past:
            for t in layer:
                if t is not None:
                    total += t.numel() * t.element_size()
    except TypeError:
        pass
    return total


def measure_kv_growth(model, tokenizer, prompt: str, device: str = "cuda") -> dict:
    """KV cache size after a prefill, measured from the cache tensors.

    prefill_alloc_delta_bytes keeps the raw allocation delta alongside it,
    which runs far higher because the full-vocabulary logits dominate.
    """
    import torch
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        out = model(**inputs, use_cache=True)
    after = torch.cuda.memory_allocated(device)

    past = getattr(out, "past_key_values", None)
    cache_len = 0
    measured = 0
    if past is not None:
        measured = kv_cache_bytes(past)
        try:
            cache_len = past.get_seq_length()
        except AttributeError:
            cache_len = int(inputs["input_ids"].shape[1])
    return {
        "prompt_tokens": int(inputs["input_ids"].shape[1]),
        "cache_len": int(cache_len),
        "measured_bytes": int(measured),
        "prefill_alloc_delta_bytes": int(after - before),
        "allocated_before": int(before),
        "allocated_after": int(after),
    }
