"""Route A driver: correctness and timing for one kernel version.

Correctness runs before timing. A version that is wrong does not get a
number, because a fast wrong kernel is the easiest way to publish nonsense.
"""

from .. import reference, shapes as shapes_mod, timing, tolerance
from ..units import PERCENT, to_gib

VERSIONS = ("attn_v0", "attn_v1", "attn_v2", "attn_v3", "attn_v4",
            "attn_v4_nopad", "attn_v5", "attn_v6")

DTYPES = {"fp16": "float16", "bf16": "bfloat16"}

# inflates scores far enough that a naive exp overflows fp16, which is what
# the running maximum in the online-softmax versions has to survive
LARGE_MAGNITUDE_SCALE = 50.0


def load_extension():
    """Import the compiled kernels, with a message that says what to do."""
    try:
        import llmperf_attn
    except ImportError as exc:
        raise RuntimeError(
            "llmperf_attn is not built; run pip install -e . on a CUDA machine"
        ) from exc
    return llmperf_attn


def torch_dtype(name: str):
    import torch
    return getattr(torch, DTYPES[name])


def make_inputs(shape, device="cuda", seed=0, scale=1.0):
    """Seeded Q, K and V for one shape.

    `scale` inflates the magnitudes so the softmax overflow path can be
    probed with the same factory.
    """
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    dims = (shape.batch, shape.heads, shape.seq_len, shape.head_dim)
    dtype = torch_dtype(shape.dtype)

    def draw():
        values = torch.randn(dims, generator=generator, dtype=torch.float32) * scale
        return values.to(device=device, dtype=dtype)

    return draw(), draw(), draw()


def check_shape(version: str, shape, device="cuda", seed=0, scale=1.0,
                k: float = tolerance.DEFAULT_K) -> dict:
    """Run one version on one shape and compare against the fp64 result."""
    ext = load_extension()
    fn = getattr(ext, version)
    q, k_t, v = make_inputs(shape, device=device, seed=seed, scale=scale)

    gold = reference.attention_reference(q, k_t, v, causal=shape.causal)
    ours = fn(q, k_t, v, shape.causal)
    sdpa = reference.sdpa_reference(q, k_t, v, causal=shape.causal)
    fp32 = reference.attention_reference(q, k_t, v, causal=shape.causal,
                                         dtype=__import__("torch").float32)

    err_ours = reference.error_against(ours, gold)
    err_sdpa = reference.error_against(sdpa, gold)
    err_floor = reference.error_against(fp32, gold)

    verdict = tolerance.check(err_ours.max_abs, err_sdpa.max_abs,
                              err_floor.max_abs, k=k)
    return {
        "version": version, "shape": shape.name, "tag": shape.tag,
        "error": err_ours.as_dict(), "sdpa_error": err_sdpa.as_dict(),
        "noise_floor": err_floor.as_dict(), "tolerance": verdict.as_dict(),
        "passed": verdict.passed,
    }


def check_matrix(version: str, shape_iter, device="cuda", seed=0,
                 scale=1.0) -> dict:
    """Correctness across a shape matrix, skipping shapes the version rejects."""
    results, skipped = [], []
    for shape in shape_iter:
        if not shapes_mod.supported(version, shape):
            skipped.append(shape.name)
            continue
        results.append(check_shape(version, shape, device=device, seed=seed,
                                   scale=scale))
    failures = [r for r in results if not r["passed"]]
    return {
        "version": version, "checked": len(results), "skipped": skipped,
        "failures": failures, "passed": not failures, "results": results,
    }


def run_correctness(version: str, device="cuda", seed=0) -> dict:
    """The full correctness suite for one version.

    The standard matrix plus an overflow probe: the same shapes run again
    with inflated inputs, which is where a softmax that forgot its running
    maximum produces infinities instead of numbers.
    """
    standard = check_matrix(version, shapes_mod.correctness_matrix(),
                            device=device, seed=seed)
    overflow = check_matrix(version, shapes_mod.large_magnitude_shapes(),
                            device=device, seed=seed,
                            scale=LARGE_MAGNITUDE_SCALE)
    return {
        "version": version,
        "checked": standard["checked"] + overflow["checked"],
        "skipped": standard["skipped"] + overflow["skipped"],
        "failures": standard["failures"] + overflow["failures"],
        "passed": standard["passed"] and overflow["passed"],
        "results": standard["results"] + overflow["results"],
    }


def time_shape(version: str, shape, device="cuda", seed=0, warmup=None,
               trials=None, flush_l2=True) -> dict:
    """Time one version on one shape, with L2 flushed between trials."""
    import torch

    ext = load_extension()
    fn = getattr(ext, version)
    q, k_t, v = make_inputs(shape, device=device, seed=seed)
    causal = shape.causal

    flusher = timing.L2Flusher(device=device) if flush_l2 else None
    kwargs = {}
    if warmup is not None:
        kwargs["warmup"] = warmup
    if trials is not None:
        kwargs["min_trials"] = trials

    torch.cuda.reset_peak_memory_stats(device)
    result = timing.benchmark(lambda: fn(q, k_t, v, causal), flusher=flusher,
                              device=device, **kwargs)
    summary = result.summary()
    summary.update(timing.derived_metrics(summary["p50_ms"], shape.flops(),
                                          shape.bytes_moved()))
    summary["vram_peak_gib"] = to_gib(torch.cuda.max_memory_allocated(device))
    return {"version": version, "shape": shape.name, "metrics": summary,
            "trials_ms": result.trials_ms}


def compare_against_sdpa(shape, device="cuda", seed=0, backend=None) -> dict:
    """Time torch SDPA on the same shape, optionally pinning the backend."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q, k_t, v = make_inputs(shape, device=device, seed=seed)
    causal = shape.causal
    call = lambda: reference.sdpa_reference(q, k_t, v, causal=causal)

    flusher = timing.L2Flusher(device=device)
    if backend is None:
        result = timing.benchmark(call, flusher=flusher, device=device)
    else:
        chosen = getattr(SDPBackend, backend.upper())
        with sdpa_kernel(chosen):
            result = timing.benchmark(call, flusher=flusher, device=device)

    summary = result.summary()
    summary.update(timing.derived_metrics(summary["p50_ms"], shape.flops(),
                                          shape.bytes_moved()))
    return {"version": f"sdpa_{backend or 'auto'}", "shape": shape.name,
            "metrics": summary, "trials_ms": result.trials_ms}


def gap_to_reference(ours_p50_ms: float, reference_p50_ms: float) -> dict:
    """How far a version sits from its comparison target.

    Reported as a percentage rather than a verdict; the report names the
    causes of the gap using the version-to-version deltas.
    """
    if reference_p50_ms <= 0:
        raise ValueError("reference time must be positive")
    return {
        "ours_p50_ms": ours_p50_ms,
        "reference_p50_ms": reference_p50_ms,
        "slower_by_pct": PERCENT * (ours_p50_ms - reference_p50_ms) / reference_p50_ms,
        "fraction_of_reference": reference_p50_ms / ours_p50_ms,
    }
