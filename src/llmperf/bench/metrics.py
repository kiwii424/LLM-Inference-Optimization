"""The metric contract both engines must satisfy.

Time to first token and decode speed are measured separately. Dividing total
time by total tokens blends prefill into the decode rate and is the most
common way these numbers get reported wrong: it makes a long prompt look
like slow decoding.
"""

from dataclasses import dataclass, field

from ..timing import percentile
from ..units import to_gib


@dataclass
class GenerationTrace:
    """Timestamps from one generation, in seconds from the request start."""
    prompt_tokens: int
    token_times: list = field(default_factory=list)

    @property
    def generated_tokens(self) -> int:
        return len(self.token_times)

    @property
    def ttft_s(self) -> float:
        if not self.token_times:
            raise ValueError("no tokens generated")
        return self.token_times[0]

    @property
    def decode_seconds(self) -> float:
        """Time spent producing tokens after the first one."""
        if len(self.token_times) < 2:
            return 0.0
        return self.token_times[-1] - self.token_times[0]

    @property
    def decode_tokens_per_s(self) -> float:
        """(n - 1) tokens over the span between first and last, prefill excluded."""
        if len(self.token_times) < 2:
            return 0.0
        return (len(self.token_times) - 1) / self.decode_seconds

    def inter_token_latencies_ms(self) -> list:
        return [1000.0 * (b - a) for a, b in
                zip(self.token_times, self.token_times[1:])]

    def total_seconds(self) -> float:
        return self.token_times[-1] if self.token_times else 0.0


def summarize(traces: list, batch_size: int = 1) -> dict:
    """Aggregate traces into the block that goes into an artifact."""
    if not traces:
        raise ValueError("no traces to summarize")

    ttfts = sorted(t.ttft_s * 1000.0 for t in traces)
    decode_rates = sorted(t.decode_tokens_per_s for t in traces)
    itls = sorted(ms for t in traces for ms in t.inter_token_latencies_ms())
    total_generated = sum(t.generated_tokens for t in traces)
    wall = max(t.total_seconds() for t in traces)

    summary = {
        "requests": len(traces),
        "batch_size": batch_size,
        "generated_tokens_total": total_generated,
        "ttft_p50_ms": percentile(ttfts, 0.50),
        "ttft_p99_ms": percentile(ttfts, 0.99),
        "decode_tokens_per_s_p50": percentile(decode_rates, 0.50),
        "decode_tokens_per_s_mean": sum(decode_rates) / len(decode_rates),
        "throughput_tokens_per_s": total_generated / wall if wall > 0 else 0.0,
    }
    if itls:
        summary.update({
            "itl_p50_ms": percentile(itls, 0.50),
            "itl_p90_ms": percentile(itls, 0.90),
            "itl_p99_ms": percentile(itls, 0.99),
        })
    return summary


def vram_block(device=None) -> dict:
    """Peak allocated and reserved memory, in GiB."""
    try:
        import torch
        if not torch.cuda.is_available():
            return {}
        return {
            "vram_peak_allocated_gib": to_gib(torch.cuda.max_memory_allocated(device)),
            "vram_peak_reserved_gib": to_gib(torch.cuda.max_memory_reserved(device)),
        }
    except ImportError:
        return {}


def reset_vram_stats(device=None) -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
    except ImportError:
        pass
