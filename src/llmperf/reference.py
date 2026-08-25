"""PyTorch attention references and error measurement.

The fp64 result is the gold standard every kernel is compared against. The
fp32 result gives the floating-point noise floor, and torch SDPA in the
kernel dtype gives the error a production implementation makes on the same
inputs, which is what the tolerance policy is built on.
"""

from dataclasses import dataclass

import torch


def causal_mask(seq_len: int, device, dtype=torch.bool) -> torch.Tensor:
    """True where a query may attend to a key."""
    idx = torch.arange(seq_len, device=device)
    return idx[:, None] >= idx[None, :]


def attention_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                        causal: bool = False,
                        dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """out = softmax(Q K^T / sqrt(D) + mask) V, computed in `dtype`.

    Inputs are [B, H, S, D]. Returns the result in `dtype`, not the input
    dtype, so callers decide when to round.
    """
    qh, kh, vh = q.to(dtype), k.to(dtype), v.to(dtype)
    scale = 1.0 / (q.shape[-1] ** 0.5)
    scores = torch.matmul(qh, kh.transpose(-2, -1)) * scale
    if causal:
        allowed = causal_mask(q.shape[-2], q.device)
        scores = scores.masked_fill(~allowed, float("-inf"))
    return torch.matmul(torch.softmax(scores, dim=-1), vh)


def sdpa_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                   causal: bool = False) -> torch.Tensor:
    """torch's own attention, in the input dtype. The comparison target."""
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)


@dataclass
class ErrorReport:
    """Distances from a candidate output to the fp64 gold result."""
    max_abs: float
    mean_abs: float
    rel_frobenius: float

    def as_dict(self) -> dict:
        return {"max_abs": self.max_abs, "mean_abs": self.mean_abs,
                "rel_frobenius": self.rel_frobenius}


def error_against(candidate: torch.Tensor, gold: torch.Tensor) -> ErrorReport:
    """Compare in fp64 so the measurement itself does not add error."""
    c = candidate.to(torch.float64)
    g = gold.to(torch.float64)
    diff = (c - g).abs()
    denom = torch.linalg.vector_norm(g)
    rel = (torch.linalg.vector_norm(c - g) / denom).item() if denom > 0 else 0.0
    return ErrorReport(max_abs=diff.max().item(), mean_abs=diff.mean().item(),
                       rel_frobenius=rel)
