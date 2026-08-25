"""The shape matrix every kernel version is checked on.

Kept in one place so the correctness run, the benchmark run, and the report
all talk about the same cases. Adversarial shapes are listed separately
because they are where indexing bugs live, not where performance lives.
"""

from dataclasses import dataclass
from typing import Iterator

# tile sizes the kernels use; the adversarial shapes are chosen against these
TILE_Q = 16
TILE_K = 64


@dataclass(frozen=True)
class Shape:
    batch: int
    heads: int
    seq_len: int
    head_dim: int
    causal: bool
    dtype: str
    tag: str = ""

    @property
    def name(self) -> str:
        mask = "causal" if self.causal else "full"
        return f"b{self.batch}_h{self.heads}_s{self.seq_len}_d{self.head_dim}_{mask}_{self.dtype}"

    def flops(self) -> int:
        """QK^T plus PV, two matmuls of 2*S*S*D flops each; causal halves it."""
        total = 4 * self.batch * self.heads * self.seq_len * self.seq_len * self.head_dim
        return total // 2 if self.causal else total

    def bytes_moved(self) -> int:
        """Q, K, V read once and O written once, at 2 bytes per element.

        The lower bound a fused kernel can reach. v0 moves far more because it
        stores the score matrix; that gap is the point of the first rung.
        """
        elems = self.batch * self.heads * self.seq_len * self.head_dim
        return 4 * elems * 2


def performance_matrix(dtypes=("fp16",)) -> Iterator[Shape]:
    """Power-of-two shapes for timing. Small and wide cases both included."""
    for dtype in dtypes:
        for batch, heads in ((1, 8), (4, 32)):
            for seq_len in (128, 512, 1024, 2048, 4096, 8192):
                for head_dim in (64, 128):
                    for causal in (False, True):
                        yield Shape(batch, heads, seq_len, head_dim, causal, dtype)


def correctness_matrix(dtypes=("fp16", "bf16")) -> Iterator[Shape]:
    """Smaller than the performance matrix, plus the shapes that break things."""
    for dtype in dtypes:
        for seq_len in (128, 512, 1024):
            for head_dim in (64, 128):
                for causal in (False, True):
                    yield Shape(1, 4, seq_len, head_dim, causal, dtype)
    yield from adversarial_matrix(dtypes[0])


def adversarial_matrix(dtype: str = "fp16") -> Iterator[Shape]:
    """Cases picked to break tile arithmetic rather than to be fast."""
    # sequence lengths that are not multiples of either tile size
    for seq_len in (1, 7, 63, 65, 127, 1000, 4095):
        yield Shape(1, 2, seq_len, 64, True, dtype, tag="ragged_seq")
        yield Shape(1, 2, seq_len, 64, False, dtype, tag="ragged_seq")
    # one query, one key: causal row 0 has a single valid entry
    yield Shape(1, 1, 1, 64, True, dtype, tag="single_token")
    # head_dim at both ends of the supported range
    yield Shape(1, 2, 130, 8, False, dtype, tag="min_head_dim")
    yield Shape(1, 2, 130, 128, False, dtype, tag="max_head_dim")


def large_magnitude_shapes(dtype: str = "fp16") -> Iterator[Shape]:
    """Used with an inflated input scale to probe softmax overflow."""
    yield Shape(1, 2, 256, 64, False, dtype, tag="large_magnitude")
    yield Shape(1, 2, 256, 64, True, dtype, tag="large_magnitude")


# versions whose launchers reject part of the matrix, so runs can skip early
VERSION_LIMITS = {
    "attn_v1": {"power_of_two_head_dim": True, "max_seq_len": 512},
    "attn_v6": {"head_dim_multiple_of": 16, "dtypes": ("fp16",)},
    "attn_v0": {"max_score_bytes": 8 << 30},
}


def supported(version: str, shape: Shape) -> bool:
    """Whether a version accepts a shape, matching its TORCH_CHECK guards."""
    limits = VERSION_LIMITS.get(version, {})
    d = shape.head_dim
    if limits.get("power_of_two_head_dim") and (d & (d - 1)) != 0:
        return False
    if d % limits.get("head_dim_multiple_of", 1) != 0:
        return False
    if shape.dtype not in limits.get("dtypes", (shape.dtype,)):
        return False
    if shape.seq_len > limits.get("max_seq_len", shape.seq_len):
        return False
    max_score = limits.get("max_score_bytes")
    if max_score is not None:
        score_bytes = shape.batch * shape.heads * shape.seq_len * shape.seq_len * 4
        if score_bytes >= max_score:
            return False
    return True
