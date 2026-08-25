"""Online softmax recurrence, in numpy.

This is the algorithm v3 and later implement in CUDA. Keeping a readable
version here means the recurrence can be tested without a GPU, so a failure
in the kernel can be separated from a failure in the idea.
"""

from dataclasses import dataclass

import numpy as np


def softmax_reference(scores: np.ndarray) -> np.ndarray:
    """Plain two-pass softmax over the last axis."""
    m = np.max(scores, axis=-1, keepdims=True)
    p = np.exp(scores - m)
    return p / np.sum(p, axis=-1, keepdims=True)


def online_attention(scores: np.ndarray, values: np.ndarray, tile: int = 64) -> np.ndarray:
    """Attention output computed one key tile at a time.

    scores: [S_q, S_k], values: [S_k, D]. Walks the keys in tiles, keeping a
    running max and sum, and rescales the accumulator whenever the max moves.
    Equivalent to softmax(scores) @ values but never holds a full row of
    probabilities.
    """
    n_q, n_k = scores.shape
    d = values.shape[1]

    m = np.full(n_q, -np.inf)
    l = np.zeros(n_q)
    acc = np.zeros((n_q, d))

    for start in range(0, n_k, tile):
        block = scores[:, start:start + tile]
        block_max = np.max(block, axis=-1)
        m_new = np.maximum(m, block_max)

        # rescale what was accumulated under the old max
        factor = np.exp(m - m_new)
        factor = np.where(np.isfinite(m), factor, 0.0)
        p = np.exp(block - m_new[:, None])

        acc = acc * factor[:, None] + p @ values[start:start + tile]
        l = l * factor + np.sum(p, axis=-1)
        m = m_new

    return acc / l[:, None]


@dataclass(frozen=True)
class QueryBlock:
    """One block of query rows, and the key tiling it walks."""
    seq_len: int
    tile: int
    start: int
    size: int
    causal: bool = False

    @property
    def highest_query(self) -> int:
        """Last query row in this block that exists in the sequence."""
        return min(self.start + self.size - 1, self.seq_len - 1)


def kv_tiles_needed(block: QueryBlock) -> int:
    """Key tiles the block actually has to visit.

    Mirrors the tile-skip logic in v3: the last query row of the block bounds
    the highest key index anyone in the block can attend to, so a causal
    block can stop early while a full block always walks the sequence.
    """
    limit = min(block.seq_len, block.start + block.size) if block.causal else block.seq_len
    return (limit + block.tile - 1) // block.tile
