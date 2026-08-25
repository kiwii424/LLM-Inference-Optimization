"""The online-softmax recurrence, checked without a GPU.

This is the algorithm v3 and later implement in CUDA. If these tests pass and
the kernel still disagrees with the reference, the bug is in the CUDA code,
not in the idea.
"""

import numpy as np
import pytest

from llmperf.online_softmax import (QueryBlock, kv_tiles_needed,
                                    online_attention, softmax_reference)


def _case(n_q=5, n_k=130, dim=16, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    scores = rng.normal(size=(n_q, n_k)) * scale
    values = rng.normal(size=(n_k, dim))
    return scores, values


def test_matches_two_pass_softmax():
    scores, values = _case()
    expected = softmax_reference(scores) @ values
    assert np.allclose(online_attention(scores, values, tile=64), expected, atol=1e-12)


@pytest.mark.parametrize("tile", [1, 7, 16, 64, 256])
def test_independent_of_tile_size(tile):
    """The recurrence must give the same answer at every tile width."""
    scores, values = _case(n_k=100)
    expected = softmax_reference(scores) @ values
    assert np.allclose(online_attention(scores, values, tile=tile), expected, atol=1e-12)


def test_large_magnitudes_do_not_overflow():
    """Scores of several hundred overflow a naive exp; the running max must not."""
    scores, values = _case(n_k=100, scale=500.0)
    result = online_attention(scores, values, tile=32)
    assert np.isfinite(result).all()
    assert np.allclose(result, softmax_reference(scores) @ values, atol=1e-12)


def test_masked_entries_contribute_nothing():
    """Masked keys enter as -inf and must not produce NaN when rescaling."""
    scores, values = _case(n_k=64)
    scores[:, 32:] = -np.inf
    result = online_attention(scores, values, tile=16)
    assert np.isfinite(result).all()
    expected = softmax_reference(scores[:, :32]) @ values[:32]
    assert np.allclose(result, expected, atol=1e-12)


def test_causal_tile_skip_covers_every_needed_key():
    """The tile-skip bound must never drop a key a query can attend to."""
    for seq_len in (1, 63, 64, 65, 1000, 4096):
        for q0 in range(0, seq_len, 16):
            block = QueryBlock(seq_len=seq_len, tile=64, start=q0, size=16,
                               causal=True)
            assert kv_tiles_needed(block) * 64 > block.highest_query, (seq_len, q0)


def test_non_causal_visits_all_tiles():
    block = QueryBlock(seq_len=1000, tile=64, start=0, size=16, causal=False)
    assert kv_tiles_needed(block) == 16
