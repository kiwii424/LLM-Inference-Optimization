"""KV cache arithmetic, including the grouped-query trap."""

import pytest

from llmperf import kvcache

# shaped like Llama-3.2-1B: 32 attention heads over 8 key/value heads
GQA_CONFIG = {"num_hidden_layers": 16, "num_attention_heads": 32,
              "num_key_value_heads": 8, "hidden_size": 2048,
              "torch_dtype": "bfloat16"}


def test_reads_kv_heads_not_attention_heads():
    """Using attention heads would overpredict by the group ratio."""
    cfg = kvcache.KVConfig.from_hf_config(GQA_CONFIG)
    assert cfg.kv_heads == 8
    assert cfg.attention_heads == 32
    assert cfg.group_ratio == 4.0

    wrong = kvcache.KVConfig(layers=16, kv_heads=32, head_dim=64, dtype="bfloat16")
    assert kvcache.kv_bytes(wrong, 8192) == 4 * kvcache.kv_bytes(cfg, 8192)


def test_bytes_match_the_formula():
    cfg = kvcache.KVConfig.from_hf_config(GQA_CONFIG)
    # 2 * 16 layers * 8 kv heads * 64 head_dim * 2 bytes * 8192 tokens
    assert cfg.head_dim == 64
    assert kvcache.kv_bytes(cfg, 8192) == 2 * 16 * 8 * 64 * 2 * 8192
    assert kvcache.kv_gib(cfg, 8192) == pytest.approx(0.25)


def test_scales_linearly_in_length_and_batch():
    cfg = kvcache.KVConfig.from_hf_config(GQA_CONFIG)
    assert kvcache.kv_bytes(cfg, 2048) == 2 * kvcache.kv_bytes(cfg, 1024)
    assert kvcache.kv_bytes(cfg, 1024, batch=4) == 4 * kvcache.kv_bytes(cfg, 1024)
    assert kvcache.kv_bytes(cfg, 0) == 0


def test_bytes_per_token():
    cfg = kvcache.KVConfig.from_hf_config(GQA_CONFIG)
    assert kvcache.bytes_per_token(cfg) == 2 * 16 * 8 * 64 * 2


def test_head_dim_derived_when_absent():
    config = dict(GQA_CONFIG)
    config.pop("head_dim", None)
    cfg = kvcache.KVConfig.from_hf_config(config)
    assert cfg.head_dim == 2048 // 32


def test_model_without_gqa_falls_back_to_attention_heads():
    cfg = kvcache.KVConfig.from_hf_config(
        {"num_hidden_layers": 12, "num_attention_heads": 12,
         "hidden_size": 768, "torch_dtype": "float16"})
    assert cfg.kv_heads == 12
    assert cfg.group_ratio == 1.0


def test_incomplete_config_is_rejected():
    with pytest.raises(ValueError):
        kvcache.KVConfig.from_hf_config({"num_attention_heads": 32})


def test_unknown_dtype_is_rejected():
    cfg = kvcache.KVConfig(layers=1, kv_heads=1, head_dim=1, dtype="fp6")
    with pytest.raises(ValueError):
        kvcache.kv_bytes(cfg, 10)


def test_context_table_covers_every_length():
    cfg = kvcache.KVConfig.from_hf_config(GQA_CONFIG)
    rows = kvcache.context_table(cfg, lengths=(512, 8192))
    assert [r["seq_len"] for r in rows] == [512, 8192]
    assert rows[1]["predicted_bytes"] == 16 * rows[0]["predicted_bytes"]
