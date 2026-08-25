"""KV cache memory accounting.

The size that matters is set by num_key_value_heads, not num_attention_heads.
Llama-3.2 uses grouped-query attention, so reading the wrong field
overpredicts by the group ratio, which for the 1B model is a factor of four.
Every field here is read from the model config at runtime; nothing is
hardcoded.
"""

from dataclasses import dataclass

from .units import to_gib

DTYPE_BYTES = {"fp32": 4, "float32": 4, "fp16": 2, "float16": 2,
               "bf16": 2, "bfloat16": 2, "fp8": 1, "int8": 1}


@dataclass
class KVConfig:
    layers: int
    kv_heads: int
    head_dim: int
    dtype: str = "fp16"
    attention_heads: int = 0

    @property
    def group_ratio(self) -> float:
        """Attention heads per key/value head. 1.0 means no GQA saving."""
        if not self.attention_heads or not self.kv_heads:
            return 1.0
        return self.attention_heads / self.kv_heads

    @classmethod
    def from_hf_config(cls, config) -> "KVConfig":
        """Read a transformers config object or a plain dict from config.json."""
        get = config.get if isinstance(config, dict) else lambda k, d=None: getattr(config, k, d)

        attention_heads = get("num_attention_heads")
        # GQA models set num_key_value_heads; older models omit it entirely
        kv_heads = get("num_key_value_heads") or attention_heads
        hidden = get("hidden_size")
        head_dim = get("head_dim") or (hidden // attention_heads if hidden and attention_heads else None)
        layers = get("num_hidden_layers")
        dtype = str(get("torch_dtype", "fp16")).replace("torch.", "")

        missing = [n for n, val in (("num_hidden_layers", layers),
                                    ("num_key_value_heads", kv_heads),
                                    ("head_dim", head_dim)) if not val]
        if missing:
            raise ValueError(f"config is missing {', '.join(missing)}")
        return cls(layers=layers, kv_heads=kv_heads, head_dim=head_dim,
                   dtype=dtype, attention_heads=attention_heads or 0)


def kv_bytes(cfg: KVConfig, seq_len: int, batch: int = 1) -> int:
    """Key and value together: 2 * layers * kv_heads * head_dim * dtype * seq * batch."""
    if seq_len < 0 or batch < 0:
        raise ValueError("seq_len and batch must be non-negative")
    try:
        width = DTYPE_BYTES[cfg.dtype]
    except KeyError:
        raise ValueError(f"unknown cache dtype {cfg.dtype}")
    return 2 * cfg.layers * cfg.kv_heads * cfg.head_dim * width * seq_len * batch


def kv_gib(cfg: KVConfig, seq_len: int, batch: int = 1) -> float:
    return to_gib(kv_bytes(cfg, seq_len, batch))


def bytes_per_token(cfg: KVConfig) -> int:
    """Handy for the interview answer: cache growth per generated token."""
    return kv_bytes(cfg, seq_len=1, batch=1)


def context_table(cfg: KVConfig, lengths=(512, 1024, 2048, 4096, 8192, 16384),
                  batch: int = 1) -> list:
    """Predicted cache size per context length, for the predicted-vs-measured plot."""
    return [{"seq_len": n, "batch": batch, "predicted_bytes": kv_bytes(cfg, n, batch),
             "predicted_gib": kv_gib(cfg, n, batch)} for n in lengths]
