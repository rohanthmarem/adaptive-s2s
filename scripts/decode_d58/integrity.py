from __future__ import annotations

from copy import copy
from math import prod

from .policy import VOCAB


def require(ok, message):
    if not ok:
        raise ValueError(message)


def shapes():
    layer = {
        "input_layernorm": (1024,), "post_attention_layernorm": (1024,),
        "self_attn.q_proj": (4096, 1024), "self_attn.k_proj": (512, 1024),
        "self_attn.v_proj": (512, 1024), "self_attn.o_proj": (1024, 2048),
        "self_attn.q_norm": (256,), "self_attn.k_norm": (256,),
        "mlp.gate_proj": (3584, 1024), "mlp.up_proj": (3584, 1024), "mlp.down_proj": (1024, 3584),
    }
    return {f"mtp.layers.0.{name}.weight": size for name, size in layer.items()} | {
        "mtp.pre_fc_norm_embedding.weight": (1024,),
        "mtp.pre_fc_norm_hidden.weight": (1024,),
        "mtp.fc.weight": (1024, 2048),
        "mtp.norm.weight": (1024,),
    }


def check_weights(table, half):
    expected = shapes()
    require(table.keys() == expected.keys(), "mtp_inventory")
    for name, shape in expected.items():
        require(tuple(table[name].shape) == shape and table[name].dtype == half, "mtp_descriptor")
    return 2 * sum(prod(s) for s in expected.values())


def checked(logits, hidden, positions, half):
    require(logits.dtype == hidden.dtype == half and tuple(logits.shape) == (1, VOCAB)
            and tuple(hidden.shape) == (1, positions, 1024), "target_descriptor")


def dimensions(k, rows):
    groups = 8 if rows >= 4096 else 4
    require(k > 64 and k % 128 == 0 and k < 16 * rows and rows % (groups * 4) == 0, "gemv_dispatch")
    return groups


def fork(entry):
    other = copy(entry)
    require(other is not entry, "cache_copy")
    if hasattr(entry, "cache"):
        require(entry.lengths is None and entry.left_padding is None and len(entry.cache) == 2, "padded_cache")
        other.cache = list(entry.cache)
    else:
        other.keys, other.values = entry.keys[:], entry.values[:]
        require(other.keys is not entry.keys and other.values is not entry.values, "shared_kv_descriptor")
    return other


def active(cache, offset):
    require(type(offset) is int and offset > 0 and len(cache) == 24, "target_offset")
    tensors = []
    for i, item in enumerate(cache):
        if i % 4 == 3:
            require(getattr(item, "offset", None) == offset and type(item.offset) is int, "kv_offset")
            for value in (item.keys, item.values):
                require(value is not None and tuple(value.shape[:2]) == (1, 2) and len(value.shape) == 4
                        and value.shape[2] >= offset and value.shape[3] == 256, "kv_extent")
                tensors.append(value[:, :, :offset, :])
        else:
            require(hasattr(item, "cache") and len(item.cache) == 2 and item.left_padding is None
                    and item.lengths is None, "linear_cache")
            conv, delta = item.cache
            require(conv is not None and delta is not None and tuple(conv.shape) == (1, 3, 6144)
                    and tuple(delta.shape) == (1, 16, 128, 128), "linear_extent")
            tensors.extend((conv, delta))
    return tensors


def compare(left, right, offset, exact, evaluate=None):
    before, after = active(left, offset), active(right, offset)
    if evaluate is not None:
        evaluate(before, after)
    for a, b in zip(before, after, strict=True):
        require(a.shape == b.shape and a.dtype == b.dtype and exact(a, b), "active_cache_drift")
    return len(before)


def bits(a, b):
    import numpy as np

    x, y = np.asarray(a), np.asarray(b)
    return (x.dtype == y.dtype and x.shape == y.shape and np.isfinite(x).all()
            and x.tobytes() == y.tobytes())
