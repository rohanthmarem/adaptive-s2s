from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import torch

REVISION = "35eaea9a0ed0f97592277d79208e40ab8917d1e3"
CHECKPOINT = "pytorch_model.bin"
CONFIG = "config.json"
FILES = {
    CONFIG: (1570, "36668778db09d5c64090b62d6afb66ba63057304fe456a45388066ff7dabb997"),
    CHECKPOINT: (3862391172, "5af5567729e2a4421e6ff5b488838faa6712b5933346d284dcfa9d9f36b52c65"),
}
KERNELS = (10, 3, 3, 3, 3, 2, 2)
STRIDES = (5, 2, 2, 2, 2, 2, 2)
POSITION = "encoder.pos_conv_embed.conv."
LEGACY = ("weight_g", "weight_v")
MODERN = ("parametrizations.weight.original0", "parametrizations.weight.original1")


def validate_config(config):
    expected = {
        "architectures": ["Wav2Vec2ForPreTraining"],
        "model_type": "wav2vec2",
        "conv_dim": [512] * 7,
        "conv_kernel": list(KERNELS),
        "conv_stride": list(STRIDES),
        "conv_bias": True,
        "feat_extract_norm": "layer",
        "feat_extract_activation": "gelu",
        "num_feat_extract_layers": 7,
        "hidden_size": 1280,
        "intermediate_size": 5120,
        "num_attention_heads": 16,
        "num_hidden_layers": 48,
        "num_conv_pos_embeddings": 128,
        "num_conv_pos_embedding_groups": 16,
        "do_stable_layer_norm": True,
        "layer_norm_eps": 1e-5,
        "hidden_act": "gelu",
        "torch_dtype": "float32",
    }
    for key, value in expected.items():
        if type(config.get(key)) is not type(value) or config[key] != value:
            raise ValueError(f"Incompatible XLS-R configuration at {key}")


def verify_file(path, size, sha):
    path = Path(path)
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Wrong size for {path.name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
            raise ValueError(f"Wrong hash for {path.name}")


def read_checkpoint(directory):
    directory = Path(directory)
    config = directory / CONFIG
    verify_file(config, *FILES[CONFIG])
    validate_config(json.loads(config.read_bytes()))
    path = directory / CHECKPOINT
    verify_file(path, *FILES[CHECKPOINT])
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(state, Mapping) or not all(isinstance(k, str) for k in state):
        raise ValueError("Expected an XLS-R pretraining state dictionary")
    root = "wav2vec2."
    if not any(k.startswith(root) for k in state) or any(
        k.startswith(("feature_extractor.", "feature_projection.", "encoder.")) for k in state
    ):
        raise ValueError("Missing or ambiguous XLS-R backbone")
    return {k[len(root) :]: v for k, v in state.items() if k.startswith(root)}


def checked(state, key, shape):
    value = state.get(key)
    if (
        not isinstance(value, torch.Tensor)
        or value.shape != shape
        or value.dtype != torch.float32
        or value.layout != torch.strided
        or value.device.type != "cpu"
        or not value.isfinite().all()
    ):
        raise ValueError(f"Invalid XLS-R weight {key}")
    return value.detach()


def positional_keys(state):
    names = {key[len(POSITION) :] for key in state if key.startswith(POSITION)} - {"bias"}
    for pair in (LEGACY, MODERN):
        if names == set(pair):
            return tuple(POSITION + k for k in pair)
    raise ValueError("Missing or ambiguous XLS-R positional weight normalization")


def position_weight(state, shape):
    gain, direction = positional_keys(state)
    g = checked(state, gain, (1, 1, shape.kernel))
    v = checked(state, direction, (shape.width, shape.width // shape.groups, shape.kernel))
    norm = torch.norm_except_dim(v, 2, 2)
    if not (norm > 0).all() or not norm.isfinite().all():
        raise ValueError("Invalid positional weight norm")
    result = v * (g / norm)
    if not result.isfinite().all():
        raise ValueError("Nonfinite XLS-R positional weights")
    return result


def context_names(depth):
    layers = {
        "norm": "layer_norm",
        "ff_norm": "final_layer_norm",
        "inner": "feed_forward.intermediate_dense",
        "outer": "feed_forward.output_dense",
        **{op: f"attention.{op}_proj" for op in ("q", "k", "v", "out")},
    }
    modules = {
        "norm": "feature_projection.layer_norm",
        "project": "feature_projection.projection",
        **{
            f"blocks.{i}.{local}": f"encoder.layers.{i}.{source}"
            for i in range(depth)
            for local, source in layers.items()
        },
    }
    return {
        "position.bias": POSITION + "bias",
        **{
            f"{key}.{kind}": f"{source}.{kind}"
            for key, source in modules.items()
            for kind in ("weight", "bias")
        },
    }
