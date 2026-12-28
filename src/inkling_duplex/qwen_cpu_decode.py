from __future__ import annotations

import asyncio
import platform
import sys
from contextlib import contextmanager
from threading import current_thread

import torch
from torch.overrides import TorchFunctionMode


def _owner():
    try:
        task = asyncio.current_task()
    except RuntimeError:
        task = None
    return current_thread(), task


def _half(x, shape):
    return (
        type(x) is torch.Tensor and x.device.type == "cpu" and x.dtype == torch.float16
        and x.layout == torch.strided and tuple(x.shape) == shape
    )


def _weights(lm):
    if (
        sys.platform != "darwin" or platform.machine() != "arm64" or torch.__version__.split("+")[0] != "2.16.0"
        or type(lm).__module__ != "transformers.models.qwen3_5.modeling_qwen3_5"
        or type(lm).__name__ != "Qwen3_5ForCausalLM" or lm.training
    ):
        return {}
    from transformers import __version__

    if __version__ != "5.27.1" or len(lm.model.layers) != 24 or lm.config.hidden_size != 1024:
        return {}
    weights = {}
    for index, layer in enumerate(lm.model.layers):
        if layer.block_type != "linear_attention":
            continue
        module = layer.linear_attn.conv1d
        weight = module.weight
        if (
            type(weight) is not torch.nn.Parameter or weight.device.type != "cpu"
            or weight.dtype != torch.float16 or weight.requires_grad or weight.shape != (6144, 1, 4)
            or not weight.is_contiguous() or module.groups != 6144 or module.bias is not None
        ):
            return {}
        weights[index] = weight
    return weights if len(weights) == 18 else {}


def _columns(x, weight):
    w = weight[:, 0].unsqueeze(-1)
    left = torch.bmm(x[0, :, :4].contiguous().unsqueeze(1), w)
    right = torch.bmm(x[0, :, 1:].contiguous().unsqueeze(1), w)
    return torch.cat((left, right), dim=2).view(1, 6144, 2)


class _Columns(TorchFunctionMode):
    def __init__(self, states):
        super().__init__()
        self.states = states
        self.joined = self.expected = None
        self.updates = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        if func is torch.cat and len(args) == 1 and kwargs == {"dim": -1}:
            result = func(*args, **kwargs)
            items = args[0]
            if isinstance(items, (tuple, list)) and len(items) == 2 and id(items[0]) in self.states:
                if _half(items[0], (1, 6144, 4)) and _half(items[1], (1, 6144, 1)):
                    self.joined = result
                    self.expected = self.states[id(items[0])]
            return result
        if func is torch.conv1d and len(args) == 3 and args[0] is self.joined and self.joined is not None:
            x, w, bias = args
            self.joined = None
            if (
                bias is None and kwargs == {"padding": 0, "groups": 6144}
                and _half(x, (1, 6144, 5)) and _half(w, (6144, 1, 4))
                and w.is_contiguous() and w.data_ptr() == self.expected.data_ptr()
            ):
                answer = _columns(x, w)
                self.updates += 1
                return answer
        return func(*args, **kwargs)


class _Decoder:
    def __init__(self, lm):
        self._lm = lm
        self._owner = _owner()
        self._weights = _weights(lm)
        self._cache = None
        self.updates = 0

    def get_input_embeddings(self):
        return self._lm.get_input_embeddings()

    def get_output_embeddings(self):
        return self._lm.get_output_embeddings()

    def model(self, *args, **kwargs):
        body = self._lm.model
        if (
            not self._weights or self._owner != _owner() or args
            or kwargs.keys() != {"inputs_embeds", "use_cache", "cache"}
            or kwargs["use_cache"] is not True or self._lm.training or torch.is_grad_enabled()
            or torch.is_autocast_enabled("cpu") or torch.get_num_threads() != 1
            or torch.compiler.is_compiling() or torch.overrides._get_current_function_mode() is not None
        ):
            return body(*args, **kwargs)
        x, cache = kwargs["inputs_embeds"], kwargs["cache"]
        if cache is None:
            self._cache = None
            result = body(**kwargs)
            if type(x) is torch.Tensor and x.ndim == 3 and x.size(1) > 1 and _half(x, (1, x.size(1), 1024)):
                self._cache = getattr(result, "cache", None)
            return result
        if cache is not self._cache or not _half(x, (1, 1, 1024)):
            return body(**kwargs)
        states = {}
        for index, weight in self._weights.items():
            layer = cache.layers[index]
            if getattr(layer, "record_past", True):
                return body(**kwargs)
            state = layer.conv_states.get(0)
            if not _half(state, (1, 6144, 4)):
                return body(**kwargs)
            states[id(state)] = weight
        try:
            with _Columns(states) as mode:
                result = body(**kwargs)
        except BaseException:
            self._cache = None
            raise
        self.updates += mode.updates
        return result

    def close(self):
        self._weights.clear()
        self._cache = None
        self._owner = None


@contextmanager
def cached_cpu(lm):
    decoder = _Decoder(lm)
    try:
        yield decoder
    finally:
        decoder.close()
