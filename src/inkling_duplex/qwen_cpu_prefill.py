from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import stat
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _get_current_dispatch_mode

from .qwen_cpu_decode import _owner, cached_cpu


SHAPES = {
    (1024, 512): 12,
    (1024, 2048): 18,
    (1024, 3584): 48,
    (1024, 4096): 6,
    (1024, 6144): 18,
    (2048, 1024): 24,
    (3584, 1024): 24,
}
WORK_FLOATS = (224 + 128) * 3584 + 224 * 128 + 2048


def _digest(path):
    path = Path(path)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise ValueError("Unsafe prefill library")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class _Kernel:
    def __init__(self, path, signature):
        if _digest(path) != signature:
            raise ValueError("Prefill library changed")
        lib = ctypes.CDLL(str(Path(path).resolve(strict=True)))
        lib.d16_support.argtypes = []
        lib.d16_support.restype = ctypes.c_int
        if lib.d16_support() != 64:
            raise RuntimeError("Unsupported SME vector length or floating-point environment")
        self.forward = lib.d16_linear
        self.forward.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_size_t] * 4
        self.forward.restype = ctypes.c_int
        self.work = torch.empty(WORK_FLOATS, dtype=torch.float32, device="cpu")

    def project(self, x, wt):
        rows, depth = x.shape
        width = wt.shape[1]
        answer = x.new_empty((rows, width))
        status = self.forward(
            x.data_ptr(), wt.data_ptr(), answer.data_ptr(), self.work.data_ptr(),
            self.work.numel(), rows, depth, width,
        )
        return answer if status == 0 else None


def _approved(receipt, signature):
    raw = Path(receipt).read_bytes()
    if hashlib.sha256(raw).hexdigest() != signature:
        raise ValueError("Unverified prefill receipt")
    approval = json.loads(raw)
    if (
        approval.get("phase") != "checks" or approval.get("stage") != "verified"
        or approval.get("eligible") is not True or approval.get("torch_git") != torch.version.git_version
        or approval["probe"]["width"] != 64 or not approval["probe"]["exact"]
        or approval["probe"]["sha256"] != approval["objects"]["link"]
        or approval["isa"]["fmopa"] < 4
        or approval.get("dispatch_operator") not in ("aten.linear.default", "aten.mm.default")
    ):
        raise ValueError("Missing native preflight or parity evidence")
    kernel = _Kernel(approval["library"], approval["objects"]["link"])
    kernel.operator = approval["dispatch_operator"]
    return kernel


def _projections(model):
    if (
        sys.platform != "darwin" or platform.machine() != "arm64" or torch.__version__.split("+")[0] != "2.16.0"
        or type(model).__module__ != "transformers.models.qwen3_5.modeling_qwen3_5"
        or type(model).__name__ != "Qwen3_5ForCausalLM" or model.training
    ):
        return {}
    from transformers import __version__

    if __version__ != "5.27.1" or len(model.model.layers) != 24 or model.config.hidden_size != 1024:
        return {}
    answer = {}
    counts = dict.fromkeys(SHAPES, 0)
    for layer in model.model.layers:
        mlp = layer.mlp
        modules = [mlp.gate_proj, mlp.up_proj, mlp.down_proj]
        if layer.block_type == "linear_attention":
            linear = layer.linear_attn
            modules.extend([linear.in_proj_qkv, linear.in_proj_z, linear.out_proj])
        elif layer.block_type == "full_attention":
            attention = layer.self_attn
            modules.extend([attention.q_proj, attention.k_proj, attention.v_proj, attention.o_proj])
        else:
            return {}
        for module in modules:
            if type(module) is not torch.nn.Linear or module.training or module.bias is not None:
                return {}
            w = module.weight
            if (
                type(w) is not torch.nn.Parameter or w.requires_grad or w.device.type != "cpu"
                or w.dtype != torch.float16 or not w.is_contiguous() or w.ndim != 2
                or (w.shape[1], w.shape[0]) not in counts or w.data_ptr() in answer
            ):
                return {}
            answer[w.data_ptr()] = w
            counts[w.shape[1], w.shape[0]] += 1
    return answer if counts == SHAPES else {}


def _plain(x):
    return (
        type(x) is torch.Tensor and x.dtype == torch.float16 and x.device.type == "cpu"
        and x.layout == torch.strided and not x.is_neg() and not x.is_conj()
    )


class _Prefill(TorchDispatchMode):
    def __init__(self, kernel, weights, rows):
        super().__init__()
        self.kernel = kernel
        self.weights = weights
        self.rows = rows
        self.used = set()
        self.transpose = None
        self.operator = getattr(kernel, "operator", None)

    def _owned(self, w):
        return (
            type(w) in (torch.Tensor, torch.nn.Parameter) and w.ndim == 2
            and w.layout == torch.strided and w.device.type == "cpu" and w.dtype == torch.float16
            and not w.requires_grad and not w.is_neg() and not w.is_conj()
            and w.stride() == (w.size(1), 1) and (w.size(1), w.size(0)) in SHAPES
            and self.weights.get(w.data_ptr()) is w and w.data_ptr() not in self.used
        )

    def _project(self, x, wt):
        answer = self.kernel.project(x, wt)
        if answer is not None:
            self.used.add(wt.data_ptr())
        return answer

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if kwargs or not 2 <= self.rows <= 224 or torch.is_grad_enabled():
            return func(*args, **(kwargs or {}))
        if (
            func is torch.ops.aten.linear.default and self.operator in (None, "aten.linear.default")
            and (len(args) == 2 or len(args) == 3 and args[2] is None)
        ):
            x, w = args[:2]
            if (
                _plain(x) and self._owned(w) and x.shape == (1, self.rows, w.size(1))
                and x.stride() == (self.rows * w.size(1), w.size(1), 1)
            ):
                answer = self._project(x.view(self.rows, w.size(1)), w.t())
                if answer is not None:
                    return answer.view(1, self.rows, w.size(0))
        elif func is torch.ops.aten.t.default and self.operator in (None, "aten.mm.default"):
            result = func(*args)
            self.transpose = (result, args[0]) if self._owned(args[0]) else None
            return result
        elif func is torch.ops.aten.mm.default and len(args) == 2 and self.transpose is not None:
            view, w = self.transpose
            self.transpose = None
            x, wt = args
            if (
                wt is view and _plain(wt) and _plain(x) and self._owned(w)
                and wt.data_ptr() == w.data_ptr() and wt.shape == w.shape[::-1]
                and wt.stride() == (1, w.size(1)) and x.shape == (self.rows, w.size(1))
                and x.stride() == (w.size(1), 1)
            ):
                answer = self._project(x, wt)
                if answer is not None:
                    return answer
        return func(*args)


class _Decoder:
    def __init__(self, model, base, receipt, signature):
        self._model = model
        self._base = base
        self._owner = _owner()
        self._receipt = receipt
        self._signature = signature
        self.projections = 0

    def get_input_embeddings(self):
        return self._base.get_input_embeddings()

    def get_output_embeddings(self):
        return self._base.get_output_embeddings()

    @property
    def updates(self):
        return getattr(self._base, "updates", 0)

    def model(self, *args, **kwargs):
        body = self._base.model
        if (
            self._owner != _owner() or args or kwargs.keys() != {"inputs_embeds", "use_cache", "cache"}
            or kwargs["cache"] is not None or kwargs["use_cache"] is not True
            or torch.is_grad_enabled() or torch.is_autocast_enabled("cpu") or torch.get_num_threads() != 1
            or torch.compiler.is_compiling() or torch.overrides._get_current_function_mode() is not None
            or _get_current_dispatch_mode() is not None
        ):
            return body(*args, **kwargs)
        x = kwargs["inputs_embeds"]
        if (
            not _plain(x) or not x.is_contiguous() or x.ndim != 3 or x.size(0) != 1
            or x.size(2) != 1024 or not 2 <= x.size(1) <= 224
        ):
            return body(**kwargs)
        weights = _projections(self._model)
        if not weights:
            return body(**kwargs)
        kernel = _approved(self._receipt, self._signature)
        with _Prefill(kernel, weights, x.size(1)) as mode:
            output = body(**kwargs)
        self.projections += len(mode.used)
        return output


@contextmanager
def prefill_cpu(model, receipt, signature, *, cached=False):
    with cached_cpu(model) if cached else nullcontext(model) as base:
        decoder = _Decoder(model, base, receipt, signature)
        try:
            yield decoder
        finally:
            decoder._owner = None
