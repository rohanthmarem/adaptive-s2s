import hashlib
import json
import re
import time

import numpy as np
import torch
from torch.nn import functional as F

from inkling_duplex import rule_reader as rule

if __package__:
    from .v6_grounded_extract import validate
else:
    from v6_grounded_extract import validate


VOCAB = 248320
BATCH = 64
SEED = 296311
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
PARAMETERS = 627203


def _check_table(table):
    if not isinstance(table, dict):
        raise ValueError("Expected a blind P44 table")
    validate(table, VOCAB)


def vocabulary(table):
    _check_table(table)
    ids = table["ids"]
    return torch.from_numpy(np.unique(ids[ids >= 0]))


def _cpu_tensor(x, dtype):
    return (
        isinstance(x, torch.Tensor)
        and x.device.type == "cpu"
        and x.layout == torch.strided
        and x.dtype == dtype
        and not x.requires_grad
    )


def compact_digest(token_ids, rows, state):
    if (
        not _cpu_tensor(token_ids, torch.int64)
        or token_ids.ndim != 1
        or not 0 < len(token_ids) < VOCAB
        or token_ids[0] < 0
        or token_ids[-1] >= VOCAB
        or not (token_ids[1:] > token_ids[:-1]).all()
        or not _cpu_tensor(rows, torch.float16)
        or rows.shape != (len(token_ids), rule.EMBED)
        or not rows.isfinite().all()
    ):
        raise ValueError("Expected sorted distinct Qwen token IDs and matching finite FP16 rows")
    if (
        not isinstance(state, dict)
        or any(type(k) is not str or not _cpu_tensor(v, torch.float32) for k, v in state.items())
        or sum(v.numel() for v in state.values()) != PARAMETERS
        or any(not v.isfinite().all() for v in state.values())
    ):
        raise ValueError("Expected the detached P44 FP32 reader state")
    digest = hashlib.sha256(f"D33:Qwen3.5-0.8B:{REVISION}:reader:{SEED}".encode())
    for name, tensor in (("ids", token_ids), ("rows", rows), *sorted(state.items())):
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)], separators=(",", ":"))
        digest.update(header.encode() + b"\0")
        digest.update(memoryview(tensor.contiguous().numpy()).cast("B"))
    return digest.hexdigest()


def _tensor(array, device):
    if not array.flags.c_contiguous or not array.flags.writeable or any(s < 0 for s in array.strides):
        array = array.copy(order="C")
    return torch.from_numpy(array).to(device)


def _turn_indices(ids, prior, current):
    masks = np.stack((prior, current), axis=1)
    sizes = masks.sum(axis=2)
    width = int(sizes.max())
    offsets = np.arange(width)
    active = offsets < sizes[..., None]
    indices = masks.argmax(axis=2)[..., None] + np.where(active, offsets, 0)
    tokens = np.take_along_axis(ids, indices.reshape(len(ids), -1), axis=1)
    return tokens.reshape(-1, width), active.reshape(-1, width)


class FastRule:
    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, token_ids, rows, state, *, expected_sha256, device="cpu"):
        start = time.perf_counter_ns()
        if type(expected_sha256) is not str or not re.fullmatch("[0-9a-f]{64}", expected_sha256):
            raise ValueError("Expected an independently pinned compact SHA-256")
        if compact_digest(token_ids, rows, state) != expected_sha256:
            raise ValueError("Compact P44 identity mismatch")
        destination = torch.device(device)
        if destination.type not in {"cpu", "cuda"}:
            raise ValueError("Only explicit CPU or CUDA bindings are supported")
        self._reader = rule.RuleReader.restore(state).eval().requires_grad_(False).to(destination)
        self._ids = token_ids.contiguous().clone()
        self._rows = rows.to(destination, copy=True).contiguous()
        self._digest = expected_sha256
        lookup = np.full(VOCAB + 1, -2, dtype=np.int64)
        lookup[self._ids.numpy()] = np.arange(len(self._ids))
        lookup[-1] = -1
        self._lookup = np.frombuffer(lookup.tobytes(), dtype=np.int64)
        with torch.autocast(self.device.type, enabled=False):
            self._values = self._rows.float()
            self._energy = self._values.square().mean(dim=-1, keepdim=True) + 1e-6
            self._positions = rule._positions(rule.MAX_TOKENS, self.device)
        self._versions = self._stamp()
        self.verify()
        self.bind_ns = time.perf_counter_ns() - start

    @property
    def device(self):
        return self._rows.device

    @property
    def sha256(self):
        return self._digest

    @property
    def storage_bytes(self):
        return {
            "token_ids": self._ids.nbytes,
            "embedding_fp16": self._rows.nbytes,
            "embedding_fp32": self._values.nbytes,
            "rms_energy": self._energy.nbytes,
            "positions": self._positions.nbytes,
            "lookup": self._lookup.nbytes,
            "reader": sum(p.nbytes for p in self._reader.parameters()),
        }

    def _stamp(self):
        caches = (self._ids, self._rows, self._values, self._energy, self._positions)
        return id(self._lookup), tuple(
            (id(t), t._version, t.requires_grad, t.grad is not None)
            for t in (*caches, *self._reader.parameters())
        )

    def _guard(self):
        if self._stamp() != self._versions or any(
            module.training or module._forward_hooks or module._forward_pre_hooks
            for module in self._reader.modules()
        ):
            raise ValueError("Frozen rule reader or embedding cache changed")

    def verify(self):
        self._guard()
        if compact_digest(self._ids, self._rows.cpu(), self._reader.export()) != self._digest:
            raise ValueError("Compact P44 identity changed")
        with torch.autocast(self.device.type, enabled=False):
            if (
                not torch.equal(self._rows.float(), self._values)
                or not torch.equal(self._energy, self._values.square().mean(-1, keepdim=True) + 1e-6)
                or not torch.equal(self._positions, rule._positions(rule.MAX_TOKENS, self.device))
            ):
                raise ValueError("Derived P44 cache mismatch")
        return self._digest

    def to(self, device):
        self.verify()
        return FastRule(
            self._ids, self._rows.cpu(), self._reader.export(),
            expected_sha256=self._digest, device=device,
        )

    def covers_exactly(self, table):
        return torch.equal(self._ids, vocabulary(table))

    def _remap(self, table):
        _check_table(table)
        ids = self._lookup[table["ids"]]
        if ids.min() < -1:
            raise ValueError("Token outside the verified compact vocabulary")
        return ids

    def _gather(self, ids, prior, current):
        tokens, active = _turn_indices(ids, prior, current)
        index = _tensor(tokens, self.device)
        values = F.embedding(index, self._values)
        energy = F.embedding(index, self._energy)
        values.mul_(torch.rsqrt(energy))
        return values, _tensor(active, self.device)

    def _read(self, values, active, cue):
        reader = self._reader
        x = reader.project(values) + self._positions[:values.shape[1]]
        for block in reader.blocks:
            x = block(x, active)
        old, new = reader.norm(x).unflatten(0, (len(cue), 2)).unbind(dim=1)
        first, last = active.unflatten(0, (len(cue), 2)).unbind(dim=1)
        query = reader.query.index_select(0, cue)
        history = rule._read(old, first, query, reader.value[0]) + reader.bias[0]
        latest = rule._read(new, last, reader.query[3], reader.value[0]) + reader.bias[1]
        switch = rule._read(new, last, reader.query[4], reader.value[1]) + reader.bias[2]
        logits = torch.lerp(history, latest, switch.sigmoid())
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite compact rule reader output")
        return logits

    @torch.inference_mode()
    def _run(self, table, eager, marks=None):
        self._guard()
        ids = self._remap(table)
        if marks is not None:
            marks["mapped"] = time.perf_counter_ns()
        outputs = []
        with torch.autocast(self.device.type, enabled=False):
            for start in range(0, len(ids), BATCH):
                sl = slice(start, start + BATCH)
                prior, current = table["prior"][sl], table["current"][sl]
                cue = _tensor(table["cue"][sl], self.device)
                if eager:
                    args = tuple(_tensor(x, self.device) for x in (ids[sl], prior, current))
                    if marks is not None:
                        marks["ready"] = time.perf_counter_ns()
                    scores = self._reader(self._rows, *args, cue)
                else:
                    values, active = self._gather(ids[sl], prior, current)
                    if marks is not None:
                        marks["ready"] = time.perf_counter_ns()
                    scores = self._read(values, active, cue)
                outputs.append(scores)
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)

    def eager(self, table):
        return self._run(table, True)

    def __call__(self, table):
        return self._run(table, False)
