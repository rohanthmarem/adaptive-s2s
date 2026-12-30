from __future__ import annotations

import torch

from scripts import v6_crosswave_export as export
from scripts import v6_crosswave_pool as pool
from scripts import v6_crosswave_precision as numeric

ROWS = 1024


class FixedRows(numeric.Packed):
    def forward(self, x):
        if (
            x.ndim not in (2, 3)
            or x.shape[-1] != self.width
            or x.dtype != torch.float64
            or x.requires_grad
            or self.training
        ):
            raise ValueError("Expected a frozen double projection of frames")
        rows = x.numel() // self.width
        if not 1 <= rows <= ROWS:
            raise ValueError("Frame batch exceeds the registered matrix size")
        aligned = x.new_zeros((ROWS, self.width))
        aligned[:rows].copy_(x.reshape(rows, self.width))
        result = super().forward(aligned)
        valid = result if rows == ROWS else result[:rows].clone()
        return valid.view(*x.shape[:-1], -1)


def context(core, product=None):
    core.project = FixedRows(core.project, product, keep_weight=True)
    for block in core.blocks:
        for name in block.projections:
            setattr(block, name, FixedRows(getattr(block, name), product))
    return numeric.Interface(core).eval()


class Engine(numeric.Engine):
    def _check(self):
        super()._check()
        if pool.MAX_FRAMES != ROWS or any(
            type(m) is not FixedRows or m.width % 8 or m.scale.shape[1] % 8
            for model in self.models.values()
            for m in model.modules()
            if isinstance(m, numeric.Packed)
        ):
            raise ValueError("Mixed projection paths in fixed-row export")


@torch.no_grad()
def _engine(base, adapter, digest):
    models = export._models(base, adapter, digest)
    packed = {
        key: context(core.to("cuda:0", dtype=torch.float64))
        for key, core in models.items()
    }
    return Engine(packed, guard=export._guard)


def prepare(base, adapter, digest, prior):
    export._configure()
    record = export._identity(digest)
    record["runtime"] = export._runtime()
    args = (base, adapter, digest)
    references = export._fresh_oracle(*args)
    first = _engine(*args)
    probes = {
        str(seed): export.compare(references[seed], first, export.packet(seed))
        for seed in export.SEEDS
    }
    del first, references
    engine = _engine(*args)
    for seed in export.SEEDS:
        export._reload(probes[str(seed)], engine, export.packet(seed))
    record["probes"] = probes
    export.verify(record, digest, prior=prior)
    return record, engine
