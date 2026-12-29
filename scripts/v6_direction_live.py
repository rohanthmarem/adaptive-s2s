from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.affect_runtime import SAMPLES, BridgeTicks
from inkling_duplex import speech_direction as steering
from scripts import run_v6_direction as job
from scripts import v6_gated_stream as reader
from scripts import v6_reply_stream as stream

ps = job.ps
slots = job.slots
WIDTH = 320 + steering.WIDTH


class DirectionCheckpoint(stream.Checkpoint):
    @property
    def width(self):
        return WIDTH


class DirectionSlots:
    def __init__(self, model):
        self.model = model

    def stream(self):
        return DirectionTurn(self.model.stream())


class DirectionTurn:
    def __init__(self, source):
        self.source = source
        self.rows = []

    @torch.inference_mode()
    def push(self, pcm):
        if (
            pcm.dtype != np.float32
            or pcm.ndim != 1
            or not len(pcm)
            or len(pcm) % SAMPLES
            or not np.isfinite(pcm).all()
        ):
            raise ValueError("Expected complete finite mono float32 ticks")
        for tick in pcm.reshape(-1, SAMPLES):
            self.source.push(tick)
            self.rows.append(self.source.last_anchor())

    def bridge_ticks(self):
        if not self.rows:
            raise ValueError("No completed tick")
        scores = self.source.scores()
        if scores.shape != (3, 8):
            raise ValueError("Expected three delivery readings")
        weights = steering.posterior(scores[:, None, :])
        _, energy, quality = self.source.bridge_ticks()
        values = torch.cat((torch.stack(self.rows), weights.expand(len(self.rows), -1)), 1)
        return BridgeTicks(values, energy, quality)


def check(record, design, inputs):
    if (
        record["study"] != job.STUDY
        or record["plan"] != design
        or record["design"] != design
        or record["inputs"] != inputs
        or record["legacy_replay"]["identical"] != job.PLAN["cohort"]["test"]["clips"]
        or not 0 <= record["legacy_replay"]["error"] <= 1e-5
        or record["original"]["identical"] != record["legacy_replay"]["identical"]
        or not 0 <= record["original"]["error"] <= 1e-5
    ):
        raise ValueError("Unverified steering checkpoint")
    return inputs


def load(stamp, audio):
    receipt = ps.checked(job.PREDICTIONS, ps.committed(job.PREDICTIONS))
    design = ps.committed(slots.DESIGN)
    digest = check(receipt, design, ps.committed(slots.INPUTS))
    meta = ps.checked(slots.INPUTS, digest)
    if (
        stamp != slots.corpus.read("inputs")
        or slots.protocol() != job.PLAN
        or meta["design"] != design
        or ps.digest(slots.VALUES) != meta["payload"]["sha"]
        or any(ps.committed(Path(p)) != v for p, v in meta["source"].items())
    ):
        raise ValueError("Steering inputs changed")
    base = stream.checkpoint("small")
    if (
        base.digest != job.PLAN["ancestor_sha"]
        or base.digest != meta["parent"]
        or base.adapters["names"] != receipt["targets"]
        or base.width != 320
    ):
        raise ValueError("Unexpected speech bridge")
    with np.load(slots.VALUES, allow_pickle=False) as bank:
        center, axes = (torch.from_numpy(bank[k]) for k in ("center", "axes"))
    bridge = steering.SpeechDirection(base.bridge, center, axes)
    result = DirectionCheckpoint("direction", digest, bridge, base.adapters, base.options)
    source = DirectionSlots(reader.build("gated", reader.reader("gated"))) if audio else None
    return result, source
