from dataclasses import replace

import torch

from inkling_duplex.context_bridge import Correction
from inkling_duplex.timed_bridge import TimedBridge
from scripts import run_v6_context_reply as job
from scripts import v6_reply_stream as stream

slots = job.slots
ps = job.ps
ARM = "wide"
WIDTH = slots.WIDTH


class NativeCorrection(Correction):
    @property
    def cfg(self):
        return replace(self.anchor.cfg, width=WIDTH + 4)


class ContextCheckpoint(stream.Checkpoint):
    @property
    def width(self):
        return WIDTH


def check(path, receipt, plan, inputs):
    if (
        path.name != f"{ARM}.pt"
        or receipt["study"] != job.STUDY
        or receipt["plan"] != plan
        or receipt["design"] != plan
        or receipt["inputs"] != inputs
        or receipt["outputs"].get(path.name) != ps.digest(path)
    ):
        raise ValueError("Unverified speech-conditioned reply checkpoint")
    return receipt["outputs"][path.name]


def checkpoint(bridge, adapters, sha):
    names = adapters["names"]
    if bridge.cfg.width != WIDTH + 4 or len(names) != 96 or len(set(names)) != len(names):
        raise ValueError("Invalid context projection or adapter layout")
    return ContextCheckpoint("context", sha, bridge, adapters, job.base.PLAN["train"])


def runtime(stamp, metadata):
    original, current = slots.setup()
    if stamp != original or current != metadata:
        raise ValueError("Context checkpoint and training features disagree")
    return slots.build()


def load(stamp, audio):

    receipt = ps.checked(job.PREDICTIONS, ps.committed(job.PREDICTIONS))
    inputs = ps.committed(slots.LOCK)
    design = ps.committed(slots.DESIGN)
    if slots.design() != job.PLAN or job.PLAN["primary"] != ARM:
        raise ValueError("Mismatched context reply plan")
    path = job.folder(receipt["job"]) / f"{ARM}.pt"
    sha = check(path, receipt, design, inputs)
    state = torch.load(job.checkpoint(), map_location="cpu", weights_only=True)
    if state["adapters"]["names"] != receipt["targets"]:
        raise ValueError("Registered speech adapter mismatch")
    anchor = TimedBridge.restore(state["bridge"])
    bridge = NativeCorrection.restore(
        anchor, torch.load(path, map_location="cpu", weights_only=True)
    ).requires_grad_(False)
    weights = checkpoint(bridge, state["adapters"], sha)
    source = runtime(stamp, ps.checked(slots.LOCK, inputs)["metadata"]) if audio else None
    return weights, source
