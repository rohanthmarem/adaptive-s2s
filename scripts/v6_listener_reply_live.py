from inkling_duplex.listener_slots import ListenerSlots
from scripts import run_v6_listener_reply as job
from scripts import v6_reply_stream as stream

slots = job.slots
ps = job.ps
ARM = "compact"
WIDTH = slots.WIDTHS[ARM]


class ListenerCheckpoint(stream.Checkpoint):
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
        raise ValueError("Invalid listener projection or adapter layout")
    return ListenerCheckpoint("listener", sha, bridge, adapters, job.base.PLAN["train"])


def runtime(stamp, metadata):
    original, current, heads = slots.setup()
    if stamp != original or current != metadata:
        raise ValueError("Listener checkpoint and training features disagree")
    return ListenerSlots(slots.live.build(), heads[slots.live.ARM])


def load(stamp, audio):
    import torch

    from inkling_duplex.timed_bridge import TimedBridge

    receipt = ps.checked(job.PREDICTIONS, ps.committed(job.PREDICTIONS))
    inputs = ps.committed(slots.LOCK)
    design = ps.committed(slots.DESIGN)
    if slots.design() != job.PLAN or job.PLAN["primary"] != ARM:
        raise ValueError("Mismatched compact reply plan")
    path = job.folder(receipt["job"]) / f"{ARM}.pt"
    sha = check(path, receipt, design, inputs)
    state = torch.load(path, map_location="cpu", weights_only=True)
    bridge = TimedBridge.restore(state["bridge"]).eval().requires_grad_(False)
    weights = checkpoint(bridge, state["adapters"], sha)
    source = runtime(stamp, ps.checked(slots.LOCK, inputs)["metadata"]) if audio else None
    return weights, source
