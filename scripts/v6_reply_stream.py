import json
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path

import numpy as np

from scripts import v6_reply as reply

corpus = reply.corpus
data = reply.data
ps = reply.ps
DESIGN = corpus.DESIGN.with_name("reply_stream_plan.json")
PLAN = json.loads(DESIGN.read_bytes())
ROOT = corpus.ROOT / "native"
TICK = PLAN["frames"]["block_samples"]


@dataclass(frozen=True)
class Runtime:
    model: object
    stem: None = None

    def stream(self):
        from adaptive_s2s.affect_runtime import AffectStream

        return AffectStream(self)


def encoder(name, stamp):
    if name == "small":
        from scripts.v6_detroit_cache import restore

        model, sha = restore(name)
        if sha != stamp["encoders"][name]:
            raise ValueError("Small speech checkpoint changed")
    elif name == "ordered":
        from scripts import v6_resolution_slots as bank

        record = ps.checked(bank.LOCK, ps.committed(bank.LOCK))
        if record["metadata"] != bank.metadata(stamp):
            raise ValueError("Ordered speech checkpoint changed")
        model = bank.seal.load_encoder(name)
    else:
        raise ValueError("Unknown speech encoder")
    return Runtime(model.eval().requires_grad_(False))


def slots(ticks, samples, width):
    import torch

    n = samples // TICK
    if (
        n < 1
        or ticks.hidden.shape != (n, width)
        or ticks.energy.shape != (n,)
        or ticks.quality.shape != (n,)
    ):
        raise ValueError("Audio ticks disagree with the sample clock")
    h, energy, quality = arrays = [
        v.detach().cpu().numpy() for v in (ticks.hidden, ticks.energy, ticks.quality)
    ]
    if any(a.dtype != np.float32 or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Expected finite float32 speech features")
    return torch.from_numpy(
        data.pack(h, {"length": np.array([n]), "energy": energy, "quality": quality})
    )


def group(runtime, wave, width):
    reply.validate_wave(wave)
    stream = runtime.stream()
    stop = len(wave) // TICK * TICK
    start = 0
    for n in cycle(PLAN["frames"]["stream_ticks_per_push"]):
        end = min(stop, start + n * TICK)
        stream.push(wave[start:end])
        start = end
        if end == stop:
            break
    return slots(stream.bridge_ticks(), len(wave), width)


def aligned(actual, expected):
    value = actual.detach().cpu().numpy()[0]
    size = len(value)
    if (
        not size
        or value.shape != expected[:size].shape
        or np.any(expected[size:] != 0)
        or value.dtype != np.float32
        or expected.dtype != np.float32
    ):
        raise ValueError("Incorrect number of packed audio slots")
    error = float(np.max(np.abs(value - expected[:size])))
    if not error <= PLAN["frames"]["max_abs"]:
        raise ValueError(f"Acoustic slot drift {error}")
    return error


def prompt_ids(ids, original):
    import torch

    pad = reply.PLAN["frozen"]["pad"]
    if (
        not ids
        or pad in ids
        or not np.array_equal(original[: len(ids)], ids)
        or not np.all(original[len(ids) :] == pad)
    ):
        raise ValueError("Generation prompt changed")
    return torch.tensor([ids])


def verified():
    ps.committed(DESIGN)
    stamp = corpus.read("inputs")
    if (
        stamp["dependencies"] != data.dependencies()
        or stamp["tokenizer"] != data.qd.vocabulary_pins()
        or any(reply.PLAN["frozen"][k] != data.qd.CFG[k] for k in ("model", "revision"))
    ):
        raise ValueError("Changed vocabulary, language or speech features")
    return stamp


def language(stamp):
    render, _, stops = data.tokenizer()
    if stops != stamp["stops"]:
        raise ValueError("Generation stop changed")
    return render, render.args[0], stops


@dataclass(frozen=True)
class Checkpoint:
    name: str
    digest: str
    bridge: object
    adapters: dict
    options: dict

    @property
    def width(self):
        return PLAN["models"][self.name]["width"]

    def connect(self, model, backend):
        if backend == "torch":
            from inkling_duplex.reply_lora import ReplyAdapters

            adapter = ReplyAdapters(model, self.options)
            adapter.load_export(self.adapters)
            return adapter.eval().connected(model)
        if backend in {"mlx", "folded"}:
            from inkling_duplex.apple_reply_adapter import connected

            return connected(
                model.backbone, self.adapters, self.options, folded=backend == "folded"
            )
        raise ValueError("Unknown adapter backend")


def checkpoint(name):
    import torch

    from inkling_duplex.timed_bridge import TimedBridge
    from scripts import run_v6_reply_lora as prior

    target = PLAN["models"][name]
    lock = DESIGN.with_name(target["source"])
    record = ps.checked(lock, ps.committed(lock))
    ps.committed(prior.DESIGN)
    if name == "small":
        if record != prior.read(name):
            raise ValueError("Incorrect small reply receipt")
        folder = prior.result(name, record["job"])
    else:
        from scripts import run_v6_resolution_reply as study

        if (
            record["study"] != study.STUDY
            or record["plan"] != ps.committed(study.slots.DESIGN)
            or record["inputs"] != ps.committed(study.slots.LOCK)
        ):
            raise ValueError("Incorrect ordered reply receipt")
        folder = study.folder(record["job"])
    path = folder / (target["arm"] + ".pt")
    digest = record["outputs"][path.name]
    if record["job"] != target["job"] or ps.digest(path) != digest:
        raise ValueError("Decoder checkpoint changed")
    state = torch.load(path, map_location="cpu", weights_only=True)
    bridge = TimedBridge.restore(state["bridge"]).eval().requires_grad_(False)
    if bridge.cfg.width != target["width"] + 4 or len(state["adapters"]["names"]) != 96:
        raise ValueError("Incompatible reply adapter")
    return Checkpoint(name, digest, bridge, state["adapters"], prior.PLAN["train"])


def engine(backend):
    if backend not in PLAN["generation"]["modes"]:
        raise ValueError("Unknown language runtime")
    return "torch" if backend == "torch" else "mlx"


def lease(backend):
    from scripts.local_gpu import acquire_gpu

    return acquire_gpu("v6 current speech adapter") if engine(backend) == "mlx" else nullcontext()


def validation_inputs(stamp, name):
    original = stamp["inputs"]["val"]
    folder = corpus.ROOT / "inputs"

    def load(key):
        info = original["data"][key]
        return data.audio.load(folder / info["file"], info["sha"])

    if name == "small":
        fields = load(name)
    else:
        from scripts import v6_resolution_slots as bank

        info = ps.checked(bank.LOCK, ps.committed(bank.LOCK))["parts"]["val"][name]
        fields = data.audio.load(bank.path("val", name), info["sha"])
    panel = corpus.panels()["val"]
    if corpus.fingerprint(panel) != original["order"] or len(panel["clips"]) != 50:
        raise ValueError("Validation inventory changed")
    return panel["clips"], fields["small"], load("language")


def validation(name, runtime, render, stamp):
    import hashlib

    output = []
    hashes = []
    clips, stored, prompts = validation_inputs(stamp, name)
    for i, row in enumerate(clips):
        wave = data.load_clip(Path(row["audio_path"]))
        hashes.append(hashlib.sha256(wave.tobytes()).hexdigest())
        values = group(runtime, wave, PLAN["models"][name]["width"])
        error = aligned(values, stored[i])
        ids = {}
        for mode in ("audio", "text"):
            count = values.shape[1] if mode == "audio" else 0
            seq = render(
                system_prompt=row["system_prompt"],
                history=row["history"],
                user_text=row["script_text"],
                num_audio_tokens=count,
            )
            ids[mode] = prompt_ids(seq, prompts[mode][i])
        output.append((ids, values, error))
    if corpus.fingerprint(hashes) != stamp["inputs"]["val"]["pcm_order"]:
        raise ValueError("Validation waveform order changed")
    return output
