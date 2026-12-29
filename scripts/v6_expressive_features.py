import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.listener_reference import pool
from adaptive_s2s.speaker_stream import TAPS
from adaptive_s2s.speaker_views import project
from scripts import v6_tone_listen as listen


PLAN = Path(__file__).resolve().parents[1] / "experiments/encoder_v6/expressive_capture_plan.json"
SPEC = json.loads(PLAN.read_bytes())
ARMS = tuple(SPEC["listeners"]["arms"])
CLOCK = SPEC["precision"]
LIMITS = SPEC["parity"]
WIDTHS = {"small": 320, "wide_delta": 320, "early": 1024, "middle": 1024, "final": 1024}


def ticks(samples):
    if type(samples) is not int or not 0 < samples <= CLOCK["tick"] * CLOCK["maximum_ticks"]:
        raise ValueError("Recording outside the registered length budget")
    return (samples + CLOCK["tick"] - 1) // CLOCK["tick"]


def requires_stream(samples, allow_batch):
    return ticks(samples) > CLOCK["batch_ticks"] or not allow_batch


def module_digest(module):
    if module.training:
        raise ValueError("Expected an evaluation model")
    state = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        if tensor.device.type != "cpu":
            raise ValueError("Expected CPU weights")
        state.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        state.update(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy())
    return state.hexdigest()


def identity(readers):
    small = readers["small"].model
    pair = readers["pair"].model
    if (
        tuple(readers[k].arm for k in ARMS) != ("small", "pair")
        or pair.widths != WIDTHS
        or tuple(pair.reader.names) != tuple(WIDTHS)
        or tuple(pair.reader.layers) != (8, 16, 24)
        or tuple(pair.wave.context.layers) != (8, 16, 24)
        or small.names != ("small",) * 5
        or small.anchor.cfg.width != WIDTHS["small"]
    ):
        raise ValueError("Incompatible frozen voice readers")
    anchor = module_digest(small.anchor)
    if pair.anchor.anchor.cfg != small.anchor.cfg or module_digest(pair.anchor.anchor) != anchor:
        raise ValueError("Different small anchor weights or configuration")
    spec = {
        "anchor": anchor,
        "dual": module_digest(pair.anchor),
        "wave": module_digest(pair.wave),
    }
    for arm, head in (("small", small), ("pair", pair.reader)):
        if len(head.heads) != 3 or set(head.bases) != set(head.names):
            raise ValueError("Incomplete registered readouts")
        bases = {}
        for name, basis in head.bases.items():
            bases[name] = [
                [str(a.dtype), a.shape, hashlib.sha256(np.ascontiguousarray(a)).hexdigest()]
                for a in basis
            ]
        spec[arm] = {
            "names": head.names,
            "power": float(head.power),
            "heads": [(module_digest(net), float(scale)) for net, scale in head.heads],
            "projections": bases,
        }
    return hashlib.sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest()


def load():
    from inkling_duplex.tone_router import AFFECT_LABELS
    from scripts import v6_expressive_pairs as pairs

    if tuple(pairs.SPEC["evaluation"]["zero_shot"]["logits"]) != tuple(AFFECT_LABELS):
        raise ValueError("Unexpected listener output order")
    if listen.SAMPLES != CLOCK["tick"] or TAPS != ("early", "middle", "final"):
        raise ValueError("Changed listener clock or tap order")
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    readers = {arm: listen.load(arm) for arm in ARMS}
    return readers, identity(readers)


@dataclass(frozen=True, slots=True)
class View:
    logits: np.ndarray
    pooled: np.ndarray
    projection: np.ndarray

    def __post_init__(self):
        for value in (self.logits, self.pooled, self.projection):
            if value.ndim != 1 or value.dtype != np.float32 or not value.size or not np.isfinite(value).all():
                raise ValueError("Invalid frozen listener output")
        if self.logits.shape != (8,) or self.pooled.size not in (640, 2048):
            raise ValueError("Unexpected output shape")


def vector(head, pooled):
    projected = {
        name: project(basis, pooled[name][None], head.power)[0]
        for name, basis in head.bases.items()
    }
    return np.concatenate([projected[key] for key in head.names])


def classify(head, pooled, key):
    projected = vector(head, pooled)
    current = torch.from_numpy(projected)[None]
    empty = torch.zeros_like(current)
    logits = torch.cat([net(current, empty)[0] * scale for net, scale in head.heads])
    return View(listen._mean(logits.numpy())[0], pooled[key], projected)


@torch.inference_mode()
def batch(readers, pcm):
    from adaptive_s2s.causal_prosody import extract_causal_frames

    x = listen._pcm(pcm)
    n = ticks(len(x))
    if n > CLOCK["batch_ticks"]:
        raise ValueError("Whole-record limit exceeded")
    if len(x) % listen.SAMPLES:
        x = np.pad(x, (0, n * listen.SAMPLES - len(x)))
    model = readers["pair"].model
    frames = extract_causal_frames(x)[0]
    encoded, _ = model.anchor.encode(torch.from_numpy(frames)[None])
    if encoded.shape != (1, n, 640):
        raise ValueError("Mismatched anchor clock")
    hidden = encoded[0].numpy()
    states = {"small": hidden[:, :320], "wide_delta": hidden[:, 320:]}
    latent, _ = model.wave.stem.features(torch.from_numpy(x)[None])
    for name, tap in zip(TAPS, model.wave.context(latent), strict=True):
        if tap.shape != (1, 4 * n, 1024):
            raise ValueError("Mismatched waveform clock")
        states[name] = tap[0].numpy()
    pooled = {name: pool(values, np.array([len(values)]))[0] for name, values in states.items()}
    return {
        "small": classify(readers["small"].model, pooled, "small"),
        "pair": classify(model.reader, pooled, "final"),
    }


class Observation:
    def __init__(self, reader):
        self.turn = reader.model.stream()

    def stream(self):
        return listen.Turn(self.turn)


@torch.inference_mode()
def stream(reader, pcm):
    ticks(len(pcm))
    observed = Observation(reader)
    logits = listen.read(observed, pcm)[0]
    turn = observed.turn
    if reader.arm == "small":
        pooled = turn.moments.pooled()
        projection = vector(reader.model, {"small": pooled})
    else:
        pooled = turn.moments["final"].pooled()
        projection = turn.vector()
    return View(logits, pooled, projection)


def predict(readers, pcm, allow_batch):
    if requires_stream(len(pcm), allow_batch):
        return {arm: stream(readers[arm], pcm) for arm in ARMS}
    return batch(readers, pcm)


def errors(candidate, streamed, reference):
    if reference.shape != (8,) or reference.dtype != np.float32 or not np.isfinite(reference).all():
        raise ValueError("Invalid registered reference")
    if candidate.pooled.shape != streamed.pooled.shape or candidate.projection.shape != streamed.projection.shape:
        raise ValueError("Mismatched parity views")
    return {
        "batch_max_abs_logit": float(np.max(np.abs(candidate.logits - reference))),
        "stream_max_abs_logit": float(np.max(np.abs(candidate.logits - streamed.logits))),
        "stream_max_projection_mae": float(np.mean(np.abs(candidate.projection - streamed.projection))),
        "stream_max_feature_mae": float(np.mean(np.abs(candidate.pooled - streamed.pooled))),
        "top_choice_identical": bool(candidate.logits.argmax() == streamed.logits.argmax() == reference.argmax()),
    }


def accept(differences):
    bounds = ("batch_max_abs_logit", "stream_max_abs_logit", "stream_max_projection_mae", "stream_max_feature_mae")
    if set(differences) != {*bounds, "top_choice_identical"} or type(differences["top_choice_identical"]) is not bool:
        raise ValueError("Incomplete parity checks")
    if any(type(differences[k]) is not float or not np.isfinite(differences[k]) or differences[k] < 0 for k in bounds):
        raise ValueError("Invalid parity discrepancy")
    return differences["top_choice_identical"] and all(differences[k] <= LIMITS[k] for k in bounds)


def compare(readers, pcm):
    candidate = batch(readers, pcm)
    return {
        arm: errors(candidate[arm], stream(readers[arm], pcm), listen.batch_reference(readers[arm], pcm)[0])
        for arm in ARMS
    }
