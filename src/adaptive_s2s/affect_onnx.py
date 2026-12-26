from pathlib import Path

import numpy as np
import torch

from .streaming_affect import EncoderConfig, StreamingAffect


class OnnxTicks:
    def __init__(self, path: Path, readout: dict):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.engine = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.cfg = EncoderConfig(**readout["config"])
        self.layered = readout.get("layered_cache", False)
        if self.layered:
            self.keys = [f"{kind}_{layer}" for kind in ("keys", "values") for layer in range(self.cfg.layers)]
        with torch.device("meta"):
            template = StreamingAffect(self.cfg)
        for key in ("pool", "head", "listener"):
            module = getattr(template, key)
            module.load_state_dict(readout[key], assign=True)
            setattr(self, key, module.requires_grad_(False).eval())

    def eval(self):
        return self

    def initial(self):
        c = self.cfg
        shape = (c.layers, 1, c.heads, 0, c.width // c.heads)
        if self.layered:
            return (np.zeros((c.layers, 1, c.width, c.kernel - 1), np.float32),
                    *(np.empty(shape[1:], np.float32) for _ in self.keys))
        return np.empty(shape, np.float32), np.empty(shape, np.float32), np.zeros((c.layers, 1, c.width, c.kernel - 1), np.float32)

    def encode(self, frames, state=None):
        if len(frames) != 1 or not frames.size(1) or frames.size(1) % 4:
            raise ValueError("A single stream of complete ticks is required")
        state = self.initial() if state is None else state
        output = []
        for tick in frames.split(4, dim=1):
            if self.layered:
                inputs = dict(zip(self.keys, state[1:], strict=True), frames=tick.numpy(), past=state[0])
            else:
                inputs = {"frames": tick.numpy(), "keys": state[0], "values": state[1], "past": state[2]}
            hidden, *state = self.engine.run(None, inputs)
            output.append(torch.from_numpy(hidden))
        return torch.cat(output, 1), tuple(state)


def load_bundle(path: Path):
    from .acoustic_tokens import AcousticUnits
    from .affect_runtime import AffectRuntime
    from .causal_frontend import CausalSpeechStem
    from .speaker_change import SpeakerChange

    readout = torch.load(path / "readout.pt", map_location="cpu", weights_only=True)
    units = None
    if "acoustic_units" in readout:
        units = AcousticUnits.from_bound_projection(path / "ticks.onnx", readout["acoustic_units"])
    model = OnnxTicks(path / "ticks.onnx", readout)
    change = None
    if "speaker_change" in readout:
        change = SpeakerChange.load(readout["speaker_change"], path / "ticks.onnx", model.cfg.width)
    stem = None
    if "stem" in readout:
        state = {}
        for name, value in readout["stem"].items():
            state[name] = value[0].float() * value[1] if isinstance(value, tuple) else value
        stem = CausalSpeechStem(state["projection.weight"].size(0))
        stem.load_state_dict(state)
        stem.requires_grad_(False)
    return AffectRuntime(model, readout["calibration"], stem, readout.get("rank_fusion"), units, change)
