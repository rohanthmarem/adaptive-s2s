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
        return np.empty(shape, np.float32), np.empty(shape, np.float32), np.zeros((c.layers, 1, c.width, c.kernel - 1), np.float32)

    def encode(self, frames, state=None):
        if len(frames) != 1 or not frames.size(1) or frames.size(1) % 4:
            raise ValueError("A single stream of complete ticks is required")
        keys, values, past = self.initial() if state is None else state
        output = []
        for tick in frames.split(4, dim=1):
            hidden, keys, values, past = self.engine.run(None, {
                "frames": tick.numpy(), "keys": keys, "values": values, "past": past,
            })
            output.append(torch.from_numpy(hidden))
        return torch.cat(output, 1), (keys, values, past)


def load_bundle(path: Path):
    from .affect_runtime import AffectRuntime
    from .causal_frontend import CausalSpeechStem

    readout = torch.load(path / "readout.pt", map_location="cpu", weights_only=True)
    model = OnnxTicks(path / "ticks.onnx", readout)
    stem = None
    if "stem" in readout:
        state = {}
        for name, value in readout["stem"].items():
            state[name] = value[0].float() * value[1] if isinstance(value, tuple) else value
        stem = CausalSpeechStem(state["projection.weight"].size(0))
        stem.load_state_dict(state)
        stem.requires_grad_(False)
    return AffectRuntime(model, readout["calibration"], stem, readout.get("rank_fusion"))
