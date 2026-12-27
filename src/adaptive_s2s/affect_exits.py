import torch
from torch import Tensor, nn

from .affect_depth import TAPS, DepthReader
from .streaming_affect import EncoderConfig, StreamingAffect

DEPTHS = (4, 8, 12)


class ExitReader(nn.Module):
    def __init__(self, model: StreamingAffect):
        super().__init__()
        if len(model.layers) != DEPTHS[-1]:
            raise ValueError("This study requires a twelve-layer encoder")
        self.encoder = DepthReader(model)
        self.pool = model.pool
        self.head = model.head
        self.listener = model.listener
        self.eval()

    def classify(self, h: Tensor, valid: Tensor) -> Tensor:
        x = self.pool(h, valid)
        return torch.stack((self.head(x), self.listener(x)), 1)

    def forward(self, frames: Tensor, valid: Tensor) -> dict[int, Tensor]:
        taps, _ = self.encoder(frames)
        last = self.classify(taps[TAPS[-1]], valid)
        with torch.random.fork_rng(
            devices=[frames.device] if frames.is_cuda else [], enabled=self.training
        ):
            early = {
                depth: self.classify(taps[name], valid)
                for depth, name in zip(DEPTHS[:-1], TAPS[:-1], strict=True)
            }
        return early | {DEPTHS[-1]: last}


def truncate(parent: dict, depth: int) -> dict:
    if type(depth) is not int or depth not in DEPTHS or parent["config"]["layers"] != DEPTHS[-1]:
        raise ValueError("Unknown exit or invalid parent")
    config = parent["config"] | {"layers": depth}
    full = parent["weights"]
    with torch.device("meta"):
        state = StreamingAffect(EncoderConfig(**parent["config"])).state_dict()
    if full.keys() != state.keys() or any(full[key].shape != v.shape for key, v in state.items()):
        raise ValueError("Incomplete encoder parent")
    weights = {
        key: value
        for key, value in full.items()
        if not key.startswith("layers.") or int(key.split(".")[1]) < depth
    }
    return {"config": config, "weights": weights}
