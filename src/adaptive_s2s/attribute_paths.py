from copy import deepcopy

import torch
from torch import nn
from torch.nn.functional import linear


def residual_copy(block):
    result = deepcopy(block)
    for layer in [result.local, result.project, result.ff[-1]]:
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
    return result


class AttributePaths(nn.Module):
    def __init__(self, parent, architecture: str):
        super().__init__()
        source = parent.body
        depth = len(source.layers)
        if architecture not in {"joint", "serial", "fork"} or depth < 2 or depth % 2:
            raise ValueError("Choose joint, serial or fork and an even-depth encoder")
        if parent.regressor.out_features != 3:
            raise ValueError("A three-axis affect readout is required")

        self.architecture = architecture
        self.depth = depth
        self.register_buffer("center", source.center.detach().clone())
        self.register_buffer("scale", source.scale.detach().clone())
        self.frame = deepcopy(source.frame).requires_grad_(False)
        self.down = deepcopy(source.down).requires_grad_(False)
        self.norm = deepcopy(source.norm).requires_grad_(False)
        blocks = []
        for i, block in enumerate(source.layers):
            blocks.append(deepcopy(block))
            if architecture == "serial" and i >= depth // 2:
                blocks.append(residual_copy(block))
        if architecture == "fork":
            blocks.extend(deepcopy(block) for block in source.layers[depth // 2 :])
        self.blocks = nn.ModuleList(blocks)
        self.shared = len(blocks) - depth
        for i, block in enumerate(self.blocks):
            block.requires_grad_(i >= self.shared)
        self.regressor = deepcopy(parent.regressor).requires_grad_(True)
        self.valence = deepcopy(source.pool).requires_grad_(True)
        self.activation = deepcopy(source.pool).requires_grad_(True)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.frame.eval()
        self.down.eval()
        self.norm.eval()
        for i in range(self.shared):
            self.blocks[i].eval()
        return self

    def encode(self, frames, state=None):
        if frames.ndim != 3 or not frames.size(1) or frames.size(1) % 4:
            raise ValueError("Use aligned 80 ms ticks")
        if state is not None and len(state) != len(self.blocks):
            raise ValueError("Each block needs its own cache")
        features = self.frame((frames - self.center) / self.scale)
        x = self.down(features.reshape(len(frames), frames.size(1) // 4, -1))
        cache = []
        fork = self.architecture == "fork"
        common = pleasure = x
        for i, block in enumerate(self.blocks):
            if fork and i == self.shared:
                common = x
            if fork and i == self.depth:
                pleasure = x
                x = common
            x, tick = block(x, None if state is None else state[i])
            cache.append(tick)
        h = self.norm(x)
        return (self.norm(pleasure) if fork else h, h), tuple(cache)

    def read(self, hidden, valid):
        pleasant = self.valence(hidden[0], valid)
        intensity = self.activation(hidden[1], valid)
        w, b = self.regressor.weight, self.regressor.bias
        return torch.cat(
            [linear(pleasant, w[:1], b[:1]), linear(intensity, w[1:], b[1:])], dim=1
        )

    def forward(self, frames, valid):
        hidden, _ = self.encode(frames)
        return self.read(hidden, valid)
