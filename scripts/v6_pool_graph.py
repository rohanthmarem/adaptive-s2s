import argparse
from pathlib import Path

import torch
from torch import nn

from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.window_readout import WindowReadout
from scripts.v6_cache import digest


class WindowGraph(nn.Module):
    def __init__(self, runtime):
        super().__init__()
        self.pool = runtime.model.pool
        self.head = runtime.model.head
        self.listener = runtime.model.listener
        self.temperature = runtime.temperature
        self.weight = runtime.listener_weight
        self.bias = runtime.bias.detach()

    def forward(self, hidden, valid):
        features = self.pool(hidden, valid)
        logits = self.head(features)
        alternate = self.listener(features)
        result = logits + (alternate - logits) * self.weight
        return torch.softmax(result / self.temperature + self.bias, dim=-1)


def export(runtime, path, source):
    import onnx

    size = WindowReadout.size
    x = torch.zeros(1, size, runtime.model.cfg.width)
    valid = torch.ones(1, size, dtype=torch.bool)
    graph = WindowGraph(runtime).eval()
    torch.onnx.export(
        graph,
        (x, valid),
        str(path),
        input_names=["hidden", "valid"],
        output_names=["probabilities"],
        opset_version=18,
        dynamo=False,
        export_params=False,
        do_constant_folding=False,
        keep_initializers_as_inputs=True,
    )
    output = onnx.load(path)
    if output.graph.initializer:
        raise ValueError("Unexpected copied parameters")
    onnx.helper.set_model_props(output, {"readout": source})
    onnx.checker.check_model(output)
    onnx.save(output, path)


def build(bundle):
    runtime = AffectRuntime.load(bundle)
    source = digest(bundle / "readout.pt")
    path = bundle / "recent.onnx"
    work = path.with_suffix(".tmp")
    export(runtime, work, source)
    candidate = WindowReadout(runtime, work, source)
    rng = torch.Generator().manual_seed(73)
    maximum = 0.0
    with torch.inference_mode():
        for n in range(1, candidate.size + 1):
            for factor in (0.1, 1, 5):
                x = torch.randn((1, n, runtime.model.cfg.width), generator=rng) * factor
                actual = candidate.predict(x)["probs"]
                expected = runtime.predict(x)["probs"]
                maximum = max(
                    maximum, max(abs(actual[k] - v) for k, v in expected.items())
                )
    if maximum > 2e-6:
        raise ValueError("Prediction drift on synthetic window shapes")
    work.replace(path)
    print(path.name, path.stat().st_size, maximum, digest(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    build(parser.parse_args().bundle)
