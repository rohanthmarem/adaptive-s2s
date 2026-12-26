import argparse
import json
import tempfile
from contextlib import ExitStack
from pathlib import Path

import torch
from v6_boundaries import fingerprint
from v6_event_probe import Panel, compare, metrics
from v6_local_events import EVENTS, PROTOCOL as EVENTS_PROTOCOL, WORK, aligned, fit, logits

from adaptive_s2s.affect_runtime import AffectRuntime

PROTOCOL = Path("experiments/encoder_v6/layers_protocol.json")
SPEC = json.loads(PROTOCOL.read_text())


@torch.inference_mode()
def layers(model, frames, depths):
    if (model.training or not depths or len(set(depths)) != len(depths)
            or not 1 <= min(depths) <= max(depths) <= len(model.layers)):
        raise ValueError("Require an evaluation encoder and distinct available depths")
    result = {}

    def capture(depth):
        def observe(module, args, output):
            result[depth] = model.norm(output[0])
        return observe

    with ExitStack() as context:
        for k in depths:
            context.enter_context(model.layers[k - 1].register_forward_hook(capture(k)))
        last, _ = model.encode(frames)
    if len(model.layers) in result:
        torch.testing.assert_close(last, result[len(model.layers)], atol=0, rtol=0)
    return result


def collect(encoder, panel, folder):
    output = {}
    for start in range(0, len(panel.x), 48):
        batch = panel.x[start:start + 48].float()
        for depth, hidden in layers(encoder, batch, SPEC["depths"]).items():
            values = aligned(hidden, SPEC["lag"])
            if depth not in output:
                path = folder / f"{panel.sha}_{depth}.bin"
                size = len(panel.x) * values[0].numel()
                buffer = torch.from_file(str(path), shared=True, size=size, dtype=torch.float16)
                output[depth] = buffer.view(len(panel.x), *values.shape[1:])
            output[depth][start:start + len(batch)] = values
    return output


def measure(path, train, held, work):
    encoder = AffectRuntime.load(path).model
    if len(encoder.layers) != SPEC["depths"][-1]:
        raise ValueError("Use the nine-layer encoder")
    with tempfile.TemporaryDirectory(dir=work) as folder:
        x = collect(encoder, train, Path(folder))
        z = collect(encoder, held, Path(folder))
        scores = {}
        for depth in SPEC["depths"]:
            projection = fit(x.pop(depth), train.target)
            scores[depth] = metrics(held.target, logits(projection, z.pop(depth)), held.teams)
            print(path.stem, depth, *(round(scores[depth][k]["average_precision"], 4) for k in EVENTS), flush=True)
        deltas = {d: compare(scores[d], scores[len(encoder.layers)]) for d in SPEC["depths"][:-1]}
    return {"sha": fingerprint(path), "depths": scores, "vs_last": deltas}


def run(args):
    train, held = Panel("train"), Panel("validation")
    if set(train.teams) & set(held.teams):
        raise ValueError("Overlapping teams")
    result = {"protocol": fingerprint(PROTOCOL), "local": fingerprint(EVENTS_PROTOCOL),
              "train": train.sha, "validation": held.sha, "models": {}}
    WORK.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    for name, path in args.model:
        if name in result["models"] or not name.isidentifier():
            raise ValueError("Expected unique layer comparisons")
        result["models"][name] = measure(Path(path), train, held, WORK)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", nargs=2, action="append", required=True)
    cli.add_argument("--out", required=True, type=Path)
    torch.set_num_threads(1)
    run(cli.parse_args())
