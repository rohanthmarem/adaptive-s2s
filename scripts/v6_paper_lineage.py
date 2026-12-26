import json
from pathlib import Path

if __package__:
    from .v6_cache import continuation, digest
else:
    from v6_cache import continuation, digest

ROOT = Path("experiments/encoder_v6")
DEPTH = ROOT / "depth_ssl_protocol.json"
DISTILL = ROOT / "distill_protocol.json"


def verify_depth(directory, design):
    receipt = json.loads((directory / "complete.json").read_bytes())
    files = ("depth.json", "pretrained.pt", "pretraining.json", "units.pt")
    outputs = receipt["outputs"]
    if not receipt["job"] or any(outputs.get(f) != digest(directory / f) for f in files):
        raise ValueError("Unverified depth artifacts")
    state = json.loads((directory / "depth.json").read_bytes())
    variant = design["variants"][directory.name]
    depth = design["training"]["layers"]
    expansion = variant["insert_after"]
    layers = depth + len(expansion)
    trainable = ([position + offset for offset, position in enumerate(expansion)]
                 if expansion else list(range(depth - variant["train_last"], depth)))
    if (state["name"] != directory.name or state["design"] != digest(DEPTH)
            or state["layers"] != layers or state["optimized"] != trainable
            or not 0 <= state["initial_error"] < 1e-5):
        raise ValueError("Unexpected depth expansion")
    return outputs["pretrained.pt"], layers


def proof(directory, log):
    growth = json.loads(DEPTH.read_bytes())
    distill = json.loads(DISTILL.read_bytes())
    if directory.name in growth["variants"]:
        fingerprint, layers = verify_depth(directory, growth)
        recipe = growth["training"]
        initial, index, teacher = growth["parent_sha"], growth["index_sha"], None
        seed, epochs, lr = recipe["seeds"][0], recipe["pretrain_epochs"], recipe["pretrain_lr"]
    elif directory.name in distill["continuation"]["runs"]:
        fingerprint = continuation(directory, DISTILL)
        recipe = distill["continuation"]
        layers, seed, epochs, lr = recipe["layers"], recipe["seed"], recipe["epochs"], recipe["learning_rate"]
        initial, index = distill["initial"], distill["index_sha"]
        teacher = ({"recipe": distill, "teacher": distill["target"]}
                   if directory.name == distill["comparisons"]["primary"][0] else None)
    else:
        raise ValueError("Unregistered continuation")
    expected = {
        "base_initialization": initial, "index_sha": index, "seed": seed, "lr": lr,
        "lag_ticks": recipe.get("lag", 2), "relation_weight": recipe.get("relation_weight", 0),
        "batch": recipe["batch"], "unit_weight": recipe["unit_weight"],
        "masked_fraction": recipe["masked_fraction"], "codes_per_stream": recipe["codes"],
    }
    config = {"features": 42, "layers": layers, "width": recipe["width"], "dropout": recipe["dropout"]}
    if (log != json.loads((directory / "pretraining.json").read_bytes())
            or any(log.get(key) != value for key, value in expected.items())
            or any(log["config"].get(key) != value for key, value in config.items())
            or log.get("alignment") != teacher or len(log["loss"]) != epochs):
        raise ValueError("Pretraining does not match the preregistered continuation")
    return fingerprint
