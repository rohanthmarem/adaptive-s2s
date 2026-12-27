import argparse
from pathlib import Path

import numpy as np

from scripts import v6_rav_ratings_data as data
from scripts import v6_rav_ratings_fit as fit
from scripts import v6_transfer_score as release
from scripts.v6_cache import digest


def keys(models):
    return [
        release.CONTROL,
        *(f"{name}.{key}" for name in models for key in data.SPEC["arms"]),
    ]


def output(stage):
    return data.ROOT / f"{stage}_logits.npz"


def validate(arrays, models, n):
    expected = {f"{model}.{kind}" for model in keys(models) for kind in ("actor", "live")}
    if set(arrays) != expected or any(
        y.shape != (n, 8) or not np.isfinite(y).all() for y in arrays.values()
    ):
        raise ValueError("Invalid listener predictions")
    for name in models:
        for arm in ("fixed", "calibration"):
            if not np.array_equal(arrays[f"{name}.{arm}.actor"], arrays[f"{name}.legacy.actor"]):
                raise ValueError("Actor changed during listener refit")


def check_actor(expected, current):
    for original, refitted in zip(expected, current, strict=True):
        if original.dtype != refitted.dtype or not np.array_equal(original, refitted):
            raise ValueError("Listener refit modified the fixed actor head")


def program_matches(path, stamp):
    if digest(Path(__file__)) == stamp:
        return True
    return (
        path == fit.path("initial", "predictions")
        and digest(path) == "3bc75bdaa4ad3c8f8e0059ddf52866b6ec208fc1922f5c2377865af22c24d8a6"
        and stamp == "07eb37a836f833e307c5ea8e399c118b23feee67931b68a67f1f302a9a5712da"
    )


def forecast(name, item, rows, frames, indices):
    from v6_evaluate import calibrated, infer

    from adaptive_s2s.affect_runtime import load_model
    from scripts import v6_transfer_body as body
    from scripts import v6_transfer_data as features
    from scripts import v6_transfer_fit as solve

    original, snap = fit.parent(name)
    reader = original["grid"][original["selected"]]["reader"]
    original_actor = fit.parameters(snap["weights"])[0]
    net = load_model(snap)
    actor, heard, pool = infer(net, frames, rows, indices, batch_size=20)
    del net, snap
    live = calibrated(actor, heard, item["legacy"]["calibration"])
    _, archived = release.observations(name, rows)
    for new, old in zip((actor, live), archived, strict=True):
        np.testing.assert_allclose(new, old, atol=2e-5, rtol=2e-5)
    result = {
        "legacy": (actor, live),
        "calibration": (
            actor,
            calibrated(actor, heard, item["calibration"]["calibration"]),
        ),
    }
    with np.load(fit.weights_path(name), allow_pickle=False) as z:
        for mode, index in item["chosen"].items():
            spec = item["grid"][index]
            params = [
                tuple(z[f"{mode}.{kind}.{field}"] for field in ("weight", "bias"))
                for kind in ("head", "listener")
            ]
            calibration = spec["calibration"]
            if spec["reader"] == reader:
                b = solve.apply(params[1], pool)
                if index == item["chosen"]["fixed"]:
                    check_actor(original_actor, params[0])
                    a = actor
                else:
                    a = solve.apply(params[0], pool)
            else:
                model, identity = features.restore(name)
                if identity != original["source"]["weights"]:
                    raise ValueError("Different trained encoder")
                selected = body.repack(
                    model, spec["reader"], *(solve.head(p) for p in params), calibration
                )
                a, b, _ = infer(load_model(selected), frames, rows, indices, batch_size=20)
            result[mode] = (a, calibrated(a, b, calibration))
    return {f"{name}.{arm}": logits for arm, logits in result.items()}


def freeze(stage):
    from scripts import v6_transfer_data as features

    destination = fit.path(stage, "predictions")
    if destination.exists():
        raise FileExistsError(destination)
    features.require_inputs()
    models = fit.verified(stage)
    rows, frames, indices = release.cohort()
    _, control = release.observations(release.CONTROL, rows)
    results = {release.CONTROL: control}
    for name, item in models.items():
        results.update(forecast(name, item, rows, frames, indices))
        print(name, len(rows), flush=True)
    arrays = {
        f"{tag}.{kind}": value
        for tag, pair in results.items()
        for kind, value in zip(("actor", "live"), pair, strict=True)
    }
    validate(arrays, models, len(rows))
    np.savez(output(stage), **arrays)
    audit = {
        "source": digest(Path(__file__)),
        "dev": digest(fit.path(stage, "dev")),
        "release": digest(Path(release.__file__)),
        "rows": release.labels_key(rows),
        "control": digest(release.checkpoint(release.CONTROL)),
        "n": len(rows),
        "models": keys(models),
        "logits": digest(output(stage)),
    }
    data.write_once(destination, audit)


def read(stage, rows):
    models = fit.verified(stage)
    audit = data.committed(fit.path(stage, "predictions"))
    if (
        not program_matches(fit.path(stage, "predictions"), audit["source"])
        or digest(fit.path(stage, "dev")) != audit["dev"]
        or digest(Path(release.__file__)) != audit["release"]
        or release.labels_key(rows) != audit["rows"]
        or digest(release.checkpoint(release.CONTROL)) != audit["control"]
        or audit["n"] != len(rows)
        or audit["models"] != keys(models)
        or digest(output(stage)) != audit["logits"]
    ):
        raise ValueError("Different listener predictions or cohort")
    with np.load(output(stage), allow_pickle=False) as z:
        arrays = dict(z)
    validate(arrays, models, len(rows))
    return {k: (arrays[k + ".actor"], arrays[k + ".live"]) for k in keys(models)}


if __name__ == "__main__":
    import torch

    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=data.SPEC["stages"])
    torch.set_num_threads(1)
    freeze(cli.parse_args().stage)
