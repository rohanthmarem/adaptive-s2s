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
    expected = {
        f"{model}.{kind}" for model in keys(models) for kind in ("actor", "live")
    }
    if set(arrays) != expected or any(
        y.shape != (n, 8) or not np.isfinite(y).all() for y in arrays.values()
    ):
        raise ValueError("Invalid listener predictions")
    for name in models:
        for arm in ("fixed", "calibration"):
            if not np.array_equal(
                arrays[f"{name}.{arm}.actor"], arrays[f"{name}.legacy.actor"]
            ):
                raise ValueError("Actor changed during listener refit")


def forecast(name, item, rows, frames, indices):
    from v6_evaluate import calibrated, infer

    from adaptive_s2s.affect_runtime import load_model
    from scripts import v6_transfer_body as body
    from scripts import v6_transfer_data as features
    from scripts import v6_transfer_fit as solve

    original, snap = fit.parent(name)
    reader = original["grid"][original["selected"]]["reader"]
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
                a, b = [solve.apply(p, pool) for p in params]
                if index == item["chosen"]["fixed"]:
                    np.testing.assert_allclose(a, actor, atol=1e-5, rtol=1e-5)
                    a = actor
            else:
                model, identity = features.restore(name)
                if identity != original["source"]["weights"]:
                    raise ValueError("Different trained encoder")
                selected = body.repack(
                    model, spec["reader"], *(solve.head(p) for p in params), calibration
                )
                a, b, _ = infer(
                    load_model(selected), frames, rows, indices, batch_size=20
                )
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
        digest(Path(__file__)) != audit["source"]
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
