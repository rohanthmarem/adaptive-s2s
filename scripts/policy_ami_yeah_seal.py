from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from time import perf_counter, perf_counter_ns
from zipfile import ZipFile

import numpy as np

from scripts import policy_ami_yeah as study
from scripts import policy_ami_yeah_features as data
from scripts import policy_ami_yeah_model as model
from scripts.policy_ami_yeah import floor, require

PARAMETERS = study.OUT / "heads.npz"
PREDICTIONS = study.OUT / "predictions.npz"


def save_new(path, arrays):
    with path.open("xb") as fp:
        np.savez(fp, **arrays)
    return floor.digest(path)


def parameter_arrays(heads, axes):
    result = {"center": axes[0], "basis": axes[1]}
    for clock, group in heads.items():
        for (arm, classes), head in group.items():
            for field in ("features", "mean", "scale", "weights", "temperature"):
                result[f"{clock}_{arm}_{classes}_{field}"] = getattr(head, field)
    return result


def serial_replay(table, heads, outputs):
    costs = []
    for i, ok in enumerate(table.valid):
        arm = "combined" if ok else "context"
        start = perf_counter_ns()
        scores = []
        for classes in model.HEADS:
            head = heads[arm, classes]
            z = head.design(table.x, [i]) @ head.weights
            scores.append(model.softmax(z / head.temperature)[0])
        costs.append(perf_counter_ns() - start)
        for classes, p in zip(model.HEADS, scores, strict=True):
            raw, temp = outputs["combined", classes]
            expected = model.softmax(raw[i:i + 1] / temp[i])[0]
            require(np.allclose(p, expected, rtol=1e-9, atol=1e-10) and p.argmax() == expected.argmax(),
                    "serial and batch decisions differ")
    return (np.quantile(costs, [0.5, 0.95]) / 1000).tolist()


def prediction_arrays(tables, heads):
    scores = {}
    timings = {}
    for clock, table in tables.items():
        tic = perf_counter()
        outputs = model.predict(table, heads[clock])
        timings[clock] = {
            "batch_seconds": perf_counter() - tic,
            "serial_combined_both_heads_us_median_p95": serial_replay(table, heads[clock], outputs),
            "context_raw_and_io_us_median_p95": (np.quantile(table.extract_ns, [0.5, 0.95]) / 1000).tolist(),
        }
        scores[f"{clock}_keys"] = np.array([r.key for r in table.items], dtype="S32")
        for name in ("valid", "matched", "donor"):
            scores[f"{clock}_{name}"] = getattr(table, name)
        for (arm, classes), (logits, temperature) in outputs.items():
            name = f"{clock}_{arm}_{classes}"
            scores[name] = logits
            scores[name + "_temperature"] = temperature
    return scores, timings


def seal():
    start = perf_counter()
    spec, facts, rows = data.inventory(replay=True)
    require(tuple(spec["analysis"]["initial_arms"]) == model.ARMS and spec["analysis"]["ridge"] == model.RIDGE,
            "registered comparison changed")
    manifest, windows = data.verify_export(spec, rows)
    heads, diagnostics = {}, {}
    with data.GUIDE.open("rb") as source:
        offset = data.header(source, manifest)
        fit, axes = data.extract("fit", rows, facts, windows, source, offset)
        calibration, _ = data.extract("calibration", rows, facts, windows, source, offset, axes)
        learned = perf_counter()
        for clock in study.CLOCKS:
            heads[clock], diagnostics[clock] = model.fit_all(fit[clock], calibration[clock])
        trained = perf_counter()
        development = {
            "fit": {k: t.coverage() for k, t in fit.items()},
            "calibration": {k: t.coverage() for k, t in calibration.items()},
        }
        del fit, calibration
        parameters = save_new(PARAMETERS, parameter_arrays(heads, axes))
        tables, _ = data.extract("evaluation", rows, facts, windows, source, offset, axes)
    scores, timing = prediction_arrays(tables, heads)
    predictions = save_new(PREDICTIONS, scores)
    return {
        "parameters_sha256": parameters, "predictions_sha256": predictions,
        "development": development, "evaluation": {k: t.coverage() for k, t in tables.items()},
        "labels_opened": ["fit", "calibration"], "numpy": np.__version__, "export": manifest,
        "pca_fit_ticks": axes[3], "pca_variance": axes[2], "fit_diagnostics": diagnostics,
        "timing": timing, "fit_seconds": trained - learned, "total_seconds": perf_counter() - start,
    }


def blind_panels(facts, rows):
    counts = facts["evaluation"]["counts"]
    tables = {clock: data.Table(counts[clock + "_anchors"], clock, metadata_only=True) for clock in study.CLOCKS}
    with floor.INDEX.open("rb") as stream:
        matched_ids = {json.loads(line)["id"] for line in stream}
    with ZipFile(floor.ARCHIVE) as archive:
        for row in rows:
            if row["part"] != "evaluation":
                continue
            for clock, item, _ in data.examples(archive, row):
                table = tables[clock]
                if clock == "offset" and item.point.issue is None and item.key in matched_ids:
                    table.matched[len(table.items)] = True
                table.items.append(item)
    for table in tables.values():
        table.complete(counts, "evaluation")
    return tables


def verified_outputs(archive, tables):
    outputs = {}
    expected = set()
    for clock, table in tables.items():
        require(all(item.role is None for item in table.items), "verification after unblinding")
        keys = np.array([item.key for item in table.items], dtype="S32")
        for name, values in (("keys", keys), ("valid", table.valid), ("matched", table.matched),
                             ("donor", table.donor)):
            key = f"{clock}_{name}"
            expected.add(key)
            require(np.array_equal(archive[key], values), "changed evaluation membership")
        group = outputs[clock] = {}
        for arm in model.arms(clock):
            for classes in model.HEADS:
                key = f"{clock}_{arm}_{classes}"
                expected.update([key, key + "_temperature"])
                z, t = archive[key], archive[key + "_temperature"]
                require(z.shape == (len(keys), classes) and np.isfinite(z).all()
                        and t.shape == (len(keys),) and np.isin(t, model.GRID).all(), "invalid sealed logits")
                group[arm, classes] = z, t
        for (arm, classes), (z, t) in group.items():
            unavailable = ~model.supported(table, arm)
            base, temp = group["context", classes]
            require(np.allclose(z[unavailable], base[unavailable], rtol=1e-10, atol=1e-10)
                    and np.array_equal(t[unavailable], temp[unavailable]), "incorrect fallback")
            if arm in (model.BLANK, model.DONOR):
                require(np.array_equal(t, group["combined", classes][1]), "intervention refitted")
            if arm == model.DONOR:
                blank = group[model.BLANK, classes][0]
                require(np.allclose(z[table.donor < 0], blank[table.donor < 0]), "unavailable donor used")
    require(set(archive) == expected, "unexpected prediction packet")
    return outputs


def unblind(tables, rows):
    targets = {item.key for item in tables["offset"].items}
    roles = {}
    with ZipFile(floor.ARCHIVE) as archive:
        for row in rows:
            if row["part"] != "evaluation":
                continue
            _, exact, channels = study.transcript(archive, row, Counter())
            mapping = data.annotations(archive, row, channels, scoring=True)
            for token in exact:
                key = floor.sha("floor1/" + token)[:32]
                if key in targets:
                    require(key not in roles, "duplicate target reference")
                    roles[key] = mapping.get(token, "missing")
    require(set(roles) == targets, "missing evaluation trigger")
    for table in tables.values():
        table.items = [replace(item, role=roles[item.key]) for item in table.items]


def score(sealed):
    from scripts.policy_ami_yeah_score import report

    require(sealed["labels_opened"] == ["fit", "calibration"]
            and sealed["parameters_sha256"] == floor.digest(PARAMETERS)
            and sealed["predictions_sha256"] == floor.digest(PREDICTIONS)
            and sealed["numpy"] == np.__version__, "unverified seal")
    _, facts, rows = data.inventory()
    tables = blind_panels(facts, rows)
    require(sealed["evaluation"] == {k: t.coverage() for k, t in tables.items()}, "changed cohort")
    with np.load(PREDICTIONS, allow_pickle=False) as archive:
        predictions = verified_outputs(archive, tables)
    unblind(tables, rows)
    return report(tables, predictions)
