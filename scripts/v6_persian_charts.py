from math import isclose
from statistics import fmean

if __package__:
    from .v6_followup_charts import read, verify
    from .v6_listening_checks_charts import CLASSES, persian_difference
    from .v6_perception_charts import entry, panel
else:
    from v6_followup_charts import read, verify
    from v6_listening_checks_charts import CLASSES, persian_difference
    from v6_perception_charts import entry, panel


FILES = (
    "persian_probe_plan",
    "persian_probe_inputs",
    "persian_probe_predictions",
    "persian_probe_test",
)
LABELS = {
    "small": "10M · guided",
    "delta": "87M · change",
    "mv_wide": "178M · five views",
    "raw": "297M · unadapted",
    "gated": "297M · adapted",
    "wf8": "WavLM · layer 8",
    "teacher": "emotion2vec · full context",
    "joint": "Combined views",
}
TITLES = {
    "speaker": "Held-out speakers",
    "clip": "Random clips",
    "provided": "Supplied speaker split",
}
COUNTS = [1058, 38, 201, 1027, 449, 225]


def population(mode, trial):
    folds = trial["folds"]
    counts = trial["by_class"]
    supplied = mode == "provided"
    n = trial["sample_count"]
    if (
        len(folds) != (1 if supplied else 10)
        or len(counts) != 6
        or min(counts) <= 0
        or sum(counts) != n
        or trial["speakers"] != (13 if supplied else 87)
        or (not supplied and counts != COUNTS)
        or (supplied and not 0 < n < sum(COUNTS))
    ):
        raise ValueError("Changed Persian comparison population")
    held = [0] * 6
    for fold in folds:
        grouped = fold["support"]
        shared = fold["shared_fit_test_speakers"]
        roles = fold["speakers_by_role"]
        if (
            len(grouped) != 3
            or any(len(col) != 6 or min(col) < 0 for col in grouped)
            or list(map(sum, zip(*grouped, strict=True))) != COUNTS
            or len(roles) != 3
            or min(roles) < 1
            or max(roles) > 87
            or (mode == "clip" and not 0 < shared <= min(roles[0], roles[2]))
            or (mode != "clip" and (shared != 0 or sum(roles) != 87))
            or (supplied and roles != [66, 8, 13])
        ):
            raise ValueError("Wrong train and test split")
        held = [a + b for a, b in zip(held, grouped[2], strict=True)]
    if held != counts:
        raise ValueError("Incorrect held-out counts")


def scores(record, counts):
    matrix = record["confusion"]
    if len(matrix) != 6 or any(
        len(row) != 6 or any(type(v) is not int or v < 0 for v in row) or sum(row) != 3 * support
        for row, support in zip(matrix, counts, strict=True)
    ):
        raise ValueError("Incomplete confusion matrix")
    recalls = [row[i] / sum(row) for i, row in enumerate(matrix)]
    hits = sum(row[i] for i, row in enumerate(matrix)) / (3 * sum(counts))
    if (
        not all(isclose(x, y) for x, y in zip(recalls, record["recall"], strict=True))
        or not isclose(hits, record["accuracy"])
        or not isclose(fmean(recalls), record["uar"])
        or any(
            len(record["seed_" + metric]) != 3
            or not isclose(fmean(record["seed_" + metric]), record[metric])
            for metric in ("uar", "accuracy")
        )
    ):
        raise ValueError("Per-label or per-seed values differ")
    return [record[k] for k in ("uar", "accuracy", "wf1")]


def section(mode, trial):
    population(mode, trial)
    models = trial["models"]
    primary = models["gated"]
    if set(models) != set(LABELS) or set(trial["gated_minus"]) != set(LABELS) - {"gated"}:
        raise ValueError("Different supervised comparisons")
    rows = []
    for name, label in LABELS.items():
        item = models[name]
        description = f"{trial['sample_count']} clips · {trial['speakers']} speakers"
        if name != "gated":
            description += " · " + persian_difference(primary, item, trial["gated_minus"][name])
        rows.append(entry(name, label, scores(item, trial["by_class"]), description))
    return panel(
        "shemo_" + mode,
        TITLES[mode],
        rows,
        ["Mean recall", "Accuracy", "Weighted F1"],
        reference="mv_wide",
    )


def panels(root):
    if not (root / "persian_probe_test.json").is_file():
        return []
    report = read(root, FILES[-1])
    verify(root, FILES[0], report["protocol"])
    verify(root, FILES[2], report["source"])
    lock = read(root, FILES[2])
    verify(root, FILES[1], lock["inputs"]["features"])
    plan = read(root, FILES[0])
    trials = report["metrics"]
    rule = plan["endpoint"]
    main = trials["speaker"]
    effect = main["gated_minus"]["mv_wide"]
    passed = (
        effect["delta"] >= rule["threshold"]
        and effect["interval"][0] > 0
        and min(effect["seed"]) > 0
    )
    if (
        report["deploy"] is not False
        or report["scale_claim"] is not False
        or report["order"] != CLASSES
        or report["seen_earlier"] != sum(COUNTS)
        or report["paired_uncertainty"] != rule["uncertainty"]
        or lock["inputs"]["protocol"] != report["protocol"]
        or lock["fits"] != 504
        or lock["folds"] != 168
        or report["paper"] != plan["paper"]
        or report["passed"] is not passed
        or main["passed"] is not passed
        or any(trials[k]["passed"] is not None for k in ("clip", "provided"))
        or set(trials) != set(TITLES)
        or len({trial["order"] for trial in trials.values()}) != 3
    ):
        raise ValueError("Changed frozen ShEMO readouts")
    result = [section(mode, trials[mode]) for mode in TITLES]
    for key, title, field, columns in (
        (
            "shemo_model_recall",
            "Held-out speaker recall",
            "recall",
            [name.title() for name in CLASSES],
        ),
        (
            "shemo_balanced",
            "Mean recall by seed",
            "seed_uar",
            [f"Seed {seed}" for seed in plan["fit"]["seed"]],
        ),
    ):
        rows = [entry(name, label, main["models"][name][field]) for name, label in LABELS.items()]
        result.append(panel(key, title, rows, columns, reference="mv_wide"))
    return result
