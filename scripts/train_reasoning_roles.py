import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from benchmark_reasoning import EXPERIMENT, digest

from inkling_duplex.reasoning_language import COUNTS, Sentence, scan
from inkling_duplex.reasoning_learned import decide
from inkling_duplex.reasoning_quantity import Unsupported
from inkling_duplex.reasoning_roles import Model, assign, family, role_features

TRAIN = EXPERIMENT / "role_train.json"
DIAGNOSTIC = EXPERIMENT / "role_diagnostics.json"
CALIBRATE = EXPERIMENT / "role_calibration.json"
DESTINATION = EXPERIMENT / "role_model.json"
REPORT = EXPERIMENT / "role_fit.json"
RULE = EXPERIMENT / "role_calibration_protocol.json"
ROLES = {
    "start",
    "end",
    "duration",
    "base",
    "increase",
    "decrease",
    "target",
    "lots",
    "rate",
    "divisor",
    "percent",
}
RELATIONS = {"ge": "at least", "gt": "more than", "le": "at most", "lt": "less than", "eq": "exactly"}
CLASS = ("time", "comparison", "open")


@dataclass(frozen=True)
class Labeled:
    template: int
    text: str
    sentence: Sentence
    roles: tuple[str, ...]
    comparison: str
    control: bool


def render(kind, relation, pattern, variant):
    cmp = tuple(RELATIONS)[variant % len(RELATIONS)]
    if relation == "*":
        relation = cmp
    event = ("lesson", "interview", "shift", "lecture", "session", "meeting")[variant % 6]
    activity = ("studying", "running", "practice", "exercise", "work", "reading")[variant % 6]
    name = ("Andy", "Kay", "David", "Amy", "Liam", "Hana")[variant % 6]
    other = ("May", "Ethan", "Cleo", "Paul", "Ann", "Kim")[variant % 6]
    item = COUNTS[("apple", "ticket", "pen", "card", "bottle", "book")[variant % 6]]
    package = COUNTS[("box", "bag", "case", "carton", "basket", "tray")[variant % 6]]
    unit = {
        "simple": ("minutes", "meters", "dollars", "liters", "grams", ""),
        "sum": ("minutes", "meters", "dollars", "liters", "grams", "seconds"),
        "stock": ("dollars", "minutes", "dollars", "dollars", "liters", "dollars"),
        "divide": ("dollars", "minutes", "dollars", "meters", "grams", ""),
        "percentage": ("dollars", "minutes", "dollars", "liters", "grams", ""),
        "pay": ("dollars",) * 6,
        "scale": ("",) * 6,
        "reject": ("dollars", item.plural, "dollars", "minutes", "meters", "liters"),
    }.get(kind, (item.plural,) * 6)[variant % 6]

    def quantity(n, measure=unit):
        return f"{n} {measure}".strip()

    slots = {
        "cmp": RELATIONS[cmp],
        "event": event,
        "name": name,
        "other": other,
        "activity": activity,
        "container": package.singular,
        "noun": item.plural,
        "singular": item.singular,
        "start": f"{8 + variant % 3}:{variant + 12:02d}",
        "end": f"{8 + variant % 3}:{variant + 42:02d}",
        "duration": quantity(29 + variant % 3, "minute" if "a {duration}" in pattern else "minutes"),
        "base": quantity(60),
        "increase": quantity(4 + variant),
        "decrease": quantity(5 + variant),
        "lots": quantity(3 + variant, {"pay": item.plural, "bundle": package.plural}.get(kind, "")),
        "rate": quantity(5),
        "target": quantity(30 + variant * 4),
        "divisor": "3",
        "percent": "25",
    }
    return pattern.format(**slots), relation


def templates(path):
    return json.loads(path.read_text())


def annotated(path, variants=10):
    for i, (kind, relation, pattern) in enumerate(templates(path)):
        slots = tuple(k for k in re.findall(r"\{(\w+)\}", pattern) if k in ROLES)
        if len(slots) != len(set(slots)) or not 2 <= len(slots) <= 3:
            raise ValueError(pattern)
        for variant in range(variants):
            text, comparison = render(kind, relation, pattern, variant)
            try:
                s = scan(text)
            except Unsupported as e:
                raise ValueError(f"{path.name} {i} {text} {e}") from e
            if len(s.facts) != len(slots) or s.relation and kind != "reject" and comparison != s.relation:
                raise ValueError(f"{path.name} {i} {text} {s}")
            roles = ("reject",) * len(slots) if kind == "reject" else slots
            yield Labeled(i, text, s, roles, comparison, kind == "reject")


def fit(examples):
    import sklearn
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    x, y, words = [], [], set()
    for row in examples:
        if not row.control:
            words.update(t for t in row.sentence.tokens if isinstance(t, str))
        for features, role in zip(role_features(row.sentence), row.roles, strict=True):
            x.append(dict.fromkeys(features, 1))
            y.append(role)
    v = DictVectorizer()
    with threadpool_limits(limits=1):
        penalty = {"alpha": 2.0} if "alpha" in LogisticRegression().get_params() else {"C": 0.5}
        clf = LogisticRegression(**penalty, tol=1e-7, max_iter=400, random_state=1509).fit(
            v.fit_transform(x), y
        )
    if int(clf.n_iter_.max()) >= 400:
        raise ValueError("convergence")
    scale = 2048
    weights = {
        key: (col * scale).round().astype(int).tolist()
        for key, col in zip(v.get_feature_names_out(), clf.coef_.T, strict=True)
    }
    data = {
        "format": "role_linear_v1",
        "labels": clf.classes_.tolist(),
        "scale": scale,
        "weights": weights,
        "bias": (clf.intercept_ * scale).round().astype(int).tolist(),
        "threshold": dict.fromkeys(CLASS, 0.0),
        "words": sorted(words),
    }
    return data, {
        "operands": len(y),
        "features": len(weights),
        "labels": Counter(y),
        "iterations": int(clf.n_iter_.max()),
        "sklearn": sklearn.__version__,
    }


def serialize(path, data):
    path.write_text(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")


def model_fit(examples, model):
    counts = Counter()
    failed_templates = set()
    for row in examples:
        counts["rows"] += 1
        try:
            result = assign(row.sentence, model)
        except Unsupported:
            counts["unsupported"] += 1
            correct = row.control
        else:
            correct = result.rejected if row.control else not result.rejected and result.roles == row.roles
        counts["exact"] += correct
        if not correct:
            failed_templates.add(row.template)
    return dict(counts, failed_templates=sorted(failed_templates))


def calibrate(examples, model):
    rule = json.loads(RULE.read_text())
    failures = {key: {} for key in CLASS}
    counts = {key: Counter() for key in CLASS}
    for row in examples:
        kind = family(row.sentence)
        stats = counts[kind]
        stats["controls" if row.control else "answerable"] += 1
        d = decide(row.sentence, model, calibrated=False)
        if not d.assignment or d.assignment.rejected:
            continue
        error = not row.control and d.assignment.roles != row.roles
        if d.result:
            stats["guarded_accepted"] += 1
            error |= row.control or d.program.relation != row.comparison
            stats["guarded_errors"] += error
        if error:
            key = row.template
            failures[kind][key] = max(failures[kind].get(key, 0), d.assignment.confidence)
    threshold = {
        key: max(rule["floor"], min(1, max(values.values(), default=0) + rule["margin"]))
        for key, values in failures.items()
    }
    return threshold, {
        "definition": digest(RULE),
        "maxima_by_template": failures,
        "counts": counts,
        "thresholds": threshold,
    }


def verified_rows(examples, model):
    counts = Counter()
    accepted = set()
    failures = set()
    for row in examples:
        d = decide(row.sentence, model)
        counts["controls" if row.control else "answerable"] += 1
        if d.result:
            counts["accepted"] += 1
            accepted.add(row.template)
            if row.control or d.assignment.roles != row.roles or d.program.relation != row.comparison:
                counts["incorrect_or_control"] += 1
                failures.add(row.template)
    return dict(counts, accepted_templates=len(accepted), failed_templates=sorted(failures))


def train(destination):
    a, b, c = ([r[2].lower() for r in templates(path)] for path in (TRAIN, DIAGNOSTIC, CALIBRATE))
    if len(set(a + b + c)) != len(a) + len(b) + len(c):
        raise ValueError("Template overlap")
    rule = json.loads(RULE.read_text())
    if len(c) < rule["calibration_templates_minimum"]:
        raise ValueError("Too few calibration templates")
    train_rows = list(annotated(TRAIN))
    diagnostic_rows = list(annotated(DIAGNOSTIC))
    calibration_rows = list(annotated(CALIBRATE, rule["template_variants"]))
    data, report = fit(train_rows)
    model = Model.from_data(data)
    data["threshold"], report["threshold_selection"] = calibrate(calibration_rows, model)
    model = Model.from_data(data)
    for name, path, rows in (
        ("training", TRAIN, train_rows),
        ("diagnostic", DIAGNOSTIC, diagnostic_rows),
        ("calibration", CALIBRATE, calibration_rows),
    ):
        report[name] = {
            "templates": len(templates(path)),
            "sha256": digest(path),
            "role_assignment": model_fit(rows, model),
            "verified": verified_rows(rows, model),
        }
    serialize(destination, data)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    report = train(args.destination)
    report["model_sha256"] = digest(args.destination)
    report["bytes"] = args.destination.stat().st_size
    result = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    args.report.write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
