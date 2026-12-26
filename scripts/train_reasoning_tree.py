import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree

from benchmark_reasoning import EXPERIMENT, digest

from inkling_duplex.reasoning_edges import Edges, abstract, combine, pair_features
from inkling_duplex.reasoning_program import require
from inkling_duplex.reasoning_quantity import Unsupported
from inkling_duplex.reasoning_tree import (
    Problem,
    Tree,
    aligned_formula,
    execute,
    label_pairs,
    parse_story,
)

PROTOCOL = EXPERIMENT / "tree_protocol.json"
MODEL = EXPERIMENT / "tree_model.json"
FIT = EXPERIMENT / "tree_fit.json"
SOURCE = json.loads((EXPERIMENT / "role_protocol.json").read_text())["after_model_freeze"]["asdiv"]
NUMBER = re.compile(r"^(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?=\s|\(|$)")
VIEWS = ("bag", "blind", "abstract", "edges")


@dataclass(frozen=True)
class Row:
    text: str
    problem: Problem
    tree: Tree
    gold: Fraction
    template: str


def group(p: Problem):
    return " ".join(abstract(w) for w in p.tokens if w not in {",", ".", "?"})


def asdiv():
    url = (
        f"https://raw.githubusercontent.com/chaochun/nlu-asdiv-dataset/{SOURCE['revision']}/dataset/ASDiv.xml"
    )
    with urlopen(url, timeout=10) as r:
        data = r.read(3_000_000)
    if sha256(data).hexdigest() != SOURCE["sha256"]:
        raise ValueError("Source mismatch")
    records = ElementTree.fromstring(data).findall(".//Problem")
    if len(records) != SOURCE["rows"]:
        raise ValueError("ASDiv incomplete")
    for record in records:
        text = " ".join((record.findtext(k) or "").strip() for k in ("Body", "Question"))
        yield text, record.findtext("Formula") or "", record.findtext("Answer") or ""


def training_rows():
    skipped = Counter()
    splits = defaultdict(list)
    seed = json.loads(PROTOCOL.read_text())["split_seed"]
    for text, formula, answer in asdiv():
        try:
            p = parse_story(text)
            tree = aligned_formula(formula, p.values)
            m = NUMBER.match(answer)
            require(m and execute(tree, p.values) == Fraction(m[1].replace(",", "")), "gold")
        except Unsupported as e:
            skipped[str(e) or "number"] += 1
            continue
        template = group(p)
        value = int(sha256(f"{seed} {template}".encode()).hexdigest()[:8], 16) % 10
        split = "training" if value < 7 else "development" if value == 7 else "calibration"
        splits[split].append(Row(text, p, tree, Fraction(m[1].replace(",", "")), template))
    if sum(map(len, splits.values())) + sum(skipped.values()) != SOURCE["rows"]:
        raise ValueError("Incomplete partition")
    if len({x.template for rows in splits.values() for x in rows}) != sum(
        len({x.template for x in rows}) for rows in splits.values()
    ):
        raise ValueError("Overlapping partitions")
    return splits, skipped


def features(rows, mode):
    inputs, labels = [], []
    for row in rows:
        try:
            vectors = pair_features(row.problem, mode)
        except Unsupported:
            if mode != "blind":
                raise
            continue
        inputs.extend(vectors)
        labels.extend(label_pairs(row.tree, len(row.problem.values)))
    return inputs, labels


def fit(vectors, labels, mode, alpha, minimum):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    frequency = Counter(t for v in vectors for t in v)
    transform = DictVectorizer()
    x = transform.fit_transform({k: 1 for k in terms if frequency[k] >= minimum} for terms in vectors)
    penalty = {"alpha": alpha} if "alpha" in LogisticRegression().get_params() else {"C": 1 / alpha}
    model = LogisticRegression(**penalty, tol=1e-6, max_iter=450, random_state=93271)
    with threadpool_limits(limits=1):
        model.fit(x, labels)
    if model.n_iter_.max() >= 450:
        raise ValueError("convergence")
    scale = 1024
    bias = model.intercept_
    coefficients = model.coef_
    if len(model.classes_) == 2:
        import numpy as np

        bias = np.r_[0, bias]
        coefficients = np.vstack((np.zeros_like(coefficients), coefficients))
    weights = {
        k: (column * scale).round().astype(int).tolist()
        for k, column in zip(transform.get_feature_names_out(), coefficients.T, strict=True)
    }
    return Edges(
        mode,
        tuple(model.classes_.tolist()),
        (bias * scale).round().astype(int).tolist(),
        weights,
        scale,
    )


def score(rows, predict):
    totals = Counter(rows=len(rows), answered=0, exact=0, scalar=0)
    sizes = defaultdict(Counter)
    for x in rows:
        size = sizes[len(x.problem.values)]
        size["rows"] += 1
        try:
            y = predict(x.problem)
        except Unsupported:
            continue
        for counts in (totals, size):
            counts["answered"] += 1
            counts["scalar"] += y.value == x.gold
            counts["exact"] += y.expression == x.tree
            if y.confidence > 0.9:
                counts["above_90"] += 1
                counts["above_90_wrong"] += y.expression != x.tree
    return dict(totals, by_arity=sizes)


def experiments(rows, dev, grid):
    models = {}
    results = {}
    for mode in VIEWS:
        vectors, labels = features(rows, mode)
        best = (-1, -1)
        trials = []
        for alpha, minimum in grid:
            trial = fit(vectors, labels, mode, alpha, minimum)
            d = score(dev, trial.predict)
            trials.append({"alpha": alpha, "minimum": minimum, "features": len(trial.weights), "result": d})
            rank = (d["exact"], -len(trial.weights))
            if rank > best:
                best = rank
                models[mode] = trial
        results[mode] = {"trials": trials, "labels": Counter(labels)}
    joint = []
    for weight in (0, 0.25, 0.5, 0.75, 1):

        def predict(p, w=weight):
            return combine(p, models["edges"], models["abstract"], w)

        joint.append({"weight": weight, "result": score(dev, predict)})
    results["joint"] = joint
    chosen = max(joint, key=lambda row: row["result"]["exact"])["weight"]
    return models, results, chosen


def train(args):
    import sklearn

    splits, skipped = training_rows()
    report = {
        "source": SOURCE["sha256"],
        "protocol": digest(PROTOCOL),
        "sklearn": sklearn.__version__,
        "omitted": skipped,
        "groups": {
            k: {
                "rows": len(v),
                "templates": len({r.template for r in v}),
                "hash": sha256("\n".join(r.text for r in v).encode()).hexdigest(),
            }
            for k, v in splits.items()
        },
    }
    grid = [(2, 2), (6, 3), (1, 3), (12, 5)] if args.grid else [(2, 2)]
    models, report["development"], weight = experiments(splits["training"], splits["development"], grid)
    report["weight"] = weight
    data = {"models": {k: asdict(m) for k, m in models.items()}, "weight": weight}
    if args.model:
        args.model.write_text(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")
        report["model"] = digest(args.model)
        report["model_bytes"] = args.model.stat().st_size
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true", required=True)
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = train(args)
    if args.output:
        args.output.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(report["groups"], report["omitted"])
    for name, d in report["development"].items():
        print(
            name,
            [
                (
                    t.get("weight", t.get("alpha")),
                    t.get("features"),
                    t["result"]["exact"],
                    t["result"]["scalar"],
                    t["result"].get("above_90"),
                    t["result"].get("above_90_wrong"),
                )
                for t in (d if name == "joint" else d["trials"])
            ],
        )


if __name__ == "__main__":
    main()
