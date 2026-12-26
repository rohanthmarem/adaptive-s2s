import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from urllib.request import urlopen

from benchmark_reasoning import EXPERIMENT
from benchmark_reasoning_tree import EXTERNAL, Record, pinned_json, source
from train_reasoning_tree import NUMBER, asdiv, group

from inkling_duplex.reasoning_evidence import Equation
from inkling_duplex.reasoning_quantity import Unsupported
from inkling_duplex.reasoning_tree import Problem, aligned_formula, parse_story

PROTOCOL = EXPERIMENT / "evidence_protocol.json"
SPEC = json.loads(PROTOCOL.read_text())
MODEL = EXPERIMENT / "evidence_model.json"
FIT = EXPERIMENT / "evidence_fit.json"


def pinned_bytes(s):
    with urlopen(s["url"], timeout=10) as response:
        data = response.read(s["bytes"] + 1)
    if len(data) != s["bytes"] or sha256(data).hexdigest() != s["sha256"]:
        raise ValueError("Unexpected source version")
    return data


def equations():
    yield (
        "asdiv",
        [
            Record(t, Fraction(m[1].replace(",", "")) if (m := NUMBER.match(a)) else None, f)
            for t, f, a in asdiv()
        ],
    )
    yield "cogcomp", source("cogcomp")
    d = EXTERNAL["svamp"]
    raw = pinned_json(f"https://raw.githubusercontent.com/arkilpatel/SVAMP/{d['revision']}/SVAMP.json", d)
    yield (
        "svamp",
        [
            Record(
                r["Body"].strip() + " " + r["Question"].strip(),
                Fraction(str(r["Answer"])),
                r["Equation"],
                r["Body"].strip(),
            )
            for r in raw
        ],
    )


def gsm_train():
    spec = SPEC["additional_scalar_verifier_source"]
    raw = pinned_bytes(spec).splitlines()
    if len(raw) != spec["rows"]:
        raise ValueError("Incorrect training data")
    for line in raw:
        r = json.loads(line)
        value = Fraction(r["answer"].rsplit("####", 1)[-1].strip().replace(",", ""))
        yield Record(r["question"], value)


def align(r, p):
    found = []
    for k in range(2, len(p.values) + 1):
        for indices in combinations(range(len(p.values)), k):
            values = tuple(p.values[i] for i in indices)
            try:
                eq = Equation(indices, aligned_formula(r.formula, values))
                if eq.evaluate(p.values) == r.answer:
                    found.append(eq)
            except Unsupported:
                continue
    return found[0] if len(found) == 1 else None


def partition(p):
    spec = SPEC["split"]
    key = sha256(f"{spec['seed']} {group(p)}".encode()).hexdigest()
    i = int(key[:8], 16) % 20
    for name in ("ranker", "verifier", "development", "calibration"):
        lo, hi = spec[name]
        if lo <= i < hi:
            return name, key
    raise ValueError("Incomplete template partitions")


@dataclass(frozen=True)
class Sample:
    source: str
    group_key: str
    record: Record
    problem: Problem
    equation: Equation | None

    def correct(self, proposal):
        return (
            proposal is not None
            and proposal.value == self.record.answer
            and (self.source == "gsm_train" or self.equation == proposal.equation)
        )


def datasets(*, prior_texts=None):
    data = defaultdict(list)
    counts = defaultdict(Counter)
    seen = set()
    for name, rows in [*equations(), ("gsm_train", gsm_train())]:
        c = counts[name]
        for r in rows:
            c["total"] += 1
            if prior_texts is not None:
                prior_texts.append(r.text)
            if r.text.strip() in seen:
                c["exact_repeat"] += 1
                continue
            seen.add(r.text.strip())
            try:
                p = parse_story(r.text)
            except Unsupported:
                c["parser_unsupported"] += 1
                continue
            fold, key = partition(p)
            if name == "gsm_train" and fold == "ranker":
                c["gsm_without_equations"] += 1
                continue
            eq = align(r, p) if name != "gsm_train" else None
            if fold == "ranker" and not eq:
                c["no_verified_equation"] += 1
                continue
            c[fold] += 1
            data[fold].append(Sample(name, key, r, p, eq))
    all_keys = {r.group_key for rows in data.values() for r in rows}
    if len(all_keys) != sum(len({r.group_key for r in rows}) for rows in data.values()):
        raise ValueError("Template group overlap")
    return data, counts


def manifests(data):
    return {
        k: {
            "rows": len(rs),
            "groups": len({x.group_key for x in rs}),
            "sha256": sha256("\n".join(x.record.text for x in rs).encode()).hexdigest(),
            "full": sum(bool(x.equation and len(x.equation.indices) == len(x.problem.positions)) for x in rs),
            "subset": sum(
                bool(x.equation and len(x.equation.indices) < len(x.problem.positions)) for x in rs
            ),
        }
        for k, rs in data.items()
    }
