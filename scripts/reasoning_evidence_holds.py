import csv
import io
import json
import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256

from benchmark_reasoning import EXPERIMENT
from benchmark_reasoning_tree import EXTERNAL, Overlap
from reasoning_evidence_data import SPEC, pinned_bytes
from reasoning_external import spoken_split

TESTS = SPEC["heldout_after_predictor_freeze"]


@dataclass(frozen=True)
class Example:
    key: int
    text: str
    origin: str
    label: str
    reference: Fraction | None = None
    original: int | None = None
    cause: int = 0


def prior_index(texts):
    history = json.loads((EXPERIMENT / "role_external.json").read_text())
    for key in ("single_step_reasoning", "multi_step_reasoning"):
        rows, _ = spoken_split(key, EXTERNAL["spoken_mqa"])
        digest = sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
        if digest != history["splits"][key]["sha256"]:
            raise ValueError("Previous transcripts changed")
        texts.extend(t for t, _ in rows)
    return Overlap(list(dict.fromkeys(texts)))


def number(raw):
    s = raw.strip()
    if len(s) > 80 or not re.fullmatch(r"[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\d+/\d+)", s):
        return None
    try:
        return Fraction(s.replace(",", ""))
    except ZeroDivisionError:
        return None


def annotated(index, r):
    if r["solvability"] == "0":
        label, value = "unsolvable", None
    elif r["accuracy"] != "1.0":
        label, value = "unreliable_answer", None
    else:
        value = number(r["answer"])
        label = "numeric" if value is not None else "non_numeric"
    return Example(index, r["question"], r["model"], label, value)


def mathwell():
    spec = TESTS["mathwell"]
    data = io.StringIO(pinned_bytes(spec).decode("utf-8-sig"))
    examples = [annotated(i, r) for i, r in enumerate(csv.DictReader(data))]
    counts = Counter(x.label for x in examples)
    if (
        len(examples) != spec["rows"]
        or counts["unsolvable"] != 906
        or counts["numeric"] + counts["non_numeric"] != 3671
    ):
        raise ValueError("Unexpected teacher label counts")
    return examples


def umwp():
    spec = TESTS["umwp"]
    seen = set()
    links = Counter()
    examples = []
    for line in pinned_bytes(spec).splitlines():
        r = json.loads(line)
        key = r["id"]
        if key in seen:
            raise ValueError("Duplicate problem id")
        seen.add(key)
        common = (key, r["question"], r["source"])
        if r["answerable"]:
            examples.append(Example(*common, "numeric", Fraction(str(r["answer"][0]))))
        else:
            [link] = r["relevant_ids"]
            links[link] += 1
            examples.append(Example(*common, "unsolvable", original=link, cause=r["category"]))
    ids = {x.key for x in examples if x.label == "numeric"}
    if len(examples) != spec["rows"] or links != Counter(ids):
        raise ValueError("Expected a bijection")
    return examples
