import json
import re
from decimal import Decimal, localcontext
from fractions import Fraction
from hashlib import sha256
from urllib.request import urlopen

from benchmark_reasoning import EXPERIMENT
from reasoning_numeric_references import PUBLIC, Trial

PROTOCOL = EXPERIMENT / "expression_protocol.json"
LABELS = EXPERIMENT / "expression_labels.json"
SPEC = json.loads(PROTOCOL.read_text())
SOURCES = SPEC["held_out"]
_MASKED_WORDS = frozenset(
    [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "seventy",
        "eighty",
        "ninety",
        "hundred",
        "thousand",
        "million",
        "decimal",
        "point",
        "half",
        "quarter",
        "quarters",
        "negative",
    ]
)
_LEXEME = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:[.,]\d+)*|[-+/^*%$×÷]")


def masked(text):
    output = []
    for t in _LEXEME.findall(text.lower().replace("’", "'")):
        if t[0].isdigit() or t in _MASKED_WORDS:
            if output[-1:] != ["#"]:
                output.append("#")
        else:
            output.append(t)
    return " ".join(output)


def fetch(url, size, checksum):
    with urlopen(url, timeout=10) as response:
        data = response.read(size + 1)
    if len(data) != size or sha256(data).hexdigest() != checksum:
        raise ValueError("Public source changed")
    return data


def records():
    source = PUBLIC["clinc"]
    data = json.loads(fetch(source["url"], source["bytes"], source["sha256"]))
    for split, (size, targets) in SOURCES["clinc"]["splits"].items():
        rows = data[split]
        if len(rows) != size or sum(k in SOURCES["clinc"]["targets"] for t, k in rows) != targets:
            raise ValueError("Incomplete CLINC split")
        yield "clinc", split, rows
    source = SOURCES["slurp"]
    for split, (size, targets, n, checksum) in source["splits"].items():
        url = source["url"].format(revision=source["revision"], split=split)
        data = fetch(url, n, checksum)
        rows = [
            (r["sentence"], r["scenario"] + "_" + r["action"]) for r in map(json.loads, data.splitlines())
        ]
        if len(rows) != size or sum(k in source["targets"] for t, k in rows) != targets:
            raise ValueError("Incomplete SLURP split")
        yield "slurp", split, rows


def labeled(rows, source, split, annotations):
    seen = set()
    for i, (text, intent) in enumerate(rows):
        if intent not in SOURCES[source]["targets"]:
            yield Trial(i, text, intent, "control", reference=split)
            continue
        entry = annotations[str(i)]
        seen.add(str(i))
        kind = entry[0]
        if len(entry) == 1:
            yield Trial(i, text, intent, kind, reference=split)
            continue
        value, unit = entry[1:]
        with localcontext() as ctx:
            ctx.prec = 36
            gold = Fraction(Decimal(value).sqrt()) if kind == "root" else Fraction(value)
        yield Trial(i, text, intent, kind, gold, unit, reference=split)
    if seen != annotations.keys():
        raise ValueError("Mismatched annotation keys")
