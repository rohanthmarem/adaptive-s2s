import ast
import csv
import io
import json
import operator
import re
import struct
import zlib
from dataclasses import dataclass, replace
from decimal import Decimal, localcontext
from fractions import Fraction
from hashlib import sha256
from urllib.request import urlopen

from benchmark_reasoning import EXPERIMENT, digest
from reasoning_external import RemoteColumns

PROTOCOL = EXPERIMENT / "numeric_protocol.json"
LABELS = EXPERIMENT / "numeric_clinc_labels.json"
LABEL_SHA = "d34d94649657d66d072120fd5766b468822ad16369afc61f75b4c1243684a08e"
PUBLIC = json.loads(PROTOCOL.read_text())["public"]
METERS = {
    "millimeter": "0.001",
    "centimeter": "0.01",
    "meter": "1",
    "kilometer": "1000",
    "inch": "0.0254",
    "foot": "0.3048",
    "yard": "0.9144",
    "mile": "1609.344",
}
TEMPS = ("Celsius", "Fahrenheit", "Kelvin")
VOLUMES = {"liter", "milliliter", "cup", "gallon", "quart", "pint", "fluid ounce", "teaspoon", "tablespoon"}
OPS = {"plus": operator.add, "minus": operator.sub, "times": operator.mul, "divided by": operator.truediv}


@dataclass(frozen=True)
class Trial:
    index: int
    text: str
    intent: str
    kind: str
    gold: Fraction | None = None
    unit: str = ""
    slots: tuple = ()
    cluster: int | None = None
    reference: str = ""


def clean_test_csv(source):
    url = source["url"]
    try:
        raw = read_member(url, source)
    except OSError:
        raw = read_member(url.replace("/records/", "/api/records/") + "/content", source)
    fields = struct.unpack_from("<4s5H3L2H", raw)
    name_end = 30 + fields[-2]
    start = name_end + fields[-1]
    if fields[0] != b"PK\x03\x04" or fields[3] != 8 or raw[30:name_end] != source["member"].encode():
        raise ValueError("Unexpected ZIP member")
    if fields[8] != source["csv_bytes"] or len(raw) - start != fields[7]:
        raise ValueError("Unexpected metadata")
    decompressor = zlib.decompressobj(-15)
    data = decompressor.decompress(raw[start:], fields[8] + 1)
    if not decompressor.eof or len(data) != fields[8] or sha256(data).hexdigest() != source["csv_sha256"]:
        raise ValueError("Unexpected transcript data")
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def read_member(url, source):
    with RemoteColumns(url, source["file_size"]) as stream:
        stream.seek(source["offset"])
        return stream.read(source["range_length"])


def temperature(amount, source, target):
    kelvin = {
        "Kelvin": amount,
        "Fahrenheit": (amount + Fraction("459.67")) * 5 / 9,
        "Celsius": amount + Fraction("273.15"),
    }[source]
    if kelvin < 0:
        return None
    return {
        "Kelvin": kelvin,
        "Fahrenheit": kelvin * 9 / 5 - Fraction("459.67"),
        "Celsius": kelvin - Fraction("273.15"),
    }[target]


def labeled_question(i, text, sem):
    intent = sem["intent"]
    s = sem["slots"]
    if intent == "SimpleMath":
        a, b = Fraction(str(s["number1"])), Fraction(str(s["number2"]))
        op = s["op"].strip()
        return Trial(i, text, intent, "arithmetic", OPS[op](a, b), slots=(op, a, b))
    if intent == "UnitConversion":
        a, source, target = Fraction(str(s["amount"])), s["unit1"], s["unit2"]
        key = ("convert", a, source, target)
        if source in METERS and target in METERS:
            return Trial(
                i,
                text,
                intent,
                "length",
                a * Fraction(METERS[source]) / Fraction(METERS[target]),
                target,
                key,
            )
        if source in TEMPS and target in TEMPS:
            result = temperature(a, source, target)
            return Trial(
                i,
                text,
                intent,
                "temperature" if result is not None else "invalid_temperature",
                result,
                target,
                key,
            )
        if {source, target} == {"liter", "milliliter"}:
            value = a * 1000 if source == "liter" else a / 1000
            return Trial(i, text, intent, "metric_volume", value, target, key)
        if {source, target} <= VOLUMES:
            return Trial(i, text, intent, "unmarked_volume", None, target, key)
    if intent not in PUBLIC["timers"]["controls"]:
        raise ValueError("Unrecognized semantic label")
    return Trial(i, text, intent, "control")


def timers():
    spec = PUBLIC["timers"]
    rows = clean_test_csv(spec)
    speakers = {}
    streams = {k: [] for k in spec["predict_separately"]}
    for i, r in enumerate(rows):
        speaker = speakers.setdefault(r["speakerId"], len(speakers))
        gold = labeled_question(i, r["transcription"], ast.literal_eval(r["semantics"]))
        for name, values in streams.items():
            values.append(
                replace(gold, text=r[name], cluster=speaker, reference=r["formatted_transcription"])
            )
    if len(rows) != spec["rows"] or len(speakers) != 10:
        raise ValueError("Incomplete speaker groups")
    return streams


def clinc():
    spec = PUBLIC["clinc"]
    with urlopen(spec["url"], timeout=10) as s:
        raw = s.read(spec["bytes"] + 1)
    if len(raw) != spec["bytes"] or sha256(raw).hexdigest() != spec["sha256"] or digest(LABELS) != LABEL_SHA:
        raise ValueError("Changed intent data")
    data = json.loads(raw)
    annotated = json.loads(LABELS.read_text())
    matched = 0
    for split, count in spec["splits"].items():
        if len(data[split]) != count:
            raise ValueError("Missing intent rows")
        for i, (text, intent) in enumerate(data[split]):
            if intent not in spec["intent_targets"]:
                yield Trial(i, text, intent, "control" if split == "test" else "out_of_scope")
                continue
            if split != "test":
                raise ValueError("Unlabeled target")
            metadata = annotated[intent][str(i)]
            kind = metadata[0]
            matched += 1
            if len(metadata) == 1:
                yield Trial(i, text, intent, kind)
                continue
            value, unit = metadata[1:]
            with localcontext() as context:
                context.prec = 32
                gold = Fraction(Decimal(value).sqrt()) if kind == "root" else Fraction(value)
            yield Trial(i, text, intent, kind, gold, unit)
    if matched != 60:
        raise ValueError("Missing CLINC labels")


def plural(unit):
    return {"foot": "feet", "inch": "inches"}.get(unit, unit if unit in TEMPS else unit + "s")


def counterfactuals(trials):
    flip = {"plus": "minus", "minus": "plus", "divided by": "times", "times": "divided by"}
    for r in trials:
        if r.kind == "arithmetic":
            op, a, b = r.slots
            new = flip[op]
            if r.text.count(" " + op + " ") != 1:
                raise ValueError("Unexpected arithmetic prompt")
            if new != "divided by" or b != 0:
                yield (
                    "operator",
                    r,
                    replace(
                        r,
                        text=r.text.replace(" " + op + " ", " " + new + " "),
                        gold=OPS[new](a, b),
                        slots=(new, a, b),
                    ),
                )
            if op in ("minus", "divided by") and a != b and a:
                nums = re.findall(r"\d+(?:\.\d+)?", r.text)
                if list(map(Fraction, nums)) != [a, b]:
                    raise ValueError("Unexpected source operands")
                order = iter(nums[::-1])
                revised = re.sub(r"\d+(?:\.\d+)?", lambda _, ordered=order: next(ordered), r.text)
                yield "swap", r, replace(r, text=revised, gold=OPS[op](b, a), slots=(op, b, a))
        elif r.kind in {"length", "temperature"}:
            _, a, source, target = r.slots
            choices = METERS if r.kind == "length" else TEMPS
            available = [u for u in choices if u not in (source, target)]
            new = available[r.index % len(available)]
            pattern = r"\b(?:" + target + "|" + plural(target) + r")\b"
            revised, n = re.subn(pattern, plural(new), r.text, flags=re.IGNORECASE)
            if n != 1:
                raise ValueError("Unexpected requested unit")
            gold = (
                temperature(a, source, new)
                if r.kind == "temperature"
                else a * Fraction(METERS[source]) / Fraction(METERS[new])
            )
            yield (
                "target",
                r,
                replace(r, text=revised, gold=gold, unit=new, slots=("convert", a, source, new)),
            )
