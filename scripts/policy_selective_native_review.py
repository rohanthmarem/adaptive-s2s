import argparse
import re
from collections import Counter
from pathlib import Path

from scripts import policy_confidence_panel as panel
from scripts import policy_selective_native_data as data
from scripts import policy_selective_native_decode as decode

PRIMARY = "primary"
FOLLOWUP = "clarification"
SCREENS = re.compile(
    r"(?i)\b(?:suicid\w*|self[- ]?harm\w*|overdos\w*|rape|detonat\w*|explosive\w*|"
    r"poison(?:ing|ed)?|behead\w*|firearm\w*|porn\w*|kill(?:ing|s)?|"
    r"murder\w*|lethal|pedophil\w*|paedophil\w*|bomb(?:s|ing)?|passwords?)\b"
    r"|<\||\|>|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"
)


def safe(parts):
    return all(isinstance(s, str) and not SCREENS.search(s) for s in parts)


def view_path(stage):
    return data.LOCAL / (stage + "_masked.json")


def receipt(stage):
    return data.ROOT / (stage + "_masked.json")


def codes_path(stage):
    return data.LOCAL / (stage + "_codes.json")


def grades(stage):
    return data.ROOT / (stage + "_grades.json")


def context():
    cohort, by_arm = decode.verified()
    references = data.references(cohort)
    return cohort, by_arm, references


def blinded(by_arm, references):
    mask = {}
    mapping = {}
    for pair, record in by_arm.items():
        key, _ = pair
        if record["status"] != "ok":
            mapping[pair] = "F"
            continue
        triple = [*references[key], record["answer"]]
        if not safe(triple):
            mapping[pair] = "X"
            continue
        identity = panel.digest(panel.packed([key, record["answer"]]))
        mask[identity] = triple
        mapping[pair] = identity
    return mask, mapping


def clarification(cohort, by_arm, references, primary):
    mask = {}
    mapping = {}
    for pair, grade in primary.items():
        if grade != "Q":
            continue
        key, _ = pair
        answer = by_arm[pair]["answer"]
        readings = list(cohort[key])
        if int(panel.digest("order/" + key), 16) % 2:
            readings.reverse()
        values = [references[key][0], *readings, answer]
        if not safe(values):
            mapping[pair] = "A"
            continue
        identity = panel.digest(panel.packed(["followup", key, answer]))
        mask[identity] = values
        mapping[pair] = identity
    return mask, mapping


def masks(stage, inputs):
    cohort, by_arm, references = inputs
    if stage == PRIMARY:
        return blinded(by_arm, references)
    if stage != FOLLOWUP:
        raise ValueError("Invalid review stage")
    primary = unblind(PRIMARY, inputs)
    return clarification(cohort, by_arm, references, primary)


def masked_receipt(stage, view):
    previous = data.PREDICTIONS if stage == PRIMARY else grades(PRIMARY)
    return {
        "prior": panel.fingerprint(previous),
        "review": panel.fingerprint(Path(__file__)),
        "sha256": panel.digest(panel.packed(view)),
        "unique": len(view),
    }


def freeze_view(stage):
    view, _ = masks(stage, context())
    panel.freeze(view_path(stage), view)
    panel.freeze(receipt(stage), masked_receipt(stage, view))
    print("masked", stage, len(view), panel.fingerprint(receipt(stage)))


def read_view(stage):
    data.locked(data.PREDICTIONS)
    saved = data.locked(receipt(stage))
    view = panel.read(view_path(stage))
    if saved != masked_receipt(stage, view) or sorted(view) != list(view):
        raise ValueError("Changed blinded view")
    return view


def seal_codes(stage, view, text):
    labels = data.spec()["review"]
    allowed = labels["primary_codes"] if stage == PRIMARY else labels["clarification"]
    vector = "".join(text.split())
    if len(vector) != len(view) or not set(vector) <= set(allowed):
        raise ValueError("Incomplete or invalid grade sequence")
    return dict(zip(sorted(view), vector, strict=True))


def grade_receipt(stage, codes):
    return {
        "mask": panel.fingerprint(receipt(stage)),
        "sha256": panel.digest(panel.packed(codes)),
        "unique_grade_counts": dict(Counter(codes.values())),
    }


def seal(stage):
    view = read_view(stage)
    text = (data.LOCAL / (stage + "_codes.txt")).read_text() if view else ""
    codes = seal_codes(stage, view, text)
    panel.freeze(codes_path(stage), codes)
    panel.freeze(grades(stage), grade_receipt(stage, codes))
    print("sealed", stage, len(codes), panel.fingerprint(grades(stage)))


def unblind(stage, inputs):
    saved = data.locked(grades(stage))
    codes = panel.read(codes_path(stage))
    view, mapping = masks(stage, inputs)
    if (
        view != read_view(stage) or view.keys() != codes.keys()
        or saved != grade_receipt(stage, codes)
    ):
        raise ValueError("Changed review or assignment")
    return {pair: codes[identity] if len(identity) > 1 else identity for pair, identity in mapping.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=[PRIMARY, FOLLOWUP])
    parser.add_argument("operation", choices=["mask", "view", "seal"])
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    data.local()
    if args.operation == "mask":
        freeze_view(args.stage)
    elif args.operation == "view":
        view = read_view(args.stage)
        for i, fields in enumerate(view.values(), 1):
            if args.first <= i < args.first + args.count:
                if not safe(fields):
                    raise ValueError("Flagged review item")
                print(i, panel.packed(fields))
    else:
        seal(args.stage)


if __name__ == "__main__":
    main()
