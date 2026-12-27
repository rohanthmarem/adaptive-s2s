from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

BASE = Path("out/reasoning_contrast_offer")
EXP = Path("experiments/reasoning")
ARMS = ("adaptive", "oracle", "oracle_open_scope", "midpoint", "ungated_diagnostic")
POSITIVES = ("raw", "spoken")


def document(name):
    return EXP / f"contrast_offer_{name}.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stream(path, expected):
    require(checksum(path) == expected, "File digest mismatch")
    with path.open() as data:
        for line in data:
            yield json.loads(line)


def independently_reconstruct(raw, donors, cards):
    confirmed = Counter()
    for group, cells in raw.items():
        for (key, doubt), row in cells.items():
            if not doubt:
                continue
            body, role, _, service = row
            original = group not in donors
            earlier = donors.get(group, body["prior"])
            alternatives = cards[(service, earlier)]
            require(alternatives, "Unrecognized earlier proposal")
            actual = cards[(service, body["current"])]
            require(
                any(
                    {t["key"]: t["value"] for t in row["terms"]} == dict(body["fields"])
                    for row in actual
                ),
                "Lost literal",
            )
            valid = set()
            for current in actual:
                for donor in alternatives:
                    prior = {term["key"]: term for term in donor["terms"]}
                    if (
                        prior.keys() != dict(body["fields"]).keys()
                        or current["extras"] != donor["extras"]
                        or current["count"] != donor["count"]
                    ):
                        continue
                    original_values = {
                        f["key"]: f["canonical"] for f in current["terms"]
                    }
                    if prior.keys() != original_values.keys():
                        continue
                    for stable, marker in prior.items():
                        if original and marker["canonical"] != original_values[stable]:
                            continue
                        earlier_text = earlier
                        if not original:
                            earlier_text = (
                                earlier[: marker["start"]]
                                + dict(body["fields"])[stable]
                                + earlier[marker["stop"] :]
                            )
                        delta = next(k for k in prior if k != stable)
                        if (
                            earlier_text == body["prior"]
                            and prior[delta]["canonical"] != original_values[delta]
                        ):
                            valid.add(delta)
            require(valid == {key} == {role}, "Unverifiable change")
            confirmed["original" if original else "edited"] += 1
    return confirmed


def verify_blocks(blocks, reported):
    actions = reported["arms"]
    require(len(blocks) == reported["quartets"], "Incomplete quartet count")
    checks = Counter()
    words = Counter()
    for cells in blocks.values():
        require(
            len(cells) == 4 and len({v[0]["prior"] for v in cells.values()}) == 2,
            "Incomplete change crossing",
        )
        for (key, doubt), (body, _, _, _) in cells.items():
            require(body == cells[key, not doubt][0], "Unmatched text between readings")
        require(
            len(
                {
                    (v[0]["reaction"], v[0]["current"], str(v[0]["fields"]))
                    for v in cells.values()
                }
            )
            == 1,
            "Changed surface wording",
        )
        if all(v[2]["text"] == "defer" for v in cells.values()):
            words[body["reaction"]] += 1
        checks["scope_loss"] += int(
            all(v[2]["oracle_open_scope"] != "defer" for v in cells.values())
            and any(v[2]["oracle"] == "defer" for v in cells.values())
        )
        checks["underlying_change_unresolved"] += int(
            any(v[2]["oracle_open_scope"] == "defer" for v in cells.values())
        )
    for arm, metrics in actions.items():
        observed = Counter()
        for cells in blocks.values():
            correct = 0
            misses = 0
            for (key, doubt), (_, _, decisions, _) in cells.items():
                action = decisions[arm]
                query = action not in {"recap", "defer"}
                observed["defer"] += action == "defer"
                observed["questions"] += query
                if doubt:
                    observed["doubt_clarified"] += action == key
                    observed["wrong_term"] += query and action != key
                    misses += action != key
                else:
                    observed["unnecessary"] += query
                correct += action == (key if doubt else "recap")
            observed["strict"] += correct
            observed["all_four"] += correct == 4
            observed["both_doubts"] += misses == 0
            observed["resolved"] += 4 - misses
        require(dict(observed) == metrics, f"Different answer counts for {arm}")
    selected = actions["adaptive"]["questions"]
    eligible = actions["always"]["questions"]
    joint = actions["always"]["both_doubts"]
    probability = Fraction(
        selected * (selected - 1) * (eligible - selected) * (eligible - selected - 1),
        eligible * (eligible - 1) * (eligible - 2) * (eligible - 3),
    )
    require(
        round(float(probability * joint), 3)
        == reported["rate_matched_expectation"]["all_four"],
        "Question matching error",
    )
    checks["wordings_with_a_whole_quartet_deferred"] = len(words)
    checks["control_eligible_turns"] = eligible
    checks["verified_arms"] = len(actions)
    return checks


def recount():
    records = {
        key: json.loads(document(key).read_text())
        for key in ("inputs", "outcomes", "lock", "results")
    }
    report = records["results"]
    lock = records["lock"]
    require(checksum(document("lock")) == report["lock"], "Unregistered results")
    require(
        checksum(document("inputs")) == lock["inputs"]
        and checksum(document("outcomes")) == lock["outcomes_manifest"],
        "Mismatched freeze",
    )
    cards = defaultdict(list)
    for card in stream(BASE / "cards.jsonl", records["inputs"]["source"]):
        if card["act"] == "OFFER":
            cards[(card["service"], card["text"])].append(card)
    blocks = {key: defaultdict(dict) for key in POSITIVES}
    controls = defaultdict(dict)
    donors = {}
    hidden = []
    cue_pairs = defaultdict(set)
    crossing = defaultdict(dict)
    verified = Counter()
    rows = (
        stream(BASE / "inputs/hold.jsonl", records["inputs"]["hashes"]["hold.jsonl"]),
        stream(
            BASE / "outcomes/hold.jsonl", records["outcomes"]["hashes"]["hold.jsonl"]
        ),
        stream(BASE / "predictions.jsonl", lock["predictions"]),
        stream(
            BASE / "inputs/hold.intervene.jsonl",
            records["inputs"]["hashes"]["hold.intervene.jsonl"],
        ),
    )
    last = ""
    for data, truth, guess, arm in zip(*rows, strict=True):
        require(
            last < data["id"] == truth["id"] == guess["id"] == arm["id"],
            "Incorrect record order",
        )
        last = data["id"]
        name, group = truth["panel"], truth["group"]
        body = data["body"]
        decisions = guess["responses"]
        doubt = truth["condition"] == "doubt"
        verified["rows"] += 1
        if name in POSITIVES:
            key = truth["role"]
            blocks[name][group][key, doubt] = (body, key, decisions, truth["service"])
            crossing[name, group][key, doubt] = (
                body["prior"],
                arm["alternate"],
                data["cue"]["three"],
                arm["swapped"],
            )
            if name == "raw":
                cue_pairs[tuple(truth["stimulus"])].add(
                    (doubt, truth["audit_perception"])
                )
        else:
            if name == "multiple":
                donors[group] = body["prior"]
            if name == "undetected_asr":
                hidden.append((group, doubt, body, decisions["adaptive"]))
            controls[name, truth["pair"]][doubt] = tuple(decisions[a] for a in ARMS)
    require(verified["rows"] == lock["rows"], "Lost rows")
    for item in crossing.values():
        for (key, doubt), (history, other, cue, opposite) in item.items():
            partner = next(role for role, state in item if role != key)
            require(
                item[key, not doubt] == (history, other, opposite, cue),
                "Unpaired listener",
            )
            require(
                item[partner, doubt] == (other, history, cue, opposite),
                "Unpaired history",
            )
    independently = {}
    for panel in POSITIVES:
        independently[panel] = verify_blocks(blocks[panel], report["panels"][panel])
    source = independently_reconstruct(blocks["raw"], donors, cards)
    for group, doubt, body, action in hidden:
        require(
            any(
                state == doubt and data[0] == body and data[2]["adaptive"] == action
                for (_, state), data in blocks["raw"][group].items()
            ),
            "Clipping changed a visible input",
        )
    verified["clipping_indistinguishable_turns"] = len(hidden)
    for (name, _), couple in controls.items():
        for i, arm in enumerate(ARMS):
            verified[name + "/" + arm] += couple[True][i] != couple[False][i]
    for name, summary in report["controls"].items():
        for arm in ARMS:
            require(
                verified[name + "/" + arm] == summary["arms"][arm]["switches"],
                "Switch count mismatch",
            )
    for pair in cue_pairs.values():
        require(len(pair) == 2, "Inconsistent listener panel")
    independent_agreement = sum(
        dict(pair)[False] > dict(pair)[True] for pair in cue_pairs.values()
    )
    return {
        "results": checksum(document("results")),
        "script": checksum(Path(__file__)),
        "phase": "after_release_without_refit_or_model_execution",
        "rows": verified["rows"],
        "source_histories": source,
        "panels": independently,
        "verified_crossings": len(crossing),
        "matched_clipped_turns": verified["clipping_indistinguishable_turns"],
        "verified_control_pairs": len(controls),
        "verified_control_arms": len(ARMS),
        "independent_perception": {
            "stimuli": len(cue_pairs),
            "ordered": independent_agreement,
        },
        "simple_utility_equals_right_minus_three_unnecessary": {
            arm: stats["doubt_clarified"] - 3 * stats["unnecessary"]
            for arm, stats in report["panels"]["raw"]["arms"].items()
        },
    }


if __name__ == "__main__":
    payload = recount()
    target = document("recount")
    if target.exists():
        saved = json.loads(target.read_text())
        del saved["created"]
        require(saved == payload, "Existing audit disagrees")
    else:
        payload["created"] = datetime.now(UTC).isoformat(timespec="seconds")
        target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload))
