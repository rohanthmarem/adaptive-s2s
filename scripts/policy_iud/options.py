import argparse
import re
from collections import Counter
from pathlib import Path, PurePosixPath

from policy_iud import EXP, METADATA, SOURCE, SPLIT, WORK, read, save, sha, stamp
from policy_iud.catalog import bound, template, words

CHOICES = WORK / "choices.json"
REQUESTS = WORK / "requests.json"
TRAIN = WORK / "fit.json"
KEY = WORK / "sealed.json"
CONTRACT = EXP / "options.json"


def locate(text, phrase):
    width = len(phrase)
    found = [(k, k + width) for k in range(len(text) - width + 1) if text[k:k + width] == phrase]
    if width == 0 or len(found) != 1:
        raise ValueError("Unresolved instruction argument")
    return found[0]


def spoken(text):
    if not re.fullmatch(r"[A-Za-z .,()]+", text):
        raise ValueError("Unexpected plan text")
    body = " ".join(text.replace("(", "").replace(")", "").split()).rstrip(".")
    if words(body) != words(text) or not body or "." in body:
        raise ValueError("Plan wording changed")
    return body + "."


def actions(record):
    text = words(record["instruction"])
    entities = sorted((locate(text, words(s)), s) for s in record["all_referents"])
    if any(a[0][1] > b[0][0] for a, b in zip(entities, entities[1:])):
        raise ValueError("Overlapping arguments")
    variants = []
    for phrase, semantic in zip(record["prosody_clarification"], record["intent_groundtruth"], strict=True):
        interpretation = spoken(phrase["interpretation"])
        roles = []
        for bounds, name in entities:
            flags = [
                name in semantic[key + "_intent_referents"] for key in ("goal", "detail", "avoidance")
            ]
            if sum(flags) > 1:
                raise ValueError("Conflicting roles")
            goal, detail, avoid = flags
            roles.append([int(goal) - int(detail) + int(avoid), int(bool(semantic["all_details"].get(name)))])
        variants.append({"plan": interpretation, "roles": roles})
    if len(variants) != 2 or words(variants[0]["plan"]) == words(variants[1]["plan"]):
        raise ValueError("Expected two different plans")
    ordered = sorted(variants, key=lambda r: stamp([text, r["plan"]]))
    entry = {"words": list(text), "entities": [list(span) for span, name in entities], "options": ordered}
    return entry, [ordered.index(row) for row in variants]


def response(option, choice, mode):
    if choice not in (0, 1):
        raise ValueError("Expected one plan")
    if mode == "choice_only":
        return ("One.", "Two.")[choice]
    if mode == "repeat":
        return option["plan"]
    action = option["plan"].removesuffix(".")
    if mode == "confirm":
        return "Do you mean " + action[0].lower() + action[1:] + "?"
    raise ValueError("Unrecognized format")


def partitions(matrix, inputs, labels):
    requests, answer = {}, {}
    for section, group in matrix.items():
        area = {}
        for s, i, v, key in group:
            word_id = stamp(words(inputs[i]))
            if key in requests:
                raise ValueError("Duplicate audio")
            requests[key] = word_id
            area[key] = {
                "correct": labels[i][v - 1], "speaker": stamp(s),
                "family": stamp(template(inputs[i])), "word_id": word_id,
            }
        answer[section] = area
    return requests, answer


def balance(sets):
    for area in sets.values():
        grouped = Counter((r["speaker"], r["word_id"], r["correct"]) for r in area.values())
        for (person, key, answer), number in grouped.items():
            if number != 1 or grouped[person, key, 1 - answer] != 1:
                raise ValueError("Expected complementary plans for each speaker and instruction")
    fit, blind = sets["fit"], sets["blind"]
    for field in ("speaker", "family", "word_id"):
        if {r[field] for r in fit.values()} & {r[field] for r in blind.values()}:
            raise ValueError("Overlapping development and blind assignments")


def prepare():
    _, matrix, inputs = bound()
    choices = {}
    labels = {}
    for item in read(SOURCE / PurePosixPath(METADATA).name):
        entry, orientation = actions(item)
        choices[stamp(entry["words"])] = entry
        labels[item["id"]] = orientation
    requests, answer = partitions(matrix, inputs, labels)
    balance(answer)
    if set(requests.values()) != set(choices):
        raise ValueError("Incomplete plan catalog")
    lengths = [len(words(opt["plan"])) for r in choices.values() for opt in r["options"]]
    fit = answer.pop("fit")
    summary = {
        "method": sha(Path(__file__)), "split": sha(SPLIT),
        "source_field": "prosody_clarification.interpretation",
        "source_order": "scripts/prosody_utils/prosody_feature_extraction.py:262",
        "presentation": "both_candidate_interpretations_sorted_by_hash_of_common_instruction_and_plan",
        "rendering": "preserve_words_remove_parentheses_normalize_whitespace_and_final_stop",
        "speaker_ids_and_answer_indices_in_requests": False,
        "source_cue_or_demonstration_in_options": False,
        "spoken_response_options": len(lengths), "max_words": max(lengths), "min_words": min(lengths),
        "paired_requests": len(requests) // 2, "fit_pairs": len(fit) // 2,
        "fit_and_primary_speaker_overlap": 0, "fit_and_primary_family_overlap": 0,
        "fit_and_primary_transcript_overlap": 0,
        "published_semantic_roles_differ": sum(r["options"][0]["roles"] != r["options"][1]["roles"] for r in choices.values()),
        "digests": {f.name: stamp(obj) for f, obj in ((CHOICES, choices), (REQUESTS, requests), (TRAIN, fit), (KEY, answer))},
    }
    return summary, [(CHOICES, choices), (REQUESTS, requests), (TRAIN, fit), (KEY, answer)]


def checked(path):
    table = read(CONTRACT)
    if table["method"] != sha(Path(__file__)) or table["split"] != sha(SPLIT) or table["digests"][path.name] != sha(path):
        raise ValueError("Changed option manifest")
    return read(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("freeze", "verify"))
    args = parser.parse_args()
    result, assignments = prepare()
    if args.operation == "freeze":
        for path, obj in assignments:
            save(path, obj)
        save(CONTRACT, result)
    elif result != read(CONTRACT) or any(checked(p) != v for p, v in assignments):
        raise ValueError("Changed catalog")
    print(sha(CONTRACT), result["spoken_response_options"], result["published_semantic_roles_differ"])


if __name__ == "__main__":
    main()
