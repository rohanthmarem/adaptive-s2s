import argparse
from collections import Counter
from datetime import datetime
from pathlib import PurePosixPath

from policy_iud import EXP, check, read, save, sha, stamp
from policy_iud.catalog import bound, words
from policy_iud.options import CHOICES, KEY, checked
from policy_iud.protocol import DESIGN, GUARD, LOCK, OUT, REPLAY, SCORES, SEAL, STAGES, committed
from policy_iud.reference import raw_cache

POST = EXP / "intent.json"


def match(entry, answer, raw):
    tokens = []
    source = []
    for line in raw.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        text, value = line.rsplit(None, 1)
        lexical = words(text)
        tokens.extend(lexical)
        source.extend([{0: 0, 1: 1, 2: -1, 3: 1}[int(value)]] * len(lexical))
    if tokens != entry["words"]:
        return "words_differ"
    agreement = []
    for option in entry["options"]:
        marks = [0] * len(tokens)
        for (a, b), (role, _) in zip(entry["entities"], option["roles"], strict=True):
            marks[a:b] = [role] * (b - a)
        agreement.append(marks == source)
    if all(agreement):
        return "indistinguishable"
    if agreement[answer]:
        return "intended_only"
    if agreement[1 - answer]:
        return "opposite_only"
    return "neither"


def token_files(online):
    committed(SEAL)
    committed(SCORES)
    check(SEAL, read(SCORES)["seal"])
    rows, _, _ = bound()
    waves = {row["sha"]: PurePosixPath(p).stem for p, row in rows.items() if p.endswith(".wav")}
    annotations = {PurePosixPath(p).stem: row for p, row in rows.items() if p.startswith("data/gold_label_txt/") and p.endswith(".txt")}
    labels = checked(KEY)
    catalog = checked(CHOICES)
    paths = {k: annotations[waves[k]] for area in labels.values() for k in area}
    files = {row["sha"]: row for row in paths.values()}
    if sum(row["size"] for row in files.values()) > 200000:
        raise ValueError("Unexpected label data volume")
    sources = {key: raw_cache(row, online) for key, row in files.items()}
    if not all(sources.values()):
        raise ValueError("Retry missing labels")
    result = {}
    for section, group in labels.items():
        counts = Counter()
        for k, row in group.items():
            answer = match(catalog[row["word_id"]], row["correct"], sources[paths[k]["sha"]])
            counts[answer] += 1
        result[section] = dict(counts)
    return {
        "seal": sha(SEAL), "score": sha(SCORES),
        "after_scoring_only": True, "labels_are_independent_listener_ratings": False,
        "source_mapping": stamp(paths), "unique_label_blobs": len(files),
        "matching_word_roles": result, "held_recordings": len(paths),
    }


def trace():
    if REPLAY:
        raise ValueError("Resource accounting applies to the original slot only")
    committed(SEAL)
    settings = read(DESIGN)["compute"]
    logs = sorted((OUT / "guard").glob("*.json"))
    events = [read(f) for f in logs]
    done = [e["stage"] for e in events if e["stage"] != "preflight" and not e["status"] and not e["stop"]]
    if done != list(STAGES) or any(e["lock"] != sha(LOCK) for e in events):
        raise ValueError("Missing or changed stage")
    start, end = (datetime.fromisoformat(settings[k]) for k in ("start", "end"))
    for i, e in enumerate(events):
        a, b = (datetime.fromisoformat(e[k]) for k in ("start", "end"))
        if not start <= a < b <= end or i and datetime.fromisoformat(events[i - 1]["end"]) > a:
            raise ValueError("Overlapping or out-of-window jobs")
        if e["status"] or e["stop"]:
            continue
        initial = e["stage"] == "preflight"
        if (
            e["pressure"] != settings["pressure"] or e["peak_mib"] >= settings["max_mib"]
            or e["growth_mib"] > settings["max_growth_mib"]
            or e["available_gib"] < settings["initial_gib" if initial else "active_gib"]
            or e["free_swap_mib"] < settings["min_swap_mib"]
            or initial and e["seconds"] < settings["stable_s"]
        ):
            raise ValueError("Inconsistent guard results")
    return {"seal": sha(SEAL), "score": sha(SCORES), "attempts": events, "trace": stamp([sha(f) for f in logs])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("observe", "verify"))
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    record = trace()
    result = token_files(args.online)
    if args.operation == "observe":
        save(POST, result)
        save(GUARD, record)
    elif result != read(POST) or record != read(GUARD):
        raise ValueError("Changed audit or guard logs")
    print(result["matching_word_roles"], len(record["attempts"]))


if __name__ == "__main__":
    main()
