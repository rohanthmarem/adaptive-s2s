import argparse
import math
from collections import Counter, defaultdict

from scripts import policy_delivery_common as study
from scripts.policy_reply_mask import canonical, fingerprint, require, screened, sha
from scripts.policy_reply_score import runs, words

ARMS = study.ARMS
NAMES = tuple(study.PLAN["secondary"]["arm"])
INTERRUPTED = {"failure": "interrupted"}


def training(rows):
    require(rows and all(isinstance(s, str) and s.strip() for s in rows), "No training inventory")
    texts = sorted(s.strip() for s in rows)
    exact = set(texts)
    normalized = {words(s) for s in exact} - {()}
    shared = {span for tokens in normalized for span in runs(tokens)}

    def overlap(reply):
        tokens = words(reply)
        return [reply.strip() in exact, tokens in normalized, bool(runs(tokens) & shared)]

    return {"count": len(texts), "distinct": len(exact), "digest": fingerprint(texts)}, overlap


def hard_label(probabilities):
    p = list(map(float, probabilities))
    require(
        len(p) == len(study.LABELS)
        and all(math.isfinite(v) and v >= 0 for v in p)
        and abs(sum(p) - 1) <= 1e-8,
        "Invalid posterior",
    )
    return p.index(max(p))


def generation(record, text, visible, stops, specials, decode):
    if record == INTERRUPTED:
        return {
            "key": None, "tokens": None, "interrupted": True,
            "limited": False, "special": False, "marker": False,
        }
    tokens = record["tokens"]
    limited = tokens[-1] not in stops
    actual = tokens if limited else tokens[:-1]
    reply = decode(actual)
    require(isinstance(reply, str), "Decoder must return text")
    key = None
    if reply.strip():
        pair = [text, reply]
        key = fingerprint(pair)
        require(visible.setdefault(key, pair) == pair, "Tuple hash collision")
    return {
        "key": key,
        "tokens": fingerprint(tokens),
        "interrupted": False,
        "limited": limited,
        "special": bool(set(actual) & specials),
        "marker": bool(key and screened(reply)),
    }


def reservations(ledger, phase, receipt, stops, validate):
    expected = {"oracle"} if phase == "requested" else set(NAMES) - {"oracle"}
    failures = defaultdict(list)
    for i, row in enumerate(ledger):
        require(set(row) == expected, "Wrong ledger conditions")
        for arm, record in row.items():
            if record == INTERRUPTED:
                failures[arm].append(i)
            else:
                validate(record, stops)
    aliases = sum(map(len, failures.values()))
    require(
        receipt["logical"] == len(ledger) * len(expected)
        and receipt["rows"] == len(ledger)
        and receipt["stops"] == stops
        and 0 <= receipt["failures"] <= aliases
        and bool(receipt["failures"]) == bool(aliases),
        "Changed interruption inventory",
    )
    return {
        "physical": receipt["physical"],
        "failed_jobs": receipt["failures"],
        "failed_occurrences": dict(failures),
        "ledger_sha256": receipt["digest"],
    }


def project(panel, rows, oracle, probabilities, train, receipts, stops, specials, decode, validate):
    require(len(rows) == len(oracle) == len(probabilities) == 2 * len(panel), "Ledger row count")
    inventories = {
        phase: reservations(ledger, phase, receipts[phase], stops, validate)
        for phase, ledger in (("predictions", rows), ("requested", oracle))
    }
    visible, pairs, wordings = {}, [], set()
    outputs = {arm: [] for arm in ARMS}
    for i, (left, right) in enumerate(panel):
        require(
            left["split"] == right["split"] == "test"
            and left["utterance_id"] == right["utterance_id"]
            and left["family_id"] == right["family_id"]
            and left["text"] == right["text"]
            and left["delivery"] != right["delivery"],
            "Changed matched pair",
        )
        text = left["text"]
        wordings.add(text)
        first = 2 * i
        indices = (first, first + 1)
        require(
            all(rows[first][a] == rows[first + 1][a] for a in ("text", "uniform")),
            "Nonconstant null condition",
        )
        pairs.append({
            "family": fingerprint(left["family_id"]),
            "unit": fingerprint(left["utterance_id"]),
            "wording": fingerprint(text),
            "style": [study.LABELS.index(c["delivery"]) for c in (left, right)],
            "hard": [hard_label(probabilities[j]) for j in indices],
        })
        for j in indices:
            predictions = rows[j] | oracle[j]
            for arm in ARMS:
                outputs[arm].append(
                    generation(predictions[arm], text, visible, stops, specials, decode)
                )
    stats, overlap = training(train)
    return {
        "wording": sorted(wordings, key=fingerprint),
        "replies": [visible[key] for key in sorted(visible)],
        "linkage": {
            "pairs": pairs,
            "arms": outputs,
            "training": stats,
            "overlap": {k: overlap(v[1]) for k, v in visible.items()},
            "reservations": inventories,
        },
    }


def validate_projection(items, expected):
    keys = {fingerprint(k): k for k in study.visible(items, "content")}
    linked = items["linkage"]
    pairs, arms = linked["pairs"], linked["arms"]
    train = linked["training"]
    require(
        set(items) == set(study.FILES)
        and set(linked) == {"pairs", "arms", "training", "overlap", "reservations"}
        and len(pairs) == expected["pairs"]
        and len({p["family"] for p in pairs}) == expected["families"]
        and len({p["unit"] for p in pairs}) == len(pairs)
        and 0 < train["distinct"] <= train["count"]
        and study.digest(train["digest"])
        and {p["wording"] for p in pairs} == set(map(fingerprint, items["wording"]))
        and set(arms) == set(ARMS)
        and all(len(rows) == expected["recordings"] for rows in arms.values())
        and sum(map(len, arms.values())) == expected["occurrences"]
        and set(keys) == set(linked["overlap"])
        and all(
            len(v) == 3 and all(type(x) is bool for x in v)
            for v in linked["overlap"].values()
        ),
        "Wrong panel, visible inventory or exposure count",
    )
    seen = set()
    for i, pair in enumerate(pairs):
        require(
            set(pair) == {"family", "unit", "wording", "style", "hard"}
            and study.digest(pair["unit"])
            and study.digest(pair["family"])
            and len(pair["style"]) == len(pair["hard"]) == len(set(pair["style"])) == 2
            and all(
                type(k) is int and 0 <= k < len(study.LABELS)
                for k in pair["style"] + pair["hard"]
            ),
            "Bad paired labels",
        )
        j = 2 * i
        fixed = ["text", "uniform"]
        if pair["hard"][0] == pair["hard"][1]:
            fixed.append("hard_wide")
        require(all(arms[k][j] == arms[k][j + 1] for k in fixed), "Null control varied")
        for side in range(2):
            index = j + side
            for arm in ARMS:
                row = arms[arm][index]
                key = row["key"]
                require(
                    set(row) == {"key", "tokens", "interrupted", "limited", "special", "marker"}
                    and all(
                        type(row[k]) is bool
                        for k in ("limited", "interrupted", "special", "marker")
                    )
                    and (
                        (
                            row["tokens"] is None and key is None
                            and not row["limited"] and not row["special"] and not row["marker"]
                        )
                        if row["interrupted"] else study.digest(row["tokens"])
                    ),
                    "Bad completion status",
                )
                if key is not None:
                    require(
                        key in keys and fingerprint(keys[key][0]) == pair["wording"],
                        "Wrong wording for completion",
                    )
                    seen.add(key)
            if pair["hard"][side] == pair["style"][side]:
                a, b = arms["hard_wide"][index], arms["oracle"][index]
                require(a["tokens"] != b["tokens"] or a == b, "Same tokens decoded differently")
    require(seen == set(keys), "Missing or unlinked reply")
    jobs = 0
    for phase, names in (("predictions", set(NAMES) - {"oracle"}), ("requested", {"oracle"})):
        record = linked["reservations"][phase]
        failures = record["failed_occurrences"]
        jobs += record["failed_jobs"]
        alias_count = sum(map(len, failures.values()))
        require(
            set(failures) <= names
            and study.digest(record["ledger_sha256"])
            and 0 < record["physical"] <= expected["recordings"] * len(names)
            and all(
                ids and sorted(set(ids)) == ids
                and all(type(i) is int and 0 <= i < expected["recordings"] for i in ids)
                for ids in failures.values()
            )
            and 0 <= record["failed_jobs"] <= min(record["physical"], alias_count)
            and bool(record["failed_jobs"]) == bool(failures),
            "Invalid failed-job count",
        )
        for arm in names & set(ARMS):
            failures_seen = [i for i, row in enumerate(arms[arm]) if row["interrupted"]]
            require(failures_seen == failures.get(arm, []), "Interrupted reservation lost")
    require(jobs > 0, "Known interruption disappeared")


def from_ledgers():
    from transformers import AutoTokenizer

    from scripts import v6_delivery_infer as infer

    return collect(infer, AutoTokenizer)


def collect(infer, tokenizer_type):
    data, src = infer.data, infer.src
    rows = infer.ledger(False)
    oracle = infer.ledger(True)
    panel = infer.roster()
    probabilities = infer.probe.posteriors()[study.WIDE]
    source = src.pairs(src.read_index(), src.DATA["totals"])
    language = data.read("language")
    excluded = set(language["inputs"]["train"]["over_limit"])
    train = [
        x["teacher_response"]
        for pair in source["train"]
        for x in pair
        if x["utterance_id"] not in excluded
    ]
    require(
        len(train) == 2 * language["inputs"]["train"]["pairs"]
        and language["tokenizer"] == data.reply.qd.vocabulary_pins(),
        "Changed public training or tokenizer inventory",
    )
    tokenizer = tokenizer_type.from_pretrained(data.reply.qd.TOKENIZER, local_files_only=True)

    def decode(tokens):
        require(all(i < len(tokenizer) for i in tokens), "Out-of-range token")
        return tokenizer.decode(
            tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    return project(
        panel, rows, oracle, probabilities, train,
        {stage: data.read(stage) for stage in ("predictions", "requested")},
        language["stops"], set(tokenizer.all_special_ids), decode, infer.validate,
    )


def reconcile(items, test):
    link = items["linkage"]
    for name, rows in link["arms"].items():
        counts = Counter()
        for row in rows:
            if row["interrupted"]:
                counts["failed"] += 1
                continue
            stopped = not row["limited"]
            valid = stopped and not row["special"]
            counts["invalid"] += row["special"]
            counts["limited"] += row["limited"]
            counts["empty"] += valid and row["key"] is None
            if valid and row["key"] is not None:
                counts["finished"] += 1
                counts["training_reuse"] += link["overlap"][row["key"]][0]
        require(
            all(
                test["arms"][name][k] == counts[k]
                for k in study.RULES["release"]["reconcile"]
            ),
            "Generation coverage differs from the locked test",
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-test-sha256", required=True)
    args = parser.parse_args()
    evidence = study.locks(args.release_test_sha256)
    items = from_ledgers()
    validate_projection(items, study.RULES["inclusion"])
    reconcile(items, study.parse(study.committed(study.receipt("test"))))
    require(evidence == study.locks(args.release_test_sha256), "Changed during projection")
    files = {name: study.encode(item) for name, item in items.items()}
    digests = {name: sha(raw) for name, raw in files.items()}
    files["manifest"] = study.encode({"evidence": evidence, "files": digests})
    study.ROOT.mkdir(parents=True, exist_ok=True)
    for name, raw in files.items():
        path = study.ROOT / f"{name}.json"
        if path.exists():
            require(path.read_bytes() == raw, "Refusing changed export")
        else:
            with path.open("xb") as out:
                out.write(raw)
    print(canonical({"manifest_sha256": sha(files["manifest"])}))


if __name__ == "__main__":
    main()
