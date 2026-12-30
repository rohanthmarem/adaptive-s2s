from scripts import reasoning_readback_lock as lock
from scripts import reasoning_readback_schema as schema


SCHEMA = "2042659d72ef3b2cbad279108ffef04fa75f5a9c23a818314b87f6e3f8218107"


def audit(plan, result):
    policy = plan["population"]
    speakers = policy["speakers"]
    nominal = policy["target_pairs_per_speaker"]
    metadata = result["metadata"]
    rows = metadata["rows_per_speaker"]
    capacity = [int(n) // 2 for n, count in rows.items() if count > 0]
    lock.require(sum(rows.values()) == speakers and metadata["speakers"] == speakers,
                 "speaker_count")
    max_missing = nominal - min(capacity)
    shared = metadata["pairwise_list_intersection"].get(str(nominal), 0)
    documented = metadata["known_list_intersections"]
    lexical = result["lexical_coverage"]
    word_matches = sum(row.get("six_match", 0) for row in lexical.values())
    checks = {
        "speaker_capacity": max_missing <= nominal * policy["max_unusable_pair_fraction_each"],
        "documented_list_support": len(documented) == len(policy["forced_train_lists"]) and
                                   all(count > 0 for count in documented),
        "no_unexpected_full_intersection": shared <= documented.count(nominal),
        "word_support": word_matches >= 2 * (policy["train"]["pairs"] + policy["held"]["pairs"]),
    }
    return {"pass": False, "stop": [name for name, passed in checks.items() if not passed],
            "speaker_rows": rows, "minimum_speaker_upper_bound_pairs": min(capacity),
            "minimum_worst_unusable_fraction": max_missing / nominal,
            "unusable_fraction_limit": policy["max_unusable_pair_fraction_each"],
            "full_intersections": shared, "documented_intersections": documented,
            "six_word_matches": word_matches, "schema": SCHEMA,
            "audio_accessed": False, "predictions": 0, "selection": False}


def evaluate(plan, history):
    header, binding, stamps = schema.binding()
    raw = lock.committed(lock.receipt("schema"), SCHEMA)
    evidence = lock.decode(raw)
    lock.require(plan == header and history["census"]["archives"] == stamps and
                 all(evidence[key] == val for key, val in binding.items()) and
                 evidence["pass"] is True and evidence["metrics"]["pass"] is True and
                 evidence["metrics"]["archives"] == stamps and
                 evidence["metrics"]["audio_accessed"] is False, "schema_mismatch")
    result = audit(plan, evidence["metrics"])
    lock.require(result["stop"], "no_proven_stop")
    return result
