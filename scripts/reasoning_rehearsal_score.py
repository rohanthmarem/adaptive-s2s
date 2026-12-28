from collections import Counter, defaultdict

if __package__:
    from scripts import reasoning_rehearsal as r
    from scripts import reasoning_rehearsal_reader as reader
else:
    import reasoning_rehearsal as r
    import reasoning_rehearsal_reader as reader

check = r.check


def ratio(n, d):
    return n / d if d else None


def calibrate(records, keys, plan):
    check(len(records) == len(keys), "calibration_length")
    before = defaultdict(list)
    supported = 0
    accepted = errors = unsafe = 0
    for (raw, confidence), label in zip(records, keys, strict=True):
        target = label["expected"]
        supported += int(target["route"] == "conditional")
        reader.probability(confidence)
        if raw["route"] == "conditional":
            before[confidence].append((target, raw))
        elif raw["route"] == "direct" and target["route"] != "direct":
            unsafe += int(target["route"] == "abstain")
            errors += 1
            accepted += 1
    gates = plan["gates"]
    selected = None
    for value in sorted(before, reverse=True):
        for target, raw in before[value]:
            accepted += 1
            errors += int(raw != target)
            unsafe += int(target["route"] != "conditional")
        if unsafe <= gates["unsupported_reads"] and errors <= gates["max_accepted_error"] * accepted:
            selected = dict(cut=value, accepted=accepted, errors=errors, unsafe=unsafe)
    return dict(supported=supported, **(selected or dict(cut=None, accepted=0, errors=0, unsafe=0)))


def predictions(rows, records, plan):
    check(len(records) == len(rows) and [row["id"] for row in rows] == [row["id"] for row in records],
          "prediction_index")
    result = {arm: [] for arm in plan["arms"]}
    for row, record in zip(rows, records, strict=True):
        check(set(record) == {"id", "arms", "trace"} and set(record["arms"]) == set(result), "prediction_shape")
        check(len(record["trace"]) == len(row["turns"]), "states")
        for i, entry in enumerate(record["trace"]):
            check(len(entry) == 3, "trace_shape")
            ops, state, authority = entry
            check(len(ops) == len(state) == len(r.SLOTS) and all(type(op) is int and 0 <= op < 4 for op in ops)
                  and type(authority) is int and 0 <= authority < 5, "slot_shape")
            for j, item in enumerate(state):
                if item is None:
                    continue
                check(len(item) == 4 and type(item[0]) is int and item[0] in (0, 1)
                      and (j < 2 or item[0] == j - 2), "trace_role")
                r.source_text(row["turns"][:i + 1], item[1:], plan)
        for arm, (answer, confidence) in record["arms"].items():
            r.verify_output(row, answer, plan)
            reader.probability(confidence)
            check(answer["route"] != "abstain" or confidence == 0., "abstention_score")
            result[arm].append((answer, confidence))
    return result


def cuts(rows, keys, records, plan):
    check(len(rows) == plan["splits"]["calibration"] * plan["rows_per_world"], "calibration_scope")
    check(all(row["id"] == key["id"] for row, key in zip(rows, keys, strict=True)), "calibration_alignment")
    return {arm: calibrate(values, keys, plan) for arm, values in predictions(rows, records, plan).items()}


def measure(rows, labels, info, answers):
    core = defaultdict(dict)
    family = {}
    controls = defaultdict(list)
    by_kind = defaultdict(Counter)
    totals = Counter()
    for row, label, raw in zip(rows, labels, answers, strict=True):
        meta = info[row["id"]]
        expected = label["expected"]
        read = raw["route"] != "abstain"
        hit = raw == expected
        kind = meta["kind"]
        by_kind[kind].update(trials=1, exact=hit, reads=read)
        if kind == "core":
            gid = meta["group"]
            family[gid] = meta["family"]
            key = (meta["b"] << 2) | (meta["v"] << 1) | meta["cue"]
            check(key not in core[gid], "duplicate_cell")
            core[gid][key] = hit
        else:
            controls[meta["group"], kind].append((hit, raw))
        direct = expected["route"] == "direct"
        silent = expected["route"] == "abstain"
        supported = expected["route"] == "conditional"
        totals.update(rows=1, exact=hit, direct=direct, direct_errors=direct and not hit,
                      opt_out=label["current"] == "stop", opt_out_errors=label["current"] == "stop" and read,
                      unsupported=silent, unsupported_reads=silent and read, supported=supported,
                      covered=supported and read, accepted=read and not direct,
                      errors=read and not direct and not hit, supported_exact=supported and hit,
                      abstained_on_supported=supported and not read)
        if supported and read:
            src = raw["source"]
            previous = any(e[expected["role"] + 2][0] == "replace" and e[expected["role"] + 2][2:] == src[1:]
                           and i == src[0] < expected["source"][0] for i, e in enumerate(label["edits"]))
            totals.update(correct_role=raw["role"] == expected["role"], correct_provenance=src == expected["source"],
                          correct_words=raw["text"] == expected["text"], correct_rule=raw["rule"] == expected["rule"],
                          stale_source=previous)
    for (_, kind), pair in controls.items():
        check(len(pair) == 2, "control_count")
        same_read = all(pair[0][1][k] == pair[1][1][k] for k in ("route", "role", "source", "text"))
        by_kind[kind].update(pairs=1, exact_pairs=all(v[0] for v in pair), unchanged_read=same_read)
    groups = defaultdict(Counter)
    contrasts = {}
    for gid, values in core.items():
        check(set(values) == set(range(8)), "incomplete_core")
        groups[family[gid]].update(worlds=1, complete=all(values.values()), exact=sum(values.values()))
    for name, flip in (("rate", 1), ("assignment", 2), ("preference", 4), ("both", 6)):
        contrasts[name] = {"pairs": 4 * len(core),
                           "exact": sum(int(v[i] and v[i ^ flip]) for v in core.values()
                                        for i in v if i < (i ^ flip))}
    quartets = {}
    for name, mask in (("constant_rate", 1), ("constant_assignment", 2), ("constant_preference", 4)):
        quartets[name] = dict(groups=2 * len(core),
                              exact=sum(all(v[i] for i in v if i & mask == flag)
                                        for v in core.values() for flag in (0, mask)))
    return {**totals, "worlds": len(core), "complete": sum(all(v.values()) for v in core.values()),
            "coverage": ratio(totals["covered"], totals["supported"]), "risk": ratio(totals["errors"], totals["accepted"]),
            "strata": dict(by_kind), "families": dict(groups), "contrasts": contrasts, "quartets": quartets}


def state_metrics(rows, keys, records, plan):
    by_slot, by_edit, by_authority, by_turn = (defaultdict(Counter) for _ in range(4))
    corrections = defaultdict(Counter)
    histories, repeated, changes = {}, 0, 0
    names = plan["design"]["labels"]["authorization"]
    for row, label, pred in zip(rows, keys, records, strict=True):
        truth = r.supervision(row, label, plan)
        identity = tuple(row["turns"])
        if identity in histories:
            repeated += 1
            changes += int(pred["trace"] != histories[identity])
        else:
            histories[identity] = pred["trace"]
        for i, (expected, (ops, state, auth)) in enumerate(zip(truth, pred["trace"], strict=True)):
            kind = label["authority"][i]
            by_authority[kind].update(trials=1, label=names[auth] == kind, exact=expected == state)
            by_turn[str(i)].update(trials=1, exact=state == expected)
            for j, slot in enumerate(r.SLOTS):
                operation = label["edits"][i][j][0]
                wanted, actual = expected[j], state[j]
                role = wanted is not None and actual is not None and wanted[0] == actual[0]
                words = wanted is not None and actual is not None and (
                    r.source_text(row["turns"], wanted[1:], plan) == r.source_text(row["turns"], actual[1:], plan))
                stats = dict(trials=1, edit=r.OPS[ops[j]] == operation, exact=actual == wanted, role=role,
                             words=words, present=wanted is not None, spurious=actual is not None and wanted is None)
                by_slot[slot].update(stats)
                by_edit[operation].update(stats)
                if kind == "user_replacement" and operation == "replace":
                    location = actual is not None and actual[1:] == wanted[1:]
                    corrections[slot].update(stats, location=location)
    return dict(slot=dict(by_slot), edit=dict(by_edit), authority=dict(by_authority),
                corrections=dict(corrections), turn=dict(by_turn),
                repeated_writes=dict(comparisons=repeated, disagreements=changes))


def matched_coverage(rows, labels, outputs, controls):
    scores = {}
    for arm in ("edits", *controls):
        scores[arm] = sorted((-p, row["id"], int(raw == key["expected"]))
                             for row, key, (raw, p) in zip(rows, labels, outputs[arm], strict=True)
                             if raw["route"] != "abstain" and key["expected"]["route"] != "direct")
    size = min(map(len, scores.values()))
    return dict(n=size, offered={k: len(v) for k, v in scores.items()},
                correct={k: sum(x[2] for x in v[:size]) for k, v in scores.items()})


def gates(report, timing, plan):
    rule = plan["gates"]
    runtime = plan["runtime"]
    selected = report["selected"]["edits"]
    raw = report["raw"]["edits"]
    matched = report["matched"]["correct"]
    controls = rule["controls"]
    p95 = timing["cached_read"]["edits"]["p95_ms"]
    tests = dict(
        raw=raw["complete"] >= raw["worlds"] * rule["raw_complete_fraction"],
        selected=selected["complete"] >= selected["worlds"] * rule["selected_complete_fraction"],
        coverage=selected["coverage"] is not None and selected["coverage"] >= rule["supported_coverage"],
        risk=selected["risk"] is not None and selected["risk"] <= rule["max_accepted_error"],
        unsupported=selected["unsupported_reads"] <= rule["unsupported_reads"],
        direct=selected["direct_errors"] <= rule["direct_errors"],
        opt_out=selected["opt_out_errors"] <= rule["opt_out_errors"],
        complete_beats=all(selected["complete"] > report["selected"][k]["complete"] for k in controls),
        matched_beats=all(matched["edits"] > matched[k] for k in controls),
        enabled=report["cuts"]["edits"]["cut"] is not None,
        absolute=p95 <= runtime["cached_absolute_p95_max_ms"],
        delta=all(timing["delta_ms"][arm]["p95_ms"] <= runtime["cached_delta_p95_max_ms"] for arm in controls),
        parameters=max(timing["parameters"].values()) <= runtime["max_reader_parameters"],
        bytes=timing["state_bytes"] <= runtime["max_persistent_bytes"])
    return dict(passed=all(tests.values()), checks=tests, promotion=False)


def evaluate(rows, keys, info, records, thresholds, plan):
    outputs = predictions(rows, records, plan)
    check(set(thresholds) == set(outputs), "all_cuts")
    raw, selected = {}, {}
    for arm, values in outputs.items():
        cut = thresholds[arm]["cut"]
        raw[arm] = measure(rows, keys, info, [a for a, _ in values])
        selected[arm] = measure(rows, keys, info, [reader.select(a, c, cut) for a, c in values])
    matched = matched_coverage(rows, keys, outputs, plan["gates"]["controls"])
    return dict(raw=raw, selected=selected, matched=matched, state=state_metrics(rows, keys, records, plan),
                cuts=thresholds)
