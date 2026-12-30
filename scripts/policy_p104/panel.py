from collections import Counter, defaultdict
from itertools import combinations

from . import PLAN, check, digest


THRESHOLDS = PLAN["veto"]
PHASES = (1, 2)


def ordered_menu(row):
    if len(row["menu"]) != 2 or not all(row["menu"]):
        return None
    a, b = (clip["id"] for clip in row["menu"])
    return (a, b) if a != b else None


def menu_id(row):
    order = ordered_menu(row)
    return tuple(sorted(order)) if order else None


def stimulus(row):
    if row["context"] and row["user"] and menu_id(row):
        return row["context"], row["user"]["id"], menu_id(row)
    return None


def groups(rows, field):
    result = defaultdict(list)
    for row in rows:
        if row[field]:
            result[row["phase"], row[field]].append(row)
    return result


def histogram(values):
    return dict(Counter(str(n) for n in values))


def coverage(rows):
    views = {
        "users": [(r["user"], r["origin"]) for r in rows],
        "candidates": [
            (r["menu"][i], r["options"][i]) if i < len(r["menu"]) else (None, {"status": "unreadable"})
            for r in rows for i in range(2)
        ],
    }
    result = {}
    for name, pairs in views.items():
        matches = Counter(d["status"] for _, d in pairs)
        readers = {d["reader"] for _, d in pairs if d.get("reader")}
        known = [d["role"] for _, d in pairs if d.get("role")]
        adaptations = [d["diagnostic"] for _, d in pairs if "diagnostic" in d]
        stats = {
            "positions": len(pairs), "readable": sum(bool(a) for a, _ in pairs),
            "unique_waveforms": len({a["id"] for a, _ in pairs if a}),
            "source_match": dict(matches), "roles": dict(Counter(known)), "unknown_roles": len(pairs) - len(known),
            "known_readers": len(readers), "unidentified_reader": sum(not d.get("reader") for _, d in pairs),
            "ambiguous_reader": sum(d.get("reader_count", 0) > 1 for _, d in pairs),
            "rates": histogram(a["rate"] for a, _ in pairs if a),
            "known_original_rates": histogram(d["rate"] for _, d in pairs if d.get("rate")),
            "recode_only_diagnostic": {
                "positions": len(adaptations), "source_match": dict(Counter(d["status"] for d in adaptations)),
                "known_readers": len({d["reader"] for d in adaptations if d.get("reader")}),
                "roles": dict(Counter(d["role"] for d in adaptations if d.get("role"))),
                "unique_scripts": len({d["script"] for d in adaptations if d.get("script")}),
            },
        }
        for field in ("aeq", "p40", "recode_aeq", "recode_p40"):
            recordings = [a["id"] for a, d in pairs if d.get(field)]
            stats[field] = {"positions": len(recordings), "distinct": len(set(recordings))}
        result[name] = stats
    return result


def universe(rows):
    contexts = groups(rows, "context")
    explicit = groups(rows, "group")
    valid_menus = [menu_id(r) for r in rows if menu_id(r)]
    valid_inputs = [stimulus(r) for r in rows if stimulus(r)]
    users = [r["origin"] for r in rows]
    clips = {r["user"]["id"] for r in rows if r["user"]}
    choices = {a["id"] for r in rows for a in r["menu"] if a}
    scripts = {d["script"] for d in users if d.get("script")}
    declarations = {r["utterance"] for r in rows if r["utterance"]}
    provenance = Counter(d.get("source", "unknown") for d in users)
    ids = Counter((r["phase"], r["id"]) for r in rows if r["id"])
    total = len(rows)
    group_crossings = sum(len({r["context"] for r in g if r["context"]}) > 1 for g in explicit.values())
    split = sum(len({r["group"] for r in g if r["group"]}) > 1 for g in contexts.values())
    return {
        "rows": total, "rows_with_issues": sum(bool(r["issues"]) for r in rows),
        "issues": dict(Counter(issue for r in rows for issue in r["issues"])),
        "unique_phase_ids": len(ids), "duplicate_id_rows": sum(n for n in ids.values() if n > 1),
        "potential_label_in_path": sum(bool(r["path_hints"]) for r in rows),
        "embedded_key_fields": sum(r["embedded"] for r in rows),
        "coverage": coverage(rows), "candidate_user_overlap": len(clips & choices),
        "both_candidates_readable": sum(len(r["menu"]) == 2 and all(r["menu"]) for r in rows),
        "unique_menus": len(set(valid_menus)), "distinct_candidate_pairs": len(valid_menus),
        "both_candidates_identified": sum(
            len(r["options"]) == 2 and all(d.get("reader") for d in r["options"]) for r in rows
        ),
        "both_candidates_one_reader": sum(
            len(r["options"]) == 2 and bool(r["options"][0].get("reader")) and
            r["options"][0]["reader"] == r["options"][1].get("reader") for r in rows
        ),
        "repeated_stimulus_rows": sum(n for n in Counter(valid_inputs).values() if n > 1),
        "user_transcript": {
            "declared_rows": sum(bool(r["utterance"]) for r in rows), "declared_unique": len(declarations),
            "verified_rows": sum(bool(d.get("script")) for d in users), "verified_unique": len(scripts),
            "unique_full_ids": len({d["full"] for d in users if d.get("full")}),
            "unverified_rows": sum(not d.get("script") for d in users),
            "contradictory_rows": sum(bool(d.get("contradicts")) for d in users),
            "provenance": dict(provenance),
            "overlap": {
                name: {
                    "declared_unique": len({r["utterance"] for r in rows if r["origin"]["declared_" + name]}),
                    "verified_unique": len({d["script"] for d in users if d["script_" + name]}),
                    "verified_rows": sum(d["script_" + name] for d in users),
                } for name in ("aeq", "p40")
            },
            "spoken_words_checked": False, "transport_authenticated": False,
        },
        "reply_transcript": {
            "provenance": dict(Counter(r["provenance"] for r in rows)),
            "declared_unique": len({r["reply"] for r in rows if r["reply"]}), "spoken_words_checked": False,
        },
        "grouping": {
            "official_grouping_verified": False, "contexts_within_phase": len(contexts),
            "rows_plus_contexts": total + len(contexts), "context_sizes": histogram(map(len, contexts.values())),
            "context_pairs": sum(len(g) * (len(g) - 1) // 2 for g in contexts.values()),
            "missing_explicit_rows": sum(not r["group"] for r in rows), "explicit_groups": len(explicit),
            "multiple_groups_in_context": split, "multiple_contexts_in_group": group_crossings,
            "one_menu_contexts": sum(
                len(g) > 1 and len({menu_id(r) for r in g}) == 1 and bool(menu_id(g[0])) for g in contexts.values()
            ),
            "one_script_contexts": sum(
                len(g) > 1 and len({r["origin"].get("full") for r in g}) == 1 and
                bool(g[0]["origin"].get("full")) for g in contexts.values()
            ),
        },
    }


def cross_phase(rows):
    def identities(phase):
        part = [row for row in rows if row["phase"] == phase]
        return {
            "question_ids": {r["id"] for r in part}, "contexts": {r["context"] for r in part},
            "users": {r["user"]["id"] for r in part if r["user"]},
            "candidates": {c["id"] for r in part for c in r["menu"] if c},
            "menus": {menu_id(r) for r in part}, "stimuli": {stimulus(r) for r in part},
            "declared_scripts": {r["utterance"] for r in part},
            "verified_scripts": {r["origin"].get("script") for r in part},
            "replies": {r["reply"] for r in part}, "readers": {r["origin"].get("reader") for r in part},
        }
    left, right = map(identities, PHASES)
    return {k: len((left[k] & right[k]) - {None}) for k in left}


def population(rows):
    check({r["phase"] for r in rows} == set(PHASES), "release_phases")
    report = {f"phase{p}": universe([r for r in rows if r["phase"] == p]) for p in PHASES}
    report["pooled"] = universe(rows)
    report["phase_overlap"] = cross_phase(rows)
    bound = PLAN["evidence"]["phase1_published_bound"]
    first = report["phase1"]
    report["phase1_public_diagnostic"] = {
        "plausible_rows": bound["items"][0] <= first["rows"] <= bound["items"][1],
        "contexts_reproduce_denominator": first["grouping"]["rows_plus_contexts"] == bound["groups_plus_items"],
        "official_groups_inferred": False,
    }
    return report


def join(rows, answers):
    phases = defaultdict(set)
    counts = Counter()
    for row in rows:
        if row["id"]:
            phases[row["id"]].add(row["phase"])
            counts[row["phase"], row["id"]] += 1
    supplied = defaultdict(list)
    uncertain = set()
    errors = Counter()
    for phase, qid, value in answers:
        if not qid or phase not in (0, *PHASES):
            errors["invalid_reference_id"] += 1
            continue
        owners = phases.get(qid, set())
        if not owners or phase and phase not in owners:
            errors["extra"] += 1
            continue
        if not phase and len(owners) != 1:
            errors["unknown_namespace"] += 1
            uncertain.add(qid)
            continue
        supplied[phase or next(iter(owners)), qid].append(value)
    result = []
    for row in rows:
        key = row["phase"], row["id"]
        values = supplied[key]
        if not row["id"]:
            status = "invalid_id"
        elif counts[key] != 1:
            status = "duplicate_id"
        elif row["id"] in uncertain:
            status = "ambiguous"
        elif not values:
            status = "missing"
        elif len(values) != 1:
            status = "duplicate" if len(set(values)) == 1 else "conflicting"
        elif values[0] not in ("A", "B"):
            status = "invalid"
        elif not ordered_menu(row):
            status = "invalid_menu"
        else:
            status = "valid"
        winner = ordered_menu(row)[values[0] == "B"] if status == "valid" else None
        result.append(row | {"key_state": status, "winner": winner})
    return result, {
        "records": len(answers), "errors": dict(errors), "unused_or_ambiguous": sum(errors.values()),
        "duplicate_references": sum(len(group) > 1 for group in supplied.values()),
        "invalid_references": sum(value not in ("A", "B") for _, _, value in answers),
    }


def known_equal(left, right, field):
    return bool(left.get(field) and left[field] == right.get(field))


def relation(left, right, field):
    if not left.get(field) or not right.get(field):
        return "unknown"
    return "same" if left[field] == right[field] else "different"


def order_table():
    return {k: {"flip": 0, "invariant": 0, "unkeyed": 0} for k in ("same_order", "reversed")}


def paired(rows, guard):
    repeated = Counter(stimulus(r) for r in rows if stimulus(r))
    explicit = groups(rows, "group")
    inconsistent = {k for k, v in explicit.items() if len({r["context"] for r in v}) != 1}
    totals = Counter()
    relations = {k: Counter() for k in ("reader", "rate", "role", "script", "reply")}
    order = {k: order_table() for k in (
        "identical_user", "distinct_user", "same_reader_rate", "recode_only_same_reader_rate", "strict",
    )}
    supported = {"flip": set(), "invariant": set()}
    readers = defaultdict(set)
    contrasts = set()
    roles = Counter()
    for (phase, _), context in groups(rows, "context").items():
        guard()
        for a, b in combinations(context, 2):
            totals["context"] += 1
            if totals["context"] % 4096 == 0:
                guard()
            menu = menu_id(a)
            if not menu or menu != menu_id(b):
                continue
            totals["fixed_menu"] += 1
            direction = "same_order" if ordered_menu(a) == ordered_menu(b) else "reversed"
            if not a["user"] or not b["user"]:
                totals["unreadable_user"] += 1
                continue
            keyed = a["winner"] and b["winner"]
            state = ("invariant" if a["winner"] == b["winner"] else "flip") if keyed else "unkeyed"
            same = a["user"]["id"] == b["user"]["id"]
            order["identical_user" if same else "distinct_user"][direction][state] += 1
            if same:
                continue
            totals["different_user"] += 1
            x, y = a["origin"], b["origin"]
            for field in relations:
                one, two = (a, b) if field == "reply" else (x, y)
                relations[field][relation(one, two, field)] += 1
            same_reader_rate = known_equal(x, y, "reader") and known_equal(x, y, "rate")
            if same_reader_rate:
                order["same_reader_rate"][direction][state] += 1
            elif "diagnostic" in x or "diagnostic" in y:
                dx, dy = x.get("diagnostic", x), y.get("diagnostic", y)
                if known_equal(dx, dy, "reader") and known_equal(dx, dy, "rate"):
                    order["recode_only_same_reader_rate"][direction][state] += 1
            if x.get("role") and y.get("role"):
                roles["+".join(sorted((x["role"], y["role"])))] += 1
            if not keyed or a["issues"] or b["issues"]:
                continue
            totals["valid_keyed"] += 1
            if repeated[stimulus(a)] > 1 or repeated[stimulus(b)] > 1:
                continue
            totals["unique_stimuli"] += 1
            if a["group"] != b["group"] or (phase, a["group"]) in inconsistent:
                continue
            totals["compatible_group"] += 1
            if (
                not known_equal(x, y, "script") or not known_equal(x, y, "full") or
                x.get("contradicts") or y.get("contradicts")
            ):
                continue
            totals["verified_same_script"] += 1
            if not known_equal(x, y, "reader"):
                continue
            totals["same_reader"] += 1
            if not same_reader_rate:
                continue
            totals["same_reader_rate"] += 1
            if relation(x, y, "role") != "different":
                continue
            totals["distinct_roles"] += 1
            if not known_equal(a, b, "reply"):
                continue
            totals["strict"] += 1
            order["strict"][direction][state] += 1
            supported[state].add(x["script"])
            if state == "flip":
                readers[x["reader"]].add(x["script"])
                contrasts.add(tuple(sorted((x["role"], y["role"]))))
    union = supported["flip"] | supported["invariant"]
    conflicts = defaultdict(set)
    for r in rows:
        if r["winner"] and stimulus(r):
            conflicts[stimulus(r)].add(r["winner"])
    result = {
        "rows": len(rows), "key_states": dict(Counter(r["key_state"] for r in rows)),
        "conflicting_repeat_groups": sum(len(v) > 1 for v in conflicts.values()),
        "fixed_menu_order": order,
        "funnel": {k: totals[k] for k in (
            "context", "fixed_menu", "unreadable_user", "different_user", "valid_keyed", "unique_stimuli",
            "compatible_group", "verified_same_script", "same_reader", "same_reader_rate", "distinct_roles", "strict",
        )},
        "fixed_menu_distinct_user": {k: dict(v) for k, v in relations.items()},
        "known_role_pairs": dict(roles),
        "strict_support": {
            "flip_scripts": len(supported["flip"]), "invariant_scripts": len(supported["invariant"]),
            "both_endpoints": len(supported["flip"] & supported["invariant"]), "independent_scripts": len(union),
            "flip_readers": len(readers), "flip_role_contrasts": len(contrasts),
            "qualifying_flip_readers": sum(len(v) >= THRESHOLDS["minimum_flip_scripts_per_reader"] for v in readers.values()),
        },
    }
    check(sum(sum(r.values()) for r in order["strict"].values()) == totals["strict"], "strict_count")
    check(all(sum(v.values()) == totals["different_user"] for v in relations.values()), "pair_count")
    return result


def veto(summary, keys, scores):
    support = scores["strict_support"]
    failed = []
    if summary["rows_with_issues"]:
        failed.append("invalid_stimulus")
    if (
        summary["duplicate_id_rows"] or scores["key_states"].get("valid", 0) != summary["rows"] or
        keys["records"] != summary["rows"] or keys["errors"] or keys["duplicate_references"] or keys["invalid_references"]
    ):
        failed.append("invalid_keys")
    if scores["conflicting_repeat_groups"]:
        failed.append("conflicting_repeats")
    for field in ("flip_scripts", "invariant_scripts", "flip_readers", "flip_role_contrasts", "independent_scripts"):
        key = "qualifying_flip_readers" if field == "flip_readers" else field
        if support[key] < THRESHOLDS["minimum_" + field]:
            failed.append("insufficient_" + field)
    return {
        "veto": bool(failed), "reasons": failed, "model_authorized": False, "training_allowed": False,
        "further_transcript_checks_required": True,
    }


def census(rows, answers, summary, guard):
    joined, keys = join(rows, answers)
    views = {f"phase{p}": paired([r for r in joined if r["phase"] == p], guard) for p in PHASES}
    views["pooled"] = paired(joined, guard)
    for name, view in views.items():
        check(
            view["rows"] == summary[name]["rows"] and
            view["funnel"]["context"] == summary[name]["grouping"]["context_pairs"], "panel_denominator",
        )
    decision = veto(summary["pooled"], keys, views["pooled"])
    seal = digest([[r["phase"], r["id"], r["key_state"], r["winner"]] for r in joined])
    return {"keys": keys, "paired": views, "support": decision, "join_sha256": seal}
