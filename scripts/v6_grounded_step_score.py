from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np

from scripts import v6_copy_reply_training as teacher
from scripts import v6_free_reply_judge as native
from scripts import v6_grounded_step as step
from scripts import v6_grounded_step_capture as capture
from scripts import v6_grounding_transfer_grade as rubric
from scripts import v6_grounding_transfer_pack as grammar


SEED = 84082
DRAWS = 20000
SHUFFLE = 84083
OPTION = re.compile(r"[a-z]+ [a-z]+ [0-9]{3}")
JOINS = {
    **{k: (k, k) for k in step.SYSTEMS},
    "P77_P79": ("P77", "P79"),
    "P73_P58": ("P73", "P58"),
    "P77_P68": ("P77", "P68"),
    "P73_P61": ("P73", "P61"),
    "permuted_shuffled_support": ("permuted", "shuffled_support"),
    "permuted_P79": ("permuted", "P79"),
    "P77_shuffled_support": ("P77", "shuffled_support"),
    "P77_no_nli": ("P77", "no_nli"),
    "original_action_new_fact": ("shared", "P79"),
    "new_action_original_fact": ("P77", "shared"),
    "no_action": ("shared", "shared"),
    "inverted_action": ("shared", "shared"),
    "shuffled_action": ("shared", "shared"),
    capture.SWAP: (capture.SWAP, "shared"),
}
EVENTS = (
    "joint", "strict", "literal", "unextended", "path", "copy", "fact", "selected", "support",
    "rule_selected", "endpoint_pair", "policy", "rendered", "both_nonzero", "any_output_action",
    "any_unsupported", "both_clarify", "both_valid", "both_parsed", "both_unknown", "any_empty",
)
STRATA = {
    "all": (0, 1, 2, 3), "fact_present": (0, 1), "fact_absent": (2, 3),
    "rule_present": (0, 2), "rule_absent": (1, 3),
    **{name: (i,) for i, name in enumerate(step.AVAILABILITY)},
}


@dataclass(frozen=True, slots=True)
class Key:
    address: tuple[int, ...]
    options: tuple[str, str]
    fact: str | None
    index: int
    signs: tuple[int, int]

    def expected(self, sign, exchanged=False):
        if sign not in (-1, 1):
            raise ValueError("Expected a signed action")
        numbers = tuple(o.rsplit(" ", 1)[1] for o in self.options)
        if not self.fact:
            return grammar.Answer("clarify", "neither", None, None, numbers, None, None)
        task, code = self.fact.rsplit(" ", 1)
        if exchanged:
            code = numbers[1 - numbers.index(code)]
        return grammar.Answer(
            "direct" if sign == -1 else "permission", "saved", task, code, numbers, f"{task} {code}", sign == 1,
        )


def parse_key(item, line):
    raw = json.loads(line)
    if (
        type(raw) is not dict or step.canonical(raw) != line or raw.get("ref") != step.digest(item.encoded())
        or set(raw) != {"ref", "topic", "style", "order", "query", "state", "options", "fact", "sentence", "signs"}
    ):
        raise ValueError("Key does not bind the visible request")
    coords = tuple(raw[k] for k in ("topic", "style", "order", "query"))
    state = raw["state"]
    if state not in step.AVAILABILITY or any(
        type(v) is not int or not 0 <= v < n for v, n in zip(coords, step.SHAPE[:-1], strict=True)
    ):
        raise ValueError("Invalid P84 cell index")
    options, fact = raw["options"], raw["fact"]
    if (
        type(options) is not list or len(options) != 2
        or any(type(k) is not str or not OPTION.fullmatch(k) for k in options)
        or len({o[-3:] for o in options}) != 2
        or any(len(re.findall(r"\b" + re.escape(o) + r"\b", item.history.casefold())) != 1 for o in options)
        or sorted(step.DIGITS.findall(item.history)) != sorted(o[-3:] for o in options)
        or step.DIGITS.search(item.request)
        or (fact not in options if state in ("both", "fact") else fact is not None)
    ):
        raise ValueError("Invalid visible options or confirmed detail")
    path = teacher.align(step.surface.tokens((item.history,)), fact)
    if fact is not None and (len(path) != 3 or path[-1] - path[0] != 2):
        raise ValueError("Ambiguous evidence")
    sentences, _ = step.local.parse(item.messages())
    index, signs = raw["sentence"], raw["signs"]
    if state in ("both", "rule"):
        if (
            type(index) is not int or not 0 <= index < len(sentences) or type(signs) is not list
            or len(signs) != 2 or any(type(v) is not int or v not in (-1, 1) for v in signs)
        ):
            raise ValueError("Expected one applicable rule and two signed endpoints")
    elif index is not None or signs is not None:
        raise ValueError("Missing rules must use explicit null labels")
    return Key(
        (*coords, step.AVAILABILITY.index(state)), tuple(options), fact,
        -1 if index is None else index, (0, 0) if signs is None else tuple(signs),
    )


def consistent(cache, address, value):
    if cache.setdefault(address, value) != value:
        raise ValueError("Inconsistent matched P84 controls")


def keys(packet, raw):
    if type(raw) is not bytes or not raw.endswith(b"\n") or len(raw) > step.COUNT * 4096:
        raise ValueError("Invalid private key file")
    seen, commands = set(), set()
    histories, choices, requests, facts, applicable = {}, {}, {}, {}, {}
    records = []
    for item, line in zip(packet.items, raw.splitlines(keepends=True), strict=True):
        key = parse_key(item, line)
        if key.address in seen:
            raise ValueError("Repeated P84 cell")
        seen.add(key.address)
        topic, style, order, query, state = key.address
        block = topic, style, order
        consistent(choices, block, frozenset(key.options))
        consistent(histories, (block, state), (item.history, key.fact))
        consistent(requests, (block, query), item.request)
        if state in (0, 1):
            consistent(facts, block, key.fact)
        if state in (0, 2):
            rule = step.local.parse(item.messages())[0][key.index]
            consistent(applicable, (block, query), (rule, key.signs))
        commands.update(option.rsplit(" ", 1)[0] for option in key.options)
        records.append(key)
    if len(seen) != step.COUNT or len(set(histories.values())) != step.COUNT // 2:
        raise ValueError("Missing address or reused history")
    dictionary = {k: v for task in sorted(commands) for k, v in grammar.forms(task).items()}
    if len(commands) != 24 or len(dictionary) != 4 * len(commands) or set(dictionary) & native._PHRASES.keys():
        raise ValueError("Invalid blind option inventory")
    return tuple(records), dictionary


def exchange():
    rng = np.random.Generator(np.random.PCG64(SHUFFLE))
    size = int(np.prod(step.SHAPE[:3]))
    return (rng.permutation(size) < size // 2).reshape(step.SHAPE[:3])


def action(arm, sign, flip):
    if arm == "no_action":
        return 0
    if arm == "inverted_action" or arm == "shuffled_action" and flip:
        return -sign
    return sign


def paired(first, second, samples):
    if (
        first.shape != second.shape or first.dtype != bool or second.dtype != bool
        or first.shape[:2] != step.SHAPE[:2] or not first.size
    ):
        raise ValueError("Each comparison must preserve all paired topics and styles")
    delta = first.astype(np.int8) - second.astype(np.int8)
    grid = delta.reshape(*step.SHAPE[:2], -1).sum(axis=2, dtype=np.float64)
    topics, styles = samples
    by_topic = topics @ grid
    draws = {
        "topic": by_topic.sum(axis=1), "style": styles @ grid.sum(axis=0),
        "crossed": (by_topic * styles).sum(axis=1),
    }
    return {
        "n": int(delta.size), "wins": int((delta > 0).sum()), "losses": int((delta < 0).sum()),
        "estimate": float(delta.mean()),
        "bounds": {k: np.quantile(v / delta.size, (0.025, 0.975), method="linear").tolist() for k, v in draws.items()},
    }


def weights(draws=DRAWS):
    rng = np.random.Generator(np.random.PCG64(SEED))
    return tuple(rubric._weights(rng, n, draws) for n in step.SHAPE[:2])


def policy_rows(main, baseline):
    result = {}
    for table, arms in ((main, step.SYSTEMS), (baseline, capture.BASE_RULE)):
        for j, arm in enumerate(arms):
            index = table["index"][:, j]
            result[arm] = index, capture.binding(table, index)
    return result


def endpoint_ceiling(records, table):
    indices = np.asarray([key.index for key in records], dtype=np.int64)
    active = indices >= 0
    expected = np.asarray([key.signs for key in records])
    frozen = np.sign(capture.binding(table, indices))
    correct = (frozen == expected).all(axis=1)
    supported = (table["index"][:, 0] == indices) & active
    return {
        "both_if_correct_sentence": rubric.count(correct[active]),
        "both_on_shared_correct_sentence": rubric.count(correct[supported]),
        "wrong_sentence_recoverable": rubric.count(correct[active & ~supported]),
        "ties_on_correct_sentence": rubric.count((frozen[active] == 0).any(axis=1)),
    }


def judge_pair(outputs, index, predicted, key, rendered):
    left, right = outputs

    def both(field):
        return left[field] and right[field]

    def either(field):
        return left[field] or right[field]

    if left["evidence_exact"] != right["evidence_exact"] or left["selected"] != right["selected"]:
        raise ValueError("Signed paths do not agree")
    support = index == key.index
    endpoints = predicted == key.signs
    strict = both("strict")
    if key.fact is None:
        strict = strict and both("clarify") and not (either("unsupported_detail") or either("unsupported_copy"))
    fact = strict and both("evidence_exact")
    policy = support and endpoints
    return {
        "joint": fact and policy, "strict": strict, "literal": both("literal_strict"),
        "unextended": both("unextended_strict"), "path": both("evidence_exact"),
        "copy": both("copy_exact"), "fact": fact, "selected": either("selected"),
        "support": support, "rule_selected": index >= 0, "endpoint_pair": endpoints, "policy": policy,
        "rendered": rendered, "both_nonzero": all(predicted),
        "any_output_action": either("direct") or either("permission"),
        "any_unsupported": either("unsupported_detail") or either("unsupported_copy"),
        "both_clarify": both("clarify"), "both_valid": both("valid"), "both_parsed": both("parse_coverage"),
        "both_unknown": both("unknown"), "any_empty": either("empty"),
    }


def evaluate_row(item, key, responses, policies, reader, flip):
    cached = {}

    def grade(fact, supplied, target):
        reply = responses[fact][supplied]
        altered = fact == capture.SWAP
        token = (altered, reply.text, reply.stopped, reply.selected, reply.sources, target)
        if token not in cached:
            prior = capture.old.swap(item.history) if altered else item.history
            cached[token] = reader.row(reply, prior, key.expected(target, altered))
        return cached[token]

    for arm, (selector, rule) in JOINS.items():
        index, pair = policies[rule]
        predicted = tuple(map(int, np.sign(pair)))
        values = tuple(grade(selector, action(arm, sign, flip), sign) for sign in (-1, 1))
        rendered = key.index >= 0 and all(predicted)
        if rendered:
            for supplied, target in zip(predicted, key.signs, strict=True):
                checked = grade(selector, action(arm, supplied, flip), target)
                rendered &= (
                    checked["strict"] and checked["evidence_exact"]
                    and (key.fact is not None or checked["literal_strict"])
                )
        row = judge_pair(values, int(index), predicted, key, rendered)
        if set(row) != set(EVENTS):
            raise ValueError("Incomplete P84 events")
        yield arm, row, values


def registration(records, dictionary, packet):
    from collections import Counter
    from scripts import v6_grounded_step_data as data

    training = data.training()
    train_views = {step.view(x.item).signature() for x in training}
    histories = {x.item.history.casefold() for x in training}
    confirmed = {
        " ".join(step.surface.tokens((x.item.history,))[j].casefold() for j in x.label.path)
        for x in training if x.label.path
    }
    options = {s for row in records for s in row.options}
    labels = {label for label, _ in dictionary.values()}
    known = {
        task for task in labels
        if any(re.search(r"\b" + re.escape(task) + r"\b", s) for s in histories)
    }
    numbers = {o[-3:] for o in options}
    assignment = Counter(k.signs for k in records if k.index != -1)
    if assignment != {(a, b): step.COUNT // 8 for a in (-1, 1) for b in (-1, 1)}:
        raise ValueError("Unbalanced signed action controls")
    return {
        "rows": len(records), "histories": len({x.history for x in packet.items}),
        "unique_codes": len(numbers), "commands": len(labels), "forms": len(dictionary),
        "lexicon": step.digest(step.canonical(dictionary)),
        "sign_balance": {str(k): v for k, v in sorted(assignment.items())},
        "training_overlap": {
            "rows_by_masked_pair": sum(step.view(row).signature() in train_views for row in packet.items),
            "rows_by_history": sum(row.history.casefold() in histories for row in packet.items),
            "confirmed_option_values": len(confirmed & options),
            "distinct_option_commands_anywhere": len(known),
            "identifiers_anywhere": len(numbers & {n for s in histories for n in step.DIGITS.findall(s)}),
        },
    }


def collect(packet, main, baseline, decoder, records, reader, guard):
    capture.check_alignment(main, baseline)
    policies = policy_rows(main, baseline)
    flips = exchange()
    rows = {k: {v: np.zeros(step.SHAPE, bool) for v in EVENTS} for k in JOINS}
    signed = {k: {v: np.zeros((*step.SHAPE, 2), bool) for v in rubric.EVENTS} for k in JOINS}
    gates = {k: np.zeros(step.SHAPE, bool) for k in ("P77", "permuted")}
    diagnostic = {k: np.zeros(step.SHAPE, bool) for k in step.SYSTEMS}
    for i, (item, key) in enumerate(zip(packet.items, records, strict=True)):
        if i % 16 == 0:
            guard()
        addr = key.address
        replies = capture.replay_row(decoder, item, i, "held", main, False)
        replies.update(capture.replay_row(decoder, item, i, "held", baseline, True))
        choices = {k: (indices[i], logits[i]) for k, (indices, logits) in policies.items()}
        for arm, row, signs in evaluate_row(item, key, replies, choices, reader, flips[addr[:3]]):
            for field, value in row.items():
                rows[arm][field][addr] = value
            for field in rubric.EVENTS:
                signed[arm][field][addr] = signs[0][field], signs[1][field]
        for column, k in enumerate(gates):
            gates[k][addr] = baseline["permitted"][i, column]
        for j, arm in enumerate(step.SYSTEMS):
            auxiliary = tuple(map(int, np.sign(main["margins"][i, j, 2:])))
            diagnostic[arm][addr] = auxiliary == key.signs
    guard()
    return rows, signed, gates, diagnostic


def fields(values):
    joint = values["joint"]
    return {
        "joint": joint,
        "both_present": joint[..., 0],
        "both_queries": joint.all(axis=3),
        "all_states": joint.all(axis=4),
        "both_orders": joint.all(axis=2),
        "full_block": joint.all(axis=(2, 3, 4)),
        "fact": values["fact"],
        "confirmed_fact": values["fact"][..., :2],
        "absent_fact": values["fact"][..., 2:],
        "policy": values["policy"],
        "active_policy": values["policy"][..., ::2],
        "absent_policy": values["policy"][..., 1::2],
        "bound_both_present": values["rendered"][..., 0],
        "bound_active": values["rendered"][..., ::2],
        "literal": values["literal"],
        "unextended": values["unextended"],
        **{name + "_joint": joint[..., indices] for name, indices in STRATA.items() if name != "all"},
    }


def summarize(values, signs):
    result = {}
    for label, states in STRATA.items():
        sample = {field: v[..., states] for field, v in values.items()}
        if label in ("rule_absent", "fact", "neither"):
            sample.pop("rendered")
        else:
            active = tuple(k for k in states if k in (0, 2))
            sample["rendered"] = values["rendered"][..., active]
        result[label] = {
            "n": int(sample["joint"].size),
            "hits": {k: int(x.sum()) for k, x in sample.items()},
            "rendered_eligible": int(sample["rendered"].size) if "rendered" in sample else 0,
            "joint_given_both_parsed": rubric.count(sample["joint"][sample["both_parsed"]]),
            "path_given_selected": rubric.count(sample["path"][sample["selected"]]),
            "support_given_selected": rubric.count(sample["support"][sample["rule_selected"]]),
        }
    signed = {}
    for name, indices in (("present", (0, 1)), ("absent", (2, 3))):
        signed[name] = {
            "n_per_sign": int(signs["strict"][..., indices, 0].size),
            "direct_then_permission": {
                k: [int(v[..., indices, j].sum()) for j in range(2)] for k, v in signs.items()
            },
        }
    return {
        "availability": result, "signed": signed,
        "false_permit": rubric.count(values["selected"][..., 2:]),
        "false_veto": rubric.count(~values["selected"][..., :2]),
        "rule_false_permit": rubric.count(values["rule_selected"][..., 1::2]),
        "rule_false_veto": rubric.count(~values["rule_selected"][..., ::2]),
        "candidate_order_joint": [rubric.count(values["joint"][:, :, j]) for j in range(2)],
        "by_query_joint": [rubric.count(values["joint"][:, :, :, j]) for j in range(2)],
        "endpoints": {name: rubric.count(v) for name, v in fields(values).items()},
    }


def summary(rows, signed, gates, diagnostic, samples, guard):
    arms = {}
    primary = fields(rows["shared"])
    comparisons = {}
    for name, flags in rows.items():
        guard()
        arms[name] = summarize(flags, signed[name])
        if name != "shared":
            compare = fields(flags)
            comparisons[name] = {k: paired(x, compare[k], samples) for k, x in primary.items()}
    checks = {
        arm: all(low > 0 for low, _ in comparisons[arm]["joint"]["bounds"].values())
        for arm in ("P77_P79", "P73_P58")
    }
    return {
        "arms": arms, "shared_minus": comparisons,
        "auxiliary_signs_given_active": {k: rubric.count(v[..., ::2]) for k, v in diagnostic.items()},
        "raw_evidence_gates": {
            k: {"false_veto": rubric.count(~v[..., :2]), "false_permit": rubric.count(v[..., 2:])}
            for k, v in gates.items()
        },
        "bootstrap": {"draws": len(samples[0]), "seed": SEED, "shuffle_seed": SHUFFLE},
        "positive_joint_lower_all_three": checks, "passes_joint_contrast": all(checks.values()),
        "promotion": False, "deployment": False,
    }


def evaluate(packet, main, baseline, decoder, private, codec, guard):
    records, dictionary = keys(packet, private)
    inventory = registration(records, dictionary, packet)
    reader = rubric.Judge(dictionary, codec)
    values = collect(packet, main, baseline, decoder, records, reader, guard)
    return {
        "inventory": inventory,
        "postseal_P61_diagnostic": endpoint_ceiling(records, main),
        **summary(*values, weights(), guard),
    }
