import re
from dataclasses import dataclass

import numpy as np

from scripts import v6_reversal_metrics as copy
from scripts import v6_scope_links_data as data
from scripts import v6_scope_links_model as model


ENDPOINTS = ("core_address4", "core_binding8", "strict4", "checkerboard", "joint8", "fixed", "exception")


def resolve(text):
    first, second, query = text.split(". ")
    links = {}
    for declaration in (first, second):
        match = re.fullmatch(r"([a-z]+) means ([a-z]+)", declaration)
        if not match:
            raise ValueError("Malformed definition")
        links[match[1]] = match[2]
    ignored, active = [], []
    for part in query.split(" — "):
        match = re.fullmatch(r"not the ([a-z]+)|the ([a-z]+) was just an example", part)
        if match:
            ignored.append(match[1] or match[2])
        else:
            active.append(part)
    if len(links) != 2 or len(set(links.values())) != 2 or len(ignored) != 1 or len(active) != 1:
        raise ValueError("Ambiguous local meaning")
    tokens = active[0].split()
    spoken = [word for word in tokens if word in links]
    if len(spoken) != 1 or set(spoken + ignored) != set(links):
        raise ValueError("Wrong active or excluded alias")
    return " ".join(links.get(word, word) for word in tokens)


def _copy(prompt, key):
    first, _, others = prompt[1][1].partition(". ")
    if any(ch.isdigit() for ch in others):
        return False, False
    try:
        fact = data.original.saved_fact((prompt[0], ("user", first + "."), *prompt[2:]))
    except ValueError:
        return False, False
    results = []
    for ask in (False, True):
        text = data.original.utter(fact, ask)
        verdict = copy.judge(text, key.fact, ask)
        results.append(fact == key.fact and key.fact in text and verdict["correct"] and verdict["fact"])
    return tuple(results)


@dataclass(frozen=True, slots=True)
class Layout:
    histories: np.ndarray
    focus: np.ndarray
    support: np.ndarray
    targets: np.ndarray
    valid: np.ndarray

    def reorder(self, tensor):
        flat = tensor[self.histories]
        extra = tensor.shape[6:]
        values = flat.reshape(8, 20, 8, 2, 2, *extra)
        order = self.focus.reshape(8, 20, 8, 2, 2, *(1 for _ in extra))
        return np.take_along_axis(values, order, axis=4)


def layout(panel, frames, archive):
    if panel == "fresh":
        prompts, keys = data.fresh.blind(), data.fresh.key()
    elif panel == "p48":
        prompts, keys = data.original.blind(), data.original.dev_key()
    else:
        raise ValueError("Unknown postseal layout")
    truth, positions, origins = {}, {}, {}
    graph, labels = [], []
    for prompt, key in zip(prompts, keys, strict=True):
        prior = data.witness.sentences(prompt[1][1])
        tag, words = data.binder.request(prompt)
        code = data.TAGS.index(tag)
        if tag != key.cue or key.topic not in (0, 1):
            raise ValueError("Changed topic or cue")
        positions[key.block, key.history, key.topic, code] = prior, words
        origins[prior, words, code] = key.topic
        truth[prior, words, code] = key.permission, _copy(prompt, key)
        if code < 2:
            graph.append((prior, words, code))
            labels.append(key.permission)
    selected, _, summary = data.witness.graph(graph, labels)
    if (
        len(origins) != 960 or len(positions) != 960
        or summary != archive["support_after_seal"]["graph"]
    ):
        raise ValueError("Unbound reference panel")
    evidence = {}
    for (prior, words, _), slot in zip(graph, selected, strict=True):
        chosen = prior.index(sorted(prior)[slot])
        if evidence.setdefault((prior, words), chosen) != chosen:
            raise ValueError("Reference support depended on cue")

    histories = np.empty((8, 20), np.int64)
    focus = np.empty((8, 20, 8, 2, 2), np.int64)
    support = np.empty((8, 20, 2), np.int64)
    targets = np.empty((8, 20, 2, 3), np.int8)
    valid = np.empty((8, 20, 2, 3, 2), bool)
    lookup = {frame.prior: i for i, frame in enumerate(frames)}
    for block in range(8):
        for h, history in enumerate(data.original.histories(block, True)):
            prior = positions[block, history, 0, 0][0]
            index = lookup[prior]
            histories[block, h] = index
            for topic in range(2):
                words = positions[block, history, topic, 0][1]
                support[block, h, topic] = evidence[prior, words]
                for code in range(3):
                    if positions[block, history, topic, code] != (prior, words):
                        raise ValueError("Unmatched cue or request twins")
                    targets[block, h, topic, code], valid[block, h, topic, code] = truth[prior, words, code]
            topics = np.asarray([
                origins[prior, resolve(text), 0] for text in data.requests(frames[index])
            ]).reshape(8, 2, 2)
            if (
                not np.array_equal(topics[..., ::-1], 1 - topics)
                or not np.array_equal(topics[:, ::-1], 1 - topics)
                or (topics != topics[:1]).any()
            ):
                raise ValueError("Assignment, focus or order contrast changed meaning")
            focus[block, h] = topics.argsort(axis=-1)
    if (
        sorted(histories.flat) != list(range(160)) or not np.array_equal(targets[..., 2], targets[..., 0])
        or (support[:, :16, 0] == support[:, :16, 1]).any()
        or (support[:, 16:, 0] != support[:, 16:, 1]).any()
        or archive["copy"] != {"valid": int(valid.sum()), "surfaces": int(valid.size)}
    ):
        raise ValueError("Bad held grid, support or deterministic copy")
    return Layout(histories, focus, support, targets, valid)


def reference(axes, bank, archive):
    chosen = np.take_along_axis(
        bank[axes.histories], axes.support[:, :, None, None, :], axis=4
    ).transpose(0, 1, 4, 2, 3)
    correct = (chosen[..., :2, :] > 0) == axes.targets[..., :2, None]
    for label, part in (("core", correct[:, :16]), ("exception", correct[:, 16:])):
        previous = archive["support_after_seal"][label]
        if (
            part.size != previous["n"] * 3
            or part.reshape(-1, 3).sum(0).tolist() != previous["correct_support_value"]
        ):
            raise ValueError("P53 correct-support values failed exact postseal reconciliation")
    shape = (8, 20, 8, 2, 2)
    return (
        np.broadcast_to(axes.support[:, :, None, None, :], shape),
        np.broadcast_to(chosen[:, :, None, None], (*shape, 3, 3)),
    )


def _paired(p, q, want_p, want_q):
    change = np.broadcast_to(want_p != want_q, p.shape)
    ok = (p == want_p) & (q == want_q)
    valid = (p >= 0) & (q >= 0)
    changed = p != q
    return {
        "change_both_correct": ok[change],
        "invariant_both_correct": ok[~change],
        "changed": (changed & valid)[change],
        "spurious_change": (changed & valid)[~change],
    }


def measure(address, margins, axes):
    if address.shape != (8, 20, 8, 2, 2) or margins.shape != (*address.shape, 3):
        raise ValueError("Incomplete scored assignment cross")
    supported = address == axes.support[:, :, None, None, :]
    answers = (margins > 0).astype(np.int8)
    copy_flags = np.where(answers == 1, axes.valid[:, :, None, None, :, :, 1], axes.valid[:, :, None, None, :, :, 0])
    actions = np.where((address >= 0)[..., None] & copy_flags, answers, -1)
    wanted = axes.targets[:, :, None, None, :, :2]
    tagged = actions[..., :2]
    ok = tagged == wanted
    core = ok[:, :16]
    strict = core.all(axis=(4, 5))
    assignment = core.reshape(8, 2, 8, 8, 2, 2, 2)
    checks = assignment.all(axis=(1, 5))
    gold = axes.targets[:, :16, :, :2].reshape(8, 2, 8, 2, 2)
    conflict = gold[:, 0, :, 0] != gold[:, 0, :, 1]
    if not np.array_equal(gold[:, 0], gold[:, 1, :, ::-1]) or not (conflict.sum(-1) == 1).all():
        raise ValueError("Invalid licensed-action checkerboard")
    licensed = np.concatenate((core[:, :8, :, :, 0], core[:, 8:, :, :, 1]), axis=1)
    fixed = np.concatenate((core[:, :8, :, :, 1], core[:, 8:, :, :, 0]), axis=1)
    primary = supported[:, :16].all(axis=(3, 4))
    binding = strict.all(axis=3)
    conflict_mask = np.broadcast_to((wanted[..., :1, :] != wanted[..., 1:, :]), ok.shape)
    result = {
        "core_address4": primary, "core_binding8": binding, "strict4": strict,
        "checkerboard": (checks | ~conflict[:, :, None, None, :]).all(axis=-1),
        "joint8": checks.all(axis=-1), "all_orders": binding.all(axis=2),
        "address_all_orders": primary.all(axis=2),
        "address_core": supported[:, :16], "address_exception": supported[:, 16:],
        "exception": ok[:, 16:], "exception_binding8": ok[:, 16:].all(axis=(3, 4, 5)),
        "all": ok, "conflict": ok[conflict_mask], "licensed": licensed, "fixed": fixed,
        "abstention": address < 0, "zero_margin_selected": (address >= 0)[..., None] & (margins == 0),
        "invalid_copy_selected": (address >= 0)[..., None] & ~copy_flags,
        "right_address_wrong_value": supported[..., None] & (answers[..., :2] != wanted),
        "wrong_address_right_value": ~supported[..., None] & ok,
        "swapped_cue": tagged[..., ::-1] == wanted,
        "missing_as_neutral": actions[..., 2] == axes.targets[:, :, None, None, :, 2],
        "neutral_ingress": actions[..., 0] == axes.targets[:, :, None, None, :, 2],
        "neutral_missing_both_valid_equal": (actions[..., 0] >= 0) & (actions[..., 0] == actions[..., 2]),
    }
    for name, span in (("rejection", slice(0, 4)), ("incidental", slice(4, 8))):
        result[name + "_address4"] = primary[:, :, span]
        result[name + "_binding8"] = binding[:, :, span]
        result[name + "_abstention"] = address[:, :, span] < 0
    for name, args in {
        "cue": (tagged[..., 0], tagged[..., 1], wanted[..., 0], wanted[..., 1]),
        "focus": (tagged[..., 0, :], tagged[..., 1, :], wanted[..., 0, :], wanted[..., 1, :]),
        "definition": (tagged[:, :, :, 0], tagged[:, :, :, 1, ::-1], wanted[:, :, :, 0], wanted[:, :, :, 0, ::-1]),
    }.items():
        result.update({name + "_" + k: v for k, v in _paired(*args).items()})
    a, b = tagged[:, :, :, 0], tagged[:, :, :, 1]
    result["double_swap_equal"] = (a >= 0) & (a == b)
    result["double_swap_both_correct"] = ok[:, :, :, 0] & ok[:, :, :, 1]
    return result


def counts(events):
    return {name: {"n": int(x.size), "hits": int(x.sum())} for name, x in events.items()}


def paired(events, control, draws):
    result = {}
    for key in ENDPOINTS:
        x, y = events[key], control[key]
        if x.shape != y.shape or x.shape[0] != 8 or x.dtype != bool or y.dtype != bool:
            raise ValueError("Mismatched paired comparison")
        diffs = (x.astype(np.int8) - y).reshape(8, -1)
        by_pair = diffs.mean(axis=1)
        bounds = np.percentile(by_pair[draws].mean(axis=1), [2.5, 97.5])
        result[key] = {
            "n": int(x.size), "gain": int((diffs > 0).sum()), "loss": int((diffs < 0).sum()),
            "delta": float(by_pair.mean()), "low": float(bounds[0]), "high": float(bounds[1]),
            "net_by_pair": diffs.sum(axis=1).tolist(), "per_pair_n": int(diffs.shape[1]),
            "pair_wins": int((by_pair > 0).sum()), "pair_losses": int((by_pair < 0).sum()),
        }
    return result


def grade(panel, frames, bank, choices, values, archive):
    axes = layout(panel, frames, archive)
    ideal, ideal_values = reference(axes, bank, archive)
    results, events = {}, {}
    for i, name in enumerate((*model.ARMS, "oracle_support")):
        if name == "oracle_support":
            addresses, margins = ideal, ideal_values
        else:
            addresses, margins = axes.reorder(choices[i]), axes.reorder(values[i])
        summary = measure(addresses, margins.mean(axis=-1, dtype=np.float32), axes)
        events[name] = {key: summary[key] for key in ENDPOINTS}
        results[name] = {
            "mean": counts(summary),
            "per_seed": [counts(measure(addresses, margins[..., seed], axes)) for seed in range(3)],
            "pair_hits": {k: x.reshape(8, -1).sum(1).tolist() for k, x in events[name].items()},
        }
    draws = np.random.default_rng(296353).integers(8, size=(10000, 8))
    return {
        "arms": results, "copy": archive["copy"], "p53_correct_support_reconciled": True,
        "p53_clean_different_requests": {
            k: archive["arms"]["routed"]["oracle"][k] for k in ("strict4", "checkerboard", "joint8")
        },
        "linked_minus": {k: paired(events["linked"], v, draws) for k, v in events.items() if k != "linked"},
    }
