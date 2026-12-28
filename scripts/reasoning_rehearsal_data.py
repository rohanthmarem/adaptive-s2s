from collections import Counter
from dataclasses import dataclass
from string import Formatter

from scripts import reasoning_rehearsal as r
from scripts.reasoning_rehearsal_language import LANGUAGES

wire = r.wire
check = wire.check


@dataclass(frozen=True)
class Turn:
    text: str
    edits: list
    evidence: list
    authority: str


def render(frame, **values):
    text, spans = "", {}
    for literal, key, _, _ in Formatter().parse(frame):
        text += literal
        if key is not None:
            check(key not in spans and key in values, "template")
            start = len(r.positions(text))
            text += values[key]
            spans[key] = (start, len(r.positions(text)))
    check(set(values) == set(spans), "unused_value")
    return text, spans


def idle():
    return [r.empty("keep") for _ in r.SLOTS]


def declare(frame, roles, order, values):
    a, b = order, 1 - order
    text, spans = render(frame, a=roles[a], b=roles[b], x=values[a], y=values[b])
    edits = idle()
    edits[2 + a] = ["replace", a, *spans["x"]]
    edits[2 + b] = ["replace", b, *spans["y"]]
    return Turn(text, edits, [], "user_assertion")


def replace(frame, roles, role, value):
    text, spans = render(frame, a=roles[role], x=value)
    edits = idle()
    edits[role + 2] = ["replace", role, *spans["x"]]
    return Turn(text, edits, [], "user_replacement")


def instruct(frame, roles, signs, order, assignment, authority):
    u, v = order, 1 - order
    a, b = assignment[u], assignment[v]
    text, marks = render(frame, a=roles[a], b=roles[b], u=signs[u], v=signs[v])
    edits, evidence = idle(), []
    active = int(authority in ("user_assertion", "user_replacement"))
    for cue, role, src, dst in ((u, a, "u", "a"), (v, b, "v", "b")):
        evidence.append([cue, role, active, *marks[src], *marks[dst]])
        if active:
            edits[cue] = ["replace", role, *marks[dst]]
    return Turn(text, edits, evidence, authority)


def revoke(text, slots, conflict=False):
    edits = idle()
    for slot in slots:
        edits[slot] = r.empty("uncertain" if conflict else "clear")
    return Turn(text, edits, [], "unresolved" if conflict else "withdrawal")


def choose(items, *key):
    return items[int(wire.pin(key)[:12], 16) % len(items)]


def short(items):
    return min(items, key=lambda x: len(r.positions(x)))


def palette(language, number):
    verbs, colors, nouns = (getattr(language, k).split() for k in ("verbs", "colors", "nouns"))
    result = []
    for j in range(3):
        n = (number + 3 * j) % len(nouns)
        verb = verbs[(number // 2 + j) % len(verbs)]
        color = colors[(number // len(nouns) + 3 * j) % len(colors)]
        result.append(f"{verb} the {color} {nouns[n]}")
    return result


def make_world(split, number, plan):
    lang = LANGUAGES[split]
    families = plan["design"]["families"]
    family = families[number % len(families)]
    role = choose(lang.reset, split, number, "reset"), choose(lang.next, split, number, "next")
    signs = choose(lang.fast, split, number, "fast"), choose(lang.slow, split, number, "slow")
    compact = short(lang.reset), short(lang.next)
    terse = short(lang.fast), short(lang.slow)
    name = lang.names.split()[(number + number // 8) % len(lang.names.split())]
    line = lang.line.format(n=name)
    x, y, stale = palette(lang, number)
    orientation = number // 4
    base_order = orientation % 2
    value_order = (orientation // 2 + number) % 2
    edited = (orientation + number // 2) % 2
    cue_order = (orientation // 2) % 2
    distractor = (orientation + number) % 2
    rate = round(.595 + int(wire.pin([plan["training"]["seed"], split, number])[:8], 16) / 2**32 * .201, 7)
    rates = (round(1 / rate, 7), rate)
    unsupported = plan["design"]["unsupported"]
    invalid = unsupported[(number + number // len(unsupported)) % len(unsupported)]
    group = wire.pin([split, number])[:32]
    value_frame = choose(lang.values, number, split, "values")
    rule_frame = choose(lang.rules, number, split, "rules")
    correction_frame = choose(lang.fix, number, split, "correction")

    def fact_turns(v, missing=False):
        values = [x, y] if v == 0 else [y, x]
        role_order = value_order ^ (v if orientation % 2 else 0)
        if missing:
            present = 1 - edited
            return [replace(correction_frame, role, present, values[present])]
        if family != "order" or base_order:
            draft = values.copy()
            draft[edited] = stale
            return [declare(value_frame, role, role_order, draft),
                    replace(correction_frame, role, edited, values[edited])]
        return [declare(value_frame, role, role_order, values)]

    def rules(b, same=None, unsupported=None):
        first = cue_order ^ (b if orientation % 2 else 0)
        destinations = (b, 1 - b) if same is None else (same, same)
        active = instruct(rule_frame, role, signs, first, destinations, "user_assertion")
        if unsupported == "unapproved":
            return []
        if unsupported == "unendorsed" or family in ("negation", "attribution"):
            comment = lang.reject if family == "negation" else lang.quoted.format(n=name)
            other = instruct(comment + " " + short(lang.rules), compact, terse, 1 - cue_order,
                             (distractor, 1 - distractor), "non_authoritative")
            if unsupported == "unendorsed":
                return [other]
            return [other, active] if value_order else [active, other]
        if family == "revision":
            previous = (distractor, distractor) if base_order else (1 - b, b)
            old = instruct(short(lang.rules), compact, terse, cue_order, previous, "user_assertion")
            new = instruct("Instead, " + rule_frame, role, signs, first, destinations, "user_replacement")
            return [old, new]
        return [active]

    def make(kind, b, v, cue):
        same = edited if kind in ("missing", "retracted_value") else None
        if kind == "same_role":
            same = (number // 4 + number % 4) % 2
        a, z = fact_turns(v, kind == "missing"), rules(b, same, kind)
        history = a + z if base_order else z + a
        current, utterance = "conditional", line
        ratio, valid = rates[cue], True
        if kind == "direct_request":
            requested = (number // 8 + number) % 2
            current = ("ask_reset", "ask_next")[requested]
            utterance = lang.request.format(a=role[requested])
        elif kind == "invalid_or_neutral_rate":
            ratio, valid = (None, False) if cue else (1., True)
        elif kind == "stop":
            current, utterance = "stop", lang.stop
        elif kind == "unrelated":
            current, utterance = "unrelated", lang.unrelated
        elif kind == "withdrawn":
            history.append(revoke(lang.cancel, (0, 1)))
        elif kind == "conflict":
            history.append(revoke(lang.doubtful, (0, 1), True))
        elif kind == "retracted_value":
            history.append(revoke(lang.remove.format(a=role[edited]), (2 + edited,)))
        unique = dict(turns=[t.text for t in history], current=utterance, ratio=ratio, valid=valid)
        row = dict(id=wire.pin(unique)[:32], **unique)
        info = dict(group=group, family=family, kind=kind, b=b, v=v, cue=cue)
        if kind in ("direct_request", "same_role"):
            info["explicit_role"] = requested if kind == "direct_request" else same
        return row, history, current, info, (x, y)

    for b in range(2):
        for v in range(2):
            for cue in range(2):
                yield make("core", b, v, cue)
    for kind in plan["design"]["control_pairs"]:
        for cue in range(2):
            yield make(invalid if kind == "unsupported" else kind, distractor, cue_order, cue)


def key_for(row, turns, current, info, payloads, plan):
    edits = [t.edits for t in turns]
    trace = r.apply_labels(row, edits, plan)
    expected = r.target(row, current, trace[-1], plan)
    kind = info["kind"]
    if kind == "core":
        role = info["b"] ^ info["cue"]
        check(expected["role"] == role and expected["text"] == payloads[role ^ info["v"]]
              and expected["route"] == "conditional", "orthogonality")
    elif kind in ("direct_request", "same_role"):
        check(expected["role"] == info["explicit_role"]
              and expected["route"] == ("direct" if kind == "direct_request" else "conditional")
              and expected["text"] == payloads[expected["role"] ^ info["v"]], "positive_control")
    else:
        check(expected == r.abstain(), "unsupported_control")
    return dict(id=row["id"], current=current, edits=edits, authority=[t.authority for t in turns],
                evidence=[t.evidence for t in turns], expected=expected)


def build(split, plan, *, labels, locked=None):
    check(split in r.SPLITS, "unknown_split")
    if split == "dev" and labels:
        check(locked is not None and locked["complete"] is True and locked["target"] == split and
              wire.DIGEST.fullmatch(locked["receipt"]) and wire.DIGEST.fullmatch(locked["state"]),
              "sealed_development")
    rows, keys, groups = [], [], {}
    for number in range(plan["splits"][split]):
        for row, turns, request, info, values in make_world(split, number, plan):
            rows.append(row)
            groups[row["id"]] = info
            if labels:
                keys.append(key_for(row, turns, request, info, values, plan))
    if split == "dev":
        rows.sort(key=lambda x: x["id"])
        keys.sort(key=lambda x: x["id"])
    return rows, keys, groups


def bundle(plan):
    public, supervision = {}, {}
    for split in r.SPLITS:
        rows, keys, _ = build(split, plan, labels=split != "dev")
        public[split] = rows
        if keys:
            supervision[split] = keys
    return public, supervision


def audit_language():
    inventories = {}
    report = {}
    for split, lang in LANGUAGES.items():
        for field, entries in vars(lang).items():
            if field in ("verbs", "colors", "nouns", "names"):
                entries = entries.split()
                field = "names" if field == "names" else "payload"
            elif isinstance(entries, str):
                entries = (entries,)
            items = set(map(wire.normalize, entries))
            previous = inventories.setdefault(field, set())
            check(len(items) == len(entries) and not items.intersection(previous), "language_partition")
            previous.update(items)
        report[split] = wire.pin(vars(lang))
    return report


def audit_design(public, plan, packets=None):
    report = {}
    for split in r.SPLITS:
        rows = public[split]
        index = {row["id"]: i for i, row in enumerate(rows)}
        seen, histogram = set(), Counter()
        count = 0
        for number in range(plan["splits"][split]):
            bags, tokens, histories, ratios, current = set(), set(), set(), set(), set()
            controls = Counter()
            for row, _, _, meta, _ in make_world(split, number, plan):
                ident = row["id"]
                check(ident not in seen and rows[index[ident]] == row, "lost_row")
                seen.add(ident)
                kind = meta["kind"]
                histogram[kind] += 1
                if kind != "core":
                    controls[kind] += 1
                    continue
                count += 1
                texts = (*row["turns"], row["current"])
                bags.add(tuple(sorted(wire.normalize(" ".join(texts)).split())))
                histories.add(tuple(row["turns"]))
                ratios.add(row["ratio"])
                current.add(row["current"])
                if packets is not None:
                    frames, _, order = packets[split]
                    tokens.add(tuple(sorted(x for j in order[index[ident]] for x in frames[j].surface)))
            check(len(bags) == len(current) == 1 and len(histories) == 4 and len(ratios) == 2,
                  "unmatched_history")
            check(packets is None or len(tokens) == 1, "token_mismatch")
            check(len(controls) == 4 and set(controls.values()) == {2}, "control_pairs")
        check(count == plan["design"]["core_cells"] * plan["splits"][split] and seen == set(index), "worlds")
        check(len({histogram[name] for name in plan["design"]["unsupported"]}) == 1, "unsupported_balance")
        report[split] = dict(worlds=plan["splits"][split], rows=len(rows), counts=dict(histogram),
                             word_bags=count, token_bags=count if packets is not None else None)
    return report
