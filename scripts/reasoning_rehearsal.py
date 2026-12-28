import math
import re
from collections import Counter
from dataclasses import dataclass

if __package__:
    from scripts import reasoning_binding_wire as wire
else:
    import reasoning_binding_wire as wire

check = wire.check
SPLITS = ("train", "audit", "calibration", "dev")
CURRENT = ("conditional", "ask_reset", "ask_next", "stop", "unrelated")
SLOTS = ("fast", "slow", "reset", "next")
OPS = ("keep", "clear", "uncertain", "replace")
WORD = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*")
PUBLIC = {"id", "turns", "current", "ratio", "valid"}


def positions(text):
    return [match.span() for match in WORD.finditer(text)]


def phrase(text, start, end, plan):
    marks = positions(text)
    cfg = plan["features"]
    check(type(start) is type(end) is int and 0 <= start < end <= len(marks)
          and end - start <= cfg["max_span"], "word_bounds")
    value = text[marks[start][0]:marks[end - 1][1]]
    check(len(value.encode()) <= cfg["max_value_bytes"], "value_length")
    return value


def source_text(turns, point, plan):
    check(type(point) is list and len(point) == 3 and type(point[0]) is int and
          0 <= point[0] < len(turns), "source_turn")
    return phrase(turns[point[0]], *point[1:], plan)


def validate_text(text, plan):
    check(type(text) is str and text == text.strip() and text.isascii() and text.isprintable()
          and "<|" not in text and "|>" not in text and 0 < len(text) <= 480
          and 0 < len(positions(text)) <= plan["features"]["max_words"], "utterance")


def valid_rate(ratio, valid, plan):
    rate = plan["rate"]
    check(type(valid) is bool and ((ratio is None and not valid) or
          (type(ratio) in (float, int) and math.isfinite(ratio)
           and rate["min_ratio"] <= ratio <= rate["max_ratio"])), "measurement")
    return valid and (ratio <= rate["slow_max"] or ratio >= rate["fast_min"])


def validate_row(row, plan):
    check(type(row) is dict and set(row) == PUBLIC and wire.identity(row["id"]), "public_fields")
    check(type(row["turns"]) is list and len(row["turns"]) <= plan["features"]["max_turns"], "turn_count")
    for text in [*row["turns"], row["current"]]:
        validate_text(text, plan)
    valid_rate(row["ratio"], row["valid"], plan)


def empty(op):
    check(op in OPS, "unknown_operation")
    return [op, -1, -1, -1]


def apply_labels(row, edits, plan):
    validate_row(row, plan)
    check(type(edits) is list and len(edits) == len(row["turns"]), "edit_count")
    state = [None] * len(SLOTS)
    history = []
    for t, update in enumerate(edits):
        check(type(update) is list and len(update) == len(SLOTS), "missing_label")
        for j, effect in enumerate(update):
            check(type(effect) is list and len(effect) == 4 and effect[0] in OPS
                  and all(type(v) is int for v in effect[1:]), "edit")
            op, role, start, end = effect
            if op != "replace":
                check(effect == empty(op), "idle_write")
                if op != "keep":
                    state[j] = None
                continue
            check(role in (0, 1) and (j < 2 or role == j - 2), "role")
            phrase(row["turns"][t], start, end, plan)
            state[j] = [role, t, start, end]
        history.append(state.copy())
    return history


def abstain():
    return dict(route="abstain", role=None, rule=None, source=None, text=None)


def target(row, current, state, plan):
    check(current in CURRENT and len(state) == 4, "query")
    rule = None
    if current in ("stop", "unrelated"):
        return abstain()
    if current == "conditional":
        if not valid_rate(row["ratio"], row["valid"], plan):
            return abstain()
        clause = state[int(row["ratio"] < 1)]
        if clause is None:
            return abstain()
        role, *rule = clause
    else:
        role = CURRENT.index(current) - 1
    value = state[role + 2]
    if value is None:
        return abstain()
    check(value[0] == role, "wrong_cell")
    source = value[1:]
    return dict(route="conditional" if rule else "direct", role=role, rule=rule,
                source=source, text=source_text(row["turns"], source, plan))


def verify_output(row, answer, plan):
    check(type(answer) is dict and set(answer) == set(abstain()), "output_schema")
    if answer["route"] == "abstain":
        check(answer == abstain(), "unsealed_abstention")
        return
    check(type(answer["role"]) is int and answer["role"] in (0, 1), "output_role")
    if answer["route"] == "conditional":
        check(valid_rate(row["ratio"], row["valid"], plan), "missing_cue")
        source_text(row["turns"], answer["rule"], plan)
    else:
        check(answer["route"] == "direct" and answer["rule"] is None, "route")
    check(answer["text"] == source_text(row["turns"], answer["source"], plan), "unfaithful_copy")


def supervision(row, label, plan):
    check(set(label) == {"id", "current", "edits", "evidence", "authority", "expected"}
          and label["id"] == row["id"], "supervision")
    trace = apply_labels(row, label["edits"], plan)
    check(len(label["evidence"]) == len(label["authority"]) == len(trace), "history_labels")
    for t, (kind, events) in enumerate(zip(label["authority"], label["evidence"], strict=True)):
        check(kind in plan["design"]["labels"]["authorization"], "authorization")
        check(isinstance(events, list), "events")
        allowed = {"user_assertion": "replace", "user_replacement": "replace", "withdrawal": "clear",
                   "unresolved": "uncertain", "non_authoritative": None}
        changes = {e[0] for e in label["edits"][t] if e[0] != "keep"}
        check(changes == ({allowed[kind]} if allowed[kind] else set()), "authority_effect")
        for link in events:
            check(type(link) is list and len(link) == 7 and all(type(v) is int for v in link), "relation")
            cue, role, active, a, b, c, d = link
            check(cue in (0, 1) and role in (0, 1) and active in (0, 1), "relation_value")
            phrase(row["turns"][t], a, b, plan)
            phrase(row["turns"][t], c, d, plan)
            check(bool(active) == (kind in ("user_assertion", "user_replacement")), "authority_link")
            if active:
                check(label["edits"][t][cue] == ["replace", role, c, d], "evidence_source")
        required = {i for i in range(2) if label["edits"][t][i][0] == "replace"}
        check(Counter(e[0] for e in events if e[2]) == Counter(required), "authority_count")
    expected = target(row, label["current"], trace[-1] if trace else [None] * 4, plan)
    verify_output(row, label["expected"], plan)
    check(expected == label["expected"], "incorrect_reference")
    return trace


def validate_splits(public, labels, plan):
    check(set(public) == set(SPLITS) == set(plan["splits"]) and set(labels) == set(SPLITS[:-1]), "split_scope")
    seen, texts, report = set(), set(), {}
    for split in SPLITS:
        rows = public[split]
        check(len(rows) == plan["splits"][split] * plan["rows_per_world"], "partition_size")
        identity = set()
        turns = set()
        for row in rows:
            validate_row(row, plan)
            check(row["id"] not in seen, "duplicate_id")
            seen.add(row["id"])
            identity.add(wire.pin({k: v for k, v in row.items() if k != "id"}))
            turns.update(wire.normalize(t) for t in [*row["turns"], row["current"]])
        check(len(identity) == len(rows) and not turns.intersection(texts), "duplicate_public")
        texts.update(turns)
        item = dict(rows=len(rows), utterances=len(turns), digest=wire.pin(rows))
        if split in labels:
            keys = labels[split]
            check(len(keys) == len(rows), "key_count")
            for row, key in zip(rows, keys, strict=True):
                supervision(row, key, plan)
            item["labels"] = wire.pin(keys)
        report[split] = item
    return report


@dataclass(frozen=True)
class Utterance:
    prompt: tuple[int, ...]
    ends: tuple[int, ...]
    surface: tuple[int, ...]


def tokenize(tok, text, plan):
    validate_text(text, plan)
    messages = [{"role": "system", "content": plan["features"]["system"]}, {"role": "user", "content": text}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    start = prompt.rfind(text)
    check(start >= 0 and prompt.count(text) == 1, "ambiguous_render")
    encoded = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids = tuple(encoded["input_ids"])
    offsets = encoded["offset_mapping"]
    check(0 < len(ids) == len(offsets) <= plan["features"]["max_tokens"], "token_budget")
    local = tuple(i for i, (a, b) in enumerate(offsets) if a < start + len(text) and b > start)
    check(local and not set(ids[i] for i in local).intersection(tok.all_special_ids), "special_token")
    ends = []
    for _, right in positions(text):
        matches = [i for i in local if offsets[i][0] < start + right <= offsets[i][1]]
        check(len(matches) == 1, "word_alignment")
        ends.append(matches[0])
    check(ends == sorted(set(ends)), "word_ownership")
    return Utterance(ids, tuple(ends), tuple(ids[i] for i in local))


def batches(frames, size):
    groups = {}
    for i, frame in enumerate(frames):
        groups.setdefault(len(frame.prompt), []).append(i)
    return [group[start:start + size] for _, group in sorted(groups.items())
            for start in range(0, len(group), size)]


def encode_split(tok, rows, plan):
    unique = sorted({s for row in rows for s in [*row["turns"], row["current"]]}, key=wire.pin)
    frames = [tokenize(tok, text, plan) for text in unique]
    index = {text: i for i, text in enumerate(unique)}
    order = [[index[s] for s in [*row["turns"], row["current"]]] for row in rows]
    groups = batches(frames, plan["runtime"]["batch"])
    report = dict(rows=len(rows), frames=len(frames), batches=len(groups),
                  tokens=sum(len(f.prompt) for f in frames), max_tokens=max(len(f.prompt) for f in frames),
                  max_words=max(len(f.ends) for f in frames),
                  digest=wire.pin([[(f.prompt, f.ends, f.surface) for f in frames], order]))
    return report, (frames, groups, order)


def encode(tok, public, plan):
    report, packets = {}, {}
    for split in SPLITS:
        report[split], packets[split] = encode_split(tok, public[split], plan)
    return report, packets
