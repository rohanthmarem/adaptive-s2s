import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby

ACTIONS = ("answer", "offer", "clarify", "stop")
SLOTS = ("answer", "offer", "abstain")
ACTS = (*ACTIONS, "abstain")
ROUTES = ("preference", "text", "abstain")
KINDS = ("inverse", "same", "partial", "invalid", "override")
FIELDS = ("facts", "user", "history")
PUBLIC = {"id", "cue", *FIELDS}
KEY = {"id", "group", "kind", "variant", "rule", "expected"}
TOKEN = re.compile("[a-f0-9]{32}")
DIGEST = re.compile("[a-f0-9]{64}")


class Rejected(ValueError):
    pass


def check(ok, reason):
    if not ok:
        raise Rejected(reason)


def raw(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, ensure_ascii=True, allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pin(obj):
    return sha(raw(obj))


def unique(items):
    result = dict(items)
    check(len(result) == len(items), "duplicate_field")
    return result


def parse(data):
    return json.loads(data, object_pairs_hook=unique)


def lines(data):
    text = data.decode("utf-8").removesuffix("\n")
    check(text and all(part.strip() for part in text.split("\n")), "empty_line")
    return [parse(part) for part in text.split("\n")]


def jsonl(rows):
    return b"".join(raw(row) + b"\n" for row in rows)


def normalize(text):
    return " ".join(re.findall("[a-z0-9]+", text.lower().replace("'", "")))


def identity(obj):
    return isinstance(obj, str) and TOKEN.fullmatch(obj)


def context(row):
    return tuple(row[name] for name in FIELDS)


def public_words(parts):
    check(all(type(s) is str and s.isascii() and s.isprintable() and s == s.strip()
              and "<|" not in s and "|>" not in s and normalize(s) for s in parts), "public_text")
    check(sum(map(len, parts)) <= 650 and sum(len(s.split()) for s in parts) <= 95, "public_limits")


def public_index(rows, shape):
    check(type(rows) is list and len(rows) == shape["rows"], "row_count")
    pairs = defaultdict(dict)
    seen = set()
    for row in rows:
        check(type(row) is dict and set(row) == PUBLIC, "public_columns")
        ident = row["id"]
        check(identity(ident) and ident not in seen, "public_id")
        seen.add(ident)
        cue = row["cue"]
        check(type(cue) is int and cue in (-1, 1), "pace")
        parts = context(row)
        public_words(parts)
        check(cue not in pairs[parts], "duplicate_sign")
        pairs[parts][cue] = ident
    check(len(pairs) == shape["unique"] and all(set(p) == {-1, 1} for p in pairs.values()), "sign_coverage")
    check(len({tuple(map(normalize, k)) for k in pairs}) == len(pairs), "ambiguous_text")
    return dict(pairs)


def public_audit(splits, plan):
    indexes, counts = {}, {}
    for split, rows in splits.items():
        indexes[split] = public_index(rows, plan["splits"][split])
        counts[split] = {"rows": len(rows), "texts": len(indexes[split]), "sha256": pin(rows)}
    names = sorted(splits)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            for name in ("id", *FIELDS):
                sets = [{normalize(r[name]) for r in splits[s]} for s in (left, right)]
                check(sets[0].isdisjoint(sets[1]), "cross_split_" + name)
    return indexes, counts


def key_index(rows, keys, split, plan):
    spec = plan["splits"][split]
    public_index(rows, spec)
    check(type(keys) is list and len(keys) == len(rows), "key_size")
    inputs = {r["id"]: r for r in rows}
    labels, worlds = {}, defaultdict(list)
    for label in keys:
        check(type(label) is dict and set(label) == KEY, "key_columns")
        ident = label["id"]
        check(identity(ident) and ident in inputs and ident not in labels, "key_id")
        check(identity(label["group"]) and label["kind"] in KINDS and label["expected"] in ACTS, "annotation")
        check(all(type(label[k]) is int and label[k] in (0, 1) for k in ("variant", "rule")), "factor")
        labels[ident] = label
        worlds[label["group"]].append(inputs[ident] | label)
    counts, same, partial, overrides = Counter(), Counter(), Counter(), Counter()
    identities = set()
    for group in worlds.values():
        scope = {(r["facts"], r["user"]) for r in group}
        check(len(scope) == 1 and (split == "train" or identities.isdisjoint(scope)), "world_identity")
        identities.update(scope)
        kind = group[0]["kind"]
        check(all(r["kind"] == kind for r in group), "world_kind")
        counts[kind] += 1
        if kind == "inverse":
            cells = {(r["rule"], r["variant"], r["cue"]) for r in group}
            check(len(cells) == len(group) == 8, "inverse_coverage")
            for rule in (0, 1):
                for version in (0, 1):
                    pair = [r for r in group if r["rule"] == rule and r["variant"] == version]
                    check(len({r["history"] for r in pair}) == 1, "inverse_sign_pair")
            for r in group:
                move = "answer" if (r["rule"] == 0) == (r["cue"] == 1) else "offer"
                check(r["expected"] == move, "orientation")
            continue
        check(len(group) == 2 and len({context(r) for r in group}) == 1
              and all(r["variant"] == r["rule"] == 0 for r in group), "control_pair")
        values = {r["expected"] for r in group}
        if kind == "partial":
            live = [r for r in group if r["expected"] != "abstain"]
            check(len(live) == 1 and live[0]["expected"] in SLOTS[:2], "partial")
            partial[live[0]["cue"], live[0]["expected"]] += 1
        elif kind == "invalid":
            check(values == {"abstain"}, "invalid")
        elif kind == "same":
            check(len(values) == 1 and values <= set(SLOTS[:2]), "same")
            same[group[0]["expected"]] += 1
        else:
            check(len(values) == 1 and values <= set(ACTIONS), "override")
            overrides[group[0]["expected"]] += 1
    check(counts == Counter({k: spec[k] for k in KINDS}), "world_counts")
    check(all(same[a] * 2 == spec["same"] for a in SLOTS[:2]), "same_balance")
    check(all(partial[s, a] * 4 == spec["partial"] for s in (-1, 1) for a in SLOTS[:2]), "partial_balance")
    check(all(overrides[a] * 4 == spec["override"] for a in ACTIONS), "override_balance")
    check(len({r["facts"] for r in rows}) == spec["worlds"] if split == "train"
          else len(identities) == spec["worlds"], "situation_count")
    return labels, dict(worlds)


@dataclass(frozen=True)
class Frame:
    prompt: tuple
    current: int
    start: int
    stop: int


def render(tokenizer, template, parts):
    values = dict(zip(FIELDS, parts, strict=True))
    body = template["user"].format(**values)
    messages = [dict(role="system", content=template["system"]), dict(role="user", content=body)]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    check(prompt.count(body) == 1, "render")
    encoding = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids = tuple(encoding["input_ids"])
    pos = encoding["offset_mapping"]
    check(len(ids) <= 230 and len(ids) == len(pos), "token_cap")
    check(ids.count(tokenizer.convert_tokens_to_ids("<|im_end|>")) == 2, "role_count")
    finish = prompt.index(body) + len(body)
    begin = finish - len(values["history"])
    now = begin - len("\nEarlier user words: ")
    check(prompt[now - len(values["user"]):now] == values["user"], "current_offset")
    current = next(i for i, (a, b) in enumerate(pos) if a < now <= b)
    indices = [i for i, (a, b) in enumerate(pos) if a < finish and b > begin]
    check(indices and current < indices[0] and indices == list(range(indices[0], indices[-1] + 1)), "span")
    return Frame(ids, current, indices[0], indices[-1] + 1)


def batches(frames, size):
    order = sorted(range(len(frames)), key=lambda i: (len(frames[i].prompt), frames[i].prompt))
    for _, indices in groupby(order, lambda i: len(frames[i].prompt)):
        items = list(indices)
        for start in range(0, len(items), size):
            yield items[start:start + size]


def collision_audit(keys, frames):
    lexical = defaultdict(list)
    for (facts, user, history), frame in zip(keys, frames, strict=True):
        words = tuple(sorted(normalize(history).split()))
        tokens = tuple(sorted(frame.prompt[frame.start:frame.stop]))
        lexical[facts, user, words].append(tokens)
    matches = [v for v in lexical.values() if len(v) == 2]
    return {"same_words": len(matches), "same_token_bag": sum(a == b for a, b in matches),
            "same_words_more_than_two": sum(len(v) > 2 for v in lexical.values())}


def encode(tokenizer, template, splits, plan):
    indexes, counts = public_audit(splits, plan)
    packet = {}
    report = {"public": counts, "tokens": {}}
    seen = set()
    for split in sorted(indexes):
        keys = sorted(indexes[split])
        frames = [render(tokenizer, template, text) for text in keys]
        prefixes = {r.prompt for r in frames}
        check(len(prefixes) == len(frames) and seen.isdisjoint(prefixes), "token_identity")
        seen.update(prefixes)
        current = {}
        for (facts, user, _), frame in zip(keys, frames, strict=True):
            ids = frame.prompt[:frame.current + 1]
            check(current.setdefault((facts, user), ids) == ids, "current_leak")
        packet[split] = (frames, [(indexes[split][key][-1], indexes[split][key][1]) for key in keys])
        report["tokens"][split] = {
            "prefixes": len(prefixes), "foregrounds": len(current), "collisions": collision_audit(keys, frames),
            "max_tokens": max(len(f.prompt) for f in frames),
            "max_history": max(f.stop - f.start for f in frames),
            "batches": sum(1 for _ in batches(frames, plan["runtime"]["batch"])),
            "ownership": pin([[vars(f), ids] for f, ids in zip(*packet[split], strict=True)]),
        }
    report["markers"] = marker_ids(tokenizer, plan)
    return report, packet


def marker_ids(tokenizer, plan):
    adapter = plan["adapter"]
    ids = adapter["ids"]
    check(adapter["actions"] == list(ACTIONS) and len(set(ids)) == len(ACTIONS)
          and not set(ids).intersection(tokenizer.all_special_ids) and adapter["abstain"] is None, "markers")
    for token, surface in zip(ids, adapter["single_id_lexemes"], strict=True):
        check(type(token) is int and tokenizer.decode([token]) == surface and
              tokenizer.encode(surface, add_special_tokens=False) == [token], "marker_identity")
    return ids


def valid_move(action, route):
    return ((route == "text" and action in ACTIONS) or (route == "preference" and action in SLOTS[:2])
            or (route == "abstain" and action == "abstain"))


def prediction_index(rows, predictions, arms):
    expected = {(r["id"], arm) for r in rows for arm in arms}
    check(type(predictions) is list and len(predictions) == len(expected), "prediction_count")
    result = {}
    for row in predictions:
        check(type(row) is dict and set(row) == {"id", "arm", "action", "route"}
              and all(type(v) is str for v in row.values()), "prediction_columns")
        key = (row["id"], row["arm"])
        check(key in expected and key not in result, "prediction_identity")
        check(valid_move(row["action"], row["route"]), "prediction_content")
        result[key] = (row["action"], row["route"])
    check(set(result) == expected, "coverage")
    return result
