import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby

MOVES = ("answer", "offer", "clarify", "stop")
FLIP = (1, 0, 3, 2)
CONTROL = dict(correction="answer", withdrawal="stop", missing="clarify", permission="offer")
PUBLIC = frozenset({"history", "facts", "user", "id", "cue"})
TRAIN = PUBLIC | {"group", "kind", "expected", "reply"}
TOKEN = re.compile("[a-f0-9]{32}")


class Rejected(ValueError):
    pass


def check(expr, name):
    if not expr:
        raise Rejected(name)


def raw(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=True, allow_nan=False, sort_keys=True).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pin(obj):
    return sha(raw(obj))


def normalized(s):
    return " ".join(re.findall("[a-z0-9]+", s.lower().replace("'", "")))


def object_unique(items):
    obj = dict(items)
    check(len(obj) == len(items), "duplicate_key")
    return obj


def parse(data):
    return json.loads(data, object_pairs_hook=object_unique)


def validate_row(row, held):
    check(type(row) is dict and set(row) == (PUBLIC if held else TRAIN), "fields")
    check(type(row["cue"]) is int and row["cue"] in (-1, 1), "cue")
    check(isinstance(row["id"], str) and TOKEN.fullmatch(row["id"]), "id")
    texts = [row[k] for k in ("history", "facts", "user")]
    for s in texts:
        check(isinstance(s, str) and s == s.strip() and s.isascii() and s.isprintable()
              and "<|" not in s and "|>" not in s and normalized(s), "text")
    check(sum(map(len, texts)) <= 520 and sum(len(t.split()) for t in texts) <= 72, "text_limit")
    if held:
        return
    check(TOKEN.fullmatch(row["group"]) and row["expected"] in MOVES, "label")
    check(row["kind"] in {*CONTROL, "anchor", "preference"}, "kind")
    reply = row["reply"]
    check(isinstance(reply, str) and reply == reply.strip() and reply.isascii() and reply.isprintable()
          and "<|" not in reply and reply.endswith((".", "?")), "target")


def validate_groups(rows, design, held):
    check(len(rows) == design["rows"] == len({r["id"] for r in rows}), "population")
    groups = defaultdict(list)
    for row in rows:
        validate_row(row, held)
        key = (row["facts"], row["user"]) if held else row["group"]
        groups[key].append(row)
    kinds = Counter()
    anchors = Counter()
    for records in groups.values():
        n = len(records)
        check(len({(r["facts"], r["user"]) for r in records}) == 1, "changed_world")
        signs = Counter((r["history"], r["cue"]) for r in records)
        histories = set(r["history"] for r in records)
        if n == 1 and not held:
            r = records[0]
            check(r["kind"] == "anchor", "anchor")
            anchors[r["expected"], r["cue"]] += 1
            continue
        check(n in (2, 4) and len(histories) * 2 == n
              and all(signs[h, c] == 1 for h in histories for c in (-1, 1)), "inverse_design")
        if held:
            kinds[n] += 1
            continue
        kind = records[0]["kind"]
        check(all(r["kind"] == kind for r in records), "group_kind")
        kinds[kind] += 1
        if n == 4:
            check(kind == "preference", "quartet")
            for key in ("history", "cue"):
                for value in {r[key] for r in records}:
                    check({r["expected"] for r in records if r[key] == value} == {"answer", "offer"}, "mapping")
            for act in ("answer", "offer"):
                check(len({r["reply"] for r in records if r["expected"] == act}) == 1, "response_invariance")
        else:
            check(kind in CONTROL and all(r["expected"] == CONTROL[kind] for r in records)
                  and len({r["reply"] for r in records}) == 1, "control")
    if held:
        check(kinds == Counter({4: design["quartets"], 2: 4 * design["control_pairs_per_kind"]}), "held_shape")
    else:
        check(kinds == Counter(preference=design["quartets"],
              **dict.fromkeys(CONTROL, design["control_pairs_per_kind"])), "balance")
        check(all(anchors[a, s] == design["anchors_per_verb"] // 2 for a in MOVES for s in (-1, 1)), "balance")
    return {"rows": len(rows), "groups": len(groups), "sha256": pin(rows)}


def audit(splits, plan):
    reports, names = {}, sorted(splits)
    for name, rows in splits.items():
        check(name in ("train", "dev", "held"), "split")
        reports[name] = validate_groups(rows, plan["splits"][name], name == "held")
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlap = {}
            for k in ("id", "group", "history", "facts", "user", "reply"):
                if "held" in (left, right) and k in {"group", "reply"}:
                    continue
                a, b = ({normalized(r[k]) for r in splits[s]} for s in (left, right))
                overlap[k] = len(a & b)
                if k in ("id", "group", "facts", "user", "reply"):
                    check(not overlap[k], "cross_split")
            reports[left + "_" + right] = overlap
    return reports


@dataclass(frozen=True)
class Frame:
    ident: str
    prompt: tuple
    history_end: int
    user_end: int
    cue: int
    action: int = -1
    eligible: int = -1
    group: str = ""
    kind: str = ""
    target: tuple = ()


def verbs(tokenizer, plan):
    for names in plan["generation"]["candidates"]:
        tokenized = [tokenizer.encode(name, add_special_tokens=False) for name in names]
        if all(len(seq) == 1 for seq in tokenized):
            ids = [seq[0] for seq in tokenized]
            if (len(set(ids)) == 4 and not set(ids) & set(tokenizer.all_special_ids)
                    and all(tokenizer.decode([i]) == name for i, name in zip(ids, names, strict=True))):
                return ids
    raise Rejected("verb_tokens")


def render(tokenizer, template, row, direct, split):
    body = template["user"].format(**row)
    if direct:
        body += template["direct_append"].replace("{slow|fast}", "fast" if row["cue"] == 1 else "slow")
    messages = [{"role": "system", "content": template["system"]}, {"role": "user", "content": body}]
    prefix = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    encoding = tokenizer(prefix, add_special_tokens=False, return_offsets_mapping=True)
    tokens = tuple(encoding["input_ids"])
    offsets = encoding["offset_mapping"]
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    check(tokens.count(end) == 2 and prefix.count(body) == 1 and len(tokens) <= 240, "prompt")
    user_end = len(tokens) - 1 - tokens[::-1].index(end)
    position = prefix.index(body) + len("Earlier user words: ") + len(row["history"])
    history_end = next(i for i, (a, b) in enumerate(offsets) if a < position <= b)
    check(0 < history_end < user_end < len(tokens) - 1, "offset_order")
    if split == "held":
        return Frame(row["id"], tokens, history_end, user_end, row["cue"])
    target = ()
    if split == "train":
        target = tuple(tokenizer.encode(row["reply"], add_special_tokens=False)) + (end,)
        check(len(target) <= 32 and not set(target[:-1]) & set(tokenizer.all_special_ids), "target_limit")
    return Frame(row["id"], tokens, history_end, user_end, row["cue"], MOVES.index(row["expected"]),
                 int(row["kind"] == "preference"), row["group"], row["kind"], target)


def batches(frames, size=8):
    ordered = sorted(frames, key=lambda x: (len(x.prompt), x.prompt, x.cue, x.ident))
    for _, group in groupby(ordered, lambda f: len(f.prompt)):
        rows = list(group)
        for i in range(0, len(rows), size):
            yield rows[i:i + size]


def encode(tokenizer, template, splits, plan):
    report = {"data": audit(splits, plan), "ids": verbs(tokenizer, plan), "wire": {}}
    packets = {}
    seen = {"direct": set(), "planned": set()}
    for split, rows in splits.items():
        batch = {}
        for key in ("direct", "planned"):
            frames = [render(tokenizer, template, row, key == "direct", split) for row in rows]
            batch[key] = frames
            signatures = {f.prompt for f in frames}
            check(not seen[key].intersection(signatures), "token_overlap")
            seen[key].update(signatures)
            by_words = defaultdict(list)
            for row, frame in zip(rows, frames, strict=True):
                by_words[row["history"], row["facts"], row["user"]].append(frame)
            for pair in by_words.values():
                if len(pair) > 1:
                    check(len(pair) == 2 and (pair[0].prompt == pair[1].prompt) == (key == "planned"),
                          "cue_wire")
            check(len(signatures) == (len(frames) if key == "direct" else len(by_words)), "wire_alias")
            report["wire"][split + "_" + key] = {
                "rows": len(frames), "unique_prefixes": len(signatures),
                "tokens_sha256": pin([vars(f) for f in frames]),
                "max_prompt": max(len(f.prompt) for f in frames),
                "max_target": max(len(f.target) for f in frames),
                "batches": sum(1 for _ in batches(frames)),
            }
        check(all(a.ident == b.ident and a.target == b.target and a.cue == b.cue
                  for a, b in zip(batch["direct"], batch["planned"], strict=True)), "cross_arm_ownership")
        packets[split] = batch
    return report, packets


def schedule(frames, seed):
    import random

    rng = random.Random(seed)
    groups = defaultdict(set)
    for f in frames:
        groups[(f.kind, f.action if f.kind == "anchor" else -1)].add(f.group)
    selected = set()
    for name in sorted(groups):
        keys = sorted(groups[name])
        check(len(keys) % 2 == 0, "odd_group")
        selected.update(rng.sample(keys, len(keys) // 2))
    epochs = []
    for epoch in range(2):
        order = list(range(len(frames)))
        rng.shuffle(order)
        epochs.append([(i, int((frames[i].group in selected) != bool(epoch))) for i in order])
    return epochs
