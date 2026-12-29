import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

REPO = "susameddin/Sympatheia-18k"
REVISION = "ab277386d735afef166c51e8cedf4a059b05752c"
TRAIN = "Neutral/metadata/text_pairs_train.jsonl"
CACHE = Path(__file__).resolve().parents[1] / "out/encoder_v6/sympatheia" / REVISION
ORIGIN = "https://huggingface.co"
FILE_LIMIT = 4 * 1024 * 1024
LINE_LIMIT = 8192
CARD_HASH = "68ddbb3e4bf1a7870a89cb6be8fe0b8004808636d604aee5d435624fff8b9f54"
FILE_HASH = "aa234d6e1c1e44151b7aa295a76dc42898858bea2aa0515cef7dfd16f53b3a05"
FILE_BLOB = "2de4ba8e4200d9c2a3040216045d4332438700cf"
FILE_SIZE = 3327050
LABELS = ("neutral", "happy", "sad", "angry")
REPLY_BUDGETS = (40, 64, 96, 128, 192, 256)
EMOTIONS = frozenset(
    "Angry Anxious Content Disgusted Excited Frustrated Happy Neutral Relaxed Sad Surprised Tired".split()
)
FIELDS = {
    "query_index",
    "query_text",
    "query_style",
    "user_emotion",
    "response_index",
    "response_text",
}
SPLIT_SEED = "sympatheia-neutral-train-component-v1"
RESERVED = frozenset({248044, 248070, 248071, 248076})


@dataclass(frozen=True, slots=True, repr=False)
class Answer:
    code: str
    code_id: int
    text: str
    ids: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True, repr=False)
class Group:
    query: str
    answers: tuple[Answer, ...]
    prompt_ids: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True, repr=False)
class Batch:
    train: tuple[Group, ...]
    dev: tuple[Group, ...]
    metrics: dict


def unique_object(entries):
    obj = dict(entries)
    if len(obj) != len(entries):
        raise ValueError("Duplicate JSON fields")
    return obj


def invalid_number(_):
    raise ValueError("Nonfinite JSON constant")


def parse(raw):
    try:
        return json.loads(
            raw.decode("utf-8"), object_pairs_hook=unique_object, parse_constant=invalid_number
        )
    except (ValueError, RecursionError):
        raise ValueError("Malformed JSON") from None


def rows(raw):
    for line in raw.removesuffix(b"\n").split(b"\n"):
        if not line or len(line) > LINE_LIMIT:
            raise ValueError("Empty or oversized JSON line")
        item = parse(line)
        if not isinstance(item, dict):
            raise ValueError("Expected an object on every line")
        yield item


class SameOrigin(HTTPRedirectHandler):
    max_redirections = 3

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if (target.scheme, target.netloc) != ("https", "huggingface.co"):
            raise ValueError("Off-origin redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(path, limit):
    request = Request(ORIGIN + path, headers={"Accept-Encoding": "identity"})
    with build_opener(ProxyHandler({}), SameOrigin()).open(request, timeout=10) as response:
        if response.status != 200 or int(response.headers.get("Content-Length", 0)) > limit:
            raise ValueError("Unexpected HTTP status or file size")
        raw = response.read(limit + 1)
    if not 0 < len(raw) <= limit:
        raise ValueError("Unexpected response size")
    return raw


def write_once(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)


def verify(raw):
    if len(raw) != FILE_SIZE or hashlib.sha256(raw).hexdigest() != FILE_HASH:
        raise ValueError("Unexpected training file")


def acquire():
    CACHE.mkdir(mode=0o700, parents=True, exist_ok=False)
    listing = parse(fetch(f"/api/datasets/{REPO}/tree/{REVISION}/Neutral/metadata", 65536))
    (entry,) = (item for item in listing if item.get("path") == TRAIN)
    if (
        entry["type"] != "file"
        or "lfs" in entry
        or entry["size"] != FILE_SIZE
        or entry["oid"] != FILE_BLOB
    ):
        raise ValueError("Expected a bounded Git blob")
    base = f"/datasets/{REPO}/resolve/{REVISION}/"
    card = fetch(base + "README.md", 32768)
    if (
        hashlib.sha256(card).hexdigest() != CARD_HASH
        or not re.search(rb"(?m)^license: cc-by-4\.0\s*$", card)
        or TRAIN.encode() not in card
    ):
        raise ValueError("Unexpected dataset card")
    write_once(CACHE / "README.md", card)
    raw = fetch(base + TRAIN, entry["size"])
    verify(raw)
    blob = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
    if len(raw) != entry["size"] or blob != entry["oid"]:
        raise ValueError("Training blob failed integrity check")
    dest = CACHE / TRAIN
    dest.parent.mkdir(parents=True, exist_ok=False)
    write_once(dest, raw)
    provenance = {
        "repo": REPO,
        "revision": REVISION,
        "path": TRAIN,
        "license": "CC-BY-4.0",
        "readme_sha256": hashlib.sha256(card).hexdigest(),
        "size": len(raw),
        "blob": blob,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    write_once(CACHE / "provenance.json", json.dumps(provenance, indent=2).encode())
    return provenance


def training_rows():
    with (CACHE / TRAIN).open("rb") as stream:
        raw = stream.read(FILE_LIMIT + 1)
    verify(raw)
    return rows(raw)


def normalize(text):
    folded = unicodedata.normalize("NFKC", text).casefold().replace("’", "").replace("'", "")
    return " ".join(re.findall(r"[^\W_]+", folded))


def safe_text(text):
    canonical = unicodedata.normalize("NFKC", text)
    if any(unicodedata.category(c).startswith("C") and c not in "\t\n\r" for c in canonical):
        return False
    return bool(normalize(text)) and not re.search(
        r"__PHASE6_AUDIO_SLOT__|<\||\|>|</?(?:think|tool_call|tool_response|system|assistant|user)>|\{%|\{\{",
        canonical,
        re.I,
    )


def plan_keys(text):
    parts = re.split(r"[.!?;:]+(?:\s+|$)|[\r\n]+", text)
    clauses = [re.sub(r"\d+", "#", value) for part in parts if (value := normalize(part))]
    body = clauses[1:-1] if len(clauses) > 2 else clauses[-1:]
    if body:
        yield " ".join(body)
    for clause in clauses:
        if len(clause.split()) >= 8:
            yield clause


def index_records(records):
    queries, replies = {}, defaultdict(dict)
    for item in records:
        if item.keys() != FIELDS or any(type(value) is not str for value in item.values()):
            raise ValueError("Unexpected training schema")
        key, label = item["query_index"], item["user_emotion"]
        if (
            not re.fullmatch(r"Neutral_[0-9]{5}", key)
            or item["query_style"] != "Neutral"
            or label not in EMOTIONS
            or item["response_index"] != key + "_" + label
            or label in replies[key]
            or queries.setdefault(key, item["query_text"]) != item["query_text"]
        ):
            raise ValueError("Inconsistent or duplicate training cell")
        replies[key][label] = item["response_text"]
    if not queries:
        raise ValueError("No training data")
    return queries, replies


def collision_keys(query, replies):
    if text := normalize(query):
        yield "text", text
    for reply in replies.values():
        if text := normalize(reply):
            yield "text", text
        for plan in plan_keys(reply):
            yield "plan", plan


def components(queries, replies):
    parent = {key: key for key in queries}
    owners, collisions = {}, set()

    def root(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for key in sorted(queries):
        for token in set(collision_keys(queries[key], replies[key])):
            first = owners.setdefault(token, key)
            if first != key:
                collisions.add(token)
                parent[root(key)] = root(first)
    families = defaultdict(list)
    for key in sorted(queries):
        families[root(key)].append(key)

    def order(family):
        names = sorted(normalize(queries[key]) for key in family)
        return hashlib.sha256("\0".join([SPLIT_SEED, *names]).encode()).digest()

    ordered = sorted(families.values(), key=order)
    dev_count = (len(ordered) + 2) // 5
    assignment = {
        key: "dev" if rank < dev_count else "train"
        for rank, family in enumerate(ordered)
        for key in family
    }
    for key in queries:
        for token in collision_keys(queries[key], replies[key]):
            if assignment[key] != assignment[owners[token]]:
                raise ValueError("A collision crossed partitions")
    return assignment, {
        "components": len(ordered),
        "development_components": dev_count,
        "largest": max(map(len, ordered)),
        "linked_queries": sum(len(family) for family in ordered if len(family) > 1),
        "shared_text_keys": sum(kind == "text" for kind, _ in collisions),
        "shared_plan_keys": sum(kind == "plan" for kind, _ in collisions),
    }


def rejection(query, replies):
    if any(name.title() not in replies for name in LABELS):
        return "missing_shared_code"
    texts = [replies[name.title()] for name in LABELS]
    if not all(map(safe_text, [query, *texts])):
        return "empty_or_control_text"
    if len(set(map(normalize, texts))) != len(LABELS):
        return "duplicate_answer"
    if len({next(plan_keys(text)) for text in texts}) != len(LABELS):
        return "duplicate_surface_plan"
    return None


def inventory(groups):
    replies = [a.text for group in groups for a in group.answers]
    return {
        "groups": len(groups),
        "answers": len(replies),
        "distinct_queries": len({normalize(g.query) for g in groups}),
        "distinct_answers": len(set(map(normalize, replies))),
        "distinct_plan_bodies": len({next(plan_keys(text)) for text in replies}),
        "unordered_pairs": len(groups) * 6,
    }


def summarize(lengths):
    values = sorted(lengths)
    if not values:
        return {}
    return {
        name: values[(len(values) - 1) * p // 100]
        for name, p in (("min", 0), ("p50", 50), ("p90", 90), ("p95", 95), ("max", 100))
    }


def prepare(records):
    queries, replies = index_records(records)
    parts, linkage = components(queries, replies)
    counts, reasons = Counter(), Counter()
    eligible = {"train": [], "dev": []}
    for key in sorted(queries):
        query, variants = queries[key], replies[key]
        counts.update(variants.keys())
        reason = rejection(query, variants)
        if reason:
            reasons[reason] += 1
            continue
        answers = tuple(
            Answer(name, idx, variants[name.title()]) for idx, name in enumerate(LABELS)
        )
        eligible[parts[key]].append(Group(query, answers))
    accepted = eligible["train"] + eligible["dev"]
    all_replies = [text for variants in replies.values() for text in variants.values()]
    longest = [max(len(a.text.split()) for a in group.answers) for group in accepted]
    metrics = {
        "raw": {
            "rows": counts.total(),
            "query_groups": len(queries),
            "distinct_queries": len(set(queries.values())),
            "distinct_answers": len(set(all_replies)),
            "normalized_queries": len(set(map(normalize, queries.values()))),
            "normalized_answers": len(set(map(normalize, all_replies))),
            "row_counts_by_condition": dict(sorted(counts.items())),
            "group_size_histogram": dict(sorted(Counter(str(len(v)) for v in replies.values()).items())),
            "shared_code_rows": sum(counts[k.title()] for k in LABELS),
        },
        "linkage": linkage,
        "pretoken": {
            "excluded_groups": dict(sorted(reasons.items())),
            "retained": inventory(accepted),
            "train": inventory(eligible["train"]),
            "dev": inventory(eligible["dev"]),
            "max_whitespace_words_per_group": summarize(longest),
            "groups_with_all_answers_at_most_n_words": {
                str(n): sum(x <= n for x in longest) for n in (39, 63, 127, 191)
            },
        },
    }
    return Batch(tuple(eligible["train"]), tuple(eligible["dev"]), metrics)


def token_ids(encode, text, forbidden):
    try:
        ids = tuple(encode(text))
    except Exception:
        raise ValueError("Encoding failed") from None
    if not ids or any(type(i) is not int or not 0 <= i < 248320 or i in forbidden for i in ids):
        raise ValueError("Empty, reserved or invalid token sequence")
    return ids


def encode_groups(
    batch,
    encode,
    *,
    render_prompt=None,
    max_prompt=224,
    max_reply=64,
    max_new_tokens=40,
    reserved_ids=(),
):
    limits = (max_prompt, max_reply, max_new_tokens)
    if any(type(n) is not int or n < 1 for n in limits) or not callable(encode):
        raise ValueError("Expected positive limits and a text encoder")
    if render_prompt is not None and not callable(render_prompt):
        raise ValueError("Expected a prompt renderer")
    forbidden = RESERVED.union(reserved_ids)
    seen, targets = {}, {}
    audit = {
        "prompt_scope": "rendered" if render_prompt is not None else "query_only",
        "max_prompt": max_prompt,
        "max_reply": max_reply,
        "max_new_tokens": max_new_tokens,
        "reserved_reply_stop_slots": 1,
    }

    def select(groups, part):
        reasons = Counter()
        budgets = dict.fromkeys(REPLY_BUDGETS, 0)
        selected, prompts, lengths = [], [], []
        for group in groups:
            query = token_ids(encode, group.query, forbidden)
            prompt = (
                query if render_prompt is None else token_ids(render_prompt, group.query, {248044})
            )
            answers = tuple(
                replace(a, ids=token_ids(encode, a.text, forbidden)) for a in group.answers
            )
            maximum = max(len(a.ids) for a in answers) + 1
            prompts.append(len(prompt))
            lengths.append(maximum)
            why = []
            if len(prompt) > max_prompt:
                why.append("prompt")
            if maximum > max_reply:
                why.append("reply")
            if maximum > max_new_tokens:
                why.append("generation")
            if len({a.ids for a in answers}) != len(answers):
                why.append("indistinguishable_answers")
            if len(prompt) <= max_prompt and "indistinguishable_answers" not in why:
                for cap in budgets:
                    budgets[cap] += maximum <= cap
            if why:
                reasons.update(why)
                continue
            for answer in answers:
                if targets.setdefault(answer.ids, answer.text) != answer.text:
                    raise ValueError("Distinct answers share tokens")
            for seq in (query, prompt, *(a.ids for a in answers)):
                if seen.setdefault(seq, part) != part:
                    raise ValueError("Cross-partition token collision")
            selected.append(replace(group, answers=answers, prompt_ids=prompt))
        if len({g.prompt_ids for g in selected}) != len(selected):
            raise ValueError("Duplicate tokenized prompts")
        audit[part] = {
            "input_groups": len(groups),
            "excluded_groups": len(groups) - len(selected),
            "nonexclusive_reasons": dict(sorted(reasons.items())),
            "prompt_tokens": summarize(prompts),
            "max_answer_tokens_with_stop": summarize(lengths),
            "groups_within_prompt_and_joint_reply_cap": {str(n): count for n, count in budgets.items()},
            "retained": inventory(selected),
        }
        return tuple(selected)

    train = select(batch.train, "train")
    dev = select(batch.dev, "dev")
    return Batch(train, dev, {**batch.metrics, "tokens": audit})


def load_groups(
    encode,
    *,
    render_prompt=None,
    max_prompt=224,
    max_reply=64,
    max_new_tokens=40,
    reserved_ids=(),
):
    return encode_groups(
        prepare(training_rows()),
        encode,
        render_prompt=render_prompt,
        max_prompt=max_prompt,
        max_reply=max_reply,
        max_new_tokens=max_new_tokens,
        reserved_ids=reserved_ids,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("acquire", "census"))
    args = parser.parse_args()
    if args.command == "acquire":
        print(json.dumps(acquire(), indent=2))
    else:
        print(json.dumps(prepare(training_rows()).metrics, indent=2))


if __name__ == "__main__":
    main()
