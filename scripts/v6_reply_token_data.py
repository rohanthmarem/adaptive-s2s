from __future__ import annotations

from collections import Counter, defaultdict
from time import perf_counter

import numpy as np

from scripts import v6_reply_token as rt
from scripts import v6_tone_prompt as prompt
from scripts.reasoning_direct_store import ROOT, digest, file_hash, parse, read, sha
from scripts.reasoning_styletalk import canonical, read_pinned
from scripts.reasoning_styletalk_model import AXES, TAGGED, Words, turns, utterance
from scripts.reasoning_styletalk_release import lexical_key
from scripts.v6_reply_token import check


DIRECTORY = ROOT / "experiments/encoder_v6"
P80 = DIRECTORY / "style_keys_prepare.json"
SAMPLE = 48
REPLAY = (0, 23, 47)
USER = "Conversation history:\n{history}\nCurrent turn:\n{current}"
SYSTEM = prompt.SYSTEMS["spoken"]


def tokenizer():
    from tokenizers import Tokenizer

    pins = read(DIRECTORY / "tone_readout_inputs.json")["tokenizer"]
    folder = ROOT / prompt.TOKENIZER
    check(set(pins) == {"chat_template.jinja", "config.json", "tokenizer.json", "tokenizer_config.json"}
          and all(file_hash(folder / name) == value for name, value in pins.items()), "tokenizer_files")
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    check(tokenizer.token_to_id("<|im_start|>") == prompt.START
          and tokenizer.token_to_id("<|im_end|>") == rt.STOPS[0]
          and tokenizer.token_to_id("<|endoftext|>") == rt.STOPS[1]
          and file_hash(folder / "tokenizer.json") == pins["tokenizer.json"], "tokenizer_markers")
    return tokenizer


def clean(words):
    history = canonical(TAGGED.sub(r"\1: ", words.history))
    current = canonical(utterance(words.current))
    check(history and current and not TAGGED.search(history) and not TAGGED.search(current), "context_style")
    return Words(history, current)


def plain(text):
    return bool(text) and not TAGGED.search(text) and "<|" not in text and "|>" not in text


def encode(vocab, text):
    check(plain(text), "unsafe_text")
    ids = vocab.encode(text, add_special_tokens=False).ids
    check(vocab.decode(ids, skip_special_tokens=False) == text, "tokenizer_roundtrip")
    return rt.lexical(ids)


def message(words):
    return USER.format(history=words.history, current=words.current)


def render(vocab, words):
    user = message(words)
    context = encode(vocab, user)
    raw = ("<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\n" + user
           + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    prompt_ids = vocab.encode(raw, add_special_tokens=False).ids
    check(prompt_ids.count(prompt.START) == 3 and prompt_ids.count(rt.STOPS[0]) == 2
          and not set(prompt_ids).intersection({rt.STOPS[1], 248070, 248076, 248071})
          and vocab.decode(prompt_ids, skip_special_tokens=False) == raw, "chat_template")
    return list(context), prompt_ids


def compact_audio(audio):
    check(audio.ndim == 2 and audio.shape[1] == 739, "p80_columns")
    return np.column_stack((audio[:, :15], audio[:, 655:])).astype(np.float64)


def training_bank():
    from scripts import v6_style_keys_run as previous

    record = read(P80)
    check(record["study"] == "P80" and record["stage"] == "prepare"
          and record["audit"]["crossings"] == 0, "training_origin")
    train = previous.unpack_training(previous.sealed("train", record))
    check(len(train.roots) == 1661 and len(set(train.roots)) == 1608, "source_count")
    return train


def encode_training(train, vocab):
    contexts = [list(encode(vocab, message(clean(w)))) for w in train.queries.words]
    replies = [list(encode(vocab, r)) for r in train.replies]
    return {"features": compact_audio(train.queries.audio).tolist(), "roots": list(train.roots),
            "labels": train.styles.tolist(), "contexts": contexts, "replies": replies}


def examples(data):
    from scripts.v6_reply_token_fit import Examples

    check(set(data) == {"features", "roots", "labels", "contexts", "replies"}, "training_fields")
    return Examples(np.asarray(data["features"]), np.asarray(data["labels"]), tuple(data["roots"]),
                    tuple(map(tuple, data["contexts"])), tuple(map(tuple, data["replies"])))


def train():
    data = encode_training(training_bank(), tokenizer())
    rows = examples(data)
    return data, {"rows": len(rows.roots), "components": len(set(rows.roots)),
                  "context_max": max(map(len, rows.contexts)), "response_max": max(map(len, rows.replies)),
                  "response_tokens": sum(map(len, rows.replies)), "prefixes": sum(
                      min(rt.LIMIT, len(row)) + 1 for row in rows.replies), "held_read": False}


def text_marks(words, replies):
    history = " ".join(x for _, x in list(turns(words))[:-1])
    return {sha(lexical_key(value).encode()) for value in (history, words.current, *replies) if value}


def fingerprint(row):
    x = rt.matrix(np.asarray(row), (rt.WIDTH,))
    return sha(np.where(x == 0, 0.0, x).astype("<f8").tobytes())


def development(head):
    from scripts import v6_style_keys_data as old
    from scripts import v6_style_keys_run as previous

    spec = read(previous.PLAN)
    train_data, blind, report, truth = old.prepare(spec, reveal=True)
    previous.aligned(train_data, blind, report, read(P80))
    truth.check(blind)
    check(len(truth.pairs) == 83 and blind.valid.sum() == 164, "dev_denominator")
    assets = spec["assets"]
    known = parse(read_pinned(ROOT / assets["manifest"], 2**22, assets["manifest_sha256"]))
    pcm = {item["sha256"] for item in known.values()}
    audio = compact_audio(blind.audio)
    features = set(map(fingerprint, compact_audio(train_data.queries.audio)))
    features.update(map(fingerprint, audio[blind.valid]))
    lexical = set()
    for queries, replies in ((train_data.queries, train_data.replies), (blind, truth.replies)):
        for words, reply in zip(queries.words, replies, strict=True):
            lexical.update(text_marks(words, [reply]))
    vocab = tokenizer()
    scores = {}
    for arm in ("full", "soft", "hard"):
        both = assignment = ties = 0
        for pair in truth.pairs:
            if not blind.valid[pair].all():
                continue
            margins = []
            for i, j in (pair, pair[::-1]):
                token = head.prepare(audio[i], encode(vocab, message(blind.words[i])), arm=arm)
                own, rival = [head.evidence(token, encode(vocab, truth.replies[k])[:rt.LIMIT]) for k in (i, j)]
                margins.append(own - rival)
            both += int(min(margins) > 1e-6)
            assignment += int(sum(margins) > 1e-6)
            ties += int(abs(sum(margins)) <= 1e-6)
        scores[arm] = {"both": both, "assignment": assignment, "assignment_ties": ties}
    return {"text": sorted(lexical), "pcm": sorted(pcm), "features": sorted(features)}, {
        "scope": "development_compatibility_only_no_decoder_or_selection", "pairs": 83, "blocked": 1,
        "prefix_energy": scores,
    }


def selection(requests, *, count=SAMPLE, expected=324):
    groups = defaultdict(list)
    for item in requests:
        groups[item.group].append(item)
    eligible = [g for g, rows in groups.items() if len(rows) == 2]
    check(len(eligible) == expected >= count and count > 0, "group_population")
    chosen = sorted(eligible, key=lambda group: sha(("P83" + group).encode()))[:count]
    selected = [tuple(sorted(groups[g], key=lambda item: item.key)) for g in chosen]
    check(len({x.key for pair in selected for x in pair}) == count * 2
          and all(a.words == b.words and a.options == b.options and len(a.options) == 2
                  for a, b in selected), "pair_order")
    return selected


def roster():
    from scripts import reasoning_styletalk_blind as blind

    source = read(blind.CUSTODY)
    requests, manifest = blind.read_packet(blind.BLIND, source["blind"])
    selected = selection(requests)
    return selected, manifest


def identifier(selected):
    return digest([[x.group, x.key, y.key] for x, y in selected])


def surface(item, manifest):
    from scripts import reasoning_styletalk_blind as blind
    from scripts import v6_firm_features as firm

    wave = blind.decode(blind.BLIND, item.key, manifest[item.key])
    _, blocks = blind.compact(firm, wave)
    ticks = int(blocks["timing"][0])
    contour = blocks["explicit_contour"]
    check((ticks, 0) == divmod(len(wave), 1280) and ticks == manifest[item.key]["frames"] // 1280
          and contour[0] == ticks and abs(contour[-1] - np.log(ticks)) < 1e-10, "audio_clock")
    return rt.matrix(np.r_[np.log(ticks), contour[1:-1], blocks["causal42"]], (rt.WIDTH,))


def response_texts(pair):
    return tuple(canonical(utterance(text)) for text in pair[0].options)


def blocked(links, barriers):
    seen = defaultdict(set)
    flags = [set() for _ in links]
    for i, record in enumerate(links):
        for kind, values in record.items():
            if barriers[kind].intersection(values):
                flags[i].add("prior_" + kind)
            for value in values:
                seen[kind, value].add(i)
    for (kind, _), indexes in seen.items():
        if len(indexes) > 1:
            for i in indexes:
                flags[i].add("repeated_" + kind)
    return flags


def rotate(groups, heard):
    check(len(groups) == len(heard), "donor_alignment")
    members = defaultdict(list)
    for i, item in enumerate(heard):
        if item is not None:
            members[item.categories[0]].append(i)
    donors = [None] * len(groups)
    for pool in members.values():
        shift = max(Counter(groups[i] for i in pool).values())
        if 2 * shift > len(pool):
            continue
        for recipient, donor in zip(pool, pool[shift:] + pool[:shift], strict=True):
            check(groups[recipient] != groups[donor] and heard[recipient].code == heard[donor].code
                  and heard[recipient].categories[0] == heard[donor].categories[0], "donor_crossing")
            donors[recipient] = donor
    check({i for i, d in enumerate(donors) if d is not None} == {i for i in donors if i is not None},
          "donor_permutation")
    return donors


def project(selected, manifest, barriers, vocab, head, *, extract=surface):
    rows, links, exclusions = [], [], []
    for pair in selected:
        words, replies = clean(pair[0].words), response_texts(pair)
        check(clean(pair[1].words) == words, "paired_prompt")
        reasons = set()
        if not all(plain(t) for t in (words.history, words.current, *replies)):
            reasons.add("markup")
        if len(set(map(lexical_key, replies))) < 2:
            reasons.add("same_reference")
        audio = [extract(item, manifest) for item in pair]
        marks = {"features": set(map(fingerprint, audio)), "text": text_marks(words, replies),
                 "pcm": {manifest[item.key]["sha256"] for item in pair}}
        if len(marks["features"]) != 2 or len(marks["pcm"]) != 2:
            reasons.add("same_audio")
        ctx, ids = [], []
        if not reasons:
            try:
                ctx, ids = render(vocab, words)
                sizes = [len(encode(vocab, r)) + 1 for r in replies]
                if max(sizes) > rt.TEACHER:
                    reasons.add("long_reference")
                if len(ids) > rt.PROMPT:
                    reasons.add("long_prompt")
            except ValueError as exc:
                if str(exc) not in {"lexical_id", "unsafe_text", "tokenizer_roundtrip"}:
                    raise
                reasons.add("unrepresentable")
        rows.append({"context": ctx, "prompt": ids, "audio": [x.tolist() for x in audio]})
        links.append(marks)
        exclusions.append(reasons)
    collisions = blocked(links, {key: set(values) for key, values in barriers.items()})
    reasons = [a | b for a, b in zip(collisions, exclusions, strict=True)]
    for i, flags in enumerate(reasons):
        if flags:
            rows[i] = None
    groups = [i for i in range(len(rows)) for _ in range(2)]
    heard = [head.listen(np.asarray(row["audio"][k])) if row else None for row in rows for k in (0, 1)]
    donor = rotate(groups, heard)
    for i, row in enumerate(rows):
        if row:
            row["donors"] = donor[2*i:2*i+2]
    valid = [x for x in heard if x is not None]
    check(valid, "no_eligible_inputs")
    return {"order": identifier(selected), "rows": rows}, {
        "pairs": len(rows), "usable": len(valid) // 2, "unusable": sum(map(bool, reasons)),
        "exclusions": dict(Counter(flag for flags in reasons for flag in flags)),
        "donor_turns": sum(d is not None for d in donor),
        "missing_donor_turns": len(valid) - sum(d is not None for d in donor),
        "donor_pairs": sum(a is not None and b is not None for a, b in zip(donor[::2], donor[1::2], strict=True)),
        "same_emotion_pairs": sum(a is not None and a.categories[0] == b.categories[0]
                                  for a, b in zip(heard[::2], heard[1::2], strict=True)),
        "same_hard_three_pairs": sum(a is not None and a.categories == b.categories
                                     for a, b in zip(heard[::2], heard[1::2], strict=True)),
        "answer_key": False, "candidates_exported": False,
    }


def panel(head, barriers):
    import torch

    torch.set_num_threads(1)
    selected, manifest = roster()
    timings = []

    def extract(item, stamps):
        start = perf_counter()
        x = surface(item, stamps)
        timings.append(perf_counter() - start)
        return x

    query, audit = project(selected, manifest, barriers, tokenizer(), head, extract=extract)
    samples = [manifest[x.key]["frames"] for pair in selected for x in pair]
    return query, audit | {"ticks": sum(n // 1280 for n in samples), "tail_samples": sum(n % 1280 for n in samples),
                           "frontend_seconds": sum(timings), "frontend_p95_s": float(np.quantile(timings, .95))}


def reference_tokens(query, selected, vocab):
    check(query["order"] == identifier(selected) and len(query["rows"]) == len(selected), "reference_order")
    rows = []
    for pair, row in zip(selected, query["rows"], strict=True):
        if row is None:
            rows.append(None)
            continue
        ctx, ids = render(vocab, clean(pair[0].words))
        check(ctx == row["context"] and ids == row["prompt"], "prompt_drift")
        answers = [list(encode(vocab, t)) + [rt.STOPS[0]] for t in response_texts(pair)]
        check(len(answers) == 2 and answers[0] != answers[1]
              and all(2 <= len(a) <= rt.TEACHER for a in answers), "teacher_targets")
        rows.append(answers)
    return {"order": query["order"], "rows": rows}


def references(query):
    selected, _ = roster()
    packet = reference_tokens(query, selected, tokenizer())
    lengths = [len(x) for row in packet["rows"] if row for x in row]
    return packet, {"responses": len(lengths), "tokens_with_stop": sum(lengths),
                    "maximum_with_stop": max(lengths), "answer_key": False}


def answer_order(selected, ledger):
    by_group = {item["group"]: item for item in ledger}
    check(len(ledger) == len(by_group), "duplicate_group")
    answers, components = [], []
    for pair in selected:
        group = by_group[pair[0].group]
        check(not group["reasons"] and len(group["members"]) == 2, "blocked_key")
        keys = {item["key"]: item["answer"] for item in group["members"]}
        check(keys.keys() == {x.key for x in pair}, "member_binding")
        hashes = [sha(t.encode()) for t in pair[0].options]
        check(len(set(hashes)) == 2 and set(hashes) == set(keys.values()), "reference_binding")
        answers.append([hashes.index(keys[item.key]) for item in pair])
        components.append(group["component"])
    check(len(set(components)) == len(selected), "repeated_component")
    return answers


def join(query, packet, vocab):
    from scripts import reasoning_styletalk_blind as blind

    selected, _ = roster()
    check(reference_tokens(query, selected, vocab) == packet, "changed_references")
    source = read(blind.CUSTODY)
    ledger = blind.BLIND.parent / "restricted/ledger.json"
    return answer_order(selected, parse(read_pinned(ledger, 4 * 2**20, source["result"]["release"]["ledger"])))
