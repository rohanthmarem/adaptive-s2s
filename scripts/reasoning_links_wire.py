from collections import Counter

if __package__:
    from scripts import reasoning_binding_wire as wire
else:
    import reasoning_binding_wire as wire

check = wire.check


def split_key(public, keys, split, plan):
    check(type(keys) is list and all(isinstance(k, dict) and set(k) == wire.KEY | {"family"} for k in keys),
          "private_fields")
    stripped = [{n: k[n] for n in wire.KEY} for k in keys]
    labels, groups = wire.key_index(public, stripped, split, plan)
    family = {}
    for k in keys:
        tag = k["family"]
        check(tag in plan["families"] if k["kind"] == "inverse" else tag == "control", "family")
        check(family.setdefault(k["group"], tag) == tag, "mixed_family")
    counts = Counter(family.values())
    check(all(counts[name] * len(plan["families"]) == plan["splits"][split]["inverse"]
              for name in plan["families"]), "family_count")
    return stripped, labels, groups, family


def validate_graph(history, spans):
    check(type(spans) is list and 0 < len(spans) <= 80, "span_count")
    previous, pairs, signs = 0, {}, {}
    for item in spans:
        check(type(item) is list and len(item) == 6 and all(type(x) is int for x in item), "span_fields")
        start, end, role, pair, sign, negated = item
        check(previous <= start < end <= len(history) and history[start:end].strip() == history[start:end],
              "span_range")
        check(0 <= role <= 4 and negated in (0, 1), "span_label")
        if role in (1, 2):
            check(0 <= pair < 8, "pair_id")
            pairs.setdefault(pair, set()).add(role)
        else:
            check(pair == -1, "extra_link")
        if role == 1:
            check(sign in (-1, 1) and signs.setdefault(pair, sign) == sign, "polarity")
        else:
            check(sign == 0, "extra_sign")
        previous = end
    check(pairs and list(pairs) == list(range(len(pairs))) and all(v == {1, 2} for v in pairs.values()), "incomplete")


def check_annotations(rows, annotations):
    check(type(annotations) is dict, "graphs")
    items = {wire.pin(r["history"]): r["history"] for r in rows}
    check(set(items) == set(annotations), "annotation_scope")
    counts = Counter()
    for key, history in items.items():
        spans = annotations[key]
        validate_graph(history, spans)
        for _, _, role, _, sign, negated in spans:
            counts["role_" + str(role)] += 1
            counts["negators"] += negated
            if role == 1:
                counts["quick" if sign == 1 else "slow"] += 1
    return {"contexts": len(items), "sha256": wire.pin(annotations), "counts": dict(counts)}


def aligned(tok, template, words, frame, spans):
    body = template["user"].format(**dict(zip(wire.FIELDS, words, strict=True)))
    messages = [dict(role="system", content=template["system"]), dict(role="user", content=body)]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    parsed = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    check(tuple(parsed["input_ids"]) == frame.prompt, "reencode")
    begin = prompt.index(body) + len(body) - len(words[-1])
    result = []
    covered = set()
    for left, right in parsed["offset_mapping"][frame.start:frame.stop]:
        covered.update(range(max(0, left - begin), min(right - begin, len(words[-1]))))
        roles = []
        for start, end, *labels in spans:
            if left < begin + end and right > begin + start:
                roles.append(labels)
        check(len(roles) <= 1, "overlapping_token")
        result.append(roles[0] if roles else [0, -1, 0, 0])
    check(all(i in covered or char.isspace() for i, char in enumerate(words[-1]))
          and len(result) == frame.stop - frame.start, "unrepresented_span")
    return result


def encode(tok, template, public, annotations, plan):
    report, packets = wire.encode(tok, template, public, plan)
    targets = None
    if "train" in public:
        rows = public["train"]
        report["structure"] = check_annotations(rows, annotations)
        originals = {r["id"]: wire.context(r) for r in rows}
        targets = []
        for frame, (slow, fast) in zip(*packets["train"], strict=True):
            words = originals[slow]
            check(words == originals[fast], "sign_alias")
            targets.append(aligned(tok, template, words, frame, annotations[wire.pin(words[-1])]))
        report["structure"]["target_pin"] = wire.pin(targets)
    else:
        check(annotations is None, "unlabeled_inference")
    return report, packets, targets
