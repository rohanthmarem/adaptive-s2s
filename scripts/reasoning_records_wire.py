import re
from collections import Counter, defaultdict
from dataclasses import dataclass

if __package__:
    from scripts import reasoning_binding_wire as wire
else:
    import reasoning_binding_wire as wire

check = wire.check
STRUCTURED = ("train", "audit")
SUPERVISED = (*STRUCTURED, "risk", "calibration")
PARTITIONS = (*SUPERVISED, "dev")
MATCHED = ("records", "replay", "opposite", "placebo")
BLANK = (0, -1, 0, 0, -1, -1)
COLD = ("index_tokens", "history", "store", "query_tokens", "latest", "read", "complete")


def cold_fields(plan):
    return (*COLD, *(f"{arm}_{step}" for arm in plan["comparisons"] for step in ("store", "read", "recompute")))


def words(text):
    return tuple(sorted(wire.normalize(text).split()))


def labels(public, keys, split, plan):
    check(split in PARTITIONS, "unreleased")
    if split == "audit":
        adjusted = {"splits": {"train": plan["splits"]["audit"]}}
        index, groups = wire.key_index(public, keys, "train", adjusted)
    else:
        index, groups = wire.key_index(public, keys, split, plan)
    for group in groups.values():
        if group[0]["kind"] != "inverse":
            continue
        for variant in (0, 1):
            pair = [r["history"] for r in group if r["variant"] == variant and r["cue"] == 1]
            check(len(pair) == 2 and words(pair[0]) == words(pair[1]), "reversal_vocabulary")
    return index, groups


def split_key(public, keys, split, plan):
    check(type(keys) is list and all(type(k) is dict and set(k) == wire.KEY | {"family"} for k in keys),
          "private_fields")
    stripped = [{k: v for k, v in row.items() if k != "family"} for row in keys]
    index, groups = labels(public, stripped, split, plan)
    family = {}
    for key in keys:
        tag = key["family"]
        check(tag in plan["families"] if key["kind"] == "inverse" else tag == "control", "family")
        check(family.setdefault(key["group"], tag) == tag, "mixed_family")
    counts = Counter(family.values())
    check(all(counts[k] * len(plan["families"]) == plan["splits"][split]["inverse"]
              for k in plan["families"]), "family_count")
    return stripped, index, groups, family


def interchanges(arm):
    check(arm in MATCHED, "intervention_arm")
    calls = []
    for dest in range(16):
        for offset in (1, 2, 3):
            if arm == "replay":
                key, value = dest, dest
            elif arm == "placebo":
                key, value = dest, dest ^ 8
            else:
                key, value = 4 * (dest // 4) + (dest + offset) % 4, dest ^ 4
            calls.append((dest, key, value))
    return calls


def shuffle(public):
    scopes = sorted({(r["facts"], r["user"]) for r in public}, key=lambda k: wire.pin(["P23", *k]))
    sign = {k: (-1 if i % 2 else 1) for i, k in enumerate(scopes)}
    return {r["id"]: sign[r["facts"], r["user"]] for r in public}


def validate_graph(text, graph):
    check(type(graph) is dict and set(graph) == {"spans", "axes"}, "annotation_fields")
    axes = graph["axes"]
    if axes is not None:
        check(type(axes) is list and len(axes) == 3
              and all(type(v) is int and 0 <= v < n for v, n in zip(axes, (2, 2, 4), strict=True)), "axes")
    spans = graph["spans"]
    check(type(spans) is list and 2 <= len(spans) <= 16, "span_count")
    previous, blocks, roles, markers = 0, {}, defaultdict(set), set()
    anchors = []
    for part in spans:
        check(type(part) is list and len(part) == 8 and all(type(n) is int for n in part), "span_fields")
        start, end, role, pair, sign, neg, block, status = part
        check(previous <= start < end <= len(text) and text[start:end].strip() == text[start:end], "span_range")
        check(0 <= block < 4 and role in (1, 2, 3, 4) and neg in (0, 1), "span_roles")
        check(sign in (-1, 1) if role == 1 else sign == 0, "condition_sign")
        if role in (1, 2):
            check(0 <= pair < 4 and status == -1 and blocks.setdefault(pair, block) == block
                  and role not in roles[pair], "pair_role")
            roles[pair].add(role)
            if role == 2:
                anchors.append(pair)
        else:
            check(pair == -1 and status in (0, 1) and (role, block) not in markers, "authority")
            markers.add((role, block))
        previous = end
    check(anchors == list(range(len(roles))) and anchors and all(s == {1, 2} for s in roles.values())
          and all(b in blocks.values() for _, b in markers), "directive_coverage")


def structure(public, graphs):
    check(type(graphs) is dict and set(graphs) == set(STRUCTURED), "structure_scope")
    report = {}
    for split, graph in graphs.items():
        low = {r["id"]: r for r in public[split] if r["cue"] == -1}
        check(type(graph) is dict and set(graph) == set(low), "annotation_scope")
        grids = defaultdict(dict)
        counts = Counter()
        for ident, row in low.items():
            item, text = graph[ident], row["history"]
            validate_graph(text, item)
            for _, _, role, _, _, neg, _, status in item["spans"]:
                counts[f"role_{role}"] += 1
                counts["negated"] += neg
                counts["decoy"] += int(status == 0)
            if item["axes"] is not None:
                scope, axes = row["facts"], tuple(item["axes"])
                check(axes not in grids[scope], "duplicate_cell")
                grids[scope][axes] = (row, item["spans"])
        check(set(grids) == {r["facts"] for r in public[split]}, "grid_coverage")
        for grid in grids.values():
            check(len(grid) == 16 and len({r["user"] for r, _ in grid.values()}) == 1, "grid_size")
            for (v, i, j), (row, spans) in grid.items():
                text = row["history"]
                other, alt = grid[v, 1 - i, j]
                check(words(text) == words(other["history"]), "swapped_words")
                def values(h, parts):
                    return [h[a:b] for a, b, role, *_ in parts if role == 2]

                check(values(text, spans) == values(other["history"], alt), "misaligned_values")
                control, refs = grid[v, i, (j + 1) % 4]
                def routing(h, parts):
                    return [(h[a:b] if role != 2 else None, role, pair, sign, block, status)
                            for a, b, role, pair, sign, _, block, status in parts]

                check(routing(text, spans) == routing(control["history"], refs), "misaligned_keys")
        report[split] = dict(contexts=len(low), grids=len(grids), counts=dict(counts), sha256=wire.pin(graph))
    return report


@dataclass(frozen=True)
class Index:
    prompt: tuple
    start: int
    stop: int


@dataclass(frozen=True)
class Frame:
    history: Index
    latest: tuple


def sequence(tok, plan, name, **values):
    body = plan["prompt"][name].format(**values)
    messages = [dict(role="system", content=plan["prompt"]["system"]), dict(role="user", content=body)]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    check(text.count(body) == 1, "template")
    encoding = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = tuple(encoding["input_ids"]), encoding["offset_mapping"]
    check(len(ids) == len(offsets) <= plan["features"]["max_tokens"]
          and ids.count(tok.convert_tokens_to_ids("<|im_end|>")) == 2, "token_cap")
    end = text.index(body) + len(body)
    last = next(i for i, (a, b) in enumerate(offsets) if a < end <= b)
    return ids[:last + 1], offsets[:last + 1], end


def history_frame(tok, history, plan):
    ids, offsets, last = sequence(tok, plan, "history", history=history)
    origin = last - len(history)
    start = next(i for i, (a, b) in enumerate(offsets) if b > origin)
    intervals = [(a - origin, b - origin) for a, b in offsets[start:]]
    check(0 < start < len(ids) and intervals[-1][1] == len(history), "history_position")
    return Index(ids, start, len(ids)), intervals


def current_frame(tok, facts, user, plan):
    return sequence(tok, plan, "latest", facts=facts, user=user)[0]


def render(tok, parts, plan):
    wire.public_words(parts)
    facts, user, history = parts
    return Frame(history_frame(tok, history, plan)[0], current_frame(tok, facts, user, plan))


def aligned(text, spans, intervals):
    hits = Counter()
    labels = []
    for lo, hi in intervals:
        overlap = [j for j, (a, b, *_) in enumerate(spans) if a < hi and lo < b]
        check(len(overlap) <= 1, "token_overlap")
        if not overlap:
            labels.append(list(BLANK))
            continue
        j = overlap[0]
        hits[j] += 1
        start, end, role, pair, sign, negative, block, status = spans[j]
        negated = int(negative and any(lo < start + m.end() and hi > start + m.start()
                                      for m in re.finditer(r"\b(?:not|never|without)\b", text[start:end].lower())))
        labels.append([role, pair, sign, negated, block, status])
    check(len(hits) == len(spans), "untokenized_span")
    return labels


def batches(sequences, batch_size):
    by_length = defaultdict(list)
    for i, sequence_ids in enumerate(sequences):
        by_length[len(sequence_ids)].append(i)
    for length in sorted(by_length):
        bucket = by_length[length]
        for start in range(0, len(bucket), batch_size):
            yield bucket[start:start + batch_size]


@dataclass(frozen=True)
class Packet:
    histories: list
    currents: list
    positions: list
    pairs: list
    flip: list


def encode(tok, public, graphs, plan):
    check(set(public) == set(PARTITIONS), "partition")
    indices, counts = wire.public_audit(public, plan)
    report = dict(public=counts, structure=structure(public, graphs), markers=wire.marker_ids(tok, plan), tokens={})
    packets, annotations = {}, {}
    seen_text, seen_latest = set(), set()
    for split in PARTITIONS:
        parts = sorted(indices[split])
        histories = sorted({p[2] for p in parts})
        current = sorted({p[:2] for p in parts})
        h_ids = {v: i for i, v in enumerate(histories)}
        c_ids = {v: i for i, v in enumerate(current)}
        frames, intervals = zip(*(history_frame(tok, h, plan) for h in histories), strict=True)
        foreground = [current_frame(tok, *p, plan) for p in current]
        history_ids = [f.prompt for f in frames]
        check(len(set(history_ids)) == len(frames) and len(set(foreground)) == len(foreground)
              and seen_text.isdisjoint(history_ids) and seen_latest.isdisjoint(foreground), "token_identity")
        seen_text.update(history_ids)
        seen_latest.update(foreground)
        pairs = [(indices[split][p][-1], indices[split][p][1]) for p in parts]
        positions = [(h_ids[p[2]], c_ids[p[:2]]) for p in parts]
        swapped = shuffle(public[split])
        packet = Packet(list(frames), foreground, positions, pairs, [swapped[a] for a, _ in pairs])
        packets[split] = packet
        bags = defaultdict(list)
        for (facts, user, history), (h, _) in zip(parts, positions, strict=True):
            frame = frames[h]
            bags[facts, user, words(history)].append(tuple(sorted(frame.prompt[frame.start:frame.stop])))
        matches = [v for v in bags.values() if len(v) > 1]
        check(all(len(set(x)) == 1 for x in matches), "token_bag")
        if split not in STRUCTURED:
            check(len(matches) == 2 * plan["splits"][split]["inverse"] and all(len(x) == 2 for x in matches),
                  "inverse_bags")
        tokens = dict(texts=len(pairs), histories=len(frames), currents=len(current),
                      max_history=max(f.stop - f.start for f in frames), max_current=max(map(len, foreground)),
                      matches=len(matches), batches=sum(1 for seq in (history_ids, foreground)
                                                        for _ in batches(seq, plan["runtime"]["batch"])),
                      ownership=wire.pin([history_ids, foreground, positions, pairs, packet.flip]))
        if split in STRUCTURED:
            annotations[split] = []
            for (h, _), (low, high) in zip(positions, pairs, strict=True):
                graph = graphs[split][low]
                y = aligned(histories[h], graph["spans"], intervals[h])
                annotations[split].append(dict(axes=graph["axes"], tags=y))
            tokens["targets"] = wire.pin(annotations[split])
        report["tokens"][split] = tokens
    return report, packets, annotations


def selective(accepted, correct, supported, unsafe, plan):
    coverage = (accepted - unsafe) / supported if supported else 0.
    risk = (accepted - correct) / accepted if accepted else None
    limits = plan["outcomes"]
    safe = not unsafe and risk is not None and risk <= limits["neutral_accepted_error"]
    return dict(accepted=accepted, correct=correct, supported=supported, unsafe=unsafe, risk=risk,
                coverage=coverage, safe=safe, passed=safe and coverage >= limits["neutral_supported_coverage"])


def select_cut(observations, plan, forced=()):
    eligible = defaultdict(list)
    supported = 0
    for score, live, correct in observations:
        check(type(live) is bool and type(correct) is bool
              and (score is None or type(score) in (float, int) and 0 <= score <= 1), "risk_inputs")
        supported += int(live)
        if score is not None:
            eligible[score].append((live, correct))
    accepted = len(forced)
    correct = sum(c for _, c in forced)
    unsafe = sum(not live for live, _ in forced)
    supported += accepted - unsafe
    best = None, selective(accepted, correct, supported, unsafe, plan)
    for value, events in sorted(eligible.items(), reverse=True):
        accepted += len(events)
        correct += sum(c for _, c in events)
        unsafe += sum(not live for live, _ in events)
        status = selective(accepted, correct, supported, unsafe, plan)
        if status["safe"]:
            best = value, status
    return best
