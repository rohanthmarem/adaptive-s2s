import json
from collections import Counter

from scripts import reasoning_reply_sets_data as original
from scripts.reasoning_gain_store import check, digest
from scripts.reasoning_reply_sets_blind import HYPOTHESES, _visible


WORDS = ("violet", "copper")
NEUTRAL = "neutral"
VOCAB = 248320
FORBIDDEN = frozenset((248044, 248070, 248076, 248071))


def pair_key(label):
    return "|".join(sorted((NEUTRAL, label)))


def project(panel):
    scenes = panel["scenes"]
    support = [Counter() for _ in scenes]
    for first, second in panel["primary"]:
        a, b = panel["clips"][first], panel["clips"][second]
        check(
            a["scene"] == b["scene"] and a["actor"] == b["actor"] and a["label"] == NEUTRAL
            and b["label"] in HYPOTHESES and b["label"] != NEUTRAL, "Unmatched training contrast",
        )
        support[a["scene"]][b["label"]] += 1
    for scene, eligible in zip(scenes, support, strict=True):
        _visible(scene["messages"])
        check(
            bool(eligible) and set(scene["references"]) == {NEUTRAL, *eligible}
            and all(type(s) is str and s.strip() for s in scene["references"].values()),
            "Missing recorded reference",
        )
    utterances = {s["messages"][-1]["content"].casefold().strip() for s in scenes}
    replies = [t.casefold().strip() for s in scenes for t in s["references"].values()]
    check(
        len(utterances) == len({tuple(s["prompt"]) for s in scenes}) == len(scenes)
        and len(set(replies)) == len(replies), "Duplicated script or reply",
    )
    return [{**s, "support": dict(c)} for s, c in zip(scenes, support, strict=True)]


def prepare(plan, guard):
    source = original.prepare(plan, guard)
    scenes = project(source)
    observed = {
        "clips": len(source["clips"]), "actors": len({c["actor"] for c in source["clips"]}),
        "scripts": len(scenes), "pairs": len(source["primary"]),
        "replies": sum(len(s["references"]) for s in scenes),
    }
    expected = plan["inventory"]["support"]
    check(all(v == expected[k] for k, v in observed.items()), "Training inventory changed")
    return scenes


def choose(scenes, policies):
    selected = []
    used = Counter()
    for i, (recipient, policy) in enumerate(zip(scenes, policies, strict=True)):
        eligible = {}
        for label in recipient["support"]:
            donors = [j for j, scene in enumerate(scenes) if j != i and label in scene["support"]]
            if len(donors) >= 2:
                eligible[label] = donors
        check(eligible, "Missing independent donor scripts")
        prompt = recipient["prompt"]
        label = min(eligible, key=lambda k: (policy[pair_key(k)] != "contrast", used[k], digest([prompt, k])))
        donors = sorted(eligible[label], key=lambda j: digest([prompt, label, scenes[j]["prompt"]]))[:2]
        used[label] += 1
        selected.append({"label": label, "donors": donors, "policy": policy[pair_key(label)]})
    return selected


def _demo(donor, reply):
    messages = [*donor["messages"][1:], {"role": "assistant", "content": reply}]
    text = json.dumps(messages, separators=(",", ":"), ensure_ascii=False)
    return "\n\nExample from a separate conversation:\n" + text + "\nEnd of example."


def _recipient(scene, word, protocol):
    messages = scene["messages"]
    if word is None:
        return messages
    check(word in WORDS, "Unexpected command direction")
    return [
        *messages[:-1], {"role": "user", "content": protocol["request"].format(word=word)},
        {"role": "assistant", "content": protocol["ack"]}, messages[-1],
    ]


def _ids(render, messages, suffix=""):
    result = list(render(
        system_prompt=messages[0]["content"] + suffix,
        history=[{"role": r["role"], "text": r["content"]} for r in messages[1:-1]],
        user_text=messages[-1]["content"], num_audio_tokens=0,
    ))
    check(
        0 < len(result) <= 640 and all(type(x) is int and 0 <= x < VOCAB for x in result)
        and FORBIDDEN.isdisjoint(result), "Invalid or oversized prompt",
    )
    return result


def prompts(scenes, choices, protocol, render):
    check(tuple(protocol["words"]) == WORDS, "Changed command directions")
    panels = []
    for i, (recipient, choice) in enumerate(zip(scenes, choices, strict=True)):
        donors = choice["donors"]
        label = choice["label"]
        check(
            len(donors) == len(set(donors)) == 2 and i not in donors and label in recipient["support"]
            and all(type(j) is int and 0 <= j < len(scenes) and label in scenes[j]["support"] for j in donors),
            "Changed or unsupported donor",
        )
        contexts = []
        for word in (None, *WORDS):
            messages = _recipient(recipient, word, protocol)
            base = _ids(render, messages)
            if word is None:
                check(len(base) <= 224 and base == recipient["prompt"], "Original prompt drift")
            pairs = []
            for j in donors:
                donor = scenes[j]
                pairs.append([
                    _ids(render, messages, _demo(donor, donor["references"][k])) for k in (NEUTRAL, label)
                ])
            contexts.append({"base": base, "pairs": pairs})
        rows = [ids for view in contexts for ids in (view["base"], *[x for pair in view["pairs"] for x in pair])]
        check(len(set(map(tuple, rows))) == 15, "Condition or command collapsed")
        panels.append({"free": contexts[0], "commands": contexts[1:]})
    return panels


def build(scenes, choices, protocol, guard):
    from scripts.v6_reply_data import tokenizer

    guard()
    render, _, stops = tokenizer()
    check(tuple(stops) == original.STOPS, "Original stop vocabulary")
    result = prompts(scenes, choices, protocol, render)
    guard()
    return result
