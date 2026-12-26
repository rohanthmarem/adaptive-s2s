from __future__ import annotations

import json
import random
from collections import Counter
from itertools import combinations

from scripts.stress_understanding import clears_gap, tokens
from scripts.stress_understanding_eval import Input, predictions, project
from scripts.stress_understanding_source import (
    ROOT,
    WORK,
    atomic,
    cast,
    checked,
    contraprost,
    counterparts,
    encode,
    sha,
    stress_test,
)

EXPERIMENTS = ROOT / "experiments/reasoning"
LOCAL = WORK / "evaluation/lm"
PUBLIC = WORK / "lm"
PLAN_SHA = "72c8622bb5f457afb81a4cfd0e90dd3c41aee3ec67d6ed7c2541a51c50992fe3"
BASELINE_SHA = "87c9d340c865abb1ae978212c68df01a5a4f8cf255c71a567705520d72daaf58"
PLAN = json.loads(checked(EXPERIMENTS / "stress_lm_protocol.json", PLAN_SHA))
MEASURED = ("v6_raw", "v6_realigned", "v6_aligned")

FACTS = (
    (
        "I have a key and permission to enter.",
        "I have a key but no permission to enter.",
        "Entry is authorized.",
        "Entry is not authorized.",
    ),
    (
        "I can reach the folder and I may copy it.",
        "I can reach the folder but I must not copy it.",
        "Copying is allowed.",
        "Copying is forbidden.",
    ),
    (
        "They approved my request although the door won't open.",
        "They denied my request although the door is open.",
        "The request succeeded.",
        "The request failed.",
    ),
    (
        "The photo is public and reuse is permitted.",
        "The photo is public but reuse is prohibited.",
        "Reuse is permitted.",
        "Reuse is prohibited.",
    ),
    (
        "Having that badge lets you in and the rules allow it.",
        "Having that badge lets you in but the rules forbid it.",
        "Going inside follows the rules.",
        "Going inside breaks the rules.",
    ),
    (
        "I can unlock it and you said I should.",
        "I can unlock it but you said I shouldn't.",
        "The listener recommended unlocking it.",
        "The listener advised against unlocking it.",
    ),
    (
        "The owner gave me access and allowed resale.",
        "The owner gave me access but banned resale.",
        "The owner permits resale.",
        "The owner forbids resale.",
    ),
    (
        "I got approval and my account works.",
        "I got approval but my account is disabled.",
        "The account can be used.",
        "The account cannot be used.",
    ),
    (
        "I'm allowed inside and my badge opens the gate.",
        "I'm allowed inside but my badge won't open the gate.",
        "The badge opens the gate.",
        "The badge fails to open the gate.",
    ),
    (
        "We may share the file and the link still works.",
        "We may share the file but the link has expired.",
        "The link is usable.",
        "The link has expired.",
    ),
    (
        "They gave permission and I know the code.",
        "They gave permission but I don't know the code.",
        "The speaker knows the code.",
        "The speaker lacks the code.",
    ),
    (
        "I am not authorized, although I can lift the barrier.",
        "I am not authorized, and I cannot lift the barrier.",
        "Lifting the barrier is possible for me.",
        "Lifting the barrier is beyond my ability.",
    ),
    (
        "Access was denied even though I hold a pass.",
        "Access was denied and I have no pass.",
        "The speaker possesses a pass.",
        "The speaker does not possess a pass.",
    ),
    (
        "I'm able to read it but not allowed to edit it.",
        "I'm unable to read it and not allowed to edit it.",
        "The speaker can read it.",
        "The speaker cannot read it.",
    ),
    (
        "The train arrived but the bus didn't.",
        "The train didn't arrive but the bus did.",
        "The train arrived.",
        "The train did not arrive.",
    ),
    (
        "I kept the ticket, not the bag.",
        "I kept the bag, not the ticket.",
        "The speaker kept the ticket.",
        "The speaker kept the bag.",
    ),
    (
        "Mira accepted the offer despite her doubts.",
        "Mira rejected the offer despite her doubts.",
        "Mira accepted.",
        "Mira declined.",
    ),
    (
        "I asked him to call and he did.",
        "I asked him to call but he never did.",
        "He made the call.",
        "He did not call.",
    ),
    (
        "We finished packing before noon.",
        "We had not finished packing by noon.",
        "Packing was complete by noon.",
        "Packing was incomplete at noon.",
    ),
    (
        "I didn't cancel dinner, I canceled lunch.",
        "I didn't cancel lunch, I canceled dinner.",
        "Lunch was canceled.",
        "Dinner was canceled.",
    ),
    (
        "No, sorry, the kitchen is open.",
        "Yes, sorry, the kitchen is closed.",
        "The kitchen is open.",
        "The kitchen is closed.",
    ),
    (
        "She planned to leave and actually left.",
        "She planned to leave but stayed.",
        "She left.",
        "She stayed.",
    ),
    (
        "Neither box is empty.",
        "Both boxes are empty.",
        "The boxes still have contents.",
        "The boxes have no contents.",
    ),
    (
        "It sounded impossible but we succeeded.",
        "It sounded easy but we failed.",
        "The attempt succeeded.",
        "The attempt failed.",
    ),
)


def render(words, positions, options):
    if any("*" in s or "<|" in s or "|>" in s for s in (*words, *options)):
        raise ValueError("Untrusted prompt markup")
    if any(i < 0 or i >= len(words) for i in positions):
        raise ValueError("Invalid focus")
    speech = " ".join(
        "**" + word.strip() + "**" if i in positions else word.strip() for i, word in enumerate(words)
    )
    return PLAN["prompt"].format(speech=speech, first=options[0], second=options[1])


class Requests:
    def __init__(self):
        self.prompts = {}
        self.tiers = {}
        self.rows = []

    def orders(self, tier, words, focus, options):
        variant = []
        for ordered in (options, options[::-1]):
            prompt = render(words, focus, ordered)
            key = sha(prompt.encode())
            if self.prompts.setdefault(key, prompt) != prompt:
                raise ValueError("Ambiguous prompt digest")
            self.tiers[key] = min(tier, self.tiers.get(key, tier))
            variant.append(key)
        return variant

    def add(self, name, questions, inputs, tier):
        pairs = counterparts(questions)
        for q in questions:
            item = inputs[q.id]
            other = inputs.get(pairs.get(q.id))
            row = {
                "arm": name,
                "id": q.id,
                "cluster": sha(q.text.encode()),
                "label": q.label,
                "other": pairs.get(q.id),
                "same_input": bool(
                    other and tuple(map(tokens, other.words)) == tuple(map(tokens, item.words))
                ),
                "admitted": bool(item.codes and clears_gap(item.codes, 206)),
            }
            focus = item.focus
            shifted = tuple(sorted((i + 1) % len(item.words) for i in focus))
            for case, indices in (("no_cue", ()), ("cue", focus), ("shift", shifted)):
                row[case] = self.orders(tier, item.words, indices, q.options)
            if other:
                swapped = other.focus if other.words == item.words else project(other, item.words)[0].focus
                row["swap"] = self.orders(tier, item.words, swapped, q.options)
            if tier == 0:
                null = combinations(item.eligible, len(focus))
            else:
                rng = random.Random(str(PLAN["shuffle"]["seed"]) + q.id)
                null = [rng.sample(item.eligible, len(focus))]
            row["shuffle"] = [self.orders(tier, item.words, selection, q.options) for selection in null]
            self.rows.append(row)

    def facts(self):
        for number, (yes, no, first, second) in enumerate(FACTS):
            for label, text in enumerate((yes, no)):
                words = text.split()
                scores = [
                    self.orders(0, words, x, (first, second))
                    for x in [(), *((i,) for i in range(len(words)))]
                ]
                self.rows.append(
                    {
                        "arm": "invariance",
                        "pair": number,
                        "label": label,
                        "no_cue": scores[0],
                        "positions": scores[1:],
                    }
                )

    def save(self):
        requests = encode(
            {"digest": key, "prompt": self.prompts[key]}
            for key in sorted(self.prompts, key=lambda k: (self.tiers[k], k))
        )
        labels = encode(self.rows)
        layout = {
            "plan": PLAN_SHA,
            "payload_sha256": sha(requests),
            "local_sha256": sha(labels),
            "payload_bytes": len(requests),
            "unique": len(self.prompts),
            "tiers": [sum(t <= i for t in self.tiers.values()) for i in range(3)],
            "arms": dict(Counter(row["arm"] for row in self.rows)),
            "words": sum(len(text.split()) for text in self.prompts.values()),
            "max_chars": max(map(len, self.prompts.values())),
        }
        PUBLIC.mkdir(exist_ok=True, parents=True)
        LOCAL.mkdir(exist_ok=True, parents=True)
        atomic(PUBLIC / "requests.jsonl", requests)
        atomic(LOCAL / "map.jsonl", labels)
        atomic(LOCAL / "layout.json", json.dumps(layout, indent=2).encode())
        return layout


def prepare():
    first = json.loads(checked(EXPERIMENTS / "stress_readout.json", BASELINE_SHA))
    requests = Requests()
    questions = stress_test()
    for name in MEASURED:
        raw = checked(WORK / (name + ".jsonl"), first[name]["sha256"])
        requests.add(name, questions, predictions(raw, questions), 0)
    for name, data, tier in (
        ("oracle", questions, 0),
        ("CAST", cast(), 1),
        ("ContraProST", contraprost(), 2),
    ):
        requests.add(name, data, {q.id: Input.oracle(q) for q in data}, tier)
    requests.facts()
    return requests.save()


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2))
