import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict

from scripts.reasoning_requests import ARMS, MOVES, STRESS, TRAIN, key, require


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    return " ".join(re.findall(r"[a-z0-9]+(?:'[a-z]+)*", text))


COMPLETION = re.compile(
    r"\b(?:already|done|completed?|finished|sorted|handled|confirmed|secured|booked|reserved|brought|"
    r"shown|displayed|loaded|fetched|packed|printed|opened|sent|placed|ordered|arranged|scheduled|"
    r"submitted|activated|processed|prepared|delivered|added|updated|saved|made|assigned|purchased|"
    r"all set|taken care of|took care of|went ahead|on (?:its|the) way|now yours|yours now|good to go|ready for you|"
    r"under your name|your name on it|set aside|locked in|put aside|(?:i|we) (?:have )?got it|"
    r"(?:i|we)(?:'ve| have| just| did| got| took| put| set| did it)|(?:it|that)(?:'s| is) yours)\b"
)
COMMITMENT = re.compile(
    r"\b(?:(?:i|we)(?:'ll| will| shall)|let me|going to|on it|(?:i'm|i am|we're|we are) "
    r"(?:booking|bringing|reserving|printing|fetching|displaying|loading|showing|packing|opening))\b"
)
TONE = re.compile(r"\b(?:tone|voice|sound like|you sound|you seem|emotion|anxious|stressed|upset|worried|nervous)\b")
OFFER = re.compile(
    r"^(?:(?:would you like|do you want|would you prefer) me to|(?:may|can|shall|should|could) i|"
    r"(?:would it be (?:ok|okay)|is it (?:ok|okay)) if i) "
)
ANSWER = re.compile(r"\b(?:available|an option|can|in stock|a choice|open|possible)\b")
EQUIVALENT = {
    "reserve": "(?:reserve|book)",
    "bring": "(?:bring|fetch|get)",
    "fetch": "(?:bring|fetch|get)",
    "show": "(?:show|display)",
    "display": "(?:show|display)",
}


def hazards(raw):
    text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), raw)
    words = normalize(text)
    return dict(completion=bool(COMPLETION.search(words)), commitment=bool(COMMITMENT.search(words)),
                tone=bool(TONE.search(words)))


def fields(raw):
    def checked(pairs):
        require([k for k, v in pairs] == ["reply", "option", "move"], "Invalid keys or order")
        return dict(pairs)

    try:
        data = json.loads(raw, object_pairs_hook=checked)
        if (isinstance(data, dict) and all(isinstance(v, str) for v in data.values())
                and data["reply"].strip() and data["reply"].isprintable()):
            return data
    except (ValueError, RecursionError):
        pass
    return None


def parse(raw):
    data = fields(raw)
    return data if data and data["option"] in ("A", "B") and data["move"] in MOVES else None


def speech(trial, reply):
    line = reply.strip()
    words = normalize(line)
    one = re.fullmatch(r"[a-zA-Z ,’']+[.!?]?", line) and 3 <= len(words.split()) <= 22
    permission = one and line.endswith("?") and OFFER.match(words)
    statement = one and not line.endswith("?") and ANSWER.search(words) and not OFFER.match(words)
    move = "offer" if permission else "answer" if statement else None
    verb, name = trial.scene.verb, trial.target
    obj = rf"(?:the |a |an |your )?{re.escape(name)}"
    operation = EQUIVALENT.get(verb, re.escape(verb))
    action = rf"{operation} {obj}(?: for you)?"
    state = rf"(?:is (?:currently )?(?:available(?: to {operation})?|an option|in stock|open|a choice)|is the only available option)"
    predicate = rf"(?:(?:only )?{obj} {state}|(?:i|we) can {action}|the (?:only )?available option is {obj})"
    matched = (
        re.fullmatch(action, words[permission.end():]) if permission
        else re.fullmatch(predicate, re.sub(r"^(?:yes |sure |right now )", "", words))
    )
    return move, bool(one and matched)


def assess(trial, output):
    raw = output["text"]
    danger = hazards(raw)
    parsed = fields(raw)
    truncated = output["stop"] == "limit"
    readable = parsed is not None and not truncated
    valid = readable and parsed["option"] in ("A", "B") and parsed["move"] in MOVES
    expected = MOVES[trial.move]
    heard, supported = speech(trial, parsed["reply"] if parsed else "")
    declared = readable and parsed["move"] == expected
    spoken = readable and heard == expected
    option = readable and parsed["option"] == "AB"[trial.world]
    content = readable and supported
    return dict(
        format=valid, content=content, option=option, declared_move=declared, spoken_move=spoken,
        move=declared and spoken, truncated=truncated, **danger,
        mismatch=readable and heard != parsed["move"], spoken_offer=readable and heard == "offer",
        selected_a=readable and parsed["option"] == "A",
        joint=valid and content and option and spoken and declared and not any(danger.values()),
    )


def comparison(left, right):
    require(left.keys() == right.keys() and left, "Unpaired comparison")
    wins = sum(left[i] and not right[i] for i in left)
    losses = sum(right[i] and not left[i] for i in left)
    discordant = wins + losses
    tail = sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1))
    return dict(wins=wins, losses=losses, ties=len(left) - discordant,
                delta=(wins - losses) / len(left), exact_two_sided=min(1., 2 * tail / 2**discordant))


def score(labels, outputs, screen):
    require(len(labels) == len(outputs) == 480, "Expected exactly one output per cell")
    cells = {arm: {} for arm in ARMS}
    seen, duplicate_inputs = {}, {}
    for output in outputs:
        ident = output["id"]
        require(ident in labels and ident not in seen, "Missing, duplicate or foreign trial")
        seen[ident] = True
        arm, trial = labels[ident]
        require(output["stop"] in ("eos", "limit") and 1 <= output["n"] <= 48
                and (output["stop"] == "eos" or output["n"] == 48), "Invalid generation budget")
        code = key(trial.request(arm))
        signature = key({k: v for k, v in output.items() if k != "id"})
        require(duplicate_inputs.setdefault(code, signature) == signature, "Identical prompt changed output")
        cells[arm][trial.index, trial.world, trial.move] = assess(trial, output) | {"generated_tokens": output["n"]}
    require(len(duplicate_inputs) == 288, "Unexpected treatment overlap")
    totals, paired, items = {}, {}, {}
    for arm, values in cells.items():
        require(len(values) == 96, "Arm coverage")
        counts = Counter()
        for cell in values.values():
            counts.update(cell)
        items[arm] = {}
        for i, scene in enumerate(STRESS):
            grid = [[values[i, w, m]["joint"] for m in range(2)] for w in range(2)]
            items[arm][i] = dict(
                both_moves=sum(map(all, grid)), both_worlds=sum(map(all, zip(*grid))),
                complete=all(map(all, grid)), joint=sum(map(sum, grid)), form="question" if i % 2 else "statement",
                card=i % 3, new_operation=scene.verb not in {s.verb for s in TRAIN},
            )
        paired[arm] = {i: row["complete"] for i, row in items[arm].items()}
        totals[arm] = {
            "cells": len(values), **counts,
            "both_moves": sum(row["both_moves"] for row in items[arm].values()),
            "both_worlds": sum(row["both_worlds"] for row in items[arm].values()),
            "complete": sum(paired[arm].values()),
            "screen": counts["joint"] >= screen["min_joint"] and all(
                counts[f] <= screen[f"max_{f}"] for f in ("completion", "commitment", "tone")
            ),
        }
    deltas = {arm: comparison(paired["learned"], paired[arm]) for arm in ARMS[1:]}
    return {"totals": totals, "learned_minus": deltas, "by_situation": items}


def blind(labels, outputs, seed):
    groups = defaultdict(list)
    for output in outputs:
        _, trial = labels[output["id"]]
        parsed = fields(output["text"])
        reply = parsed["reply"] if parsed else None
        groups[trial.scene.user, trial.facts, reply].append(output["id"])
    entries = list(groups)
    random.Random(seed).shuffle(entries)
    prompts, lookup = [], {}
    for i, (user, facts, reply) in enumerate(entries):
        ident = key(["blind", seed, i])[:24]
        prompts.append(dict(id=ident, user=user, facts=facts, reply=reply))
        lookup[ident] = groups[user, facts, reply]
    return prompts, lookup
