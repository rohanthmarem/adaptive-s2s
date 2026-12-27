import random
import re
from collections import defaultdict
from dataclasses import dataclass

STYLES = {
    "sad": r"unhappy|downcast|sad",
    "happy": r"upbeat|cheerful|happ",
    "whisper": r"whisper|hushed",
    "laughing": r"laugh|chuckl",
    "confused": r"lost|confus|puzzl",
    "enunciated": r"enunciat|articulat|pronounc",
    "default": r"neutral|plain|ordinary",
}
MOODS = {
    "sad": r"sad",
    "happy": r"happy",
    "disgusted": r"disgusted",
    "angry": r"angry",
    "fearful": r"frightened|anxious",
    "neutral": r"calm",
    "surprised": r"surpris",
}
STEPS = {
    "first": r"first|clip 1|before the pause",
    "second": r"second|clip 2|after the pause",
    "same": r"neither|same",
}
BINARY = {
    "hesitant": ("hesitant", "fluently"),
    "sarcastic": ("sarcastic", "sincerely"),
    "whispering": ("whisper", "not a whisper"),
}
DIRECT = {
    "emotion": set(MOODS),
    "vocal_effort": {"normal", "loud"},
    "speaking_rate": {"slow", "normal", "fast"},
    "sarcasm": {"deadpan", "sincere", "sarcastic"},
}


@dataclass(frozen=True)
class Query:
    feature: str
    order: tuple[str, ...]

    def choice(self, label):
        return self.order.index(label)


def match(text, patterns):
    for word, pattern in patterns.items():
        if re.search(pattern, text):
            return word
    raise ValueError(f"Unrecognized prompt or option: {text}")


def ask(row):
    text = row.question.lower()
    kind = row.task
    choices = tuple(text.lower().split()[0].rstrip(".:") for text in row.options)
    if kind == "style_clip":
        feature = match(text, STYLES)
        choices = tuple(match(x.lower(), STEPS) for x in row.options)
        expected = set(STEPS)
        if "less " in text or "further from" in text:
            choices = tuple(
                {"first": "second", "second": "first"}.get(x, x) for x in choices
            )
    elif kind in BINARY or kind == "sounds_emotion":
        expected = {"yes", "no"}
        if kind == "sounds_emotion":
            feature = match(text, MOODS)
            reverse = "wrong to" in text or "anything other than" in text
        else:
            feature, negative = BINARY[kind]
            reverse = negative in text
        if reverse:
            choices = choices[::-1]
    else:
        feature = kind
        expected = DIRECT[kind]
    if set(choices) != expected or len(choices) != len(expected):
        raise ValueError(f"Inconsistent options for {kind}")
    return Query(feature, choices)


def reorder(rows, seed):
    by_task = defaultdict(list)
    for i, q in enumerate(rows):
        by_task[q.task].append(i)
    rng = random.Random(seed)
    indices = [None] * len(rows)
    for ids in by_task.values():
        rng.shuffle(ids)
        for shift in range(1, len(ids)):
            moved = ids[shift:] + ids[:shift]
            if all(
                set(rows[i].clips).isdisjoint(rows[j].clips)
                for i, j in zip(ids, moved, strict=True)
            ):
                for i, j in zip(ids, moved, strict=True):
                    indices[i] = j
                break
        else:
            raise ValueError("Cannot derange all recordings")
    return indices
