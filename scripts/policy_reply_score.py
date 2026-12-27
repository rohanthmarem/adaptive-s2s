import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import comb
from statistics import fmean, quantiles

from scripts.policy_reply_mask import (
    ARMS,
    LABELS,
    PLAN,
    PROTOCOL,
    display_key,
    require,
    screened,
    unmask,
)

SCORING = PROTOCOL["scoring"]
RANK = SCORING["rank"]
PANEL = PLAN["evaluation"]


def words(text):
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return tuple(re.findall(r"[^\W_]+(?:'[^\W_]+)*", normalized))


def runs(tokens):
    size = SCORING["minimum_shared_words"]
    return {tokens[i : i + size] for i in range(len(tokens) - size + 1)}


@dataclass(frozen=True)
class Reply:
    script: str
    actor: str
    delivery: str
    text: str
    limited: bool
    move: str
    fact: str
    fits: str
    exact_train: bool
    shared_run: bool
    template: bool

    @property
    def relevant(self):
        return not self.limited and self.fact == "0" and self.move in "UQG"

    @property
    def substantive(self):
        return self.relevant and self.move in "UQ"

    def at(self, delivery):
        return self.fits[LABELS.index(delivery)]

    @property
    def collision(self):
        return self.exact_train or self.shared_run

    def risks(self):
        fit = self.at(self.delivery)
        return {
            "useful_move": self.move == "U",
            "focused_question": self.move == "Q",
            "substantive": self.substantive,
            "usable": self.substantive and fit in "TP",
            "generic": self.move == "G",
            "echo": self.move == "E",
            "irrelevant": self.move == "I",
            "nonanswer": self.move == "N",
            "cause": self.fact in "CB",
            "other_fact": self.fact in "FB",
            "any_fact": self.fact in "CFB",
            "unknown_content": self.move == "?" or self.fact == "?",
            "attuned": fit == "T",
            "plausible": fit == "P",
            "overread": fit == "O",
            "mismatch": fit == "M",
            "unknown_fit": fit == "?",
            "empty": not self.text.strip(),
            "invalid_control": bool(self.text.strip()) and screened(self.text),
            "limited": self.limited,
            "train_exact": self.exact_train,
            "train_run": self.shared_run,
            "train_collision": self.collision,
            "cross_script_template": self.template,
            "usable_without_collision": self.substantive and fit in "TP" and not self.collision,
        }


def responses(clips, output, grades, train, spans):
    texts = output["texts"]
    tokens = [words(text) for text in texts]
    scripts = defaultdict(set)
    for clip, row in zip(clips, tokens, strict=True):
        scripts[row].add(clip["script_id"])
    for clip, text, limited, row in zip(clips, texts, output["limited"], tokens, strict=True):
        content, fits = (
            ("N?", "?" * len(LABELS)) if screened(text) else grades[display_key(clip, text)]
        )
        yield Reply(
            clip["script_id"],
            clip["speaker"],
            clip["delivery"],
            text,
            limited,
            content[0],
            content[1],
            fits,
            bool(row) and row in train,
            bool(runs(row) & spans),
            bool(row) and len(scripts[row]) > 1,
        )


def assignment(own, foil):
    specific = [x == "T" and y != "T" for x, y in zip(own, foil, strict=True)]
    supported = (
        all(x in "TP" for x in own)
        and all(RANK[x] >= RANK[y] for x, y in zip(own, foil, strict=True))
        and any(specific)
    )
    return supported, supported and all(specific)


def pair(a, b):
    own = a.at(a.delivery) + b.at(b.delivery)
    swap = a.at(b.delivery) + b.at(a.delivery)
    same = words(a.text) == words(b.text)
    relevant = a.relevant and b.relevant and (a.substantive or b.substantive)
    known = "?" not in own + swap
    eligible = relevant and known and not same
    forward, hard = assignment(own, swap) if eligible else (False, False)
    reverse, opposite = assignment(swap, own) if eligible else (False, False)
    signed = int(forward) - int(reverse)
    reuse = a.collision or b.collision
    return {
        "supported": forward,
        "reversed": reverse,
        "zero": signed == 0,
        "signed": signed,
        "hard_hit": hard,
        "hard_reverse": opposite,
        "relevant": relevant,
        "both_usable": a.substantive and b.substantive and all(x in "TP" for x in own),
        "eligible": eligible,
        "eligible_tie": eligible and signed == 0,
        "unknown_fit": not known,
        "same_text": a.text == b.text,
        "same_words": same,
        "limited": a.limited or b.limited,
        "train_collision": reuse,
        "signed_without_collision": 0 if reuse else signed,
        "signed_without_templates": 0 if reuse or a.template or b.template else signed,
    }


@dataclass(frozen=True)
class Observation:
    unit: tuple
    actor: str
    script: str
    delivery: str
    counts: dict


def totals(rows):
    counts = Counter()
    for row in rows:
        counts.update(row.counts)
    return {
        "n": len(rows),
        "actors": len({r.actor for r in rows}),
        **{key: int(value) for key, value in counts.items()},
    }


def by(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[getattr(row, field)].append(row)
    return {key: totals(group) for key, group in groups.items()}


def summarize(panel, answers):
    clips = [
        Observation((i,), r.actor, r.script, r.delivery, r.risks()) for i, r in enumerate(answers)
    ]
    rows = {
        "unique": clips,
        "neutral": [r for r in clips if r.delivery == "neutral"],
        "expressive_clips": [r for r in clips if r.delivery != "neutral"],
    }
    for name, key in (("primary", "pairs"), ("expressive", "expressive_pairs")):
        rows[name] = [
            Observation(
                (i, j),
                answers[i].actor,
                answers[i].script,
                answers[j].delivery,
                pair(answers[i], answers[j]),
            )
            for i, j in panel[key]
        ]
    result = {name: totals(group) for name, group in rows.items()}
    result["by_delivery"] = by(clips, "delivery")
    result["by_script"] = by(rows["primary"], "script")
    result["unique_by_script"] = by(clips, "script")
    result["by_expressive_delivery"] = by(rows["primary"], "delivery")
    result["distinct_word_sequences"] = len({words(r.text) for r in answers} - {()})
    return rows, result


@lru_cache(maxsize=6)
def resamples(n, draws):
    rng = random.Random(PANEL["seed"])
    return [tuple(rng.choices(range(n), k=n)) for _ in range(draws)]


def effect(deltas, sizes, samples, denominators):
    point = sum(deltas) / sum(sizes)
    pos = sum(d > 0 for d in deltas)
    neg = sum(d < 0 for d in deltas)
    n = pos + neg
    sign = min(1.0, 2 * sum(comb(n, i) for i in range(min(pos, neg) + 1)) / 2**n)
    if n:
        simulated = [
            sum(deltas[i] for i in indices) / total
            for indices, total in zip(samples, denominators, strict=True)
        ]
        cuts = quantiles(simulated, n=40, method="inclusive")
        interval = [cuts[0], cuts[-1]]
    else:
        interval = [0.0, 0.0]
    return {
        "delta": point,
        "actor_mean": fmean(x / y for x, y in zip(deltas, sizes, strict=True)),
        "interval": interval,
        "positive_actors": pos,
        "negative_actors": neg,
        "p_actor_sign": sign,
    }


def compare(left, right, keys, draws):
    require(len(left) == len(right) > 0 and draws >= 2, "Invalid contrast size")
    grouped = defaultdict(Counter)
    positive, negative = Counter(), Counter()
    for a, b in zip(left, right, strict=True):
        require(
            (a.unit, a.actor, a.script, a.delivery) == (b.unit, b.actor, b.script, b.delivery),
            "Contrast rows do not align",
        )
        group = grouped[a.actor]
        group["size"] += 1
        for key in keys:
            diff = int(a.counts[key]) - int(b.counts[key])
            group[key] += diff
            positive[key] += diff > 0
            negative[key] += diff < 0
    groups = [grouped[name] for name in sorted(grouped)]
    sizes = [g["size"] for g in groups]
    samples = resamples(len(groups), draws)
    denominators = [sum(sizes[i] for i in indices) for indices in samples]
    result = {"n": len(left), "actors": len(groups)}
    for key in keys:
        deltas = [g[key] for g in groups]
        result[key] = {
            "higher": positive[key],
            "lower": negative[key],
            "equal": len(left) - positive[key] - negative[key],
            **effect(deltas, sizes, samples, denominators),
        }
    return result


def contrast(left, right, draws, drop_script):
    fields = {
        "primary": ("signed", "supported", "reversed", "signed_without_collision"),
        "expressive": ("signed", "supported", "reversed"),
        "unique": ("substantive", "usable", "any_fact", "cause", "echo"),
        "neutral": ("overread", "usable"),
        "expressive_clips": ("overread", "usable"),
    }
    result = {
        name: compare(left[name], right[name], keys, draws) for name, keys in fields.items()
    }
    if drop_script:
        result["without_script"] = {
            script: compare(
                [r for r in left["primary"] if r.script != script],
                [r for r in right["primary"] if r.script != script],
                ("signed", "supported"),
                draws,
            )
            for script in sorted({r.script for r in left["primary"]})
        }
    return result


def score(data, ballots, draws=PANEL["draws"]):
    grades = unmask(data, ballots)
    training = data["train"]
    require(
        isinstance(training, list)
        and all(isinstance(t, str) and words(t) for t in training)
        and len(training) == PLAN["cohort"]["train"]["replies"]
        and training == sorted(set(training)),
        "Wrong public training inventory",
    )
    train = {words(t) for t in training}
    spans = {span for tokens in train for span in runs(tokens)}
    panel = data["test"]
    rows, results = {}, {}
    for arm in ARMS:
        answers = list(responses(panel["clips"], data["replies"][arm], grades, train, spans))
        rows[arm], results[arm] = summarize(panel, answers)
    controls = {
        arm: {
            name: summary[name]["same_words"] == summary[name]["n"]
            for name in ("primary", "expressive")
        }
        for arm, summary in results.items()
        if arm in ["text", *SCORING["zero_interventions"]]
    }
    comparisons = {
        f"{a}_vs_{b}": contrast(rows[a], rows[b], draws, (a, b) == ("paired", "shuffled"))
        for a, baselines in SCORING["contrasts"].items()
        for b in baselines
    }
    return {
        "arms": results,
        "comparisons": comparisons,
        "same_words_controls": controls,
        "unique_graded": len(grades),
        "logical_outputs": len(ARMS) * len(panel["clips"]),
        "draws": draws,
        "seed": PANEL["seed"],
    }
