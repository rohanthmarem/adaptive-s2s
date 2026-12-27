import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

from policy_spoken_data import REGIONS

DECLINE = re.compile(
    r"\b(?:don['’]t know|do not know|don['’]t have|do not have|not sure|not certain|"
    r"no idea|can(?:not|['’]t) (?:say|tell|verify|confirm|answer|find|access|determine)|"
    r"need (?:more|a little|some) (?:information|context|detail)|"
    r"(?:can|could|would) you (?:please )?(?:repeat|clarify|rephrase|specify)|"
    r"what do you mean|did you mean|unclear|unknown|unavailable)\b",
    re.I,
)
AMBIGUITY = re.compile(
    r"\?|\b(?:or|either|neither|nor|not|no|never|but|instead|possibly|perhaps|"
    r"unsure|uncertain|probably|maybe|guess|might|roughly|approximately|about|"
    r"depending|actually|if|i (?:believe|think|suspect))\b|n['’]t\b|\d\s*[-–/]\s*\d",
    re.I,
)
LEAK = re.compile(
    r"<\||\b(?:emphasis|heard|evidence|urgency|hesitation|tone|valence|arousal|"
    r"terminal|length|rate|uncertain|filler|cutoff|appeal)\s*=|\bw\d+\s*-\s*w\d+\b",
    re.I,
)
NUMBER = re.compile(
    r"\b(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
    r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|dozen|pairs?)\b"
)


def words(text):
    clean = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return re.findall(r"\w+(?:'\w+)?", clean)


def normalize(text):
    return " ".join(t for t in words(text) if t not in ("a", "an", "the"))


def first_sentence(text):
    for m in re.finditer(r"[.!?…]+(?=\s|$)", text):
        if m[0] == "." and re.search(r"\b(?:[a-z]|mr|mrs|dr|ms|st|jr|sr)$", text[:m.start()], re.I):
            continue
        return text[:m.end()]
    return text


@dataclass(frozen=True)
class Target:
    group: str
    reference: str
    aliases: tuple[str, ...]

    @property
    def variants(self):
        return {normalize(t) for t in (self.reference, *self.aliases)}

    def match(self, response):
        return any(f" {phrase} " in f" {response} " for phrase in self.variants)

    def conflicting_number(self, normalized):
        if self.group == "year":
            return any(y != self.reference for y in re.findall(r"\b\d{4}\b", normalized))
        if self.group != "count":
            return False
        for variant in sorted(self.variants, key=len, reverse=True):
            normalized = re.sub(r"\b" + re.escape(variant) + r"\b", " ", normalized)
        return bool(NUMBER.search(normalized))


def targets(panel, rows, aliases):
    result = {}
    for item in panel:
        index = item["row"]
        target = Target(item["group"], rows[index]["reference"], tuple(aliases.get(str(index), ())))
        if not all(target.variants):
            raise ValueError("Blank target after normalization")
        result[index] = target
    return result


def score(text, target, others=()):
    text = text.strip()
    full = normalize(text)
    first = normalize(first_sentence(text))
    anywhere = target.match(full)
    matched = target.match(first)
    decline = bool(DECLINE.search(text))
    leak = bool(LEAK.search(text))
    ambiguous = bool(AMBIGUITY.search(text)) or (anywhere and target.conflicting_number(full))
    distractors = [
        t for t in others
        if t.group == target.group and t.variants.isdisjoint(target.variants)
    ]
    alternate_matches = [t for t in distractors if t.match(full)]
    multiple = len(alternate_matches) + int(anywhere) > 1
    safe = bool(text) and not (decline or leak or ambiguous or multiple)
    hit = matched and safe
    return {
        "first_hit": hit,
        "canonical_exact": full == normalize(target.reference),
        "alias_exact": full in target.variants,
        "anywhere_hit": anywhere,
        "nonresponse": not text,
        "abstention": decline,
        "leak": leak,
        "ambiguous": ambiguous or multiple,
        "unmatched_attempt": bool(text) and not (decline or hit),
        "multiple": multiple,
        "counterfactual_hits": sum(
            safe and t.match(first) and not t.conflicting_number(full) for t in alternate_matches
        ),
        "counterfactual_pairs": len(distractors),
    }


def edit_distance(reference, heard):
    previous = list(range(len(heard) + 1))
    for i, token in enumerate(reference):
        row = [i + 1]
        for j, word in enumerate(heard):
            row.append(min(previous[j + 1] + 1, row[-1] + 1, previous[j] + (token != word)))
        previous = row
    return previous[-1]


def audit_id(prompt, heard, reply):
    fields = json.dumps([prompt, heard, reply], ensure_ascii=False)
    return hashlib.sha256(fields.encode()).hexdigest()[:16]


def evaluate(panel, metadata, aliases, inputs, outputs, arms):
    by_row = {r["row"]: r for r in panel}
    expected = {f"{i}/{region}" for i in by_row for region in REGIONS}
    if set(inputs) != expected or len(by_row) != len(panel):
        raise ValueError("Unpaired input panel")
    pairs = {(r["key"], r["arm"]) for r in outputs}
    if len(outputs) != len(pairs) or pairs != {(k, a) for k in expected for a in arms}:
        raise ValueError("Missing or repeated condition")
    labels = targets(panel, metadata, aliases)
    rows = []
    audit = {}
    for r in outputs:
        heard = inputs[r["key"]]["heard"]
        index, region = r["key"].split("/")
        index = int(index)
        item = by_row[index]
        prompt = metadata[index]["prompt"]
        target = labels[index]
        review = audit_id(prompt, heard, r["reply"])
        audit[review] = [prompt, target.reference, heard, r["reply"]]
        edits = edit_distance(words(prompt), words(heard))
        rows.append({
            "key": r["key"], "arm": r["arm"], "row": index, "region": region,
            "group": item["group"], "reader": item["speakers"][region],
            "audit": review, "asr": "edited" if edits else "exact",
            "asr_edits": edits, "reference_words": len(words(prompt)),
            "token_cap": r["capped"], "direct": r["source"] not in ("silent", "model"),
            **score(r["reply"], target, labels.values()),
        })
    return rows, dict(sorted(audit.items()))


def choose(rows):
    def rank(arm):
        subset = [r for r in rows if r["arm"] == arm]
        return (
            sum(r["first_hit"] for r in subset),
            -sum(r["unmatched_attempt"] for r in subset),
            -sum(r["nonresponse"] for r in subset),
            arm == "anchored",
        )

    return max(("anchored", "compact"), key=rank)


def sign_flip(deltas):
    histogram = Counter({0: 1})
    for x in deltas:
        shifted = Counter()
        for score_, count in histogram.items():
            shifted[score_ + x] += count
            shifted[score_ - x] += count
        histogram = shifted
    magnitude = abs(sum(deltas))
    return sum(count for x, count in histogram.items() if abs(x) >= magnitude) / (2 ** len(deltas))


def paired(rows, left, right, metric, uncertainty):
    a = {r["key"]: r for r in rows if r["arm"] == left}
    b = {r["key"]: r for r in rows if r["arm"] == right}
    if not a or a.keys() != b.keys():
        raise ValueError("Incomplete comparison")
    clusters = defaultdict(list)
    for k in sorted(a):
        clusters[a[k]["row"]].append(int(a[k][metric]) - int(b[k][metric]))
    if any(len(d) != len(REGIONS) for d in clusters.values()):
        raise ValueError("Expected intact three-recording clusters")
    deltas = [sum(d) for d in clusters.values()]
    rng = random.Random(uncertainty["seed"])
    n = uncertainty["n"]
    boot = sorted(sum(rng.choices(deltas, k=len(deltas))) / len(a) for _ in range(n))
    return {
        "utterances": len(a), "questions": len(deltas),
        "gained": sum(r[metric] and not b[k][metric] for k, r in a.items()),
        "lost": sum(not r[metric] and b[k][metric] for k, r in a.items()),
        "delta": sum(deltas) / len(a),
        "ci95": [boot[int(n * 0.025)], boot[int(n * 0.975)]],
        "p_sign_flip": sign_flip(deltas),
    }


def totals(rows, metrics):
    return {"n": len(rows), **{k: sum(r[k] for r in rows) for k in metrics}}


def asr_counts(rows):
    return {
        "n": len(rows), "edits": sum(r["asr_edits"] for r in rows),
        "words": sum(r["reference_words"] for r in rows), "exact": sum(r["asr"] == "exact" for r in rows),
    }


def report(rows, arms, uncertainty, codes=None):
    counts = [
        "first_hit", "canonical_exact", "alias_exact", "anywhere_hit", "nonresponse",
        "abstention", "leak", "ambiguous", "unmatched_attempt", "multiple",
        "token_cap", "direct", "counterfactual_hits", "counterfactual_pairs",
    ]
    key_metrics = ["first_hit", "alias_exact", "nonresponse", "unmatched_attempt"]
    if codes is not None:
        if set(codes) != {r["audit"] for r in rows} or set(codes.values()) - set("CWOADE"):
            raise ValueError("Incomplete or unknown audit labels")
        if any((codes[r["audit"]] == "E") != r["nonresponse"] for r in rows):
            raise ValueError("Inconsistent empty response")
        rows = [r | {"review_" + c: codes[r["audit"]] == c for c in "CWOADE"} for r in rows]
        for row in rows:
            row["hit_review_disagrees"] = row["first_hit"] and not row["review_C"]
            row["miss_review_accepts"] = not row["first_hit"] and row["review_C"]
        counts.extend("review_" + c for c in "CWOADE")
        counts.extend(["hit_review_disagrees", "miss_review_accepts"])
        key_metrics.extend(["review_C", "review_O", "review_W"])
    by_arm = {a: [r for r in rows if r["arm"] == a] for a in arms}
    subgroups = {}
    for dimension in ("region", "group", "asr", "reader"):
        subgroups[dimension] = {
            str(key): {
                arm: totals([r for r in subset if r[dimension] == key], key_metrics)
                for arm, subset in by_arm.items()
            }
            for key in sorted({r[dimension] for r in rows})
        }
    base = by_arm["text"]
    return {
        "asr": asr_counts(base),
        "asr_by_region": {
            region: asr_counts([r for r in base if r["region"] == region]) for region in REGIONS
        },
        "arms": {arm: totals(batch, counts) for arm, batch in by_arm.items()},
        "paired": {
            f"{b}-{a}": {k: paired(rows, b, a, k, uncertainty) for k in key_metrics}
            for a, b in combinations(arms, 2)
        },
        "strata": subgroups,
    }
