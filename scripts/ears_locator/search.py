from __future__ import annotations

import ctypes
import math
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from rapidfuzz.distance import Levenshtein
from rapidfuzz.fuzz import ratio

from scripts.ears_focus_language import locate

ARMS = ("exact", "current", "phones", "text", "duration", "checked", "expand", "rescue")
VOWELS = frozenset("aæɑɒɐəɚɜɛɪiɔoʊʌue")
GROUPS = ("pb", "tdɾ", "kɡg", "fv", "θð", "sz", "ʃʒ", "mnŋ", "ɹrl", "hwj")


class Pronounce:
    def __init__(self):
        import espeakng_loader

        lib = ctypes.CDLL(espeakng_loader.get_library_path())
        lib.espeak_Initialize.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int)
        if lib.espeak_Initialize(2, 0, str(espeakng_loader.get_data_path()).encode(), 0) <= 0:
            raise RuntimeError("eSpeak initialization failed")
        if lib.espeak_SetVoiceByName(b"en-us"):
            raise RuntimeError("Missing English pronunciation data")
        self.convert = lib.espeak_TextToPhonemes
        self.convert.restype = ctypes.c_char_p
        self.convert.argtypes = (ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int)

    @lru_cache(maxsize=8192)
    def __call__(self, word):
        if not re.fullmatch(r"[a-z]+(?:'[a-z]+)*", word):
            raise ValueError("Expected an English lexical token")
        source = ctypes.pointer(ctypes.c_char_p(word.encode()))
        result = self.convert(source, 1, 2 | ord("_") << 8)
        if not result:
            return tuple(word)
        clean = re.sub("[ˈˌːˑ]", "", result.decode().strip())
        return tuple(x for x in re.split(r"[_\s]+", clean) if x) or tuple(word)


def family(phone):
    if phone[0] in VOWELS:
        return "V"
    return next((group for group in GROUPS if phone in group), phone)


@dataclass(frozen=True)
class Term:
    text: str
    phones: tuple
    classes: tuple
    size: int

    @classmethod
    def build(cls, words, pronounce):
        phones = tuple(p for w in words for p in pronounce(w))
        return cls("".join(words).replace("'", ""), phones, tuple(map(family, phones)), len(words))


@dataclass(frozen=True)
class Segment:
    first: int
    stop: int
    term: Term
    times: tuple[float, float]
    active: float
    level: float
    trough: float
    gap: float
    syllables: int
    speed: float


def segments(words, spans, times, levels, pronounce):
    if not words:
        return []
    t, db = np.asarray(times), np.asarray(levels)
    if (len(spans) != len(words) or t.shape != db.shape or t.ndim != 1 or not len(t)
            or not np.isfinite(db).all() or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or any(not 0 <= a < b for a, b in spans) or any(b > c for (_, b), (c, _) in zip(spans, spans[1:]))):
        raise ValueError("Invalid word timing or power trace")
    top = float(np.quantile(db, .90))
    rate = np.median([(b - a) / (1 + len(pronounce(w))) for w, (a, b) in zip(words, spans, strict=True)])
    out = []
    for i in range(len(words)):
        for j in range(i + 1, min(len(words), i + 3) + 1):
            start, end = spans[i][0], spans[j - 1][1]
            left, right = np.searchsorted(t, [start, end])
            x = db[left:right]
            if not len(x):
                x = np.array([-120.])
            voiced = x > max(-75., top - 18.)
            gap = max((spans[p][0] - spans[p - 1][1] for p in range(i + 1, j)), default=0.)
            out.append(Segment(i, j, Term.build(words[i:j], pronounce), (start, end), float(voiced.mean()),
                               float(x.max() - top), float(x.min() - top), float(gap),
                               int(np.sum(np.diff(np.r_[False, voiced].astype(int)) > 0)), float(rate)))
    return out


def features(target, segment):
    found = segment.term
    text = Levenshtein.normalized_similarity(target.text, found.text)
    phone = Levenshtein.normalized_similarity(target.phones, found.phones)
    family_match = Levenshtein.normalized_similarity(target.classes, found.classes)
    n = len(target.phones)
    vowel = target.classes.count("V")
    text_features = (
        text, float(target.text == found.text), ratio(target.text, found.text) / 100,
        phone, float(target.phones == found.phones), family_match, min(text, phone), max(text, phone),
        target.phones[0] == found.phones[0], target.phones[-1] == found.phones[-1],
        abs(n - len(found.phones)), min(n, 8), n < 3,
        abs(target.size - found.size), found.size, abs(vowel - found.classes.count("V")),
    )
    duration = segment.times[1] - segment.times[0]
    pace = math.log((duration + .025) / (n + 1))
    acoustic = (
        pace, abs(pace - math.log(.07)), abs(pace - math.log(max(.01, segment.speed))),
        min(.4, segment.gap), segment.active, max(-36., segment.level), max(-45., segment.trough),
        abs(vowel - segment.syllables), float(segment.active == 0), segment.active * phone,
    )
    return text_features + acoustic


N_TEXT = 16
N_DURATION = N_TEXT + 4


def exact(words, target):
    if not target:
        return None
    for i in range(len(words) - len(target) + 1):
        if tuple(words[i:i + len(target)]) == tuple(target):
            return (i, i + len(target), 1.)
    return None


def at_time(span, times):
    return times[span[0]][0], times[span[1] - 1][1]


def timing(proposal, references):
    a, b = proposal
    choices = []
    for start, end in references:
        intersection = max(0., min(b, end) - max(a, start))
        iou = intersection / (max(b, end) - min(a, start))
        center = abs(a + b - start - end) / 2
        hit = iou >= .30 and center <= .16
        choices.append((not hit, center, -iou, abs(a - start), abs(b - end)))
    missed, center, negative_iou, left, right = min(choices)
    return {"hit": bool(not missed), "center_ms": center * 1000, "iou": -negative_iou,
            "start_ms": left * 1000, "end_ms": right * 1000}


def fit(rows, outcome, width):
    x = np.asarray(rows, dtype=np.float64)[:, :width]
    y = np.asarray(outcome, dtype=np.float64)
    if len(x) != len(y) or not 0 < y.sum() < len(y) or not np.isfinite(x).all():
        raise ValueError("Expected finite labeled candidate matches")
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .02)
    design = np.column_stack((np.ones(len(x)), (x - mean) / scale))
    ridge = np.eye(width + 1) * 8.
    ridge[0, 0] = 0.
    beta = np.zeros(width + 1)
    beta[0] = math.log(y.mean() / (1 - y.mean()))
    for _ in range(40):
        z = design @ beta
        prediction = 1 / (1 + np.exp(-np.clip(z, -35., 35.)))
        gradient = design.T @ (prediction - y) + ridge @ beta
        hessian = design.T @ ((prediction * (1 - prediction))[:, None] * design) + ridge
        change = np.linalg.solve(hessian, gradient)
        if np.max(np.abs(change)) < 1e-8:
            break
        old = np.logaddexp(0., z).sum() - y @ z + .5 * beta @ ridge @ beta
        for i in range(20):
            proposal = beta - change / 2**i
            trial = design @ proposal
            if np.logaddexp(0., trial).sum() - y @ trial + .5 * proposal @ ridge @ proposal <= old:
                beta = proposal
                break
        else:
            break
    weights = beta[1:] / scale
    return {"coefficients": weights.tolist(), "intercept": float(beta[0] - mean @ weights)}


def scores(x, model):
    weights = np.asarray(model["coefficients"])
    z = x[:, :len(weights)] @ weights + model["intercept"]
    return 1 / (1 + np.exp(-np.clip(z, -35., 35.)))


class Search:
    def __init__(self, words, spans, times, levels, pronounce):
        self.words = tuple(words)
        self.spans = spans
        self.pronounce = pronounce
        self.bank = segments(words, spans, times, levels, pronounce)

    def candidates(self, target):
        needle = Term.build(target, self.pronounce)
        return [features(needle, v) for v in self.bank]

    def proposals(self, target, models):
        result = {"exact": exact(self.words, target), "current": locate(self.words, target)}
        if not self.bank or not target:
            return result | dict.fromkeys(("phones", "text", "duration", "checked"))
        x = np.asarray(self.candidates(target))
        for arm, values in (("phones", x[:, 3]), ("text", scores(x, models["text"])),
                            ("duration", scores(x, models["duration"])),
                            ("checked", scores(x, models["checked"]))):
            if arm == "checked":
                values = np.where([s.active > 0 for s in self.bank], values, -1.)
            i = int(values.argmax())
            best = self.bank[i]
            result[arm] = (best.first, best.stop, float(values[i])) if values[i] >= 0 else None
        return result


def select(proposals, thresholds, score=lambda span: span[2]):
    result = {arm: span if span and score(span) >= thresholds.get(arm, 0.) else None for arm, span in proposals.items()}
    result["expand"] = result["current"] or result["checked"]
    candidate = proposals["checked"]
    safe = candidate and score(candidate) >= thresholds.get("rescue", 1.01)
    result["rescue"] = result["current"] or (candidate if safe else None)
    return result
