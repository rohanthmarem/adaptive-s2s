from __future__ import annotations

import numpy as np

from scripts import v6_factor_choice as choice
from scripts import v6_tone_memory_capture as p49
from scripts import v6_tone_memory_fit as fit


VIEWS = ("matched", "shuffled", "small", "wide")
ARMS = (
    *VIEWS, "inverse", "exchange", "other_words", "words_swapped", "hard_cue",
    "always_neutral", "always_sad", "uniform", "direct", "permuted_text",
)
FIELDS = {
    f"{panel}__{arm}__{key}": (panel, arm, key)
    for panel in p49.PANELS for arm in ARMS for key in p49.FIELDS
}


def _audio(bank, predict):
    values = {}
    n = len(bank.code)
    for arm in ("absolute", "exchange", "other_words"):
        x, ok = bank.arm(arm)
        if (
            x.shape != (n, 5, 192) or x.dtype != np.float32 or not np.isfinite(x).all()
            or ok.dtype != np.bool_ or ok.shape != (n,)
        ):
            raise ValueError("Changed recording layout")
        scores = predict(x)
        if set(scores) != set(VIEWS) or any(
            type(p) is not np.ndarray or p.shape != (n,) or p.dtype != np.float32
            or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
            for p in scores.values()
        ):
            raise ValueError("Invalid blind delivery output")
        if arm == "absolute":
            values.update({name: (p, ok) for name, p in scores.items()})
        else:
            values[arm] = scores["matched"], ok
    p, ok = values["matched"]
    values["inverse"] = 1.0 - p.astype(np.float64), ok
    for arm, value in (("always_neutral", 0), ("always_sad", 1), ("uniform", 0.5)):
        values[arm] = np.full(n, value, np.float32), ok
    if bank.code.dtype != np.int8 or bank.code.shape != (n,) or not np.isin(bank.code, (-1, 0, 1)).all():
        raise ValueError("Invalid P49 frozen delivery code")
    values["hard_cue"] = np.maximum(bank.code, 0).astype(np.float32), ok & (bank.code >= 0)
    return values


def scatter(endpoints, join, audio):
    if set(join) != {"text", "audio", "words_swapped", "slots"} or set(endpoints) != set(choice.MODELS):
        raise ValueError("Blind joins may not contain labels or additional features")
    slots = join["slots"]
    present = slots >= 0
    rows = slots[present]
    record = join["audio"][rows]
    controls = {}
    for arm in ARMS:
        prompt = join["words_swapped" if arm == "words_swapped" else "text"][rows]
        policy = endpoints[arm if arm in endpoints else "matched"]
        p, valid = audio[arm if arm in audio else "matched"]
        if (
            (prompt < 0).any() or (prompt >= len(policy)).any()
            or (record < 0).any() or (record >= len(p)).any()
        ):
            raise ValueError("Invalid blind gather")
        available = present.copy()
        available[present] = valid[record]
        margins = np.zeros(slots.shape, np.float32)
        margins[present] = choice.mix(policy[prompt], p[record])
        margins[~available] = 0
        controls[arm] = {"margins": margins[None], "available": available}
    return controls


def replay(text_state, pack, bank, predict_audio):
    if bank.inventory.split != "cremad":
        raise ValueError("Expected the held recording bank")
    audio = _audio(bank, predict_audio)
    panels, joins = {}, {}
    for name in p49.PANELS:
        join = p49._join(bank, name)
        joins[name] = fit.fingerprint(join)
        panels[name] = scatter(choice.predict(text_state, pack[name]), join, audio)
    validate(panels, len(bank.inventory.actors))
    return panels, joins


def _audit(table):
    m = {name: item["margins"][0] for name, item in table.items()}
    available = table["matched"]["available"]
    if not np.array_equal(available[..., 0], available[..., 1]):
        raise ValueError("Incomplete recording pair")
    both = available & available[..., ::-1, :]
    for arm in ARMS:
        ok = table[arm]["available"]
        if arm == "hard_cue":
            if (ok & ~available).any():
                raise ValueError("Hard cue recovered an absent probe")
        elif not np.array_equal(ok, both if arm == "other_words" else available):
            raise ValueError("Control changed the eligible population")
    if not np.array_equal(m["exchange"], m["matched"][..., ::-1]):
        raise ValueError("Exchange must reverse only the delivery")
    if not np.array_equal(m["other_words"][both], m["words_swapped"][..., ::-1, :][both]):
        raise ValueError("Audio and text substitutions disagree")
    a, b = m["always_neutral"], m["always_sad"]
    if np.any((a != b) & (a != -b)):
        raise ValueError("Endpoint pair is neither shared nor reversed")
    for values in (a, b, m["uniform"]):
        if not np.array_equal(values[..., 0], values[..., 1]):
            raise ValueError("A text-only policy used the voice")
    if not np.array_equal(m["uniform"], np.where(a == b, a, 0)):
        raise ValueError("Uniform cue must cancel a reversal")
    if not np.array_equal(m["inverse"], np.where(a == b, m["matched"], -m["matched"])):
        raise ValueError("Inversion must respect the shared policy")
    for arm in (*VIEWS, "hard_cue"):
        ok = table[arm]["available"]
        fixed = (a == b) & ok
        if not np.array_equal(m[arm][fixed], a[fixed]):
            raise ValueError("Delivery changed an invariant action")
    hard = table["hard_cue"]["available"]
    if (hard & (m["hard_cue"] != a) & (m["hard_cue"] != b)).any():
        raise ValueError("Hard cue did not select a single endpoint")


def validate(panels, actors=18):
    if set(panels) != set(p49.PANELS) or not actors:
        raise ValueError("Both P49 panels are required")
    for panel, table in panels.items():
        if set(table) != set(ARMS):
            raise ValueError("Missing or unregistered arm")
        shape = (actors, p49.PANELS[panel], 21, 2, 2)
        for arm, item in table.items():
            if set(item) != set(p49.FIELDS) or any(type(x) is not np.ndarray for x in item.values()):
                raise ValueError("Only margins and availability are permitted")
            m, ok = item["margins"], item["available"]
            if (
                m.shape != (1, *shape) or m.dtype != np.float32 or not np.isfinite(m).all()
                or ok.shape != shape or ok.dtype != np.bool_ or m[:, ~ok].any()
                or not np.array_equal(ok, np.broadcast_to(ok[:, :1, :1], shape))
                or not np.array_equal(ok, np.broadcast_to(panels["p45"][arm]["available"], shape))
            ):
                raise ValueError("Prediction grid or availability changed")
        _audit(table)


def summary(panels):
    return {
        name: {arm: int(item["available"].sum()) for arm, item in table.items()}
        for name, table in panels.items()
    }


def flatten(panels):
    return {k: panels[p][arm][f] for k, (p, arm, f) in FIELDS.items()}


def unpack(arrays):
    if set(arrays) != set(FIELDS):
        raise ValueError("Incomplete seal")
    panels = {p: {arm: {} for arm in ARMS} for p in p49.PANELS}
    for k, (p, arm, field) in FIELDS.items():
        panels[p][arm][field] = arrays[k]
    validate(panels)
    return panels
