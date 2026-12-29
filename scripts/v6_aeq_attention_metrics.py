import numpy as np

from scripts import v6_aeq_metrics as prior


SCRIPTS = prior.SCRIPTS
LABELS = prior.TONE_LABELS
DELIVERY = prior.DELIVERY
FIRST, SECOND = prior.FIRST, prior.SECOND
LISTENERS = ("gated", "wide", "small")
MODELS = ("context", "shared", "shuffled", "readout", "zero")
ROTATIONS = {"rotate_left": (1, 2, 0), "rotate_right": (2, 0, 1)}
ORACLE = tuple(prior.ROUTED)
CLIPS = (SCRIPTS, len(DELIVERY))
ROWS = (SCRIPTS, len(LABELS))
MATRIX = (*ROWS, len(DELIVERY))
FOCUS = prior.FOCUS
DRAWS = prior.DRAWS
SEED = prior.SEED
MARGIN = prior.MARGIN


def _panel(values, names, dtype, shape):
    if (
        not isinstance(values, dict)
        or values.keys() != set(names)
        or any(type(k) is not str for k in values)
    ):
        raise ValueError(f"Expected exactly {names}")
    for name in names:
        prior._array(values[name], dtype, shape)


def _check_order(values, expected):
    if (
        not isinstance(values, (list, tuple))
        or any(type(v) is not str for v in values)
        or tuple(values) != expected
    ):
        raise ValueError(f"Expected axis order {expected}")


def _validate(codes, likelihood, overlap, suffix, stopped, suffix_valid, reference_valid):
    _panel(codes, LISTENERS, np.int64, CLIPS)
    if any((x < 0).any() or (x >= len(LABELS)).any() for x in codes.values()):
        raise ValueError("Expected hard listener indices in [0, 3]")
    _panel(likelihood, MODELS, np.float64, MATRIX)
    if any((x > 0).any() for x in likelihood.values()):
        raise ValueError("Expected nonpositive mean log probabilities")
    for panel in (overlap, suffix):
        _panel(panel, MODELS, np.float64, MATRIX)
        if any((x < 0).any() or (x > 100).any() for x in panel.values()):
            raise ValueError("Expected chrF scores in [0, 100]")
    _panel(stopped, MODELS, np.bool_, ROWS)
    if suffix_valid is None and reference_valid is None:
        reference_valid = np.ones(CLIPS, dtype=bool)
        suffix_valid = {model: np.ones(MATRIX, dtype=bool) for model in MODELS}
    prior._array(reference_valid, np.bool_, CLIPS)
    _panel(suffix_valid, MODELS, np.bool_, MATRIX)
    for panel in (likelihood, overlap, suffix, stopped, suffix_valid):
        zero = panel["zero"]
        if (zero != zero[:, :1]).any():
            raise ValueError("Raw zero must repeat exactly across the four cue codes")
    return suffix_valid, reference_valid


def _populations(speakers, rates):
    prior._array(speakers, np.int64, CLIPS)
    prior._array(rates, np.int64, CLIPS)
    same = speakers[:, FIRST] == speakers[:, SECOND]
    if np.unique(speakers).size != 4 or tuple(same.sum(axis=0)) != prior.SAME_COUNTS:
        raise ValueError("Expected four speakers and the original matched pair counts")
    if not ((rates == 16000) | (rates == 44100)).all():
        raise ValueError("Expected original sample rates of 16000 or 44100 Hz")
    return {
        "all": np.ones_like(same),
        "same": same,
        "same_speaker_same_rate": same & (rates[:, FIRST] == rates[:, SECOND]),
    }


def _bindings(codes):
    gated = codes[FOCUS]
    oracle = np.broadcast_to(np.asarray(ORACLE, dtype=np.int64), CLIPS)
    return {
        **{name: ("context", codes[name]) for name in LISTENERS},
        "readout": ("readout", gated),
        "shuffled": ("shuffled", gated),
        "oracle": ("context", oracle),
        **{name: ("context", gated[:, order]) for name, order in ROTATIONS.items()},
        "shared": ("shared", gated),
        "zero": ("zero", gated),
    }


def _pair_mask(valid):
    return valid[:, FIRST] & valid[:, SECOND]


def _both(scores):
    pairs = {}
    prior._rank("score", scores, {}, pairs)
    return pairs["score_both"]


def _grade(bindings, likelihood, overlap, suffix, stopped, suffix_valid, references):
    paired = {}
    for arm, (model, codes) in bindings.items():
        index = (np.arange(SCRIPTS)[:, None], codes)
        natural = _pair_mask(stopped[model][index])
        cells = suffix_valid[model][index]
        eligible = (
            natural
            & references
            & cells[:, FIRST, FIRST]
            & cells[:, FIRST, SECOND]
            & cells[:, SECOND, FIRST]
            & cells[:, SECOND, SECOND]
        )
        paired[arm] = {
            "likelihood_both": _both(likelihood[model][index]),
            "overlap_both": natural & _both(overlap[model][index]),
            "suffix_both": eligible & _both(suffix[model][index]),
            "natural_stop_both": natural,
            "suffix_eligible": eligible,
        }
    return paired


def _coverage(mask, references, speakers):
    selected = mask & references
    ends = np.stack((speakers[:, FIRST], speakers[:, SECOND]), axis=-1)
    return {
        "voices": int(np.unique(ends[mask]).size),
        "both_reference_pairs": int(selected.sum()),
        "scripts_with_reference_pair": int(selected.any(axis=1).sum()),
        "all_three_references": int((mask.any(1) & references.all(1)).sum()),
        "reference_pair_voices": int(np.unique(ends[selected]).size),
    }


def _population(paired, mask, weights, references, speakers):
    table = prior._population(paired, mask, "pairs", prior.PAIRS, weights)
    table.update(_coverage(mask, references, speakers))
    for i, name in enumerate(prior.PAIRS):
        selected = mask & (np.arange(3) == i)
        table["by_pair"][name].update(_coverage(selected, references, speakers))
    return table


def _design(has_masks):
    return {
        "scripts": SCRIPTS,
        "voices": 4,
        "focus": FOCUS,
        "primary_population": "all",
        "primary": "likelihood_both",
        "primary_pairs": SCRIPTS * len(FIRST),
        "margin": MARGIN,
        "delivery": list(DELIVERY),
        "routed_columns": list(LABELS),
        "oracle_codes": list(ORACLE),
        "happy_is_proxy_for_amused": True,
        "rotations_of_gated": {k: list(v) for k, v in ROTATIONS.items()},
        "suffix_slice": [8, 32],
        "suffix_masks_supplied": has_masks,
        "require_two_natural_stops": ["overlap_both", "suffix_both"],
        "bootstrap": {
            "unit": "script",
            "size": SCRIPTS,
            "draws": DRAWS,
            "seed": SEED,
            "quantiles": [0.025, 0.975],
            "method": "linear",
            "pointwise": True,
            "shared": True,
            "conditional_on_observed_voices": True,
            "zero_denominator": "omit_undefined_draw_without_retry",
        },
        "listener_ratings": False,
        "selection": False,
        "promote": False,
    }


def evaluate(
    codes, likelihood, overlap, suffix, stopped, speakers, rates, *,
    labels=LABELS, delivery=DELIVERY, suffix_valid=None, suffix_reference_valid=None,
):
    _check_order(labels, LABELS)
    _check_order(delivery, DELIVERY)
    populations = _populations(speakers, rates)
    design = _design(suffix_valid is not None)
    valid, targets = _validate(
        codes, likelihood, overlap, suffix, stopped, suffix_valid, suffix_reference_valid
    )
    bindings = _bindings(codes)
    references = _pair_mask(targets)
    paired = _grade(bindings, likelihood, overlap, suffix, stopped, valid, references)
    weights = prior._draws()
    return {
        "design": design,
        "routing": {
            name: {
                "model": model,
                "changed_codes_vs_gated": int((selected != codes[FOCUS]).sum()),
                "identical_code_pairs": int((selected[:, FIRST] == selected[:, SECOND]).sum()),
                "stopped": int(stopped[model][np.arange(SCRIPTS)[:, None], selected].sum()),
            }
            for name, (model, selected) in bindings.items()
        },
        "shared_scripts_differing_by_code": {
            name: int((x != x[:, :1]).reshape(SCRIPTS, -1).any(1).sum())
            for name, x in (
                ("likelihood", likelihood["shared"]), ("overlap", overlap["shared"]),
                ("suffix", suffix["shared"]), ("stopped", stopped["shared"]),
            )
        },
        "populations": {
            name: _population(paired, mask, weights, references, speakers)
            for name, mask in populations.items()
        },
    }
