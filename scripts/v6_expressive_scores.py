import hashlib
import re

import numpy as np

from scripts import v6_expressive_probes as probes


TRIPLE = ("default", "confused", "sad")
PANELS = {"primary": TRIPLE, "extended": TRIPLE + ("happy",)}
CODES = ("angry", "disgusted", "fearful", "happy", "neutral", "sad", "calm", "surprised")
KNOWN = {"default": "neutral", "sad": "sad", "happy": "happy"}
WIDTHS = {"small_logits": 8, "pair_logits": 8, "small": 640, "pair24": 2048}
DIGEST = re.compile("[a-f0-9]{64}")
EPSILON = 1e-6


def uid_hash(uid):
    return hashlib.sha256(uid.encode()).hexdigest()


def recordings(groups, source):
    if set(groups) != set(PANELS) or set(source["panels"]) != set(PANELS) or source["target_rate"] != 16000:
        raise ValueError("Expected both registered panels at 16 kHz")
    union, primary, families = set(), {}, {}
    for name, styles in PANELS.items():
        ordered = groups[name]
        h = hashlib.sha256()
        held = dict.fromkeys(probes.ACTORS, 0)
        previous = None
        texts = set()
        for group in ordered:
            speaker, key, ids = group.actor, group.text_sha256, tuple(group.recordings)
            if (
                speaker not in held or not DIGEST.fullmatch(key) or not group.family.isalnum()
                or families.setdefault(key, group.family) != group.family
                or len(ids) != len(styles) or (previous is not None and previous >= ids)
                or (speaker, key) in texts
            ):
                raise ValueError("Malformed or noncanonical matched group")
            texts.add((speaker, key))
            held[speaker] += 1
            h.update(("\t".join((speaker, key, *ids)) + "\n").encode())
            previous = ids
            if name == "primary":
                primary[speaker, key] = ids
            elif primary.get((speaker, key)) != ids[:3]:
                raise ValueError("Quartet outside the primary panel")
            for uid, style in zip(ids, styles, strict=True):
                if not re.fullmatch(f"{speaker}_{style}_[0-9]{{5}}", uid):
                    raise ValueError("Reading in the wrong speaker or style column")
                if name == "primary" or style == "happy":
                    token = uid_hash(uid)
                    if token in union:
                        raise ValueError("Recording used twice")
                    union.add(token)
        identity = {"groups": len(ordered), "held": list(held.values()), "sha256": h.hexdigest()}
        if identity != source["panels"][name]:
            raise ValueError("Stage A grouping differs from the audio seal")
    return union


def alignment(groups, manifest, arrays):
    expected = recordings(groups, manifest["source"])
    n = len(expected)
    schema = {"pcm_sha256": ("S64", (n,)), "samples": (np.int64, (n,))}
    schema.update({key: (np.float32, (n, width)) for key, width in WIDTHS.items()})
    if "streamed" in arrays:
        schema["streamed"] = (np.bool_, (n,))
    if set(arrays) != set(schema) or len(manifest["records"]) != n:
        raise ValueError("Expected only the matched recording arrays")
    for key, (dtype, shape) in schema.items():
        a = arrays[key]
        if not isinstance(a, np.ndarray) or np.ma.isMaskedArray(a) or a.dtype != np.dtype(dtype) or a.shape != shape:
            raise ValueError("Invalid frozen array shape or type")
    by_pcm = {value.decode("ascii"): i for i, value in enumerate(arrays["pcm_sha256"])}
    if len(by_pcm) != n:
        raise ValueError("Duplicate prediction digest")
    index = {}
    for record in manifest["records"]:
        uid, pcm, size = record["uid_sha256"], record["pcm_sha256"], record["samples"]
        if (
            uid not in expected or uid in index or not DIGEST.fullmatch(pcm) or pcm not in by_pcm
            or type(size) is not int or not 0 < size <= 16000 * 120
        ):
            raise ValueError("Different or repeated sealed digest")
        location = by_pcm.pop(pcm)
        if arrays["samples"][location] != size:
            raise ValueError("Changed unpadded sample count")
        index[uid] = location
    return index


def ranking(margin, valid):
    n = int(margin.size)
    wins = int((valid & (margin > EPSILON)).sum())
    ties = int((valid & (np.abs(margin) <= EPSILON)).sum())
    return {
        "n": n, "wins": wins, "ties": ties, "losses": n - wins - ties,
        "incomplete": int((~valid).sum()), "score": (wins + 0.5 * ties) / n if n else None,
    }


def top1(predicted, target):
    n = int(predicted.size)
    hits = int((predicted == target).sum())
    return {
        "n": n, "hits": hits, "invalid": int((predicted < 0).sum()),
        "accuracy": hits / n if n else None,
    }


def zero_counts(logits, styles):
    values = logits.astype(np.float64)
    valid = np.isfinite(values).all(axis=2)
    values[~valid] = 0
    predicted = values.argmax(axis=2)
    predicted[~valid] = -1
    with np.errstate(under="ignore"):
        uncertainty = 1.0 - 1.0 / np.exp(values - values.max(axis=2, keepdims=True)).sum(axis=2)
    known = [i for i, style in enumerate(styles) if style in KNOWN]
    targets = np.array([CODES.index(KNOWN[styles[i]]) for i in known])
    result = {
        "groups": len(values),
        "histogram": {
            style: np.bincount(predicted[valid[:, i], i], minlength=8).tolist()
            for i, style in enumerate(styles)
        },
        "invalid_by_style": {style: int((~valid[:, i]).sum()) for i, style in enumerate(styles)},
        "known_top1": top1(predicted[:, known], targets),
        "known_by_style": {
            styles[i]: top1(predicted[:, i], target) for i, target in zip(known, targets, strict=True)
        },
    }
    default = styles.index("default")
    neutral = CODES.index("neutral")
    confused = styles.index("confused")
    result["confused_uncertainty"] = {
        styles[i]: ranking(uncertainty[:, confused] - uncertainty[:, i], valid[:, confused] & valid[:, i])
        for i in known
    }
    for i in known:
        if i != default:
            margin = values[:, :, CODES.index(KNOWN[styles[i]])] - values[:, :, neutral]
            result[styles[i] + "_vs_default"] = ranking(margin[:, i] - margin[:, default], valid[:, i] & valid[:, default])
    return result


def zero_means(measures, styles):
    known = [s for s in styles if s in KNOWN]
    return {
        "known_top1": sum(m["known_top1"]["accuracy"] for m in measures) / len(measures),
        "known_by_style": {
            s: sum(m["known_by_style"][s]["accuracy"] for m in measures) / len(measures)
            for s in known
        },
        "confused_uncertainty": {
            s: sum(m["confused_uncertainty"][s]["score"] for m in measures) / len(measures)
            for s in known
        },
        **{
            s + "_vs_default": sum(m[s + "_vs_default"]["score"] for m in measures) / len(measures)
            for s in known if s != "default"
        },
    }


def confusion(predicted, styles):
    classes = len(styles)
    resolved = np.where(predicted < 0, classes, predicted)
    counts = np.stack([np.bincount(col, minlength=classes + 1) for col in resolved.T])
    diagonal = np.diag(counts)
    supports = counts.sum(1)
    predicted_counts = counts[:, :classes].sum(0)
    return {
        "n": int(predicted.size),
        "confusion": counts.tolist(),
        "invalid_by_style": {s: int(counts[i, -1]) for i, s in enumerate(styles)},
        "macro_f1": float(np.mean(2 * diagonal / (supports + predicted_counts))) if len(predicted) else None,
        "balanced_accuracy": float(np.mean(diagonal / supports)) if len(predicted) else None,
    }


def evaluate_panel(groups, styles, index, arrays):
    rows = np.array([
        [index[uid_hash(uid)] for uid in group.recordings] for group in groups
    ], dtype=np.int64).reshape(-1, len(styles))
    actors = np.array([group.actor for group in groups], dtype="U4")
    families = [g.family for g in groups]
    folds, answers = probes.predict(actors, families, rows, arrays)
    complete = all(f["eligible"] for f in folds.values())
    zero, learned = {}, {}
    for arm in ("small", "pair"):
        logits = arrays[arm + "_logits"][rows]
        per_speaker = {actor: zero_counts(logits[actors == actor], styles) for actor in probes.ACTORS}
        zero[arm] = {
            "per_speaker": per_speaker,
            "speaker_mean": zero_means(per_speaker.values(), styles) if complete else None,
            "pooled": zero_counts(logits, styles),
        }
    for name, values in answers.items():
        view = name.removesuffix("_shuffled")
        available = complete and (
            view == "constant" or all(f["views"][view]["eligible"] for f in folds.values())
        )
        per_speaker = {actor: confusion(values[actors == actor], styles) for actor in probes.ACTORS}
        learned[name] = {
            "per_speaker": per_speaker,
            "speaker_mean": {
                metric: sum(result[metric] for result in per_speaker.values()) / len(per_speaker)
                for metric in ("macro_f1", "balanced_accuracy")
            } if available else None,
            "pooled": confusion(values, styles),
            "four_folds_available": available,
        }
    return {
        "styles": list(styles),
        "groups": len(groups),
        "clips": int(rows.size),
        "histogram_columns": list(CODES),
        "confusion_columns": [*styles, "missing"],
        "folds": folds,
        "four_folds_available": complete,
        "zero_shot": zero,
        "learned_probe": learned,
    }


def evaluate(groups, manifest, arrays):
    index = alignment(groups, manifest, arrays)
    return {
        name: evaluate_panel(groups[name], styles, index, arrays)
        for name, styles in PANELS.items()
    }
