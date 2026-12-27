import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import v6_vab as vab
from scripts.v6_cache import digest

DESIGN = vab.REPORTS / "context_protocol.json"
SPEC = vab.read(DESIGN)
META = Path("out/causal_prosody_v4/cache/affect_meta.json")
ROOT = vab.WORK / "context"
TAGS = [format(i, "03b") for i in range(8)]


def sizes(length, width):
    if min(length, width) <= 0:
        raise ValueError("Need positive audio and window lengths")
    return np.minimum(length - np.arange(0, length, width), width)


def views(pcm, width, extract):
    full, local, state = [], [], None
    if len(pcm) == 0 or width < 1:
        raise ValueError("Empty audio or invalid window")
    for start in range(0, len(pcm), width):
        part = pcm[start : start + width]
        x, _, state = extract(part, state)
        full.append(x)
        local.append(extract(part, None)[0] if start else x)
    return np.concatenate(full), np.concatenate(local)


def restrict(probabilities, indices):
    p = probabilities[:, indices]
    if not np.isfinite(p).all() or (p < 0).any() or not (p.sum(1) > 0).all():
        raise ValueError("Bad per-class probabilities")
    return p / p.sum(1, keepdims=True)


def predictor(checkpoint):
    import torch

    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.causal_prosody import AFFECT_LABELS, extract_causal_frames
    from adaptive_s2s.delivery_model import SAMPLES

    runtime = AffectRuntime.load(checkpoint)
    if runtime.stem is not None:
        raise ValueError("Expected the default acoustic path")
    model = runtime.model
    ticks = SPEC["block_ticks"]
    width = SAMPLES * ticks

    @torch.inference_mode()
    def infer(pcm, classes):
        if pcm.ndim != 1 or not np.isfinite(pcm).all():
            raise ValueError("Invalid waveform")
        weights = sizes(len(pcm), width)
        padded = np.pad(pcm, (0, (-len(pcm)) % SAMPLES))
        indices = [AFFECT_LABELS.index(k) for k in classes]

        def pool(h):
            mask = torch.ones(h.shape[:2], dtype=torch.bool)
            actor = model.head(model.pool(h, mask)).softmax(-1)
            live = runtime.probabilities(h, mask)
            return restrict(torch.cat((live, actor)).numpy(), indices)

        scores = []
        for x in views(padded, width, extract_causal_frames):
            frames = torch.from_numpy(x)[None]
            global_h = model.encode(frames)[0]
            local_h = torch.cat(
                [model.encode(block)[0] for block in frames.split(4 * ticks, 1)], 1
            )
            for h in [global_h, local_h]:
                scores.append(pool(h))
                scores.append(
                    vab.combine([pool(window) for window in h.split(ticks, 1)], weights)
                )
        return np.stack(scores)

    return infer


def compare(y, ref):
    endpoints = y[[0, -1]]
    if (
        endpoints.shape != ref.shape
        or not np.allclose(
            endpoints,
            ref,
            rtol=0,
            atol=SPEC["replay"]["verify_original_probability_atol"],
        )
        or not np.array_equal(endpoints.argmax(-1), ref.argmax(-1))
    ):
        raise ValueError("Replay differs from original full or independent paths")
    return float(np.abs(endpoints - ref).max())


def estimate(values, corpus, actor):
    data = np.asarray(values)
    if (
        data.shape != (len(corpus), 8)
        or len(actor) != len(corpus)
        or not np.isfinite(data).all()
    ):
        raise ValueError("Expected an intact factorial per recording")
    rng = np.random.default_rng(SPEC["seed"])
    result = np.zeros((SPEC["draws"] + 1, 8))
    groups = sorted(set(corpus))
    for label in groups:
        rows = np.asarray(corpus) == label
        identities = np.asarray(actor)[rows]
        averages = np.array(
            [
                data[rows][identities == speaker].mean(0)
                for speaker in sorted(set(identities))
            ]
        )
        n = len(averages)
        result[0] += averages.mean(0)
        counts = rng.multinomial(n, np.full(n, 1 / n), size=SPEC["draws"])
        result[1:] += counts @ averages / n
    result /= len(groups)

    def describe(x):
        return {
            "mean": float(x[0]),
            "ci95": np.quantile(x[1:], [0.025, 0.975]).tolist(),
        }

    output = {k: describe(x) for k, x in zip(TAGS, result.T, strict=True)}
    for i, key in enumerate(SPEC["interventions"]):
        m = np.array([tag[i] == "1" for tag in TAGS])
        output[key] = describe((result[:, m] - result[:, ~m]).mean(1))
        output[key + "_alone"] = describe(result[:, 1 << (2 - i)] - result[:, 0])
        output[key + "_last"] = describe(result[:, -1] - result[:, 7 - (1 << (2 - i))])
    output["all_minus_none"] = describe(result[:, -1] - result[:, 0])
    return output


def development():
    spec = SPEC["development"]
    rows = [r for r in vab.read(META) if r["fold"] == spec["fold"]]
    paths = {v["path"]: digest(Path(v["path"])) for v in rows}
    if (
        len(paths) != spec["clips"]
        or hashlib.sha256(json.dumps(paths, sort_keys=True).encode()).hexdigest()
        != spec["sha256"]
    ):
        raise ValueError("Changed development observations")
    groups = defaultdict(list)
    for row in rows:
        groups[row["corpus"], row["speaker"], row["label"]].append(row["path"])
    rng = np.random.default_rng(SPEC["seed"])
    for (corpus, speaker, label), clips in sorted(groups.items()):
        classes = sorted({k[2] for k in groups if k[0] == corpus})
        yield (
            corpus,
            speaker,
            label,
            classes,
            rng.permutation(sorted(clips)).tolist(),
            None,
        )


def replay(arm, sha, freeze):
    inventory = vab.verify_files()
    labels, _ = vab.observed(list(inventory))
    classes = vab.SPEC["classes"]
    for label, (path, out, tag) in zip(
        labels, vab.recordings(arm, inventory, sha, freeze), strict=True
    ):
        yield (
            "VAB",
            out.stem,
            classes[label],
            classes,
            [str(path)],
            vab.stored(out, tag),
        )


def waveform(path):
    import soundfile as sf
    import soxr

    pcm, hz = sf.read(path, dtype="float32")
    if pcm.ndim == 2:
        pcm = pcm.mean(axis=1)
    return soxr.resample(pcm, hz, 16000) if hz != 16000 else pcm


def run(panel):
    import torch

    torch.set_num_threads(1)
    for path, sha in SPEC["locked_sources"].items():
        if digest(Path(path)) != sha:
            raise ValueError(f"Changed study input {path}")
    selection, models, freeze = vab.systems()
    (arm,) = SPEC["arms"]
    if arm != selection["family"]:
        raise ValueError("Incorrect locked family")
    predict = predictor(Path(selection["checkpoints"][arm]["path"]))
    dest = ROOT / panel
    dest.mkdir(parents=True, exist_ok=True)
    history = []
    diff = []
    source = (
        development() if panel == "development" else replay(arm, models[arm], freeze)
    )
    run_tag = digest(DESIGN) + digest(Path(__file__)) + models[arm]
    for i, (corpus, speaker, target, classes, paths, ref) in enumerate(source):
        key = hashlib.sha256(json.dumps([run_tag, paths, classes]).encode()).hexdigest()
        saved = dest / (key + ".npz")
        if not saved.exists():
            pcm = np.concatenate([waveform(Path(p)) for p in paths])
            y = predict(pcm, classes)
            if ref is not None:
                compare(y, ref)
            tmp = saved.with_suffix(".part.npz")
            np.savez(tmp, probs=y, samples=len(pcm))
            tmp.replace(saved)
        with np.load(saved, allow_pickle=False) as f:
            y = f["probs"]
            n = int(f["samples"])
        if (
            y.shape != (8, 2, len(classes))
            or not np.allclose(y.sum(-1), 1)
            or (y < 0).any()
            or n < 1
        ):
            raise ValueError("Invalid cached observation")
        if ref is not None:
            diff.append(compare(y, ref))
        idx = classes.index(target)
        history.append(
            (
                corpus,
                speaker,
                target,
                n,
                y.argmax(-1) == idx,
                y[:, :, idx],
                y.argmax(-1) == classes.index("neutral"),
            )
        )
        if (i + 1) % 10 == 0:
            print(panel, i + 1, flush=True)
    corpora, speakers, truth, lengths, *predictions = zip(*history, strict=True)
    report = {
        "panel": panel,
        "design": digest(DESIGN),
        "source": digest(Path(__file__)),
        "model": models[arm],
        "n": len(history),
        "clusters": len(set(speakers)),
        "seconds": sum(lengths) / 16000,
        "max_posterior_error": max(diff, default=None),
        "heads": {},
    }
    for j, head in enumerate(SPEC["heads"]):
        metrics = {}
        for variable, series in zip(
            ("accuracy", "target_p", "neutral"), predictions, strict=True
        ):
            data = np.stack(series)[:, :, j].astype(float)
            metrics[variable] = estimate(data, corpora, speakers)
        correct = np.stack(predictions[0])[:, :, j]
        metrics["correct"] = dict(zip(TAGS, correct.sum(0).tolist(), strict=True))
        metrics["recall"] = {
            label: dict(
                zip(
                    TAGS,
                    correct[np.asarray(truth) == label].mean(0).tolist(),
                    strict=True,
                )
            )
            for label in sorted(set(truth))
        }
        report["heads"][head] = metrics
        print(head, metrics["correct"])
    (ROOT / (panel + ".json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=("development", "replay"))
    run(parser.parse_args().panel)
