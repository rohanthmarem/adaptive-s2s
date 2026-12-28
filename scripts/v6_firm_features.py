import argparse
import json
import re
from pathlib import Path

import numpy as np

from scripts import v6_firm_source as source
from scripts import v6_map_audio as audio
from scripts import v6_prosem as ps
from scripts.v6_firm_rank import DESIGN, SPEC, fit
from scripts.v6_firm_rank import predict as apply

ROOT = source.ROOT / "transfer"
ARMS = SPEC["features"]["arms"]
NAMES = SPEC["features"]["ablations"]
ASR = DESIGN.with_name("firm_words.json")
HEADS = DESIGN.with_name("firm_heads.json")
TRAIN = ROOT / "source.npz"
MODELS = ROOT / "rank.npz"
FILES = (
    "v6_firm_features",
    "v6_firm_rank",
    "v6_firm_source",
    "run_v6_firm",
    "v6_firm_gpu",
    "v6_map_audio",
    "v6_language_features",
    "v6_subesco_predict",
)
MODULES = (
    "adaptive_s2s/asr",
    "adaptive_s2s/causal_prosody",
    "adaptive_s2s/affect_runtime",
    "adaptive_s2s/streaming_affect",
    "adaptive_s2s/wider_affect",
    "inkling_duplex/speech",
)


def versions():
    for path, key in [
        (source.DESIGN, "source_sha256"),
        (DESIGN.with_name("firm_inputs.json"), "inputs_sha256"),
        (DESIGN.with_name("reply_plan.json"), "reply_plan_sha256"),
    ]:
        if ps.committed(path) != SPEC[key]:
            raise ValueError("Source design changed")
    paths = [
        DESIGN,
        *[Path("scripts", name + ".py") for name in FILES],
        *[Path("src", name + ".py") for name in MODULES],
    ]
    return {str(p): ps.committed(p) for p in paths}


def layout(rows):
    if rows != source.examples():
        raise ValueError("Unregistered synthesis order, speaker or words")
    return (
        np.arange(48).reshape(-1, 2)[:, ::-1].copy(),
        np.arange(48, 52).reshape(-1, 2)[:, ::-1].copy(),
        np.arange(52, 58),
    )


def words(text):
    if not isinstance(text, str) or "\x00" in text:
        raise ValueError("Expected recognized words or an empty transcript")
    return re.findall("[a-z0-9]+", text.casefold().replace("’", "").replace("'", ""))


def errors(ref, hyp):
    row = list(range(len(hyp) + 1))
    for i, word in enumerate(ref, 1):
        prior = row
        row = [i]
        for j, token in enumerate(hyp, 1):
            row.append(min(row[-1] + 1, prior[j] + 1, prior[j - 1] + (token != word)))
    return row[-1]


def fidelity(rows, hypotheses):
    train, val, plain = layout(rows)
    cfg = SPEC["asr"]
    if len(hypotheses) != len(rows):
        raise ValueError("Incomplete ASR evidence")
    ref = list(map(words, [r["text"] for r in rows]))
    hyp = list(map(words, hypotheses))
    cost = np.array([errors(a, b) for a, b in zip(ref, hyp, strict=True)])
    length = np.array(list(map(len, ref)))
    match = cost == 0

    def stats(ids):
        count = int(length[ids].sum())
        edits = int(cost[ids].sum())
        return {
            "n": len(ids),
            "words": count,
            "errors": edits,
            "wer": edits / count,
            "exact": int(match[ids].sum()),
        }

    pairs = np.vstack([train, val])
    both = int(match[pairs].all(1).sum())
    base = stats(np.arange(len(rows)))
    return base | {
        "slices": {
            name: stats(ids)
            for name, ids in zip(
                ["tentative", "firm", "override", "train", "val"],
                [pairs[:, 0], pairs[:, 1], plain, train.ravel(), val.ravel()],
                strict=True,
            )
        },
        "pairs_both_exact": both,
        "pairs_same_asr": sum(hyp[i] == hyp[j] for i, j in pairs),
        "pass": bool(base["wer"] <= cfg["max_wer"] and both >= cfg["min_pairs_both_exact"]),
    }, match


def signals():
    from scipy.signal import resample_poly

    from scripts import run_v6_firm as run

    seal = json.loads(run.SEAL.read_bytes())
    ps.committed(run.SEAL)
    folder, evidence = run.verified(seal["job"])
    if evidence != seal or seal["rate"] != 24000:
        raise ValueError("Mismatched synthesis records")
    result = []
    for n in range(seal["rows"]):
        wave = np.load(folder / run.gpu.wave_name(n), allow_pickle=False)
        result.append(resample_poly(wave, 2, 3).astype(np.float32))
    return result


def transcribe():
    from inkling_duplex.speech import WhisperWordRecognizer

    pins = versions()
    waves = signals()
    recognizer = WhisperWordRecognizer(model_name=SPEC["asr"]["model"], align_ctc=False)
    transcripts = [recognizer.transcribe(w) for w in waves]
    report, _ = fidelity(source.examples(), transcripts)
    path = ROOT / "recognized.json"
    ps.write_json(path, transcripts)
    ps.write_json(
        ASR,
        {
            "versions": pins,
            "source": ps.committed(DESIGN.with_name("firm_render.json")),
            "transcript_digest": ps.digest(path),
            "result": report,
        },
    )
    print(report)


def verified_matches():
    ps.committed(ASR)
    record = json.loads(ASR.read_bytes())
    path = ROOT / "recognized.json"
    if (
        record["versions"] != versions()
        or record["source"] != ps.committed(DESIGN.with_name("firm_render.json"))
        or ps.digest(path) != record["transcript_digest"]
    ):
        raise ValueError("Unsealed word retention check")
    report, mask = fidelity(source.examples(), json.loads(path.read_bytes()))
    if report != record["result"]:
        raise ValueError("Word retention changed")
    return mask


def basis(waves):
    if not waves or any(w.ndim != 1 or len(w) < 1280 or not np.isfinite(w).all() for w in waves):
        raise ValueError("Expected one or more finite 16 kHz mono waves")
    return audio.acoustics(
        [np.ascontiguousarray(w[: len(w) // 1280 * 1280], np.float32) for w in waves]
    )


def active(wave):
    frames = wave[: len(wave) // 1280 * 1280].reshape(-1, 320)
    rms = np.sqrt(np.mean(frames.astype(float) ** 2, axis=1))
    return (rms > 0) & (rms >= 0.08 * rms.max())


def contour(frames, activity):
    if (
        frames.ndim != 2
        or frames.shape[1] != 42
        or not len(frames)
        or len(frames) % 4
        or activity.shape != (len(frames),)
        or activity.dtype != np.bool_
        or not np.isfinite(frames).all()
    ):
        raise ValueError("Expected aligned activity and 20 ms acoustic frames")

    def difference(x):
        if len(x) < 2:
            return 0, 0
        size = (len(x) + 3) // 4
        last = x[-size:].mean()
        return last - x[:size].mean(), last - x[:-size].mean()

    voiced = frames[:, 36] > 0
    return np.array(
        [
            voiced.mean(),
            activity.mean(),
            *difference(frames[voiced, 33].astype(float)),
            *difference(frames[activity, 32].astype(float)),
            np.log(len(frames) // 4),
        ]
    )


def baselines(batch, waves):
    from scripts.v6_subesco_predict import summaries

    f, n = batch["frames"], batch["length"]
    low = summaries(f, n)
    groups = np.split(f, np.cumsum(n[:-1]) * 4)
    changes = np.stack([contour(x, active(w)) for x, w in zip(groups, waves, strict=True)])
    return {
        "duration": n[:, None].astype(float),
        "pitch_level_clock": low,
        "contour": np.column_stack((low, changes)),
        "causal42": audio.pool(f, n * 4),
    }


def representations(waves):
    import torch

    from scripts import v6_language_features as states

    batch = basis(waves)
    output = baselines(batch, waves)
    for arm, sha in ARMS.items():
        if ps.digest(states.checkpoint(arm)) != sha:
            raise ValueError("Encoder changed since registration")
        with torch.inference_mode():
            enc = states.model_fn(arm)
            bank = states.local_states(enc, batch["frames"], batch["length"] * 4)
            output[arm] = audio.pool(bank["states"].astype(np.float32), batch["length"])
            del enc, bank
    return output


def blocks(bank, arm):
    if arm not in NAMES[1:]:
        raise ValueError("Unexpected projection request")
    if arm.endswith("_contour"):
        return [bank[arm.removesuffix("_contour")], bank["contour"]]
    return [bank[arm.removesuffix("_randomized")]]


def train_heads(bank):
    positions = layout(source.examples())[0]
    if set(bank) != {*ARMS, "pitch_level_clock", "duration", "contour", "causal42"} or any(
        len(v) != 58 for v in bank.values()
    ):
        raise ValueError("Expected the complete registered source feature bank")
    return {
        arm: fit(
            [x[:48] for x in blocks(bank, arm)], positions, randomized=arm == "wide_randomized"
        )
        for arm in NAMES[1:]
    }


def predict(bank, states):
    if set(states) != set(NAMES[1:]) or len({len(x) for x in bank.values()}) != 1:
        raise ValueError("Incomplete projection inventory")
    return np.column_stack(
        [
            np.zeros(len(bank["duration"])),
            *[apply(blocks(bank, arm), states[arm]) for arm in NAMES[1:]],
        ]
    )


def flattened(heads):
    return {arm + "__" + k: v for arm, head in heads.items() for k, v in head.items()}


def heads_record():
    from scripts.v6_prosem_audio import publish

    verified_matches()
    bank = representations(signals())
    first = publish(TRAIN, bank)
    heads = train_heads(bank)
    second = publish(MODELS, flattened(heads))
    record = {
        "versions": versions(),
        "asr": ps.committed(ASR),
        "source_bank": first,
        "heads": second,
        "features": {k: list(v.shape) for k, v in bank.items()},
        "order": NAMES,
    }
    ps.write_json(HEADS, record)
    print(record["features"])


def verified_heads():
    mask = verified_matches()
    ps.committed(HEADS)
    record = json.loads(HEADS.read_bytes())
    if (
        record["versions"] != versions()
        or record["asr"] != ps.committed(ASR)
        or ps.digest(TRAIN) != record["source_bank"]
        or ps.digest(MODELS) != record["heads"]
        or record["order"] != NAMES
    ):
        raise ValueError("Changed projection weights or source inputs")
    with np.load(TRAIN, allow_pickle=False) as f:
        bank = dict(f)
    if {k: list(v.shape) for k, v in bank.items()} != record["features"]:
        raise ValueError("Unexpected source feature shapes")
    heads = train_heads(bank)
    expected = flattened(heads)
    with np.load(MODELS, allow_pickle=False) as saved:
        if set(saved) != set(expected) or any(
            not np.allclose(saved[k], v, rtol=1e-10, atol=1e-10) for k, v in expected.items()
        ):
            raise ValueError("Synthetic-only fit did not reproduce")
        fitted = {arm: {k: saved[arm + "__" + k] for k in values} for arm, values in heads.items()}
    return mask, bank, fitted


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["words", "fit", "verify"])
    args = parser.parse_args()
    if args.phase == "words":
        transcribe()
    else:
        import torch

        torch.set_num_threads(1)
        if args.phase == "fit":
            heads_record()
        else:
            print("verified", len(verified_heads()[2]))
