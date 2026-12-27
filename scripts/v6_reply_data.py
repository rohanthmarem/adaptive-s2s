from functools import partial
from pathlib import Path

import numpy as np

from scripts import v6_map_audio as frames
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_prosem_qwen_data as qd
from scripts import v6_prosem_slots as slots
from scripts import v6_reply_corpus as corpus
from scripts.v6_translate_data import right_pad

PLAN = corpus.PLAN
FROZEN = PLAN["frozen"]
LIMITS = PLAN["training"]
FIXED = PLAN["inputs"]["fixed_slots"]
ENCODERS = PLAN["widths"]
FILES = (
    "scripts/v6_reply_corpus.py",
    "scripts/v6_reply_data.py",
    "scripts/v6_transfer_data.py",
    "scripts/v6_continuous_data.py",
    "scripts/v6_width_transfer.py",
    "scripts/v6_prosem.py",
    "scripts/v6_prosem_audio.py",
    "scripts/v6_prosem_qwen_data.py",
    "scripts/v6_translate_data.py",
    "src/adaptive_s2s/audio_hnet.py",
    "src/adaptive_s2s/affect_runtime.py",
    "src/inkling_duplex/qwen_audio_runtime.py",
    "src/inkling_duplex/qwen_audio_bridge.py",
)


def dependencies():
    return {file: ps.committed(Path(file)) for file in FILES} | slots.dependencies()


def load_clip(path):
    import soundfile as sf

    wave, rate = sf.read(path, dtype="float32")
    usable = len(wave) // 1280 * 1280
    if rate != 16000 or wave.ndim != 1 or not usable or not np.isfinite(wave).all():
        raise ValueError("Expected finite 16 kHz mono speech")
    return wave[:usable]


def pack(h, batch):
    import torch

    from adaptive_s2s.audio_hnet import UniformTickChunker

    lengths = torch.as_tensor(batch["length"])
    if lengths.ndim != 1 or not len(lengths) or min(lengths) < 1 or sum(lengths) != len(h):
        raise ValueError("Invalid tick counts")

    def pad(x):
        blocks = torch.as_tensor(x).split(lengths.tolist())
        return torch.nn.utils.rnn.pad_sequence(blocks, batch_first=True)

    valid = torch.arange(int(lengths.max()))[None, :] < lengths[:, None]
    features, mask = UniformTickChunker(h.shape[1], stride=4).pack(
        pad(h), valid, pad(batch["energy"]), pad(batch["quality"])
    )
    if not torch.equal(mask.sum(1), (lengths + 3) // 4):
        raise ValueError("Incomplete final audio group")
    return features.numpy()


def equal_time(h, lengths):
    from adaptive_s2s.utterance_tokens import equal_time_slots

    features = np.zeros((len(lengths), FIXED, h.shape[-1] + 4), np.float32)
    features[:, :, :-4] = equal_time_slots(h, lengths, FIXED)
    features[:, :, -4] = np.arange(1, FIXED + 1) / FIXED
    features[:, :, -3] = 1 / FIXED
    return features


def language(panel, counts, render, encode, stop, held):
    rows = panel["clips"]
    output = {}
    for kind, totals in (
        ("text", [0] * len(rows)),
        ("audio", counts),
        ("fixed_audio", [FIXED] * len(rows)),
    ):
        prompts = []
        for row, count in zip(rows, totals, strict=True):
            ids = render(
                system_prompt=row["system_prompt"],
                history=row["history"],
                user_text=row["script_text"],
                num_audio_tokens=int(count),
            )
            if ids.count(FROZEN["audio_start_pad_end"][1]) != count:
                raise ValueError("Acoustic prefix length mismatch")
            prompts.append(ids)
        output[kind] = right_pad(prompts, LIMITS["max_prompt"])
    choices = panel["choices"]
    forbidden = {FROZEN["pad"], stop, *FROZEN["audio_start_pad_end"]}
    tokens = {s: list(encode(s)) for options in choices.values() for s in options}
    if any(not seq or forbidden.intersection(seq) for seq in tokens.values()) or len(
        set(map(tuple, tokens.values()))
    ) != len(tokens):
        raise ValueError("Reserved tokens or ambiguous targets")
    if held:
        count = len(next(iter(choices.values())))
        if any(len(v) != count for v in choices.values()):
            raise ValueError("Unequal held candidate counts")
        flat = [tokens[s] + [stop] for r in rows for s in choices[r["script_id"]]]
        output["candidates"] = right_pad(flat, LIMITS["max_reply"]).reshape(len(rows), count, -1)
    else:
        output["target"] = right_pad(
            [tokens[r["target_reply"]] + [stop] for r in rows], LIMITS["max_reply"]
        )
        output["pairs"] = np.array(panel["pairs"], np.int64)
    return output


def tokenizer():
    from transformers import AutoTokenizer

    from inkling_duplex.qwen_audio_bridge import resolve_audio_token_ids
    from inkling_duplex.qwen_audio_runtime import render_audio_prompt

    qd.vocabulary_pins()
    vocab = AutoTokenizer.from_pretrained(qd.TOKENIZER, local_files_only=True)
    markers = resolve_audio_token_ids(vocab)
    stops = [vocab.convert_tokens_to_ids(tag) for tag in PLAN["decoding"]["stopping"]]
    if (
        list(markers) != FROZEN["audio_start_pad_end"]
        or FROZEN["pad"] != vocab.pad_token_id
        or None in stops
        or len(set(stops)) != 2
    ):
        raise ValueError("Changed language or audio tokens")
    return (
        partial(render_audio_prompt, vocab, audio_ids=markers),
        partial(vocab.encode, add_special_tokens=False),
        stops,
    )


def store(split, name, arrays):
    path = corpus.ROOT / "inputs" / f"{split}_{name}.npz"
    sha = audio.publish(path, arrays)
    if path.stat().st_size > 40_000_000:
        raise ValueError("Unexpectedly large audio prefix array")
    return {"file": path.name, "sha": sha, "shape": {k: list(x.shape) for k, x in arrays.items()}}


def basis(clips):
    import hashlib

    signals = []
    hashes = []
    for row in clips:
        path = Path(row["audio_path"])
        wave = load_clip(path)
        signals.append(wave)
        hashes.append(hashlib.sha256(wave.tobytes()).hexdigest())
    lengths = np.array([len(x) // 1280 for x in signals], np.int64)
    features = frames.acoustics(signals)
    if not np.array_equal(lengths, features["length"]):
        raise ValueError("Incomplete waveform frames")
    return features, hashes


def prepare():
    import torch

    from scripts.v6_detroit_cache import restore

    torch.set_num_threads(1)
    parts = corpus.panels()
    render, encode, stops = tokenizer()
    record = {
        "inputs": {},
        "dependencies": dependencies(),
        "stops": stops,
        "encoders": {},
        "tokenizer": qd.vocabulary_pins(),
        "folds": ps.digest(corpus.META),
    }
    seen = set()
    bases = {}
    for split, panel in parts.items():
        batch, hashes = basis(panel["clips"])
        if len(set(hashes)) != len(hashes) or seen.intersection(hashes):
            raise ValueError("Duplicate waveform")
        seen.update(hashes)
        counts = (batch["length"] + 3) // 4
        prompts = language(panel, counts, render, encode, stops[0], split == "test")
        bases[split] = batch
        record["inputs"][split] = {
            "order": corpus.fingerprint(panel),
            "pcm_order": corpus.fingerprint(hashes),
            "data": {"language": store(split, "language", prompts)},
            "total_ticks": int(batch["length"].sum()),
            "slots": int(counts.sum()),
        }
        print(split, prompts["audio"].shape, counts.min(), counts.max(), flush=True)
    for key, width in ENCODERS.items():
        model, record["encoders"][key] = restore(key)
        for split, batch in bases.items():
            h = frames.encode(model, batch, width)
            values = pack(h, batch)
            dest = record["inputs"][split]["data"]
            dest[key] = store(split, key, {key: values})
            if key == "small":
                dest["fixed"] = store(split, "fixed", {"fixed": equal_time(h, batch["length"])})
            print(key, split, values.shape, flush=True)
        del model
    if record["dependencies"] != dependencies():
        raise ValueError("Changed reply data code")
    corpus.seal("inputs", record)


if __name__ == "__main__":
    prepare()
