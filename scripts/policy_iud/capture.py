import hashlib
import io
import wave

import numpy as np

from policy_iud import ROOT, read, save, sha, stamp
from policy_iud.audio import AUDIO, inspect
from policy_iud.blocks import collect, completed, panel, read_block
from policy_iud.protocol import ASSETS, CHUNK, GAMMA, LOCK, OUT, whisper_path


def mono(record):
    from inkling_duplex.speech import to_rate

    raw = (AUDIO / (record["id"] + ".wav")).read_bytes()
    if {"id": record["id"]} | inspect(raw) != record:
        raise ValueError("Changed wave data")
    with wave.open(io.BytesIO(raw)) as stream:
        channels = stream.getnchannels()
        data = np.frombuffer(stream.readframes(record["frames"]), dtype="<i2")
    audio = to_rate(data.reshape(-1, channels).astype(np.float32) / 32768., 48000, 16000)
    if (
        audio.ndim != 1 or audio.dtype != np.float32 or abs(len(audio) - record["frames"] / 3) > 1
        or not np.isfinite(audio).all() or not audio.any()
    ):
        raise ValueError("Invalid resample")
    return audio, hashlib.sha256(audio.astype("<f4", copy=False).tobytes()).hexdigest()


def segment(data, lengths, step=1):
    if (
        data.ndim != 2 or lengths.ndim != 1 or len(data) != int(lengths.sum()) * step
        or lengths.dtype.kind not in "iu" or not (lengths > 0).all() or not np.isfinite(data).all()
    ):
        raise ValueError("Invalid tick sequence")
    return np.split(data, np.cumsum(lengths[:-1]) * step)


def verify_mono():
    hashes = []
    for i, batch in enumerate(panel()):
        with read_block("v5", i, batch) as source:
            hashes.extend(source["digest"].tolist())
    if len(hashes) != len(set(hashes)) or len(hashes) != 1540:
        raise ValueError("Repeated mono capture")
    return stamp(hashes)


def backbone(stage):
    if stage == "v5":
        from adaptive_s2s.causal_prosody import load_causal_student

        return load_causal_student(ROOT / ASSETS[stage])[0].eval()
    from adaptive_s2s.affect_runtime import AffectRuntime

    runtime = AffectRuntime.load(GAMMA if stage == "gamma" else ROOT / ASSETS[stage])
    if runtime.stem is not None or runtime.model.cfg.features != 42:
        raise ValueError("Expected the same 42 channel front end")
    return runtime.model.eval()


def acoustic(stage):
    import torch
    from adaptive_s2s.causal_prosody import extract_causal_frames

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if stage != "v5":
        completed("v5")
    encoder = backbone(stage)

    def compute(i, batch):
        arrays = {}
        if stage == "v5":
            frames, digests, sizes = [], [], []
            for record in batch:
                audio, checksum = mono(record)
                x, _, _ = extract_causal_frames(audio)
                ticks = len(audio) // 1280
                if x.shape != (len(audio) // 320, 42) or ticks <= 0:
                    raise ValueError("Changed frame width or hop")
                frames.append(x[:4 * ticks])
                sizes.append(len(audio))
                digests.append(checksum)
            arrays.update(front=np.vstack(frames), samples=np.asarray(sizes), digest=np.asarray(digests))
            lengths = np.asarray(sizes) // 1280
        else:
            with read_block("v5", i, batch) as source:
                lengths = source["ticks"]
                frames = segment(source["front"], lengths, 4)
        states = []
        for x, n in zip(frames, lengths, strict=True):
            tensor = torch.from_numpy(x).float()[None]
            h = encoder.encode_ticks(tensor) if stage == "v5" else encoder.encode(tensor)[0]
            if h.ndim != 3 or tuple(h.shape[:2]) != (1, n) or not h.isfinite().all():
                raise ValueError("Unexpected frozen state")
            states.append(h[0].cpu().numpy())
        return arrays | {"ticks": lengths, "hidden": np.vstack(states)}

    with torch.inference_mode():
        collect(stage, compute)
    if stage == "v5":
        print("mono", verify_mono())


def recognizer():
    from faster_whisper.utils import _MODELS
    from adaptive_s2s.asr import cached_model_path
    from inkling_duplex.speech import WhisperWordRecognizer

    spec = read(LOCK)["models"]["asr"]
    name = spec["model_name"]
    if cached_model_path(_MODELS[name]) != str(whisper_path(spec)):
        raise ValueError("Whisper revision changed")
    model = WhisperWordRecognizer(name, align_ctc=False)
    if (model.asr.device, model.asr.compute_type) != (spec["device"], spec["compute_type"]):
        raise ValueError("Whisper execution changed")
    return model


def speech():
    from inkling_duplex.speech import recognize_speech

    completed("v5")
    verify_mono()
    model = recognizer()
    lock = sha(LOCK)

    def compute(i, batch):
        heard = []
        with read_block("v5", i, batch) as source:
            digests = source["digest"]
        for j, (record, expected) in enumerate(zip(batch, digests, strict=True)):
            path = OUT / "heard" / f"{i * CHUNK + j:04}.json"
            signature = stamp([lock, record["id"], str(expected)])
            if not path.exists():
                audio, checksum = mono(record)
                if checksum != expected:
                    raise ValueError("ASR input differs from encoder input")
                observed = recognize_speech(model, audio, numeric_spacing=False)
                save(path, {"recording": signature, "transcript": observed.text})
            row = read(path)
            if row["recording"] != signature or not isinstance(row["transcript"], str):
                raise ValueError("Wrong ASR capture")
            heard.append(row["transcript"])
        return {"text": np.asarray(heard), "digest": digests}

    collect("asr", compute)
