from __future__ import annotations

import hashlib
import io
import math
import os
import struct
import time
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import policy_hvb_data as data
from scripts import policy_spokenwoz as files


AUDIO = data.PLAN["audio"]
EXEC = data.PLAN["execution"]
SUFFIX = 20480
CHUNK = EXEC["chunks"]
WIDTH = {"small": 660, "large": 8192}
TICK = 1280


class InvalidAudio(ValueError):
    pass


def suffix(blob, duration):
    if not isinstance(blob, bytes) or not 44 <= len(blob) <= 32 << 20:
        raise InvalidAudio("audio_size")
    try:
        with wave.open(io.BytesIO(blob), "rb") as wav:
            n = wav.getnframes()
            if (wav.getnchannels() != 1 or wav.getframerate() != 16000 or wav.getsampwidth() != 2
                    or wav.getcomptype() != "NONE"):
                raise InvalidAudio("audio_format")
            if not n or abs(16 * duration - n) > 320:
                raise InvalidAudio("audio_duration")
            raw = wav.readframes(n)
            if len(raw) != 2 * n:
                raise InvalidAudio("short_pcm")
    except (wave.Error, EOFError, struct.error) as exc:
        raise InvalidAudio("audio_container") from exc
    return raw[-2 * SUFFIX:], data.digest(raw)


def pad(blob):
    if not 2 <= len(blob) <= 2 * SUFFIX or len(blob) % 2:
        raise ValueError("Invalid suffix size")
    samples = np.frombuffer(blob, dtype="<i2")
    x = np.zeros(math.ceil(len(samples) / TICK) * TICK, np.float32)
    x[:len(samples)] = samples.astype(np.float32) * (1.0 / 32768)
    return x


def seal(path, blob, verify):
    if verify or path.exists():
        files.checked(path, data.digest(blob), len(blob))
    else:
        files.publish(path, blob)


def pcm_path(work, block):
    if block["side"] not in data.SIDES or type(block["index"]) is not int or block["index"] < 0:
        raise ValueError("Bad suffix address")
    return work / "pcm" / block["side"] / f'{block["index"]:04d}.pcm'


def write_block(work, side, index, pcms, verify):
    if not 1 <= len(pcms) <= CHUNK or any(not 2 <= len(x) <= SUFFIX * 2 or len(x) % 2 for x in pcms):
        raise ValueError("Invalid batch shape")
    blob = b"".join(pcms)
    block = {"side": side, "index": index, "sizes": [len(x) for x in pcms], "sha256": data.digest(blob)}
    seal(pcm_path(work, block), blob, verify)
    return block


def read_block(work, block):
    raw = files.checked(pcm_path(work, block), block["sha256"], CHUNK * 2 * SUFFIX)
    offset, pcms = 0, []
    for count in block["sizes"]:
        if type(count) is not int or count % 2 or not 2 <= count <= SUFFIX * 2:
            raise ValueError("Invalid suffix")
        pcms.append(raw[offset:offset + count])
        offset += count
    if offset != len(raw) or not 1 <= len(pcms) <= CHUNK:
        raise ValueError("Changed suffix layout")
    return pcms


def weights(basename, check, mmap=True):
    import torch

    matches = [(Path(name), sha) for name, sha in AUDIO["weights"].items() if Path(name).name == basename]
    (path, expected), = matches
    before = files.local(path).stat()
    if not path.is_file() or before.st_size > 1261990257:
        raise ValueError("Unexpected checkpoint")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while part := stream.read(1 << 20):
            h.update(part)
            check()
    if h.hexdigest() != expected:
        raise ValueError("Checkpoint mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    after = files.local(path).stat()
    if (not os.path.samestat(before, after) or before.st_mtime_ns != after.st_mtime_ns
            or before.st_ctime_ns != after.st_ctime_ns or before.st_size != after.st_size):
        raise ValueError("Checkpoint moved")
    check(True)
    return state


def small_encoder(check):
    import torch
    from adaptive_s2s.causal_prosody import extract_causal_frames
    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
    from scripts.v6_perceived_strength_features import _describe

    payload = weights("encoder.pt", check)
    cfg = EncoderConfig(**payload["config"])
    if (cfg.width, cfg.features) != (320, 42):
        raise ValueError("Unexpected acoustic representation")
    net = StreamingAffect(cfg)
    net.load_state_dict(payload["weights"], strict=True)
    net.eval().requires_grad_(False)
    check(True)

    @torch.inference_mode()
    def encode(pcms, monitor):
        values = []
        for pcm in pcms:
            state = None
            frames = []
            for chunk in pad(pcm).reshape(-1, TICK):
                x, _, state = extract_causal_frames(chunk, state)
                if x.shape != (4, 42):
                    raise ValueError("Invalid prosody")
                frames.append(x)
            active = np.concatenate(frames)
            prosody = _describe(active.astype(np.float16), None, ("ordered",))[0]
            states = net.encode(torch.from_numpy(active)[None])[0][0]
            values.append(np.concatenate([prosody, pool(states)]))
            monitor()
        return np.asarray(values, dtype="<f4")

    return encode


def pool(states):
    import torch

    if states.ndim != 2 or not states.shape[0]:
        raise ValueError("Invalid state pool")
    return torch.cat([states.mean(0), states.std(0, correction=0)]).numpy()


def large_encoder(check):
    import torch
    from adaptive_s2s import gated_wave
    from adaptive_s2s.causal_frontend import CausalSpeechStem

    state = weights("pytorch_model.bin", check)
    stem = CausalSpeechStem()
    stem.projection = torch.nn.Identity()
    for i, (conv, norm) in enumerate(zip(stem.convs, stem.norms, strict=True)):
        for module, name in ((conv, "conv"), (norm, "layer_norm")):
            prefix = f"feature_extractor.conv_layers.{i}.{name}."
            params = {key: state[prefix + key] for key in module.state_dict()}
            if any(x.dtype != torch.float32 or not x.isfinite().all() for x in params.values()):
                raise ValueError("Invalid stem parameters")
            module.load_state_dict(params, strict=True)
    stem.eval().requires_grad_(False)
    check(True)
    model = gated_wave.convert(gated_wave.GatedContext.from_ssl(state))
    check(True)
    with torch.no_grad():
        gated_wave.load_adaptation(model, weights("adapter.pt", check, False))
        context = gated_wave.merge(model)
    check(True)
    if not context.causal or context.shape.taps != (4, 8, 12, 16) or context.shape.width != 1024:
        raise ValueError("Unexpected frozen listener")

    @torch.inference_mode()
    def encode(pcms, monitor):
        groups = defaultdict(list)
        for i, pcm in enumerate(pcms):
            x = pad(pcm)
            groups[len(x)].append((i, x))
        result = np.empty((len(pcms), WIDTH["large"]), dtype="<f4")
        for size, group in sorted(groups.items()):
            for j in range(0, len(group), 6):
                entries = group[j:j + 6]
                audio = torch.from_numpy(np.stack([x for _, x in entries]))
                lengths = torch.full((len(entries),), size // 320, dtype=torch.int64)
                latent = stem.features(audio)[0].half().float()
                monitor()
                taps = context(latent, lengths)
                if len(taps) != 4 or any(tuple(t.shape) != (len(entries), size // 320, 1024) for t in taps):
                    raise ValueError("Bad acoustic tap")
                for k, (index, _) in enumerate(entries):
                    result[index] = np.concatenate([pool(t[k]) for t in taps])
                monitor(True)
        return result

    return encode


def listener(name, check):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(95017)
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise RuntimeError("Thread cap")
    return {"small": small_encoder, "large": large_encoder}[name](check)


def feature_path(work, name, index):
    return work / "features" / name / f"{index:04d}.bin"


def feature_bytes(work, name, block, encode, check):
    y = encode(read_block(work, block), check)
    if (y.shape != (len(block["sizes"]), WIDTH[name]) or y.dtype != np.dtype("<f4")
            or not np.isfinite(y).all()):
        raise ValueError("Invalid listener feature")
    return y.tobytes(order="C")


def header(name, bound, index, block, previous, payload):
    return {
        "stage": name, "binding": bound, "index": index, "block": data.key(block),
        "previous": previous, "values": data.digest(payload), "width": WIDTH[name],
        "rows": len(block["sizes"]),
    }


def read_feature(work, name, bound, i, block, previous):
    length = 4 * len(block["sizes"]) * WIDTH[name]
    raw = files.read(feature_path(work, name, i), 2048 + length)
    meta, _, y = raw.partition(b"\n")
    expected = header(name, bound, i, block, previous, y)
    if len(y) != length or data.canonical(expected) != meta + b"\n":
        raise ValueError("Corrupted or reordered feature block")
    values = np.frombuffer(y, dtype="<f4").reshape(-1, WIDTH[name])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite listener states")
    return data.digest(raw), values


def audit_indices(blocks):
    indices = set()
    for side in data.SIDES:
        found = [i for i, block in enumerate(blocks) if block["side"] == side]
        if found:
            indices.update((found[0], found[len(found) // 2], found[-1]))
    return indices


def prefix(work, name, bound, blocks, check, audit=(), encode=None, collect=False):
    root = files.local(work / "features" / name)
    present = set(root.iterdir()) if root.exists() else set()
    n = len(present)
    if n > len(blocks) or present != {feature_path(work, name, i) for i in range(n)}:
        raise ValueError("Feature prefix has gaps")
    chain, values = bound, defaultdict(list)
    for i, block in enumerate(blocks[:n]):
        chain, y = read_feature(work, name, bound, i, block, chain)
        if i in audit and feature_bytes(work, name, block, encode, check) != y.tobytes():
            raise ValueError("Fresh listener replay differs")
        if collect:
            values[block["side"]].append(y)
        check()
    return n, chain, values


def capture(context, blocks, encode):
    work, name, bound = context.work, context.stage, context.bound
    budget = context.budget
    existing = work / "features" / name
    resume = len(list(files.local(existing).iterdir())) if existing.exists() else 0
    start, chain, _ = prefix(work, name, bound, blocks, budget.check, {resume - 1}, encode)
    if start != resume:
        raise ValueError("Changing feature directory")
    times = []
    count = start
    projection = 0
    first_projection = None
    while count < len(blocks):
        if (context.limit is not None and count - start >= context.limit) or budget.remaining() < max(times or [1]) * 1.8 + 2:
            break
        block = blocks[count]
        before = time.monotonic()
        y = feature_bytes(work, name, block, encode, budget.check)
        meta = header(name, bound, count, block, chain, y)
        raw = data.canonical(meta) + y
        files.publish(feature_path(work, name, count), raw)
        chain = data.digest(raw)
        count += 1
        times.append(time.monotonic() - before)
        cumulative = budget.check(True)["cumulative"]
        projection = round(sum(times) / len(times) * (len(blocks) - count + len(audit_indices(blocks))), 3)
        if len(times) == 1:
            first_projection = projection
            if projection >= EXEC["seconds"] - cumulative:
                return {"blocked": ["projected_time"], "projected_seconds": projection, "complete": count}
    if count < len(blocks):
        return {
            "paused": True, "complete": count, "total": len(blocks), "new": count - start,
            "estimated_remaining_seconds": projection, "prefix_sha256": chain,
        }
    return {
        "features_sha256": chain, "rows": sum(len(b["sizes"]) for b in blocks), "blocks": count,
        "resumed_blocks": start, "resume_last_verified": bool(start),
        "first_projection_last_window_seconds": first_projection,
        "width": WIDTH[name], "weights": {Path(k).name: v for k, v in AUDIO["weights"].items()
                                        if (Path(k).name == "encoder.pt") == (name == "small")},
    }


def validated(context, name, blocks, collect, encode=None):
    original = context.records[name]
    audit = audit_indices(blocks) if encode is not None else set()
    n, chain, rows = prefix(
        context.work, name, original["binding"], blocks, context.budget.check, audit, encode, collect,
    )
    if (n != len(blocks) or n != original["result"]["blocks"]
            or chain != original["result"]["features_sha256"]
            or sum(len(b["sizes"]) for b in blocks) != original["result"]["rows"]):
        raise ValueError("Unsealed feature product")
    return rows


def verify(context, blocks, encode):
    name = context.stage.removeprefix("verify-")
    validated(context, name, blocks, False, encode)
    return {
        "verified": True, "features_sha256": context.result(name)["features_sha256"],
        "blocks_recomputed": len(audit_indices(blocks)), "blocks_rehashed": len(blocks),
    }


def arrays(context, blocks, sides):
    values = {side: {} for side in sides}
    for name in WIDTH:
        grouped = validated(context, name, blocks, True)
        for side in sides:
            values[side][name] = np.concatenate(grouped[side])
    return values
