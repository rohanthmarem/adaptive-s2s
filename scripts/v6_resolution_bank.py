import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from scripts import run_v6_resolution as job
from scripts import v6_language_features as language
from scripts import v6_resolution_aesdd as speech
from scripts import v6_resolution_seal as seal
from scripts.v6_cache import cached, digest, save
from scripts.v6_rav_ratings_data import committed


def arms():
    p = json.loads(job.PLAN.read_bytes())["evaluation"]
    return [*p["controls"], *p["models"]]


def bank_path(arm):
    if arm not in arms():
        raise ValueError("Unknown representation")
    return speech.ROOT / "features" / (arm + ".npz")


def experiment(arm):
    protocol = job.design()
    p = protocol["evaluation"]
    header = committed(speech.PANEL)
    locked = committed(job.LOCK)
    info = {
        "panel": digest(speech.PANEL),
        "models": digest(job.LOCK),
        "source": digest(Path(__file__)),
        "extractor": digest(Path(language.__file__)),
        "arm": arm,
        "plan": digest(job.PLAN),
        "order": header["identities"],
        "frontend": digest(Path("src/adaptive_s2s/causal_prosody.py")),
    }
    if arm in p["models"]:
        fitted = "ordered" if arm == "reversed" else arm
        info["checkpoint"] = locked["outputs"][fitted]["file"]
        info["detail"] = digest(Path("src/adaptive_s2s/resolution.py"))
        info["report"] = digest(Path(seal.__file__))
    elif arm in p["controls"]:
        path = language.checkpoint(arm)
        if path is not None:
            actual = digest(path)
            if arm in ("emotion2vec_base", "guided_medium232"):
                expected = language.data.SPEC["models"][arm]
            else:
                expected = committed(job.PLAN.with_name(f"release_{arm}_dev.json"))["weights"]
            if expected != actual:
                raise ValueError("Changed baseline weights")
            info["checkpoint"] = actual
            if arm == "emotion2vec_base":
                info["config"] = digest(path.with_name("config.yaml"))
                info["loader"] = digest(Path("scripts/e2v_features.py"))
            else:
                info["runtime"] = digest(Path("src/adaptive_s2s/affect_runtime.py"))
    else:
        raise ValueError("Undeclared network")
    if arm != "causal42":
        info["raw"] = digest(verified("causal42"))
    return info


def verified(arm):
    path = bank_path(arm)
    if not cached(path, experiment(arm)):
        raise ValueError(f"Missing or stale {arm} representation")
    return path


def keys():
    with np.load(verified("causal42"), allow_pickle=False) as data:
        return [r.tobytes().hex() for r in data["wave_ids"]]


def causal(model, frames, lengths, condition):
    if (
        lengths.ndim != 1
        or min(lengths) < 4
        or np.any(lengths % 4)
        or lengths.sum() != len(frames)
        or model.training
    ):
        raise ValueError("Unaligned causal frames or unfrozen model")
    split = torch.from_numpy(frames).split(lengths.tolist())
    bank = language.Bank(lengths // 4, model.detail.cfg.hidden)
    maximum = 0.0
    for group in np.array_split(np.argsort(lengths, kind="stable"), (len(lengths) + 11) // 12):
        x = pad_sequence([split[i] for i in group], batch_first=True).float()
        h = model.encode(x, condition=condition)[0]
        state = None
        at = 0
        streamed = []
        for ticks in itertools.cycle((1, 2, 3, 5, 11)):
            chunk = x[:, at : at + 4 * ticks]
            z, state = model.encode(chunk, state, condition=condition)
            streamed.append(z)
            at += chunk.shape[1]
            if at >= x.shape[1]:
                break
        y = torch.cat(streamed, 1)
        if y.shape != h.shape or not torch.isfinite(y).all():
            raise ValueError("Changed temporal grid")
        maximum = max(maximum, (y - h).abs().max().item())
        if maximum > 0.00015:
            raise ValueError(f"Chunked model mismatch: {maximum:.7g}")
        bank.add(group, h.float().numpy())
    return bank.finish(), {
        "clips": len(lengths),
        "ticks": int(lengths.sum() // 4),
        "max_abs": maximum,
    }


def calculate(arm):
    if arm in ("causal42", "emotion2vec_base"):
        waves, hashes = speech.audio()
        if arm == "causal42":
            result = language.acoustics(waves)
            result["wave_ids"] = np.stack(
                [np.frombuffer(bytes.fromhex(k), dtype="u1") for k in hashes]
            )
            return result
        if hashes != keys():
            raise ValueError("Teacher inputs diverged from causal input")
        return language.teacher_states(language.model_fn(arm), waves)
    with np.load(verified("causal42"), allow_pickle=False) as raw:
        x, n = raw["states"], raw["lengths"]
    if arm in job.design()["evaluation"]["models"]:
        result, proof = causal(seal.load_encoder(arm), x, n, arm)
        result["parity"] = np.array([proof[k] for k in ("clips", "ticks", "max_abs")])
        return result
    return language.local_states(language.model_fn(arm), x, n)


def run(arm):
    seal.sealed()
    header = speech.verified()
    info = experiment(arm)
    output = bank_path(arm)
    start = time.monotonic()
    if not cached(output, info):
        with torch.inference_mode():
            bank = calculate(arm)
        if len(bank["lengths"]) != len(header) or int(sum(bank["lengths"])) != len(bank["states"]):
            raise ValueError("Missing outputs")
        save(output, info, bank)
    with np.load(verified(arm), allow_pickle=False) as d:
        print(
            arm,
            len(d["lengths"]),
            d["states"].shape,
            round(time.monotonic() - start, 2),
            d["parity"].tolist() if "parity" in d else None,
            flush=True,
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=arms())
    run(parser.parse_args().arm)
