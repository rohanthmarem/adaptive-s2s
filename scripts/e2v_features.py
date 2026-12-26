import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import yaml
from train_causal_v4 import _load_audio_16k
from train_v5_ranking import AMI_ROOT, SBC_ROOT, _load_slice

ROOT = Path("out/e2v_study")
CACHE = Path("out/causal_prosody_v4/cache")
V4 = CACHE.parent / "student.pt"
V5 = Path("out/causal_prosody_v5_rank/student.pt")
LABELS = Path("experiments/ranking/astra_ami_sbc_rankings.json")
REVISION = "0c9a3152734f9d7a7a05b4ee6bfb3c109d288664"
WEIGHTS = "4f14ddf7ba394bcafdd4bff6ae0f24ab2e4134260d4dd42c58ea791a201b02dd"
CONFIG = "844e4728d4ca9ab355a2f77b905c7a2e74fe21ed3294444e88d1e52fd874f4ef"
FOLDS = {-1: "test", 4: "validation", **dict.fromkeys(range(4), "train")}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_splits(rows, key):
    owners = {}
    for row in rows:
        identity = row["corpus"], row[key]
        if owners.setdefault(identity, row["split"]) != row["split"]:
            raise ValueError(f"Overlapping splits for {identity}")


def datasets():
    clips = json.loads((CACHE / "affect_meta.json").read_text())
    for row in clips:
        row["split"] = FOLDS[row["fold"]]
    pairs = json.loads(LABELS.read_text())["pairs"]
    for rows, key in [(clips, "id"), (pairs, "pair_id")]:
        check_splits(rows, "speaker")
        assert len({row[key] for row in rows}) == len(rows)
    check_splits(pairs, "meeting")
    turns = sorted({(p["corpus"], p["meeting"], *span) for p in pairs for span in p["spans"]})
    return clips, pairs, turns


def read_turn(key):
    corpus, meeting, start, end = key
    path = (
        AMI_ROOT / "audio" / f"{meeting}.Mix-Headset.wav"
        if corpus == "ami"
        else SBC_ROOT / "audio" / f"{meeting}.wav"
    )
    assert sf.info(path).samplerate == 16000
    x = _load_slice(*key)
    assert len(x) == round((end - start) * 16000), key
    return x


def load_teacher(device):
    from funasr.models.emotion2vec.model import Emotion2vec

    path = ROOT / "emotion2vec_base.pt"
    assert path.stat().st_size == 1125606009 and digest(path) == WEIGHTS
    assert digest(ROOT / "config.yaml") == CONFIG
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    cfg["model_conf"]["norm_eps"] = float(cfg["model_conf"]["norm_eps"])
    model = Emotion2vec(**cfg)
    model.load_state_dict(torch.load(path, mmap=True, map_location="cpu", weights_only=True)["model"])
    return model.requires_grad_(False).eval().to(device)


def audio_frames(wave):
    return 1 + (len(wave) - 400) // 320


@torch.inference_mode()
def extract(model, keys, read, name):
    device = next(model.parameters()).device
    groups = defaultdict(list)
    hashes = []
    for i, key in enumerate(keys):
        wav = read(key)
        hashes.append(hashlib.sha256(wav).hexdigest())
        groups[audio_frames(wav)].append(i)
    path = ROOT / f"{name}.npz"
    ids = np.array([json.dumps(k) for k in keys])
    output = np.full((len(keys), 768), np.nan, dtype=np.float32)
    errors = []
    if path.exists():
        with np.load(path) as prior:
            assert prior["sha256"] == WEIGHTS and prior["revision"] == REVISION
            assert np.array_equal(ids, prior["ids"]) and np.array_equal(hashes, prior["hashes"])
            output[:] = prior["x"]
            errors = prior["errors"].tolist()
    count = int(np.isfinite(output[:, 0]).sum())
    checkpoint = count
    for frames, indices in sorted(groups.items()):
        pending = [i for i in indices if not np.isfinite(output[i, 0])]
        if not pending:
            continue
        batch_size = min(24, 2600 // frames)
        for j in range(0, len(pending), batch_size):
            batch = pending[j : j + batch_size]
            waves = [torch.from_numpy(read(keys[i])) for i in batch]
            normalized = [F.layer_norm(w, w.shape) for w in waves]
            length = 400 + (frames - 1) * 320
            x = torch.stack([w[:length] for w in normalized]).to(device)
            states = model.extract_features(x)["x"]
            assert states.shape == (len(batch), frames, 768)
            values = states.mean(1).cpu().numpy()
            assert np.isfinite(values).all()
            if len(batch) > 1 and (not errors or frames >= errors[-1][0] + 50):
                single = model.extract_features(normalized[-1][None].to(device))["x"].mean(1).cpu().numpy()[0]
                err = float(np.abs(single - values[-1]).max())
                assert err < 1e-4, err
                errors.append([frames, err])
            output[batch] = values
            count += len(batch)
        if count - checkpoint >= 500 or count == len(keys):
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, ids=ids, x=output, hashes=hashes, errors=errors, sha256=WEIGHTS, revision=REVISION)
            tmp.replace(path)
            checkpoint = count
            print(name, count, len(keys), frames, errors[-1], flush=True)
    assert np.isfinite(output).all() and errors


def load_features(name, keys):
    with np.load(ROOT / f"{name}.npz") as f:
        assert f["sha256"] == WEIGHTS and f["revision"] == REVISION
        assert np.array_equal(f["ids"], [json.dumps(k) for k in keys])
        assert np.isfinite(f["x"]).all() and np.max(f["errors"][:, 1]) < 1e-4
        return f["x"]


if __name__ == "__main__":
    torch.set_num_threads(3)
    clips, pairs, turns = datasets()
    teacher = load_teacher("mps" if torch.backends.mps.is_available() else "cpu")
    print(len(clips), len(pairs), len(turns), sum(p.numel() for p in teacher.parameters()), flush=True)
    extract(teacher, [r["path"] for r in clips], lambda k: _load_audio_16k(Path(k)), "affect")
    extract(teacher, turns, read_turn, "turns")
