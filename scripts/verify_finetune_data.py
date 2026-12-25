import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))

import finetune_data as fd

RATE = fd.SAMPLE_RATE
DURATION = 30.0


def speech(rng, seconds):
    t = np.arange(int(seconds * RATE)) / RATE
    tone = 0.3 * np.sin(2 * np.pi * rng.uniform(140, 260) * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    return (tone + 0.02 * rng.standard_normal(len(t))).astype(np.float32)


def planted_turns(offset):
    turns, start, speaker = [], 0.5 + offset, fd.AGENT
    while start + 2.5 < DURATION - 0.5:
        length = 2.0 + (len(turns) % 3) * 0.4
        turns.append((speaker, start, min(start + length, DURATION - 0.5)))
        start += length + 0.6
        speaker = fd.USER if speaker == fd.AGENT else fd.AGENT
    return turns


def write_sample(directory, sample_id, episode, feed, split, rng, offset=0.0):
    channels = {fd.AGENT: np.zeros(int(DURATION * RATE), np.float32), fd.USER: np.zeros(int(DURATION * RATE), np.float32)}
    for channel in channels.values():
        channel += 0.001 * rng.standard_normal(len(channel)).astype(np.float32)
    alignments = []
    for speaker, start, end in planted_turns(offset):
        a, b = int(start * RATE), int(end * RATE)
        channels[speaker][a:b] += speech(rng, (b - a) / RATE)
        cursor, number = start, 0
        while cursor + 0.3 <= end:
            alignments.append([f"w{number}", [round(cursor, 3), round(cursor + 0.3, 3)], speaker])
            cursor += 0.35
            number += 1
    alignments.sort(key=lambda a: a[1][0])
    wav = directory / "stereo" / f"{sample_id}.wav"
    fd.write_stereo(wav, channels[fd.AGENT], channels[fd.USER])
    sf.write(directory / "voice" / f"{sample_id}.wav", speech(rng, 7.5), RATE, subtype="PCM_16")
    sidecar = {"alignments": alignments, "turns": fd.group_turns(alignments), "text_prompt": fd.TEXT_PROMPT,
               "voice_prompt": f"../voice/{sample_id}.wav",
               "origin": {"kind": "real", "episode_id": episode, "split_group": feed, "split": split,
                          "agent_speaker": f"{episode}:a", "user_speaker": f"{episode}:b"},
               "counterfactual": None}
    wav.with_suffix(".json").write_text(json.dumps(sidecar))
    return fd.index_record(sample_id, wav, sidecar)


def build(directory):
    rng = np.random.default_rng(0)
    for sub in ("stereo", "voice", "control", "manifests"):
        (directory / sub).mkdir(parents=True, exist_ok=True)
    records = [write_sample(directory, "train-a", "ep-a", "feed-a", "train", rng),
               write_sample(directory, "train-b", "ep-b", "feed-b", "train", rng, offset=0.3),
               write_sample(directory, "train-c", "ep-c", "feed-c", "train", rng, offset=0.1),
               write_sample(directory, "eval-d", "ep-d", "feed-d", "eval", rng, offset=0.2)]
    fd.write_jsonl(directory / "samples.jsonl", records)
    return records


def write_manifest(directory, name, records):
    fd.write_jsonl(directory / "manifests" / fd.MANIFESTS[name], [{"path": r["path"], "duration": r["duration"]} for r in records])


def failure_keys(directory):
    return set(fd.validate_dataset(directory, verbose=False)["failures"])


def expect(condition, message):
    if not condition:
        sys.exit(f"FAIL: {message}")
    print(f"ok: {message}")


def main():
    work = Path(tempfile.mkdtemp(prefix="verify_finetune_"))
    try:
        records = build(work)
        train, evaluation = records[:3], records[3:]
        write_manifest(work, "train", train)
        write_manifest(work, "eval", evaluation)
        report = fd.validate_dataset(work, verbose=False)
        expect(report["ok"], f"good planted dataset passes (failures: {list(report['failures'])})")

        fd.shuffle(type("Args", (), {"root": str(work), "seed": 0})())
        report = fd.validate_dataset(work, verbose=False)
        expect(report["ok"], f"shuffled control passes validation (failures: {list(report['failures'])})")
        controls = [r for r in fd.read_jsonl(work / "samples.jsonl") if r["kind"] == "shuffled_control"]
        expect(len(controls) == len(train), "one control per training sample")
        for control in controls:
            side = json.loads(Path(control["path"]).with_suffix(".json").read_text())
            base = next(r for r in train if r["id"] == side["origin"]["base_sample"])
            base_audio, _ = sf.read(base["path"], dtype="float32")
            control_audio, _ = sf.read(control["path"], dtype="float32")
            expect(np.array_equal(base_audio[:, 0], control_audio[:, 0]), f"{control['id']} keeps the agent channel exactly")
            expect(not np.allclose(base_audio[:, 1], control_audio[:, 1]), f"{control['id']} replaces the user channel")
            expect(side["origin"]["donor_episode_id"] != side["origin"]["episode_id"], f"{control['id']} draws the user from another conversation")
            base_side = json.loads(Path(base["path"]).with_suffix(".json").read_text())
            expect([a for a in side["alignments"] if a[2] == fd.AGENT] == [a for a in base_side["alignments"] if a[2] == fd.AGENT],
                   f"{control['id']} keeps the agent words exactly")

        swapped = work / "stereo" / "train-b.wav"
        original = swapped.read_bytes()
        audio, _ = sf.read(swapped, dtype="float32")
        sf.write(swapped, audio[:, ::-1], RATE, subtype="PCM_16")
        keys = failure_keys(work)
        expect("train:SPEAKER_BROKER_words_not_on_own_channel" in keys and "train:SPEAKER_CLIENT_words_not_on_own_channel" in keys,
               "swapped channels are caught")
        swapped.write_bytes(original)

        sidecar_path = work / "stereo" / "train-c.json"
        original_sidecar = sidecar_path.read_text()
        sidecar = json.loads(original_sidecar)
        sidecar["alignments"].append(["late", [DURATION + 1.0, DURATION + 1.4], fd.AGENT])
        sidecar_path.write_text(json.dumps(sidecar))
        expect("train:alignment_outside_audio" in failure_keys(work), "alignment past the end of the audio is caught")
        sidecar["alignments"] = sidecar["alignments"][:-1]
        sidecar["alignments"][3], sidecar["alignments"][4] = sidecar["alignments"][4], sidecar["alignments"][3]
        sidecar_path.write_text(json.dumps(sidecar))
        expect("train:alignments_not_sorted" in failure_keys(work), "out-of-order alignments are caught")
        sidecar_path.write_text(original_sidecar)

        mono = work / "stereo" / "train-a.wav"
        original_mono = mono.read_bytes()
        audio, _ = sf.read(mono, dtype="float32")
        sf.write(mono, np.stack([audio[:, 0], audio[:, 0]], axis=1), RATE, subtype="PCM_16")
        expect("train:channels_identical" in failure_keys(work), "identical channels are caught")
        mono.write_bytes(original_mono)

        write_manifest(work, "eval", evaluation + [train[0]])
        keys = failure_keys(work)
        expect({"train_eval_overlap:path", "train_eval_overlap:conversation"} <= keys, "train/eval overlap is caught")
        write_manifest(work, "eval", evaluation)

        long_wav = work / "stereo" / "train-c.wav"
        original_long = long_wav.read_bytes()
        audio, _ = sf.read(long_wav, dtype="float32")
        sf.write(long_wav, np.concatenate([audio] * 5), RATE, subtype="PCM_16")
        expect("train:over_context" in failure_keys(work), "a sample longer than the context is caught")
        long_wav.write_bytes(original_long)

        report = fd.validate_dataset(work, verbose=False)
        expect(report["ok"], "restored dataset passes again")
        print("verify_finetune_data: all checks passed")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()


def check_mix_configs():
    import tempfile
    import types

    import yaml

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "manifests").mkdir()
        (root / "configs").mkdir()
        (root / "configs" / fd.MODEL_CONFIG).write_text("{}")
        rows = {"train": [{"path": "a.wav", "duration": 1.0}], "train_shuffled": [{"path": "b.wav", "duration": 1.0}],
                "train_synthetic": [{"path": "s1.wav", "duration": 2.0}, {"path": "s2.wav", "duration": 2.0}],
                "train_synthetic_shuffled": [{"path": "c1.wav", "duration": 2.0}, {"path": "c2.wav", "duration": 2.0}]}
        for name, entries in rows.items():
            fd.write_jsonl(root / "manifests" / fd.MANIFESTS[name], entries)
        fd.write_configs(types.SimpleNamespace(root=str(root), run_dir=None))
        real = fd.read_jsonl(root / "manifests" / "train_mix_real.jsonl")
        control = fd.read_jsonl(root / "manifests" / "train_mix_control.jsonl")
        assert [e["path"] for e in real] == ["a.wav", "s1.wav", "s2.wav"] and [e["path"] for e in control] == ["a.wav", "c1.wav", "c2.wav"]
        config = yaml.safe_load((root / "configs" / "mix_real.yaml").read_text())
        assert config["data"]["eval_data"].endswith("eval_synthetic.jsonl") and config["max_steps"] == 96
        assert config["moshi_paths"]["config_path"].endswith(fd.MODEL_CONFIG)
        pilot = yaml.safe_load((root / "configs" / "pilot_real.yaml").read_text())
        assert pilot["data"]["eval_data"].endswith("eval.jsonl") and pilot["max_steps"] == 64
    print("PASS: mixed configs train on real plus matched or tone-shuffled synthetic data, evaluate on held-out synthetic scenarios, and carry the full PersonaPlex model config")


check_mix_configs()
