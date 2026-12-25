import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

DATA = ROOT / "out/bench/raw/trelis-yodas3"
OUT = ROOT / "out/trelis/bursts"
FRAME_RATE = 12.5
PRE = 50
POST = 31
GAP = 4
LEAD = 6
MIN_LAUGH, MAX_LAUGH = 4, 40
MIN_PRE, MIN_POST = 10, 6
PER_RECORDING = 2
NONVERBAL_EXCLUDED = {"mumble"}
REPORT_LAYERS = (0, 4, 8, 12, 16, 20, 24, 28, 32)


def load_rows(root=DATA):
    import pandas as pd

    frames = []
    for path in sorted(root.glob("*/*.parquet")):
        frames.append(pd.read_parquet(path).assign(folder=path.parent.name))
    rows = pd.concat(frames, ignore_index=True)
    return rows[[str(t.get("status")) == "ok" for t in rows["tokens"]]].reset_index(drop=True)


def to_frame(sample, row):
    return int(round((int(sample) - int(row["start_sample"])) / row["audio"]["sample_rate"] * FRAME_RATE))


def masks(row, frames):
    speech = np.zeros(frames, dtype=bool)
    for word in row["words"] if row["words"] is not None else []:
        start, stop = int(float(word["start_s"]) * FRAME_RATE), int(np.ceil(float(word["end_s"]) * FRAME_RATE))
        speech[max(start, 0):min(stop, frames)] = True
    nonverbal = np.zeros(frames, dtype=bool)
    laughs = []
    for burst in row["vocal_bursts"] if row["vocal_bursts"] is not None else []:
        if burst["burst_class"] in NONVERBAL_EXCLUDED:
            continue
        start, stop = to_frame(burst["start_sample"], row), to_frame(burst["end_sample"], row)
        nonverbal[max(start - 2, 0):min(stop + 2, frames)] = True
        if burst["burst_class"] == "laugh" and str(burst["counted"]) == "True":
            laughs.append((start, stop, burst["label"], float(burst["label_probability"])))
    return speech, nonverbal, laughs


def regions(speech, nonverbal, start, laugh):
    pre = [i for i in range(start + 6, start + PRE - 6) if speech[i] and not nonverbal[i]]
    post = [i for i in range(start + PRE + laugh + GAP, start + PRE + laugh + POST) if speech[i] and not nonverbal[i]]
    return pre, post


def plan_event(row, frames, speech, nonverbal, laugh, rng):
    a, b, label, probability = laugh
    length = b - a
    if not MIN_LAUGH <= length <= MAX_LAUGH:
        return None
    start = a - PRE
    span = PRE + length + POST
    if start < 0 or start + span > frames or nonverbal[start:a - 2].any():
        return None
    pre, post = regions(speech, nonverbal, start, length)
    if len(pre) < MIN_PRE or len(post) < MIN_POST:
        return None
    candidates = []
    for other in range(0, frames - span):
        if abs(other - start) < span or nonverbal[other:other + span].any():
            continue
        middle = speech[other + PRE:other + PRE + length].mean()
        other_pre, other_post = regions(speech, nonverbal, other, length)
        if middle >= 0.5 and len(other_pre) >= MIN_PRE and len(other_post) >= MIN_POST:
            candidates.append((other, other_pre, other_post))
    if not candidates:
        return None
    other, other_pre, other_post = candidates[int(rng.integers(len(candidates)))]
    middle = list(range(PRE, PRE + length))
    shift = lambda indices, origin: [i - origin for i in indices]
    return {"folder": row["folder"], "key": row["tokens"]["key"], "recording": row["recording_id"], "label": label,
            "probability": probability, "laugh_frames": length, "span": span,
            "windows": {"laugh": {"start": start, "laugh": middle, "pre": shift(pre, start), "post": shift(post, start)},
                        "control": {"start": other, "laugh": middle, "pre": shift(other_pre, other), "post": shift(other_post, other)}}}


def prepare(args):
    rows = load_rows()
    rng = np.random.default_rng(0)
    events, per_recording = [], {}
    for index in rng.permutation(len(rows)):
        row = rows.iloc[int(index)]
        frames = int(row["tokens"]["frames"])
        speech, nonverbal, laughs = masks(row, frames)
        for laugh in sorted(laughs, key=lambda l: -l[3]):
            if per_recording.get(row["recording_id"], 0) >= PER_RECORDING:
                break
            event = plan_event(row, frames, speech, nonverbal, laugh, rng)
            if event:
                events.append(event)
                per_recording[row["recording_id"]] = per_recording.get(row["recording_id"], 0) + 1
        if len(events) >= args.limit:
            break
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "events.json").write_text(json.dumps(events, indent=1))
    print(len(events), "events from", len(per_recording), "recordings;",
          "laugh frames median", int(np.median([e["laugh_frames"] for e in events])))


def run_codes(listener, codes, seed=0):
    import mlx.core as mx
    from moshi_mlx import models, utils

    from moshi_dialogue import TEXT_PAD

    model = listener.moshi.model
    mx.random.seed(seed)
    model.warmup()
    silence = listener.silence_codes

    def keep_quiet_text(tokens):
        tokens[:] = TEXT_PAD

    def keep_quiet_audio(tokens):
        for codebook in range(tokens.shape[1]):
            tokens[:, codebook, 0] = int(silence[codebook])

    steps = np.concatenate([np.repeat(silence[:, None], LEAD, axis=1), codes.astype(np.int64)], axis=1)
    gen = models.LmGen(model=model, max_steps=steps.shape[1] + 5, text_sampler=utils.Sampler(top_k=25),
                       audio_sampler=utils.Sampler(top_k=250), check=False,
                       on_text_hook=keep_quiet_text, on_audio_hook=keep_quiet_audio)
    states, speak, emitted = [], [], []
    for t in range(steps.shape[1]):
        emitted.append(gen.step(mx.array(steps[:, t][None, :].astype(np.int32)))[0].item())
        hidden, probs = listener.sink.take(listener.layers)
        states.append(hidden)
        speak.append(float(1.0 - probs[TEXT_PAD]))
    if any(e != TEXT_PAD for e in emitted):
        raise RuntimeError("Moshi's own text was not held silent")
    return np.stack(states)[LEAD:], np.array(speak)[LEAD:]


def summarise_window(states, speak, window):
    out = {}
    for name in ("laugh", "pre", "post"):
        index = np.array(window[name])
        out[name] = states[index].mean(axis=0).astype(np.float16)
        out[f"speak_{name}"] = float(speak[index].mean())
    return out


def capture(args):
    from moshi_tone_probe import Listener

    events = json.loads((OUT / "events.json").read_text())
    if args.limit:
        events = events[: args.limit]
    listener = Listener(args.repo)
    tokens = {}
    arrays = {f"{kind}_{name}": [] for kind in ("laugh", "control") for name in ("laugh", "pre", "post")}
    speak = {key: [] for key in arrays}
    started = time.time()
    for index, event in enumerate(events, 1):
        if event["folder"] not in tokens:
            tokens[event["folder"]] = np.load(DATA / event["folder"] / "tokens.npz")
        codes = tokens[event["folder"]][event["key"]]
        for kind in ("laugh", "control"):
            window = event["windows"][kind]
            states, probs = run_codes(listener, codes[:8, window["start"]:window["start"] + event["span"]])
            summary = summarise_window(states, probs, window)
            for name in ("laugh", "pre", "post"):
                arrays[f"{kind}_{name}"].append(summary[name])
                speak[f"{kind}_{name}"].append(summary[f"speak_{name}"])
        if index % 10 == 0 or index == len(events):
            print(f"{index}/{len(events)} events in {time.time() - started:.0f}s", flush=True)
    np.savez_compressed(OUT / "states.npz", **{k: np.stack(v) for k, v in arrays.items()},
                        **{f"speak_{k}": np.array(v) for k, v in speak.items()})
    (OUT / "captured.json").write_text(json.dumps(events, indent=1))
    analyse(args)


def pause_window(row, event, rng):
    frames = int(row["tokens"]["frames"])
    speech, nonverbal, _ = masks(row, frames)
    start, span, length = event["windows"]["laugh"]["start"], event["span"], event["laugh_frames"]
    candidates = []
    for other in range(0, frames - span):
        if abs(other - start) < span or nonverbal[other:other + span].any() or speech[other + PRE:other + PRE + length].any():
            continue
        other_pre, other_post = regions(speech, nonverbal, other, length)
        if len(other_pre) >= MIN_PRE and len(other_post) >= MIN_POST:
            candidates.append((other, other_pre, other_post))
    if not candidates:
        return None
    other, other_pre, other_post = candidates[int(rng.integers(len(candidates)))]
    return {"start": other, "laugh": list(range(PRE, PRE + length)), "pre": [i - other for i in other_pre], "post": [i - other for i in other_post]}


def prepare_pause(args):
    rows = load_rows()
    by_key = {r["tokens"]["key"]: r for _, r in rows.iterrows()}
    events = json.loads((OUT / "captured.json").read_text())
    rng = np.random.default_rng(1)
    found = 0
    for event in events:
        window = pause_window(by_key[event["key"]], event, rng)
        if window:
            event["windows"]["pause"] = window
            found += 1
    (OUT / "captured.json").write_text(json.dumps(events, indent=1))
    print(found, "of", len(events), "events have a silent-pause control window")


def capture_pause(args):
    from moshi_tone_probe import Listener

    events = json.loads((OUT / "captured.json").read_text())
    chosen = [i for i, e in enumerate(events) if "pause" in e["windows"]]
    listener = Listener(args.repo)
    tokens = {}
    arrays = {name: [] for name in ("laugh", "pre", "post")}
    speak = {name: [] for name in arrays}
    started = time.time()
    for count, index in enumerate(chosen, 1):
        event = events[index]
        if event["folder"] not in tokens:
            tokens[event["folder"]] = np.load(DATA / event["folder"] / "tokens.npz")
        window = event["windows"]["pause"]
        codes = tokens[event["folder"]][event["key"]]
        states, probs = run_codes(listener, codes[:8, window["start"]:window["start"] + event["span"]])
        summary = summarise_window(states, probs, window)
        for name in arrays:
            arrays[name].append(summary[name])
            speak[name].append(summary[f"speak_{name}"])
        if count % 20 == 0 or count == len(chosen):
            print(f"{count}/{len(chosen)} pause windows in {time.time() - started:.0f}s", flush=True)
    np.savez_compressed(OUT / "states_pause.npz", index=np.array(chosen), **{f"pause_{k}": np.stack(v) for k, v in arrays.items()},
                        **{f"speak_pause_{k}": np.array(v) for k, v in speak.items()})
    analyse(args)


def paired_probe(real, control, groups, layers):
    from probe_compare import logistic_accuracy

    rows = []
    labels = np.array([1] * len(real) + [0] * len(control))
    both = np.concatenate([groups, groups])
    rng = np.random.default_rng(0)
    for layer in layers:
        features = np.concatenate([real[:, layer], control[:, layer]]).astype(np.float64)
        hits = logistic_accuracy(features, labels, both)
        unique = np.unique(groups)
        per_group = {g: hits[both == g] for g in unique}
        boots = []
        for _ in range(1000):
            sample = rng.choice(unique, size=len(unique))
            boots.append(np.concatenate([per_group[g] for g in sample]).mean())
        rows.append({"layer": layer - 1, "accuracy": float(hits.mean()),
                     "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]})
    return rows


def analyse(args):
    events = json.loads((OUT / "captured.json").read_text())
    data = np.load(OUT / "states.npz")
    groups = np.array([e["recording"] for e in events])
    report = {"events": len(events), "recordings": int(len(np.unique(groups))), "chance": 0.5,
              "layer_note": "layer -1 is Moshi's input embedding of the current frame (codec-level control)"}
    for name, question in (("laugh", "is the laugh itself readable"), ("post", "does the state still carry a laugh that just ended, during normal speech"),
                           ("pre", "leakage check: speech before the laugh")):
        report[name] = {"question": question,
                        "probe": paired_probe(data[f"laugh_{name}"], data[f"control_{name}"], groups, REPORT_LAYERS),
                        "speak_prob_real": float(data[f"speak_laugh_{name}"].mean()),
                        "speak_prob_control": float(data[f"speak_control_{name}"].mean())}
        print(name, question)
        for row in report[name]["probe"]:
            print(f"  layer {row['layer']:>3}: {100 * row['accuracy']:.0f}% [{100 * row['ci'][0]:.0f}, {100 * row['ci'][1]:.0f}]")
        print(f"  Moshi wants to speak: after laugh {report[name]['speak_prob_real']:.3f} vs control {report[name]['speak_prob_control']:.3f}")
    if (OUT / "states_pause.npz").exists():
        pause = np.load(OUT / "states_pause.npz")
        index = pause["index"]
        report["pause_control"] = {"events": int(len(index)), "note": "laugh window versus a window whose middle is a silent pause of the same length"}
        for name, question in (("laugh", "laugh versus silent pause"), ("post", "speech after a laugh versus speech after a silent pause"),
                               ("pre", "leakage check: speech before")):
            report["pause_control"][name] = {"question": question,
                                             "probe": paired_probe(data[f"laugh_{name}"][index], pause[f"pause_{name}"], groups[index], REPORT_LAYERS),
                                             "speak_prob_real": float(data[f"speak_laugh_{name}"][index].mean()),
                                             "speak_prob_pause": float(pause[f"speak_pause_{name}"].mean())}
            print("pause control:", question)
            for row in report["pause_control"][name]["probe"]:
                print(f"  layer {row['layer']:>3}: {100 * row['accuracy']:.0f}% [{100 * row['ci'][0]:.0f}, {100 * row['ci'][1]:.0f}]")
    (OUT / "summary.json").write_text(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "capture", "analyse", "prepare-pause", "capture-pause"])
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--repo", default="kyutai/moshiko-mlx-q8")
    args = parser.parse_args()
    {"prepare": prepare, "capture": capture, "analyse": analyse, "prepare-pause": prepare_pause, "capture-pause": capture_pause}[args.mode](args)


if __name__ == "__main__":
    main()
