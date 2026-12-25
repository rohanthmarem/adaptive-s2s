import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

warnings.filterwarnings("ignore")


def variants(tokenizer, word):
    ids = set()
    for form in (word, word.capitalize(), " " + word, " " + word.capitalize()):
        ids.add(tokenizer.encode(form)[0])
    return sorted(ids)


def capture(args):
    from omni_tone import Omni, ask_prompt, manifest_emotions

    manifest = json.loads((args.root / "manifest.json").read_text())
    emotions = manifest_emotions(manifest)
    from omni_tone import CALL

    omni = Omni(taps=True)
    groups = [variants(omni.tokenizer, e) for e in emotions]
    flat = [t for g in groups for t in g]
    ask = ask_prompt(emotions)
    conditions = {"call_prompt": (ask, CALL), "no_system": (ask, None), "no_system_reversed": (ask_prompt(emotions[::-1]), None)}
    rows, by_condition = [], {name: [] for name in conditions}
    started = time.time()
    for index, clip in enumerate(manifest, 1):
        for name, (question, system) in conditions.items():
            probs = omni.listen(clip["file"], text=question, token_ids=flat, system=system)["chosen_probs"]
            offset, scores = 0, []
            for g in groups:
                scores.append(float(probs[offset:offset + len(g)].sum()))
                offset += len(g)
            by_condition[name].append(scores)
        rows = by_condition["call_prompt"]
        if index % 100 == 0:
            print(f"{index}/{len(manifest)} ({time.time() - started:.0f}s)", flush=True)
    words = {}
    for number, text in sorted({c["sentence"]: c["text"] for c in manifest}.items()):
        prompt = f'Someone said: "{text}"\n' + ask.replace("hear in the speaker's voice", "is the speaker most likely feeling")
        from mlx_vlm.utils import prepare_inputs
        import mlx.core as mx

        inputs = prepare_inputs(omni.processor, prompts=omni.prompt(prompt, None, None))
        logits = omni.model.thinker(inputs["input_ids"], mask=None)
        logits = getattr(logits, "logits", logits)
        p = np.array(mx.softmax(logits[0, -1].astype(mx.float32)))
        words[str(number)] = [float(p[g].sum()) for g in groups]
    out = args.root / "qwen3-omni" / "forced_choice.json"
    out.write_text(json.dumps({"emotions": emotions, "token_groups": groups, "scores": rows, "words_only": words,
                               "conditions": by_condition}))
    print(out)


def analyse(args):
    from sklearn.linear_model import LogisticRegression

    manifest = json.loads((args.root / "manifest.json").read_text())
    data = json.loads((args.root / "qwen3-omni" / "forced_choice.json").read_text())
    emotions = data["emotions"]
    labels = np.array([c["emotion"] for c in manifest])
    speakers = np.array([c["voice"] for c in manifest])
    scores = np.log(np.array(data["scores"]) + 1e-12)
    raw = np.array(emotions)[scores.argmax(axis=1)]
    calibrated = np.empty(len(labels), dtype=object)
    prior_only = np.empty(len(labels), dtype=object)
    for speaker in np.unique(speakers):
        test = speakers == speaker
        model = LogisticRegression(C=1.0, max_iter=2000).fit(scores[~test], labels[~test])
        calibrated[test] = model.predict(scores[test])
        prior_only[test] = np.array(emotions)[(scores[test] - scores[~test].mean(axis=0)).argmax(axis=1)]
    words = np.array([emotions[int(np.argmax(data["words_only"][str(c["sentence"])]))] for c in manifest])
    report = {"raw_argmax": float((raw == labels).mean()),
              "mean_centred_argmax": float((prior_only == labels).mean()),
              "calibrated_6_numbers": float((calibrated == labels).mean()),
              "words_only_argmax": float((words == labels).mean()),
              "raw_answers": {e: int((raw == e).sum()) for e in emotions},
              "mean_prob_mass_on_list": float(np.exp(scores).sum(axis=1).mean()),
              "per_emotion_calibrated": {e: float((calibrated[labels == e] == e).mean()) for e in emotions}}
    for name, values in data.get("conditions", {}).items():
        logs = np.log(np.array(values) + 1e-12)
        picked = np.array(emotions)[logs.argmax(axis=1)]
        fitted = np.empty(len(labels), dtype=object)
        for speaker in np.unique(speakers):
            test = speakers == speaker
            fitted[test] = LogisticRegression(C=1.0, max_iter=2000).fit(logs[~test], labels[~test]).predict(logs[test])
        report[f"condition {name}"] = {"raw_argmax": float((picked == labels).mean()),
                                       "says_neutral": float((picked == "neutral").mean()),
                                       "calibrated_6_numbers": float((fitted == labels).mean())}
    (args.root / "qwen3-omni" / "forced_choice_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["capture", "analyse"])
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    capture(args) if args.mode == "capture" else analyse(args)


if __name__ == "__main__":
    main()
