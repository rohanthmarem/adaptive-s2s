import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import judge_panel

mixture = judge_panel.normalise({"Anger": 2, "sadness": 1, "calm": 1, "other": 5})
assert np.allclose(mixture, [0.25, 0, 0.25, 0.5, 0, 0, 0]), mixture
assert np.allclose(judge_panel.normalise({}), 1 / 7)
same = judge_panel.jensen_shannon([1, 0, 0], [1, 0, 0])
opposite = judge_panel.jensen_shannon([1, 0, 0], [0, 1, 0])
assert same < 1e-6 and abs(opposite - 1) < 1e-6 and 0 < judge_panel.jensen_shannon([0.5, 0.5, 0], [1, 0, 0]) < 1
crowd = judge_panel.reference("crema-d", {"human_counts": {"angry": 3, "disgusted": 1}, "emotion": "angry", "human_raters": 4})
assert np.allclose(crowd["mixture"], [0, 0, 0, 0.75, 0, 0.25, 0]) and crowd["kind"] == "crowd"
assert judge_panel.reference("ravdess", {"emotion": "calm"})["intended"] == "neutral"
print("PASS: judge mixtures map dataset and model labels onto seven emotions, drop unmapped mass, and keep crowd votes as soft references")

payload = json.dumps({"structured_output": {"emotion_mixture": {"angry": 0.6, "disgusted": 0.2, "neutral": 0.2, "happy": 0, "sad": 0, "fearful": 0, "surprised": 0},
                                            "valence": -0.6, "arousal": 0.7, "dominance": 0.5, "sarcasm": 0, "intensity": 0.7, "confidence": 0.8, "delivery": "sharp"}})
parsed = judge_panel.parse_gemini(payload)
assert np.allclose(parsed["mixture"], [0.2, 0, 0, 0.6, 0, 0.2, 0])
fallback = judge_panel.parse_gemini(json.dumps({"response": json.dumps({"emotion_mixture": {"happy": 2, "neutral": 2}})}))
assert np.allclose(fallback["mixture"], [0.5, 0.5, 0, 0, 0, 0, 0])
print("PASS: Gemini structured output parses from either the structured field or the raw response, with mixtures renormalised")

row = {"reference": {"mixture": [0, 0, 0, 1, 0, 0, 0], "intended": "angry"}}
angry = {"mixture": [0, 0, 0, 1, 0, 0, 0], "valence": -0.6, "arousal": 0.7}
happy = {"mixture": [0, 1, 0, 0, 0, 0, 0], "valence": 0.7, "arousal": 0.6}
agree = judge_panel.disagreement(row, {"emotion2vec": angry, "gemini": angry, "dimensional": angry})
clash = judge_panel.disagreement(row, {"emotion2vec": angry, "gemini": happy, "dimensional": angry})
assert agree["score"] < 0.01 and agree["distinct_tops"] == 1
assert clash["score"] > 0.3 and clash["distinct_tops"] == 2 and clash["tops"]["gemini"] == "happy" and clash["valence_arousal_gap"] > 0.6
print("PASS: the contentiousness score is near zero when judges and reference agree and ranks a judge that hears the opposite emotion high")

sarcastic = judge_panel.reference("mustard", {"Implicit_Emotion": "Ridicule", "Explicit_Emotion": "Happiness", "Sarcasm": "1", "Sarcasm_Type": "PRO", "Valence": "3", "Arousal": "7"})
assert np.allclose(sarcastic["mixture"], [0, 1 / 3, 0, 0, 0, 2 / 3, 0]) and sarcastic["sarcasm"] == 1 and sarcastic["valence"] == -0.5 and sarcastic["arousal"] == 0.5
whisper = judge_panel.reference("expresso", {"style": "whisper"})
assert whisper["mixture"] is None and whisper["style"] == "whisper" and judge_panel.reference("expresso", {"style": "laughing"})["intended"] == "happy"
styled = judge_panel.disagreement({"reference": whisper}, {"emotion2vec": angry, "gemini": angry, "dimensional": angry})
assert "reference" not in styled["tops"] and styled["score"] < 0.01
assert judge_panel.auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0 and judge_panel.auc([0.5, 0.5], [1, 0]) == 0.5 and judge_panel.auc([0.3], [1]) is None
print("PASS: sarcasm clips keep implicit over explicit emotion and human valence and arousal on a [-1, 1] scale, style-only clips are judged without a reference, and sarcasm AUC ranks correctly")

names = [judge_panel.opaque_name(f"crema-d-{i}_DFA_ANG_XX") for i in range(2000)]
assert len(set(names)) == 2000 and all(n[:-4].isdigit() for n in names)
assert not judge_panel.leaked_names([{"file": "/x/" + n} for n in names])
assert judge_panel.leaked_names([{"file": "/x/crema-d-1002_DFA_ANG_XX.wav"}, {"file": "/x/ravdess-a23_fearful_strong.wav"}, {"file": "/x/123.wav"}]) == ["/x/crema-d-1002_DFA_ANG_XX.wav", "/x/ravdess-a23_fearful_strong.wav"]
print("PASS: clips sent to the audio-LLM judge get digit-only names, and any name that reveals a dataset or emotion label is caught before judging")

request = judge_panel.openrouter_request("QUJD")
body = json.dumps(request)
assert request["model"] == "google/gemini-3.8-flash" and request["messages"][0]["content"][1]["input_audio"] == {"data": "QUJD", "format": "wav"}
assert ".wav" not in body and "crema" not in body and request["response_format"]["json_schema"]["schema"] == judge_panel.GEMINI_SCHEMA
reply = {"model": "google/gemini-3.8-flash", "usage": {"cost": 0.002},
         "choices": [{"message": {"content": "```json\n" + json.dumps({"emotion_mixture": {"sad": 3, "neutral": 1}, "valence": -0.5}) + "\n```"}}]}
parsed = judge_panel.parse_openrouter(reply)
assert np.allclose(parsed["mixture"], [0.25, 0, 0.75, 0, 0, 0, 0]) and parsed["cost"] == 0.002
print("PASS: the OpenRouter judge sends only the prompt and raw audio, never a file name, and parses fenced JSON replies with their cost")

import judge_verdicts

clip = {"id": "x", "dataset": "crema-d", "reference": {"mixture": [0, 0, 0, 1, 0, 0, 0]},
        "judges": {"emotion2vec": {"mixture": [0, 1, 0, 0, 0, 0, 0]}, "gemini": {"mixture": [0, 0, 0.8, 0.2, 0, 0, 0], "valence": -0.5, "arousal": -0.2},
                   "dimensional": {"valence": 0.5, "arousal": 0.5, "dominance": 0.0}}}
sad_panel = {"a": {"mixture": [0, 0, 0.9, 0.1, 0, 0, 0], "sarcasm": 0.8, "valence": -0.6, "arousal": -0.3},
             "b": {"mixture": [0.1, 0, 0.7, 0.2, 0, 0, 0], "sarcasm": 0.6, "valence": -0.4, "arousal": -0.1}}
ruling = judge_verdicts.verdict(clip, sad_panel)
assert ruling["closest"] == "gemini" and ruling["emotions"][0] == "sad" and ruling["sarcastic"] == "yes" and ruling["panel_spread"] is not None
assert ruling["valence_arousal_gap"]["gemini"] < ruling["valence_arousal_gap"]["dimensional"]
single = judge_verdicts.verdict(clip, {"a": sad_panel["a"]})
assert single["panel_spread"] is None and single["models"] == ["a"] and judge_verdicts.verdict(clip, {}) is None
print("PASS: model-panel verdicts pick the judge whose mixture is nearest the panel, order the panel's emotions, and record how many models ruled")
