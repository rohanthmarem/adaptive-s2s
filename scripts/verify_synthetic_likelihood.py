import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import synthetic_likelihood as sl

tokens = {"Hi": [11], "there": [12, 13], "friend": [14]}
stream = sl.agent_text_stream([("Hi", 0.4), ("there", 0.48), ("friend", 2.0)], 30, lambda w: tokens[w])
assert stream[4:6] == [sl.EPAD, 11] and stream[6:9] == [sl.EPAD, 12, 13] and stream[24:26] == [sl.EPAD, 14]
assert stream.count(sl.EPAD) == 3 and all(t == sl.PAD for i, t in enumerate(stream) if i not in (4, 5, 6, 7, 8, 24, 25))
late = sl.agent_text_stream([("Hi", 5.0)], 30, lambda w: tokens[w])
assert late == [sl.PAD] * 30
print("PASS: agent words become EPAD then their tokens at the word's start frame, later words are pushed past earlier tokens, and words past the context are dropped")

with tempfile.TemporaryDirectory() as tmp:
    rows = []
    for scenario, kind, tones in (("t01", "tone", sl.DELIVERIES), ("t02", "tone", ("sad", "happy")), ("s01", "sarcasm", ("sarcastic", "sincere"))):
        for tone in tones:
            wav = Path(tmp, f"{scenario}-{tone}.wav")
            wav.write_bytes(b"")
            wav.with_suffix(".json").write_text(json.dumps({"origin": {"scenario": scenario, "scenario_kind": kind}, "counterfactual": {"user_tone": tone}}))
            rows.append(json.dumps({"path": str(wav), "duration": 20.0}))
    manifest = Path(tmp, "eval.jsonl")
    manifest.write_text("\n".join(rows))
    groups = sl.scenarios(manifest)
    assert list(groups) == ["t01"] and set(groups["t01"]) == set(sl.DELIVERIES)
print("PASS: only tone scenarios with all four deliveries are scored; incomplete and sarcasm scenarios are left out")
