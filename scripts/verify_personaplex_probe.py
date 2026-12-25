import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import personaplex_probe as probe

script = iter([" Hello", "."] + ["PAD"] * 20 + ["PAD"] * 10 + [" Oh", " no", "."] + ["PAD"] * 40)
fed = []


def step(chunk):
    fed.append(chunk is not None)
    return next(script)


turns = [np.zeros((3, probe.FRAME), np.float32), np.zeros((2, probe.FRAME), np.float32)]
pieces, events = probe.schedule(turns, step, tail_frames=5)
first, second = events
assert first["start_frame"] == 1 + probe.QUIET_FRAMES and first["end_frame"] == first["start_frame"] + 3, events
assert all(not f for f in fed[: first["start_frame"]]) and all(fed[first["start_frame"]: first["end_frame"]])
assert second["start_frame"] >= first["end_frame"] + probe.QUIET_FRAMES and len(pieces) == second["end_frame"] + 5
print("PASS: the probe lets the model finish its greeting and plays each user turn only after the model has been quiet for 0.6 s")

silent = probe.schedule([np.zeros((1, probe.FRAME), np.float32)], lambda chunk: "PAD", tail_frames=0)[1]
assert silent[0]["start_frame"] == probe.MAX_WAIT_FRAMES
print("PASS: a model that never speaks still gets the user turn after the maximum wait")

reply_pieces = ["PAD"] * 20 + [" Hi"] + ["PAD"] * 9 + [" I", "'m", " sorry"] + ["PAD"] * 10
events = [{"turn": 0, "start_frame": 22, "end_frame": 30}]
audio = np.zeros(len(reply_pieces) * probe.FRAME, np.float32)
audio[31 * probe.FRAME: 33 * probe.FRAME] = 0.1
metrics = probe.reply_metrics(reply_pieces, events, audio)
assert metrics["reply"] == "I'm sorry" and metrics["silent_at_offset"] and metrics["latency_s"] == 0.0 and metrics["speech_s"] == 0.16 and abs(metrics["active_db"] + 20) < 0.1, metrics
talking = probe.reply_metrics(["PAD"] * 25 + [" still"] * 5 + [" more"] + ["PAD"] * 5, [{"turn": 0, "start_frame": 22, "end_frame": 30}], np.zeros(36 * probe.FRAME, np.float32))
assert not talking["silent_at_offset"] and talking["latency_s"] is None and talking["replied"]
print("PASS: latency counts only when the model was silent as the user finished, and loudness covers only frames with speech")

items = probe.dialogue_items(4)
assert len(items) == 4 and all(set(i["targets"]) == set(probe.DELIVERIES) and len(i["context"]) == 2 for i in items)
assert all(i["voice"] in Path(f).name for i in items for f in list(i["targets"].values()) + [c["file"] for c in i["context"]])
runs = [{"context_id": "a", "seed": 0, "pieces": ["x", "y", "z"], "events": [{"start_frame": 2}]}, {"context_id": "a", "seed": 0, "pieces": ["x", "y", "q"], "events": [{"start_frame": 2}]},
        {"context_id": "b", "seed": 0, "pieces": ["x", "y"], "events": [{"start_frame": 2}]}, {"context_id": "b", "seed": 0, "pieces": ["x", "w"], "events": [{"start_frame": 2}]}]
assert probe.prefix_agreement(runs) == 0.5
print("PASS: each dialogue item keeps one actor across neutral context turns and four deliveries of the same words, and prefix identity is measured per context and seed")

import rustymimi
from personaplex_mlx.persona_utils import DEFAULT_HF_REPO, get_or_download_mimi

mimi = get_or_download_mimi(DEFAULT_HF_REPO, None)
frames = probe.frames_of(probe.load_24k(items[0]["context"][0]["file"]))
encode = lambda codec: np.concatenate([np.array(codec.encode_step(f[None, None])) for f in frames], axis=-1)
assert np.array_equal(encode(rustymimi.Tokenizer(mimi, num_codebooks=8)), encode(rustymimi.Tokenizer(mimi, num_codebooks=8)))
assert "self.codec = self.new_codec()" in Path(probe.__file__).read_text() and "codec.reset()" not in Path(probe.__file__).read_text()
print("PASS: every conversation encodes with a fresh Mimi codec, because rustymimi's reset() leaves encoder state behind and made identical runs diverge")
