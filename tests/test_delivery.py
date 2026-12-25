import itertools
import json
import runpy
from pathlib import Path

import numpy as np
import pytest
import torch

from adaptive_s2s.audio import save_wav
from adaptive_s2s.cli import main
from adaptive_s2s.delivery import decode, encode
from adaptive_s2s.delivery_model import (
    RATE,
    VOCAB,
    DeliveryModel,
    acoustic_frames,
    load_model,
    pack_codes,
    unpack_codes,
)
from adaptive_s2s.types import Transcript, Word


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "model.pt"
    torch.manual_seed(7)
    torch.save(DeliveryModel().state_dict(), path)
    return path


@pytest.fixture
def model(checkpoint):
    return load_model(checkpoint)


def tone(frequency=200, seconds=1):
    return (0.2 * np.sin(2 * np.pi * frequency * np.arange(int(RATE * seconds)) / RATE)).astype(np.float32)


def test_all_delivery_ids_round_trip():
    ids = torch.arange(VOCAB)
    torch.testing.assert_close(pack_codes(unpack_codes(ids)), ids)


def test_decoder_only_needs_serialized_ids(model):
    features, _, _ = acoustic_frames(tone())
    ids = json.loads(json.dumps(model.tokenize(features)))
    assert len(ids) == 13
    target = model.predict(ids)
    assert sum(target.values()) == pytest.approx(1)
    packet = json.loads(json.dumps(encode(tone(), model)))
    assert packet["segments"][0]["ids"] == ids
    assert "replay" not in packet
    packet["transcript"] = {"text": "I am angry", "words": []}
    assert decode(packet, model)["windows"][0]["perceived_tone"] == target
    packet["transcript"]["text"] = "I am happy"
    packet["segments"][0]["contour"] = encode(tone(300), model)["segments"][0]["contour"]
    packet["replay"] = {"frames": []}
    assert decode(packet, model)["windows"][0]["perceived_tone"] == target


def test_aligned_pitch_and_internal_gap(model):
    audio = np.r_[tone(120), np.zeros(8000), tone(240)]
    transcript = Transcript("same same", [Word("same", 0, 1), Word("same", 1.5, 2.5)])
    packet = encode(audio, model, transcript)
    result = decode(json.loads(json.dumps(packet)), model)
    assert result["text"] == "same same"
    assert [w["pitch_hz"] for w in result["words"]] == pytest.approx([120, 240], rel=0.02)
    assert len(result["pauses"]) == 1
    assert result["pauses"][0] == pytest.approx({"start": 1, "end": 1.5}, abs=0.03)


@pytest.mark.parametrize("size", [1, 319, 320, 321, 81920, 81921, 160001])
def test_silence_has_no_tone_or_false_internal_gaps(size, model):
    result = decode(encode(np.zeros(size), model), model)
    assert not result["pauses"]
    assert result["windows"][0]["start"] == 0
    assert result["windows"][-1]["end"] == size / RATE
    for w in result["windows"]:
        assert w["majority_prediction"] is None and w["perceived_tone"] == {}


def test_long_recording_has_contiguous_windows(model):
    a = np.r_[tone(130, 3), np.zeros(RATE), tone(260, 4), np.zeros(RATE), tone(190, 3.01)]
    result = decode(encode(a, model), model)
    windows = result["windows"]
    assert len(windows) >= 3
    assert windows[-1]["end"] == len(a) / RATE
    assert all(left["end"] == right["start"] for left, right in itertools.pairwise(windows))
    assert len(result["pauses"]) == 2


@pytest.mark.parametrize("bad", [[], [[0.1]], [np.nan], [np.inf]])
def test_invalid_audio(model, bad):
    with pytest.raises(ValueError):
        encode(np.array(bad), model)


@pytest.mark.parametrize(
    "field,value",
    [
        ("format", "other"),
        ("model_sha256", "other"),
        ("samples_16k", True),
        ("samples_16k", 2),
        ("segments", []),
        ("segments", [{"ids": []}]),
        ("transcript", {"text": "", "words": [{"text": "x", "start": 0, "end": 2}]}),
    ],
)
def test_invalid_packet(model, field, value):
    packet = encode(tone(), model)
    with pytest.raises(ValueError):
        decode({**packet, field: value}, model)


@pytest.mark.parametrize("key,bad", [("ids", VOCAB), ("ids", True), ("ids", 0.5), ("contour", -1)])
def test_rejects_invalid_codes(model, key, bad):
    packet = encode(tone(), model)
    packet["segments"][0][key][0] = bad
    with pytest.raises(ValueError):
        decode(packet, model)


def test_real_cli_operates_without_source_audio(tmp_path, checkpoint):
    source, packet, result = [str(tmp_path / name) for name in ("a.wav", "a.json", "decoded.json")]
    save_wav(source, tone(), RATE)
    options = ["--model", str(checkpoint)]
    assert main(["encode", source, "--no-asr", "-o", packet, *options]) == 0
    Path(source).unlink()
    assert main(["decode", packet, "-o", result, *options]) == 0
    decoded = json.loads(Path(result).read_text())
    assert decoded["text"] is None
    assert len(decoded["windows"][0]["perceived_tone"]) == 6
    assert main(["decode", packet, "-o", result, "--wav", source, *options]) == 1
    assert not Path(source).exists()
    assert main(["decode", packet, "-o", packet, *options]) == 1


def test_speakers_and_sentences_held_out_together():
    train = runpy.run_path(str(Path(__file__).parents[1] / "scripts/train_delivery.py"))
    rows = [{"speaker": str(i), "sentence": s} for i in range(1001, 1092) for s in ("DFA", "TIE", "IOM")]
    split = train["split"](rows)
    groups = [{r["speaker"] for r in items} for items in split.values()]
    assert list(map(len, groups)) == [61, 10, 20]
    assert len(set.union(*groups)) == 91
    labels = {k: {r["sentence"] for r in v} for k, v in split.items()}
    assert labels["test"].isdisjoint(labels["train"] | labels["validation"])
