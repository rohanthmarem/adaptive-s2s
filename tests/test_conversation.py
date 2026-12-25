import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from adaptive_s2s import conversation_speech
from adaptive_s2s.audio import save_wav
from adaptive_s2s.cli import main
from adaptive_s2s.conversation import agent_input, events
from adaptive_s2s.conversation_model import (
    WINDOW,
    ConversationModel,
    detections,
    load_conversation,
)
from adaptive_s2s.delivery import CONVERSATION, VERSION, decode, encode
from adaptive_s2s.delivery_model import RATE, SAMPLES, VOCAB, pack_codes, unpack_codes
from adaptive_s2s.types import Transcript, Word


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(7)
    model = ConversationModel()
    torch.save(
        {
            "frontend": model.frontend,
            "weights": model.state_dict(),
            "thresholds": [0.65, 0.8],
            "variant": "scratch",
        },
        tmp_path / "c.pt",
    )
    return tmp_path / "c.pt"


@pytest.fixture
def waveform():
    t = np.arange(WINDOW * SAMPLES + 1601) / RATE
    return (0.25 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_predict_is_decoded_from_ids_alone(waveform, checkpoint):
    model = load_conversation(checkpoint)
    words = Transcript("let us go", [Word("let", 0, 0.5), Word("us", 0.7, 0.9), Word("go", 3.5, 4.1)])
    packet = json.loads(json.dumps(encode(waveform, model, words)))
    assert packet["format"] == CONVERSATION
    assert [len(s["ids"]) for s in packet["segments"]] == [64, 2]
    result = decode(packet, model)
    assert "windows" not in result
    assert result["duration_s"] == len(waveform) / RATE
    assert result["words"][2]["pitch_hz"] == pytest.approx(220, rel=0.02)
    for segment in packet["segments"]:
        codes = unpack_codes(torch.tensor([segment["ids"]]))
        with torch.inference_mode():
            expected = model.logits(codes).sigmoid()[0].numpy()
        np.testing.assert_allclose(model.predict(segment["ids"]), expected)
        segment["contour"] = [0] * len(segment["contour"])
    packet["transcript"] = None
    assert result["events"] == decode(packet, model)["events"]


@pytest.mark.parametrize("mutation", ["version", "length", "invalid", "short_block", "hash"])
def test_packets_reject_invalid_layout(waveform, checkpoint, mutation):
    model = load_conversation(checkpoint)
    packet = encode(waveform, model)
    a, b = packet["segments"]
    if mutation == "version":
        packet["format"] = VERSION
    if mutation == "length":
        packet["samples_16k"] += 1600
    if mutation == "invalid":
        a["ids"][0] = VOCAB
    if mutation == "short_block":
        b["ids"].insert(0, a["ids"].pop())
        b["contour"][:0] = a["contour"][-4:]
        del a["contour"][-4:]
    if mutation == "hash":
        packet["model_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        decode(packet, model)


def test_deployment_rejects_continuous_or_corrupt_checkpoint(checkpoint):
    obj = torch.load(checkpoint, weights_only=True)
    torch.save({**obj, "variant": "continuous"}, checkpoint)
    with pytest.raises(ValueError, match="discrete"):
        load_conversation(checkpoint)
    assert not load_conversation(checkpoint, allow_continuous=True).training
    for thresholds in ([0.1], [np.nan, 0.5], [1.01, 0.5]):
        torch.save({**obj, "thresholds": thresholds}, checkpoint)
        with pytest.raises(ValueError, match="thresholds"):
            load_conversation(checkpoint)


def test_joined_detections_and_exclusion_from_agent_input():
    assert detections(np.array([0, 0.5, 0, 0.5, 0, 0, 0.9, 0]), 0.5) == [(1, 4)]
    model = SimpleNamespace(thresholds=(0.65, 0.8), predict=lambda ids: np.asarray(ids))
    pieces = [{"ids": [[0.8, 0], [0.8, 0.84]]}, {"ids": [[0, 0.92], [0, 0.86]]}]
    found = events(pieces, model, 0.265)
    assert found == [
        {"start": 0, "end": 0.16, "kind": "laugh", "peak_score": 0.8},
        {"start": 0.08, "end": 0.265, "kind": "filler", "peak_score": 0.92},
    ]
    data = {
        "events": found,
        "text": "run it",
        "words": [{"text": "run", "start": 0, "end": 0.16}, {"text": "it", "start": 0.17, "end": 0.4}],
        "pauses": [{"start": 0.4, "end": 0.65}, {"start": 2.01, "end": 2.41}],
    }
    assert agent_input(data, min_peak=0.8) == {
        "transcript": "run it",
        "audible_cues": [
            {"start": 0.08, "end": 0.265, "cue": "possible um or uh", "near": "run it"},
            {"start": 2.01, "end": 2.41, "cue": "pause"},
        ],
    }


def test_agent_filter_preserves_raw_prediction_and_abstains_on_weak_evidence():
    data = {
        "events": [
            {"kind": "laugh", "start": 0.0, "end": 0.3, "peak_score": 1.0},
            {"kind": "filler", "start": 0.5, "end": 0.9, "peak_score": 0.9599},
            {"kind": "filler", "start": 1.5, "end": 1.9, "peak_score": 0.96},
        ],
        "text": None,
        "words": [],
        "pauses": [],
    }
    result = agent_input(data, min_peak=0.96)
    assert result == {
        "transcript": None,
        "audible_cues": [{"start": 1.5, "end": 1.9, "cue": "possible um or uh"}],
    }
    assert len(data["events"]) == 3


class FakeSpeechEncoder:
    dtype = torch.float32
    device = "cpu"

    def __call__(self, x, output_hidden_states):
        assert output_hidden_states
        assert x.shape[1] == 81920 + 160
        assert torch.all(x[:, :80] == 0) and torch.all(x[:, -80:] == 0)
        h = x[:, 80:-80].reshape(-1, 256, 320).mean(2, keepdim=True)
        features = torch.cat([h.expand(-1, -1, 384), -h.expand(-1, -1, 384)], dim=-1)
        return SimpleNamespace(hidden_states=[features] * 13)


def test_wavlm_timing_remainder_and_rounded_codes(waveform, monkeypatch):
    encoder = FakeSpeechEncoder()
    monkeypatch.setattr(conversation_speech, "speech_encoder", lambda device: encoder)
    x = conversation_speech.speech_features(encoder, waveform, batch=1)
    assert x.shape == (66, 768)
    np.testing.assert_allclose(x, conversation_speech.speech_features(encoder, waveform, batch=2))
    model = ConversationModel("wavlm").eval()
    model.fingerprint = "test"
    model.thresholds = np.array([0.65, 0.8])
    packet = encode(waveform, model)
    codes = [i for segment in packet["segments"] for i in segment["ids"]]
    with torch.inference_mode():
        assert codes == pack_codes(model.codec.encode(torch.tensor(x).half().float())).tolist()
    assert decode(packet, model)["text"] is None
    for bad in (np.array([]), np.array([np.inf]), np.zeros((1, 1))):
        with pytest.raises(ValueError):
            conversation_speech.speech_features(encoder, bad)


def test_cli_auto_selects_conversation_packet_without_audio(waveform, checkpoint, tmp_path):
    sound, tokens, result, notes = [
        str(tmp_path / p) for p in ("input.wav", "codes.json", "data.json", "agent.json")
    ]
    save_wav(sound, waveform, RATE)
    options = ["--model", str(checkpoint)]
    assert main(["encode", sound, "--conversation", "--no-asr", "-o", tokens, *options]) == 0
    Path(sound).unlink()
    assert main(["decode", tokens, "-o", result, "--agent-input", notes, *options]) == 0
    assert json.loads(Path(notes).read_text()) == agent_input(json.loads(Path(result).read_text()))
    assert main(["decode", tokens, "-o", result, "--agent-input", tokens, *options]) == 1
    assert json.loads(Path(tokens).read_text())["format"] == CONVERSATION


def test_joint_packet_for_requested_or_automatically_aligned_phrases(waveform, monkeypatch, tmp_path):
    from adaptive_s2s import conversation_model
    from adaptive_s2s.conversation_units import CUES
    from adaptive_s2s.delivery_words import transcribe_words

    model = ConversationModel("wavlm", joint=True)
    path = tmp_path / "joint.pt"
    torch.save(
        {
            "frontend": "wavlm",
            "variant": "joint",
            "unit_labels": CUES,
            "weights": model.state_dict(),
            "thresholds": [0.5, 0.65],
        },
        path,
    )
    monkeypatch.setattr(conversation_model, "JOINT_MODEL", path)
    monkeypatch.setattr(conversation_speech, "speech_encoder", lambda device: FakeSpeechEncoder())
    utterance = Transcript("one, two", [Word("one,", 0, 0.5), Word("two", 1.0, 1.6)])
    monkeypatch.setattr(f"{transcribe_words.__module__}.transcribe_words", lambda audio: utterance)
    sound, packet, output, notes = [
        str(tmp_path / s) for s in ("a.wav", "codes.json", "cues.json", "agent.json")
    ]
    save_wav(sound, waveform, RATE)
    assert main(["encode", sound, "--joint", "-o", packet]) == 0
    Path(sound).unlink()
    assert main(["decode", packet, "--agent-input", notes, "-o", output]) == 0
    result = json.loads(Path(output).read_text())
    assert [p["source"] for p in result["phrases"]] == ["asr", "asr"]
    assert [p["text"] for p in result["phrases"]] == ["one,", "two"]
    assert set(result["phrases"][0]["cue_scores"]) == set(CUES)
    assert all(0 <= v <= 1 for v in result["phrases"][0]["cue_scores"].values())
    assert json.loads(Path(notes).read_text()) == agent_input(result)
    assert main(["decode", packet, "--span", "0", ".5", "--span", "4.8", "5.2", "-o", output]) == 0
    requested = json.loads(Path(output).read_text())["phrases"]
    assert [p["source"] for p in requested] == ["requested", "requested"]
    assert requested[0]["cue_scores"] == result["phrases"][0]["cue_scores"]
    data = json.loads(Path(packet).read_text())
    data["transcript"] = None
    same = decode(data, load_conversation(path), spans=[(0, 0.5), (4.8, 5.2)])
    assert same["phrases"] == requested
    for left, right in ((-0.1, 0.7), (0, 0.2), (0, 5.13), (5, 6), (1, 0), (0, float("nan"))):
        with pytest.raises(ValueError, match="in-range span"):
            decode(data, load_conversation(path), spans=[(left, right)])
    assert main(["decode", packet, "--span", "0", "5.13", "-o", output]) == 1


def test_agent_policy_uses_the_threshold_for_the_checkpoint_type():
    base = {
        "events": [
            {"kind": "filler", "start": i, "end": i + 0.25, "peak_score": value}
            for i, value in enumerate((0.9449, 0.945, 0.9549, 0.955))
        ],
        "text": None,
        "pauses": [],
        "words": [],
    }
    assert [c["start"] for c in agent_input(base)["audible_cues"]] == [3]
    assert [c["start"] for c in agent_input({**base, "phrases": []})["audible_cues"]] == [1, 2, 3]


def test_inline_delivery_keeps_punctuation_and_exact_transcript_spacing():
    from adaptive_s2s.conversation import annotated_text

    record = {
        "text": "Don't  stop. Try this.",
        "words": [
            {"text": "Do", "start": 0.0, "end": 0.2},
            {"text": "n't", "start": 0.2, "end": 0.3},
            {"text": "stop.", "start": 0.8, "end": 1.0},
            {"text": "Try", "start": 1.5, "end": 1.7},
            {"text": "this.", "start": 2.0, "end": 2.2},
        ],
        "events": [
            {"start": 1.71, "end": 1.995, "peak_score": 0.99, "kind": "filler"},
            {"start": 0.2, "end": 0.3, "peak_score": 0.99, "kind": "laugh"},
        ],
        "pauses": [{"start": 1.0, "end": 1.5}],
    }
    result = annotated_text(record)
    assert result == "Don't  stop. [pause 0.50s] Try [possible um/uh 0.29s] this."
    with pytest.raises(ValueError, match="Transcript differs"):
        annotated_text({**record, "text": "stop."})
    with pytest.raises(ValueError, match="transcript"):
        annotated_text({**record, "text": None, "words": []})


def test_detected_fillers_do_not_duplicate_existing_words():
    from adaptive_s2s.conversation import annotated_text

    record = {
        "text": "Um, right.",
        "words": [{"text": "Um,", "start": 0, "end": 0.5}, {"text": "right.", "start": 0.6, "end": 1.0}],
        "events": [{"start": 0.1, "end": 0.5, "peak_score": 0.971, "kind": "filler"}],
        "pauses": [],
    }
    assert annotated_text(record) == record["text"]


def test_no_asr_does_not_overwrite_an_export_with_missing_words(waveform, checkpoint, tmp_path):
    source, packet, result, export = [
        tmp_path / name for name in ("test.wav", "packet.json", "reading.json", "text.txt")
    ]
    save_wav(str(source), waveform, RATE)
    opts = ["--model", str(checkpoint)]
    assert main(["encode", str(source), "--conversation", "--no-asr", "-o", str(packet), *opts]) == 0
    export.write_text("keep this")
    assert main(["decode", str(packet), "--annotated-text", str(export), "-o", str(result), *opts]) == 1
    assert export.read_text() == "keep this"
    assert not result.exists()
    assert main(["decode", str(packet), "--annotated-text", str(result), "-o", str(result), *opts]) == 1


def test_nearest_word_preserves_first_match_for_overlaps_gaps_ties_and_unsorted_times():
    from adaptive_s2s.conversation import nearby

    words = [
        {"text": str(i), "start": t[0], "end": t[1]}
        for i, t in enumerate(
            [(0, 0.5), (0.3, 0.9), (0.6, 0.9), (1.7, 2), (2.1, 2.4), (2.4, 2.4), (2.7, 3)]
        )
    ]
    ends = [w["end"] for w in words]
    for start in np.arange(0, 5, 0.1):
        for seconds in (0, 0.38, 1.6):
            assert nearby(words, start, start + seconds, ends) == nearby(words, start, start + seconds)
    record = {
        "words": list(reversed(words)),
        "text": "",
        "events": [],
        "pauses": [{"start": 1.2, "end": 1.8}],
    }
    assert agent_input(record)["audible_cues"][0]["near"] == nearby(record["words"], 1.2, 1.8)


def test_recognizer_selection_keeps_identical_codes_and_events_but_updates_alignment(
    waveform, checkpoint, tmp_path, monkeypatch
):
    from adaptive_s2s import delivery_words
    from adaptive_s2s.types import Transcript, Word

    sound = tmp_path / "take.wav"
    save_wav(str(sound), waveform, RATE)
    before = Transcript("today", [Word("today", 0.1, 0.4)], model="test")
    after = Transcript("today", [Word("today", 0.2, 0.5)], model="test")
    monkeypatch.setattr(delivery_words, "transcribe_turbo", lambda audio: before)
    monkeypatch.setattr(delivery_words, "refine_times", lambda audio, words: after)
    options = ["encode", str(sound), "--model", str(checkpoint), "--conversation"]
    packets = []
    for mode in ["--no-asr", "--mlx-turbo", "--mlx-turbo-ctc"]:
        target = tmp_path / f"packet{mode}.json"
        assert main([*options, mode, "-o", str(target)]) == 0
        packets.append(json.loads(target.read_text()))
    assert packets[0]["segments"] == packets[1]["segments"] == packets[2]["segments"]
    assert packets[0]["transcript"] is None
    assert packets[1]["transcript"]["words"][0]["start"] == 0.1
    assert packets[2]["transcript"]["words"][0]["start"] == 0.2
    model = load_conversation(checkpoint)
    events = [decode(packet, model)["events"] for packet in packets]
    assert events[0] == events[1] == events[2]
    with pytest.raises(SystemExit):
        main([*options, "--no-asr", "--mlx-turbo", "-o", str(tmp_path / "invalid.json")])
