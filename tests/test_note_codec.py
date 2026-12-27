import json
import sys

import pytest

from adaptive_s2s.note_codec import NoteCodec


def example(size, text="I… agree!"):
    tokens = []
    for i in range(size):
        item = dict(start_ms=i * 80, end_ms=(i + 1) * 80, available_ms=(i + 3) * 80,
                    speech_id=i % 256, delivery_id=255 - i % 256, tone_id=i % 2)
        if i >= 8:
            item.update(event_id=i % 256, event_scores={"unsafe": 1.0})
        tokens.append(item)
    return dict(words=[dict(text=" I…", start=0, end=0.16, prob=0.4),
                       dict(text=" agree!", start=0.16, end=1.1, prob=0.5, affect={"forbidden": 1})],
                text=text, audio_ms=(size + 2) * 80 + 33.25, tick_ms=80, delay_ms=160,
                codes_per_stream=256, tokens=tokens, context={"stride_ms": 2560, "overlap_ms": 1280})


def codebook(label="happy"):
    return NoteCodec(["angry", "disgusted", "fearful", label, "neutral", "sad", "calm", "surprised"],
                     ["laugh", "filled_pause", "overlap", "reparans", "word_end"],
                     [[1.0, -1.0] + [0.0] * 6, [-1.0, 1.0] + [0.0] * 6] * 128,
                     [[i / 255.0] * 5 for i in range(256)], 8, 2, 32)


def test_recover_only_words_and_ids_from_fixed_width_note():
    c = codebook()
    tables = c.serialize()
    assert len(tables) < 14000
    trace = example(20)
    binary = c.pack(trace)
    assert b"unsafe" not in binary and b"forbidden" not in binary
    assert len(c.pack(example(200))) - len(binary) < 4 * 180 + 4
    result = NoteCodec.load(tables).unpack(binary)
    assert result["text"] == trace["text"] and result["uncovered_tail_ms"] == 193.25
    assert result["context"] == trace["context"]
    assert "tone_prefix" not in result["words"][0]
    word = result["words"][1]
    assert (word["text"], word["prob"]) == (" agree!", 0.5)
    assert word["tone_prefix"]["available_ms"] == 1040
    assert word["tone_prefix"]["count"] == 11
    assert word["tone_prefix"]["target_end_ms"] == 880
    assert word["tone_prefix"]["probs"]["angry"] > word["tone_prefix"]["probs"]["disgusted"]
    assert word["event_peaks"]["laugh"] == pytest.approx(13 / 255)
    assert word["events_available_ms"] == 1280
    assert result["tokens"][3]["word_index"] == 1
    assert result["tokens"][-1]["word_index"] is None
    for old, new in zip(trace["tokens"], result["tokens"], strict=True):
        for key in ("start_ms", "end_ms", "available_ms", "speech_id", "delivery_id", "tone_id", "event_id"):
            assert old.get(key) == new.get(key)
        assert ("event_scores" in old) == ("event_scores" in new)


def test_rejects_wrong_vocabulary_corruption_invalid_codes_and_gap():
    c = codebook()
    binary = c.pack(example(15))
    with pytest.raises(ValueError):
        codebook("different").unpack(binary)
    for corrupt in [binary[:-1], binary + b"x", binary[:5], b"quux" + binary[4:]]:
        with pytest.raises(ValueError):
            c.unpack(corrupt)
    with pytest.raises(ValueError):
        NoteCodec.load(c.serialize()[:-1])
    for change in [{"event_id": 1}, {"tone_id": 256}, {"delivery_id": -1}, {"available_ms": 10}, {"speech_id": True}]:
        value = example(13)
        value["tokens"][0].update(change)
        with pytest.raises(ValueError):
            c.pack(value)
    wrong = example(19)
    wrong["tokens"].pop()
    with pytest.raises(ValueError):
        c.pack(wrong)


def test_empty_audio_and_short_prefix_before_events():
    c = codebook()
    for n in [0, 1, 8]:
        trace = example(n)
        trace.update(text=None, words=[])
        if n == 0:
            trace["audio_ms"] = 12.375
        decoded = c.unpack(c.pack(trace))
        assert not any("event_id" in row for row in decoded["tokens"])
        assert len(decoded["tokens"]) == n
        assert not decoded["words"] and decoded["text"] is None


def test_decoding_does_not_change_when_future_codes_change():
    c = codebook()
    full = example(100)
    a = c.unpack(c.pack(full))
    full["tokens"][11]["tone_id"] = 0
    b = c.unpack(c.pack(full))
    assert a["words"][1]["tone_prefix"] == b["words"][1]["tone_prefix"]


def test_decoder_runs_as_a_standalone_stdlib_program(tmp_path):
    import subprocess

    c = codebook()
    note, tables, out = [tmp_path / k for k in ("note.s2n", "codebook.s2b", "result.json")]
    note.write_bytes(c.pack(example(14)))
    tables.write_bytes(c.serialize())
    subprocess.run([sys.executable, "-I", "-S", "src/adaptive_s2s/note_codec.py", str(note),
                    "--tables", str(tables), "--out", str(out)], check=True)
    assert len(json.loads(out.read_text())["tokens"]) == 14


def test_accept_native_recognizer_scalars_and_reject_coercible_text():
    import numpy as np

    codec = codebook()
    trace = example(16)
    first = trace["words"][0]
    first.update(start=np.float64(0), end=np.float64(.16), prob=np.float32(.4))
    assert codec.unpack(codec.pack(trace))["words"][0]["prob"] == pytest.approx(.4)
    for prob in [True, "0.9", float("nan"), 1.2]:
        first.update(prob=prob)
        with pytest.raises(ValueError):
            codec.pack(trace)


def test_focus_stream_is_one_byte_per_word_after_the_utterance():
    from adaptive_s2s.note_codec import split

    codec = codebook()
    trace = example(20)
    old = codec.pack(trace)
    trace["focus"] = {"kind": "requested_emphasis", "available_ms": trace["audio_ms"]}
    trace["words"][0]["focus_id"] = 147
    packet = codec.pack(trace)
    assert packet[:4] == b"S2N2"
    assert len(split(b"S2N2", packet)[1]) == len(split(b"S2N1", old)[1]) + 2
    result = codec.unpack(packet)
    assert result["focus"] == trace["focus"]
    assert result["words"][0]["focus_id"] == 147
    assert "focus_id" not in result["words"][1]
    assert "focus" not in codec.unpack(old)
    trace["words"][0]["focus_id"] = -2
    with pytest.raises(ValueError):
        codec.pack(trace)
    trace["words"][0]["focus_id"] = 12
    trace["focus"]["available_ms"] = 60
    with pytest.raises(ValueError):
        codec.pack(trace)


def test_profiled_voice_note_round_trip_preserves_words_and_local_peaks(tmp_path):
    from scripts.v6_recorded_note import decode, package, save

    trace = example(20)
    trace["focus"] = {"available_ms": trace["audio_ms"], "kind": "requested_emphasis"}
    trace["words"][0]["focus_id"] = 180
    trace["words"][1]["focus_id"] = 20
    profile = {"encoder": "a" * 64, "projection": "b" * 64, "min_gap_exclusive": 81}
    payload = package(trace, codebook(), profile)
    destination = tmp_path / "note"
    with pytest.raises(ValueError):
        save(destination, payload | {"../words.json": b""})
    save(destination, payload)
    read = decode(destination)
    assert read["text"] == trace["text"]
    assert read["highlights"][0]["word"] == 1
    assert read["highlights"][0]["text"] == trace["words"][0]["text"]
    assert "tone_prefix" in read["words"][1]
    assert read["profile"]["projection"] == profile["projection"]
    with pytest.raises(FileExistsError):
        save(destination, payload)
    (destination / "speech.s2n").write_bytes(payload["speech.s2n"][:-1])
    with pytest.raises(ValueError):
        decode(destination)


def test_no_unprofiled_codes_or_mismatched_text_in_spoken_notes():
    from scripts.v6_recorded_note import package

    profile = {"encoder": "a" * 64, "projection": "b" * 64, "min_gap_exclusive": 81}
    with pytest.raises(ValueError):
        package(example(20), codebook(), profile)
    trace = example(20, "words from another clip")
    trace["focus"] = {"available_ms": trace["audio_ms"], "kind": "requested_emphasis"}
    with pytest.raises(ValueError):
        package(trace, codebook(), profile)


def test_temporal_alerts_keep_confirmation_time_and_confidence_even_before_code_burn_in():
    book = codebook()
    trace = example(14)
    unchanged = book.pack(trace)
    alert = {"event": "filled_pause", "word_index": 1, "start_ms": 80, "end_ms": 240, "available_ms": 400, "score": 0.988812}
    trace["alerts"] = [alert]
    packet = book.pack(trace)
    assert packet[:4] == unchanged[:4]
    assert 0 < len(packet) - len(unchanged) < 64
    assert book.unpack(packet)["alerts"] == trace["alerts"]
    assert "alerts" not in book.unpack(unchanged)
    for bad in [{"available_ms": 320},{"start_ms": -1},{"score": float("nan")},{"event": "urgent"},
                {"word_index": 0},{"end_ms": 400},{"score": True}]:
        with pytest.raises(ValueError):
            book.pack({**trace,"alerts":[alert | bad]})
    with pytest.raises(ValueError):
        book.pack({**trace,"alerts":[alert,alert]})


def test_note_alert_payload_rejects_out_of_grid_and_duplicate_records():
    from adaptive_s2s.note_codec import envelope, split

    book = codebook()
    raw = book.pack(example(3))
    meta, data = split(raw[:4],raw)
    for bad in [[[3,1,.98]],[[0,1,.98]],[[2,2,.99]],[[2,1,1.3]],[[True,0,1]],[[1,1,.9],[2,1,.95]],[None],{}]:
        with pytest.raises(ValueError):
            book.unpack(envelope(raw[:4],{**meta,"alert_ticks":bad},data))


def test_profiled_voice_note_for_a_text_model_preserves_alert_evidence(tmp_path):
    from adaptive_s2s.voice_prompt import view
    from scripts.v6_recorded_note import decode, package, save

    trace = example(20)
    trace["focus"] = {"available_ms": trace["audio_ms"], "kind": "requested_emphasis"}
    trace["words"][0]["focus_id"] = 180
    trace["words"][1]["focus_id"] = 20
    trace["alerts"] = [
        {
            "event": "filled_pause",
            "word_index": 1,
            "start_ms": 80,
            "end_ms": 240,
            "available_ms": 400,
            "score": 0.9901,
        }
    ]
    profile = {"encoder": "a" * 64, "projection": "b" * 64, "min_gap_exclusive": 81}
    destination = tmp_path / "voice"
    save(destination, package(trace, codebook(), profile))
    doc = decode(destination)
    assert doc["alerts"] == trace["alerts"]
    assert view(doc)["delivery"] == [
        {"cue": "emphasis", "text": "I…", "word": 1, "at_ms": 80},
        {"cue": "filled_pause", "near_word": 2, "at_ms": 160},
    ]
    assert (
        json.loads((destination / "words.json").read_bytes())["alerts"]
        == trace["alerts"]
    )
