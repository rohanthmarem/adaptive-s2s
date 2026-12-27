import io
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from scripts import v6_recorded_ko as ko


def test_asr_punctuation_is_discarded_without_generating_words():
    assert ko.clean("  누구, 잡혀갔어요?\n") == "누구 잡혀갔어요"
    assert ko.clean("1.2 가요—요?!") == "12 가요요"
    assert ko.clean(" ! ") == ""
    assert ko.clean(ko.clean("A  1")) == "A 1"
    with pytest.raises(TypeError):
        ko.clean(None)


def test_packet_and_recognizer_get_identical_unpadded_floats():
    stream = Mock()
    stream.finish.return_value = bytes(range(64))
    pcm = np.arange(1599, dtype=np.float32) / 1600
    source = io.BytesIO()
    sf.write(source, pcm, 16000, format="WAV", subtype="FLOAT")
    hear = Mock(return_value="네")
    result = ko.read_turn(source.getvalue(), stream, hear)
    frames = [x.args[0] for x in stream.push.call_args_list]
    assert list(map(len, frames)) == [512, 512, 512, 63]
    np.testing.assert_array_equal(np.concatenate(frames), pcm)
    np.testing.assert_array_equal(hear.call_args.args[0], pcm)
    stream.finish.assert_called_once_with()
    assert result["packet"] == bytes(range(64)).hex()
    assert result["transcript"] == "네"
    assert result["audio_s"] == len(pcm) / 16000
    with pytest.raises(ValueError):
        ko.read_turn(source.getvalue(), stream, lambda x: "네?")


def test_wave_writer_is_mono_and_refuses_to_overwrite(tmp_path):
    path = tmp_path / "turn.wav"
    voice = Mock()
    voice.synthesize.return_value = np.linspace(-2, 2, 4410)
    pcm = ko.synthesize(voice, "Who went?")
    voice.synthesize.assert_called_once_with("Who went?")
    ko.render(path, pcm)
    output, rate = sf.read(path)
    assert output.shape == (4410,)
    np.testing.assert_allclose(output, pcm, atol=1 / 32768)
    assert rate == 24000
    with pytest.raises(FileExistsError):
        ko.render(path, pcm)
    for bad in [np.zeros(0), np.zeros(512), np.ones((4, 2)), np.array([np.nan])]:
        voice.synthesize.return_value = bad
        with pytest.raises(ValueError):
            ko.synthesize(voice, "A")


def test_fail_closed_on_partial_or_control_token_output():
    assert ko.spoken_text({"text": " Ready? ", "limited": False}) == "Ready?"
    assert not ko.spoken_text({"text": "Go", "limited": True})
    for bad in ["", " ", "<|im_start|>Sure", "special|>", "..."]:
        assert not ko.spoken_text({"text": bad, "limited": False})


def test_prompt_mismatch_cannot_be_hidden_as_missing_data(monkeypatch):
    from inkling_duplex.turn_language import PromptOverflow
    from scripts import v6_turn_reply as call

    translation = ko.Translator.__new__(ko.Translator)
    translation.prefix = {"MALE": Mock()}
    translation.vocab, translation.lm = Mock(), Mock()
    for text in ("", "가" * 129):
        outcome = translation("MALE", text, b"123", "text")
        assert outcome["reason"] == "asr"
    prepare = Mock(side_effect=PromptOverflow("excessive"))
    monkeypatch.setattr(call, "prepare", prepare)
    assert translation("MALE", "네", b"123", "text")["reason"] == "length"
    prepare.side_effect = ValueError("incompatible audio IDs")
    with pytest.raises(ValueError, match="incompatible"):
        translation("MALE", "네", b"123", "text")
