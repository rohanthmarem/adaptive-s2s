import hashlib
import io
import sys
import wave
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from policy_iud.audio import inspect
from policy_iud.catalog import recordings, section, template, verify_blob


def test_noun_verb_substitutions_do_not_cross_template_boundaries():
    original = "Bring a silver star from that bag to the tower."
    assert template(original) == template("Move the large blue key from a box to an office.")
    assert template(original) != template("Move a key from a box beside a tower.")
    assert section(False, False) == "fit"
    assert section(True, False) == "new_speaker"
    assert section(False, True) == "new_instruction"
    assert section(True, True) == "blind"


def test_padded_directories_must_bind_to_the_same_speaker():
    wave_name = "data/pid_f010/pid_f11_001_i2.wav"
    with pytest.raises(ValueError, match="speaker tokens disagree"):
        recordings({wave_name: {"sha": "2" * 40, "size": 600000}})
    with pytest.raises(ValueError, match="cross-reference"):
        recordings({wave_name.replace("f11", "f10"): {"sha": "2" * 40, "size": 600000}})


def test_source_identity_requires_content_and_length():
    content = b"abcd"
    row = {"size": 4, "sha": hashlib.sha1(b"blob 4\0" + content).hexdigest()}
    verify_blob(row, content)
    with pytest.raises(ValueError):
        verify_blob(row | {"size": 5}, content)
    with pytest.raises(ValueError):
        verify_blob(row, b"efgh")


def test_stereo_identity_is_verified_separately_from_the_wave_container():
    def clip(raw):
        handle = io.BytesIO()
        with wave.open(handle, "wb") as stream:
            stream.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
            stream.writeframes(raw)
        return handle.getvalue()

    pcm = b"\x04\x00\x02\x00" * 30000
    source = clip(pcm)
    assert inspect(source) == {
        "channels": 2, "frames": 30000, "pcm": hashlib.sha256(pcm).hexdigest(),
        "wave": hashlib.sha256(source).hexdigest(), "bytes": len(source),
    }
    for bad in (clip(bytes(len(pcm))), source[:-1], clip(pcm[:8])):
        with pytest.raises(ValueError):
            inspect(bad)
