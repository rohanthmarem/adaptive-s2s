import io

import numpy as np
import pytest
import soundfile as sf

from scripts import v6_slue_data as data


def example(n, path="id10809_3f_74-4324x_00000"):
    buf = io.BytesIO()
    sf.write(buf, np.linspace(-0.5, 0.5, n, dtype=np.float32), 16000, format="FLAC")
    return {"file": path, "audio": {"bytes": buf.getvalue()}}


def test_interview_ids_keep_all_underscores_inside_the_video_key():
    assert data.key("id10809_3f_74-4324x_00000") == ("id10809", "id10809_3f_74-4324x")
    with pytest.raises(ValueError):
        data.key("../x")


def test_only_waveforms_and_ids_are_available_during_preparation(tmp_path):
    records = [example(1280), example(2561, "id11040_Bb3g7f-98fe_00003")]

    def mock(audio):
        return (np.full((len(audio) // 320, 42), audio.mean()),)

    path = tmp_path / "01.npz"
    desc = data.prepare(records, path, {"archive": "fake"}, mock)
    assert len(list(tmp_path.iterdir())) == 2
    assert desc["clips"] == 2
    null = data.prepare(records, path, {"archive": "fake"}, None)
    assert null == desc
    with np.load(path) as z:
        assert z["x"].shape == (16, 42)
        np.testing.assert_array_equal(z["ticks"], [1, 3])
        assert [len(a) for a in data.audio(z)] == [1280, 2561]
    records[0]["label"] = "unknown"
    with pytest.raises(ValueError):
        data.prepare(records, path, {"archive": "fake"}, mock)


def test_do_not_let_a_repeated_interview_clip_cross_shards():
    with pytest.raises(ValueError):
        data.check_index(["id10809_3f_74-4324x_00000"] * 2, 2)
