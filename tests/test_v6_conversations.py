from pathlib import Path

import numpy as np


def test_pretraining_blocks_speakers_even_across_meetings(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_conversations import partition

    rows = [
        {"meeting": "a", "source": "ami", "split": "train", "speakers": {"A": "p"}},
        {"meeting": "b", "source": "ami_scenario", "split": "train", "speakers": {"B": "p"}},
        {"meeting": "c", "source": "ami", "split": "train", "speakers": {"A": "q"}},
        {"meeting": "d", "source": "sbc", "split": "validation", "speakers": ["0001"]},
        {"meeting": "e", "source": "sbc", "split": "train", "speakers": ["0001", "0002"]},
        {"meeting": "f", "source": "sbc", "split": "train", "speakers": ["0003"]},
    ]
    pairs = [{"meeting": "a", "corpus": "ami", "speaker": "p", "split": "test"}]
    allowed, excluded = partition(rows, pairs)
    assert [r["meeting"] for r in allowed] == ["c", "f"]
    assert excluded == {"a": "meeting", "b": "speaker", "d": "meeting", "e": "speaker"}


def test_pretraining_quantization_is_symmetric(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_ssl_cache import quantize

    x = np.linspace(-4, 4, 1000)
    out = quantize(x)
    assert out.dtype == np.int8
    np.testing.assert_allclose(out / 31.75, x, atol=0.016)
    np.testing.assert_array_equal(quantize(np.array([-9, 9])), [-127, 127])
