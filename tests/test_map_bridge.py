import numpy as np
import pytest
import torch

from adaptive_s2s.audio_hnet import UniformTickChunker
from adaptive_s2s.map_bridge import ChunkDecision, contour, exchange, prepare


def block():
    rng = np.random.default_rng(660)
    total, width = 19, 8
    frames = rng.normal(size=(total * 4, 42)).astype("f")
    frames[:, 36] = rng.choice([-1.0, 1.0], len(frames))
    return {
        "frames": frames,
        "energy": rng.random(total, dtype=np.float32),
        "quality": rng.random(total, dtype=np.float32),
        "length": np.array([2, 6, 11]),
    }, rng.normal(size=(total, width)).astype("f")


def test_chunk_evidence_equals_endpoint_model_and_ignores_the_next_move():
    raw, hidden = block()
    chunk, valid = prepare(raw, hidden, "alpha157")
    assert chunk.shape == (3, 3, 12)
    assert valid.tolist() == [
        [True, False, False],
        [True, True, False],
        [True, True, True],
    ]
    start = 0
    for i, length in enumerate(raw["length"]):
        span = slice(start, start + length)
        inputs = [
            torch.from_numpy(x[span])[None]
            for x in [hidden, raw["energy"], raw["quality"]]
        ]
        expected = UniformTickChunker(8)(inputs[0], energy=inputs[1], snr=inputs[2])
        torch.testing.assert_close(chunk[i, valid[i]], expected.embeddings[0])
        start += length
    altered = hidden.copy()
    altered[2:] *= -8.0
    other, _ = prepare(raw, altered, "alpha157")
    torch.testing.assert_close(chunk[0], other[0])
    timing, _ = prepare(raw, None, "timing")
    torch.testing.assert_close(timing, chunk[..., -4:])


def test_voice_shape_ignores_pitch_where_voicing_is_absent():
    raw, _ = block()
    x = torch.from_numpy(raw["frames"])
    v = contour(x)
    x[x[:, 36] < 0, 33:36] = 200.0
    torch.testing.assert_close(contour(x), v)
    assert torch.isfinite(v).all()
    z = torch.zeros(24, 42)
    assert torch.isfinite(contour(z)).all()


def test_exchanges_stay_within_text_and_role_and_never_use_targets():
    rows = [
        {"id": str(i), "text": w, "role": r}
        for i, (w, r) in enumerate(
            [
                ("right", "g"),
                ("right", "f"),
                ("right", "g"),
                ("mhm", "f"),
                ("right", "g"),
            ]
        )
    ]
    swaps = exchange(rows, 17)
    assert sorted(swaps) == list(range(len(rows)))
    assert all(i != swaps[i] for i in [0, 2, 4])
    assert swaps[1] == 1 and swaps[3] == 3
    assert list(exchange([dict(r, target=1) for r in rows], 17)) == list(swaps)


def test_head_is_invariant_to_padding_and_rejects_unobserved_moves():
    x, valid = prepare(*block(), "joint20")
    head = ChunkDecision(x.size(2), 16, 0.1).eval()
    head.calibrate(x, valid)
    logits = head(x, valid)
    assert logits.shape == (3,)
    altered = x.masked_fill(~valid[..., None], float("nan"))
    torch.testing.assert_close(head(altered, valid), logits)
    for i, n in enumerate(valid.sum(1)):
        torch.testing.assert_close(
            head(x[i : i + 1, :n], valid[i : i + 1, :n]), logits[i : i + 1]
        )
    with pytest.raises(ValueError):
        head(x, torch.zeros_like(valid))
