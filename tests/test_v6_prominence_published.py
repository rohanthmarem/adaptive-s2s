from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import v6_prominence_published as pub


def test_every_annotated_word_keeps_its_own_slot_even_if_shorter_than_a_frame():
    times, spoken = pub.intervals([["a", 0.1, 0.201], ["b", 0.201, 0.203], ["c", 0.237, 0.5]], 0.57)
    assert times.tolist() == [[0, 10], [10, 20], [20, 20], [20, 23], [23, 50], [50, 57]]
    assert spoken.tolist() == [False, True, True, False, True, False]
    words, _ = pub.intervals([["abc", 0, 0.071], ["x", 0.071, 0.8]], 0.8)
    assert words.tolist() == [[0, 7], [7, 80]]


def test_word_sums_use_exclusive_ends_and_no_padding():
    x = torch.arange(22, dtype=torch.float32).view(1, 2, 11)
    bounds = np.array([[0, 3], [3, 3], [3, 6], [7, 14]])
    expected = torch.tensor([[[3, 0, 12, 34], [36, 0, 45, 78]]], dtype=torch.float32)
    torch.testing.assert_close(pub.word_sums(x, bounds), expected)
    with pytest.raises(ValueError):
        pub.word_sums(x, np.array([[2, 1]]))


def test_identical_mel_cannot_see_word_tokens_or_scores():
    model = pub.Stack()
    torch.manual_seed(106)
    for p in model.parameters():
        torch.nn.init.uniform_(p, -0.05, 0.05)
    x = torch.randn(1, 80, 31)
    ranges = np.array([[0, 4], [4, 10], [10, 31]])
    frames = model.frame_encoder(model.input_layer(x))
    words = torch.stack([frames[..., i:j].sum(-1) for i, j in ranges], -1)
    expected = torch.sigmoid(model.output_layer(model.word_decoder(words))).ravel()
    torch.testing.assert_close(model(x, ranges), expected)
    assert sum(p.numel() for p in model.parameters()) == 250881
    with pytest.raises(ValueError):
        model(x.expand(2, -1, -1), ranges)


def test_source_verification_refuses_changes_before_import(tmp_path):
    f = tmp_path / "model.pt"
    f.write_bytes(b"bogus")
    with pytest.raises(ValueError):
        pub.load(f)
    with pytest.raises(ValueError):
        pub.verified_source(Path(__file__))


def test_held_pair_bootstrap_resamples_people_and_keeps_utterance_length_weighting():
    from scripts import v6_prominence_compare as compare

    y = np.array([0.6, 0.3, 0.1, 0.4, 0.9, 0.2, 0.7, 0.2])
    p = np.array([0.6, 0.1, 0.3, 0.2, 0.8, 0.4, 0.9, 0.45])
    q = np.array([0.2, 0.3, 0.1, 0.2, 0.6, 0.3, 0.2, 0.9])
    people = np.array([2, 2, 2, 5, 5, 5, 5, 5])
    report = compare.paired(y, p, q, people)
    actual = np.corrcoef(y, p)[0, 1] - np.corrcoef(y, q)[0, 1]
    assert report["delta"] == pytest.approx(actual)
    assert report["readers"] == 2
    assert report == compare.paired(y, p, q, people + 60)
    assert compare.paired(y, p, p, people)["delta95"] == pytest.approx((0.0, 0.0))
    with pytest.raises(ValueError):
        compare.paired(y, p, p[:-1], people)


def test_download_recipe_uses_fixed_commits_and_rejects_wrong_modules(tmp_path):
    import io
    from hashlib import sha256
    from unittest.mock import patch

    import requests

    items = list(pub.assets())
    assert {p.name for p, _, _ in items} == {"model.pt", *pub.SPEC["modules"]}
    assert len(items) == 6
    assert all("/main/" not in url and url.startswith("https://") for _, url, _ in items)
    assert next(url for p, url, _ in items if p.name == "model_core.py").endswith(
        "/emphases/model/core.py"
    )
    dest = tmp_path / "release" / "module.py"
    url = "https://example.invalid/reference.py"
    checked = sha256(b"expected").hexdigest()

    def sample(content):
        item = requests.Response()
        item.status_code = 200
        item.raw = io.BytesIO(content)
        return item

    with patch("requests.get", return_value=sample(b"altered")):
        with pytest.raises(ValueError):
            pub.retrieve(dest, url, checked)
        assert not dest.exists()
    with patch("requests.get", return_value=sample(b"expected")):
        pub.retrieve(dest, url, checked)
    assert dest.read_bytes() == b"expected"
    with patch("requests.get", side_effect=AssertionError):
        pub.retrieve(dest, url, checked)
        dest.write_bytes(b"unexpected")
        with pytest.raises(ValueError):
            pub.retrieve(dest, url, checked)


def test_archive_validation_distinguishes_gaps_from_words_even_when_counts_match():
    stamps = np.array([0.0, 0.0, 1.0, 0.25])
    response = {
        "spoken": stamps[[0, 1]],
        "nonspeech": stamps[[2, 3]],
        "without_silence": np.ones(2),
        "positions": np.array([True, True, False, False]),
    }
    pub.validate(response, words=2, gaps=2)
    for name, v in [
        ("positions", np.array([True, False, False, False])),
        ("positions", np.array([1, 0, 0, 1])),
        ("nonspeech", np.array([np.nan, 0.5])),
        ("spoken", np.array([[0.1, 0.2]])),
        ("extra", np.ones(1)),
    ]:
        with pytest.raises(ValueError):
            pub.validate(response | {name: v}, words=2, gaps=2)
