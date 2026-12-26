from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
import torch


@pytest.fixture
def local(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_local_events

    return v6_local_events


def test_reparans_uses_replacement_words_only_and_resolves_nested_ranges(local):
    xml = ElementTree.fromstring("""
        <root>
          <dsfl>
            <pointer role="dsfl-type" href="dsfl-types.xml#id(ami_dsfl_12)"/>
            <dsfl>
              <pointer role="dsfl-type" href="dsfl-types.xml#id(ami_dsfl_19)"/>
              <child href="m.words.xml#id(m.1)"/>
            </dsfl>
            <dsfl>
              <pointer role="dsfl-type" href="dsfl-types.xml#id(ami_dsfl_18)"/>
              <dsfl><child href="m.words.xml#id(m.2)..id(m.4)"/></dsfl>
            </dsfl>
          </dsfl>
        </root>""")
    names = [f"m.{i}" for i in range(6)]
    assert local.reparans(xml, names) == {"m.2", "m.3", "m.4"}
    with pytest.raises(ValueError):
        local.reparans(xml, names[:4])


def test_partial_labels_do_not_convert_unannotated_repair_or_silence_to_negative(local):
    events = np.array([[0, 1], [0, 0], [-1, 0], [1, 0]], np.int8)
    overlap = np.array([1, 0, 1, 2])
    words = [(0., .16, False), (.16, .32, True)]
    target = local.labels(events, overlap, words, annotated=False)
    assert target[:, 2].tolist() == [0, -1, 0, 1]
    assert target[:, 3].tolist() == [-1] * 4
    assert target[:, 4].tolist() == [0, 1, 0, 1]
    assert target[2, 0] == -1
    assert local.labels(events, overlap, words, annotated=True)[:, 3].tolist() == [0, 0, 1, 1]


def test_alignment_uses_common_output_times_without_crossing_windows(local):
    x = torch.arange(2 * 64).view(2, 64, 1)
    now, late = local.aligned(x, 0), local.aligned(x, 2)
    assert now.shape == late.shape == (2, 54, 1)
    assert torch.equal(now + 2, late)
    assert late[:, -1, 0].tolist() == [63, 127]
    with pytest.raises(ValueError):
        local.aligned(x, -1)


def test_event_projection_reproduces_logits_and_ignores_held_back_values(local):
    generator = torch.Generator().manual_seed(83)
    x = torch.randn(30, 54, 6, generator=generator)
    y = (x[:, :, :5] > 0).float()
    y[:3] = -1
    fitted = local.fit(x, y, epochs=8)
    scores = local.logits(fitted, x)
    x[:3] = torch.nan
    repeated = local.fit(x, y, epochs=8)
    torch.testing.assert_close(fitted, repeated)
    assert scores.shape == y.shape
    assert ((scores[3:] > 0) == (y[3:] > 0)).float().mean() > 0.82
    assert torch.isfinite(scores).all()
    with pytest.raises(ValueError):
        local.fit(x, y.fill_(-1))


def test_event_comparison_uses_paired_teams_and_hides_missing_roles(local):
    from v6_event_probe import compare, metrics

    teams = np.repeat(["a", "b", "c"], 2)
    values = torch.zeros(6, 4, 5)
    values[:, 1:3] = 1
    scores = values * 12 - 6
    values[2:, :, 3] = -1
    good = metrics(values, scores, teams)
    wrong = metrics(values, -scores, teams)
    assert good["laugh"]["average_precision"] == 1
    assert good["laugh"]["shifted_ap"] == 0.5
    assert good["reparans"]["positives"] == 4
    report = compare(good, wrong)
    assert report["word_end"]["ci95"] == [0.5, 0.5]
    assert report["reparans"]["ci95"] is None
    assert set(metrics(values, scores[:, :, :3], teams)) == set(local.EVENTS[:3])


def test_bounded_projection_matches_dense_for_strided_half_and_partial_labels(local):
    generator = torch.Generator().manual_seed(311)
    x = torch.randn(73, 29, 80, generator=generator).half()[:, 2:-2]
    y = (x[:, :, :5] > 0).float()
    y[::3, :, -1] = -1
    y[:8] = -1
    x[:8] = torch.nan
    expected = local.fit(x, y, epochs=3)
    actual = local.fit(x, y, epochs=3, bounded=True)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
    assert torch.isnan(x[:8]).all()
