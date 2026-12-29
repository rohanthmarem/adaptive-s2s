import numpy as np
import pytest

from scripts import v6_persian_listen as listen


def test_expected_names_derive_from_the_protocol():
    assert listen.names() == [
        "mv_small",
        "mv_dual",
        "mv_top",
        "mv_speech",
        "mv_continued",
        "mv_wide",
        "guided_medium232",
        "wide_delta",
        "gated",
        "shallow",
        "late",
        "raw",
        "project",
        "isolated",
        "hybrid",
    ]


def test_three_seeds_eight_orders_four_controls_are_never_averaged_at_capture(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(listen, "ROOT", tmp_path)
    monkeypatch.setattr(listen.data, "N", 6)
    rng = np.random.default_rng(67)
    values = rng.standard_normal((3, 4, 8, 6, 8), dtype=np.float32)
    meta = {"digest": "original"}
    code = listen.record("mv_wide", values, meta, True)
    np.testing.assert_array_equal(listen.read("mv_wide", meta, code), values)
    np.testing.assert_array_equal(listen.read("mv_wide", meta), values)
    with pytest.raises(ValueError):
        listen.record("mv_wide", values[:, :, ::-1], meta, True)
    for name, x, params in [
        ("typo", values, meta),
        ("gated", values[:, :, :, :5], meta),
        ("gated", values.mean(axis=0), meta),
        ("gated", values.astype(float), meta),
        ("mv_wide", values, {"other": 1}),
    ]:
        with pytest.raises(ValueError):
            listen.record(name, x, params, True)
    with pytest.raises(ValueError):
        listen.read("mv_wide", meta, "wrong")
    assert not listen.path_for("gated").exists()


def test_schedule_reindexes_no_prior_cache_or_current_labels(monkeypatch):
    from scripts.v6_persian import timeline

    part = timeline(np.repeat(np.arange(3), 9))
    x = np.random.default_rng(4).normal(size=(3, 4, 8, 27, 8)).astype(np.float32)
    x[:, 2] = x[:, 2, :1]
    x[:, 3] = x[:, 3, :1]
    for draw, t in enumerate(part["rounds"]):
        x[:, 0, draw, t == 0] = x[:, 2, draw, t == 0]
        x[:, 1, draw, t == 0] = x[:, 2, draw, t == 0]
    listen.audit(x, part)
    for bad in [
        x[:, :2],
        x[:, :, :7],
        x[:, :, :, :26],
        x[:, :, :, :, :7],
        x.astype(float),
        x * float("nan"),
    ]:
        with pytest.raises(ValueError):
            listen.audit(bad, part)
    i = np.flatnonzero(part["rounds"][0] == 0)[0]
    for j in [0, 1, 2, 3]:
        y = x.copy()
        y[0, j, 0, i, 0] += 0.2
        with pytest.raises(ValueError):
            listen.audit(y, part)
