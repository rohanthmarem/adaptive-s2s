from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_distill

    return v6_distill


def test_three_depths_keep_normal_encode_and_exclude_future_audio(study):
    import torch

    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

    torch.set_num_threads(1)
    net = StreamingAffect(EncoderConfig(width=24, layers=6, dropout=0)).eval()
    signal = torch.randn(3, 20, 42)
    expected = net.encode(signal)[0]
    final, hidden = study.encode_depths(net, signal, (2, 4, 6))
    torch.testing.assert_close(expected, final)
    signal[:, 12:] += 20
    _, other = study.encode_depths(net, signal, (2, 4, 6))
    assert len(hidden) == len(other) == 3
    for a, b in zip(hidden, other, strict=True):
        torch.testing.assert_close(a[:, :3], b[:, :3])
        assert not torch.equal(a[:, 3:], b[:, 3:])
    with pytest.raises(ValueError):
        study.encode_depths(net, signal[:, :15], (2, 4, 6))
    assert all(not block._forward_hooks for block in net.layers)
    for bad in [(2, 4, 7), (4, 2), (4, 4), (0,)]:
        with pytest.raises(ValueError):
            study.encode_depths(net, signal, bad)


def test_identity_alignment_recovers_changes_and_ignores_future(study):
    import torch

    x = torch.randn(3, 16, 32)
    head = study.projection(x, x, 1e-6)
    level, delta = study.match_path(head, x, x)
    assert level.item() < 1e-5 and delta.item() < 1e-5
    level, delta = study.match_path(head, x, x.flip(1))
    assert min(level.item(), delta.item()) > 0.3
    assert torch.isfinite(torch.stack(study.match_path(head, x[:, :1], x[:, :1]))).all()


def test_student_is_the_only_encoder_trained_and_calibration_does_not_advance_rng(
    study,
):
    import torch

    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

    torch.set_num_threads(1)
    student = StreamingAffect(EncoderConfig(width=16, layers=3, dropout=0.12))
    teacher = StreamingAffect(EncoderConfig(width=24, layers=6))
    config = {
        "teacher_layers": [2, 4, 6],
        "student_layers": [1, 2, 3],
        "initialization": {"sample_windows": 2, "ridge": 0.01},
        "objective": {"change": 0.5, "weight": 0.6, "absolute": 1.0},
    }
    model = study.TeacherAlignment(teacher, config, "test")
    x = torch.randn(4, 16, 42)
    before = torch.get_rng_state()
    optim = model.initialize(student, x)
    assert student.training and not teacher.training
    assert torch.equal(before, torch.get_rng_state())
    assert set(optim) == set(model.heads.parameters())
    h, extra, parts = model(student, x + 0.2, x)
    assert h.shape == (4, 4, 16) and parts.shape == (2,)
    torch.testing.assert_close(extra, 0.6 * (parts[0] + 0.5 * parts[1]))
    extra.backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in optim)
    assert all(block.qkv.weight.grad.norm() > 0 for block in student.layers)
    assert not any("teacher" in key for key in student.state_dict())


def test_colab_rejects_unpaired_teacher(monkeypatch, tmp_path):
    import argparse

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_v6_colab

    options = argparse.Namespace(
        out=tmp_path,
        run="test",
        gpu="T4",
        ssl=None,
        init=None,
        spans=None,
        training=["--pretrain-only"],
        distill_from=tmp_path / "teacher.pt",
    )
    with pytest.raises(ValueError, match="distillation"):
        run_v6_colab.launch(options, tmp_path)


def test_both_runs_export_identical_size_and_match_initial_loss(
    study, tmp_path, monkeypatch
):
    import json
    import sys
    from dataclasses import asdict

    import numpy as np
    import torch
    import train_v6

    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    rng = np.random.default_rng(3)
    data = tmp_path / "shard.npz"
    np.savez(
        data,
        x=rng.integers(-80, 80, (6, 8, 4, 42), dtype=np.int8),
        speech=rng.standard_normal((6, 8, 96)),
        mid=rng.standard_normal((6, 8, 96)),
        final=rng.standard_normal((6, 768)),
    )
    index = tmp_path / "ssl.json"
    index.write_text(
        json.dumps(
            {
                "seconds": {"speech": 6 * 5.12},
                "shards": [{"path": data.name, "sha256": train_v6.digest(data)}],
            }
        )
    )
    small, large = tmp_path / "init.pt", tmp_path / "tutor.pt"
    for dest, width, depth in [(small, 16, 3), (large, 24, 6)]:
        cfg = EncoderConfig(width=width, layers=depth)
        torch.save(
            {
                "config": asdict(cfg),
                "weights": StreamingAffect(cfg).state_dict(),
                "pretraining": {"index_sha": train_v6.digest(index)},
            },
            dest,
        )
    design = tmp_path / "plan.json"
    spec = json.loads(Path("experiments/encoder_v6/distill_protocol.json").read_text())
    spec.update(
        initial=train_v6.digest(small),
        target=train_v6.digest(large),
        index_sha=train_v6.digest(index),
        student_layers=[1, 2, 3],
        teacher_layers=[2, 4, 6],
    )
    spec["continuation"].update(
        width=16, layers=3, codes=4, batch=2, epochs=2, dropout=0.12
    )
    design.write_text(json.dumps(spec))
    results = []
    for name, path in zip(spec["continuation"]["runs"], (None, large), strict=True):
        out = tmp_path / name
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "study",
                "--pretrain-only",
                "--smoke",
                "--job",
                name,
                "--name",
                name,
                "--init",
                str(small),
                "--index",
                str(index),
                "--out",
                str(out),
                "--seeds",
                "17",
                "--width",
                "16",
                "--layers",
                "3",
                "--codes",
                "4",
                "--batch",
                "2",
                "--pretrain-epochs",
                "2",
                "--pretrain-lr",
                ".00015",
                "--unit-weight",
                ".1",
            ],
        )
        args = train_v6.parse(pretraining=True)
        study.run(args, design, path)
        receipt = json.loads((out / "complete.json").read_text())
        assert receipt["outputs"]["pretrained.pt"] == train_v6.digest(
            out / "pretrained.pt"
        )
        assert receipt["outputs"]["continuation.json"] == train_v6.digest(
            out / "continuation.json"
        )
        result = torch.load(out / "pretrained.pt", weights_only=True)
        results.append((result, torch.random.get_rng_state()))
        assert np.isfinite(result["pretraining"]["loss"]).all()
    (left, s1), (right, s2) = results
    assert torch.equal(s1, s2)
    assert left["weights"].keys() == right["weights"].keys()
    assert not torch.equal(
        left["weights"]["frame.0.weight"], right["weights"]["frame.0.weight"]
    )
    assert "alignment" not in left["pretraining"]
    assert right["pretraining"]["alignment"]["teacher"] == spec["target"]
    with pytest.raises(ValueError, match="settings"):
        study.validate(args, spec, None)
    with pytest.raises(ValueError, match="artifacts"):
        study.validate(args, spec, small)


def test_colab_notebook_checks_and_runs_the_uploaded_source_without_file(monkeypatch, tmp_path):
    import sys

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_v6_colab import notebook_entry

    entry = tmp_path / "test_distill.py"
    entry.write_text("from pathlib import Path\nimport sys\nPath('stamp').write_text(Path(__file__).name + sys.argv[1])")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["kernel", "-run"])
    wrapper = notebook_entry(tmp_path, entry)
    exec(wrapper.read_bytes(), {"__name__": "__main__"})
    assert (tmp_path / "stamp").read_text() == entry.name + "-run"
    entry.write_text("raise AssertionError")
    with pytest.raises(ValueError, match="source"):
        exec(wrapper.read_bytes(), {"__name__": "__main__"})
