from types import SimpleNamespace as Bag

import pytest

from scripts.reasoning_direct_store import digest, file_hash, read, save, sha
from scripts.reasoning_styletalk_audio import key_for
from scripts.v6_style_custody import check_fit, release, train_records


def fixture(base):
    config = {
        "population": {"pairs": 83, "priority": ["timing_soft", "timing_hard", "causal42_soft"]}
    }
    folds = []
    for fold in range(5):
        file = f"fold_{fold}.jsonl"
        (base / file).write_bytes(bytes([fold]))
        folds.append({"fold": fold, "file": file, "sha256": file_hash(base / file)})
    save(base / "partition.json", {})
    lock = {"folds": folds, "partition": file_hash(base / "partition.json")}
    save(base / "oof_lock.json", lock)
    save(base / "checks.json", {"passed": 21})
    calls = [{"success": True, "finite": True, "iterations": 7} for _ in range(180)]
    save(base / "convergence.json", calls)
    metrics = {
        "pairs": 83,
        "complete": {"timing_soft": 18, "timing_hard": 18, "causal42_soft": 16},
        "selected": "timing_soft",
        "order_effects": 0,
    }
    save(base / "comparison.json", metrics)
    (base / "final").mkdir()
    pins = {}
    for k in ("dictionary.json", "weights.npz"):
        (base / "final" / k).write_bytes(k.encode())
        pins[k] = sha(k.encode())
    final = {
        "training_only": True,
        "registration": digest(config),
        "selected": metrics["selected"],
        "primary": "small_soft",
        "pins": pins,
        "comparison": digest(metrics),
        "oof_lock": digest(lock),
    }
    save(base / "predictor.json", final)
    run = {
        "held_access": False,
        "training_only": True,
        "predictor": digest(final),
        "final": final,
        "metrics": metrics,
        "oof": lock,
        "freeze": "0" * 40,
        "lock": "a" * 64,
        "solver_proof": {
            "sha256": digest(calls),
            "total": 180,
            "maxiter": 2400,
            "all_successful": True,
        },
    }
    save(base / "training.json", run)
    guard = {
        k: file_hash(base / (k + ".json"))
        for k in ("training", "checks", "predictor", "convergence")
    }
    guard["ok"] = True
    save(base / "guard.json", guard)
    return config


def check(base, config):
    return check_fit(
        base, digest(read(base / "guard.json")), config, digest(config), "a" * 64, "0" * 40
    )


def rewrite(path, value):
    path.unlink()
    save(path, value)


def test_all_digests_and_priority(tmp_path):
    config = fixture(tmp_path)
    pin = check(tmp_path, config)
    assert pin["predictor"] == file_hash(tmp_path / "predictor.json")
    assert pin["selected"] == "timing_soft"
    assert pin["guard"] == file_hash(tmp_path / "guard.json")
    config["population"]["priority"].reverse()
    with pytest.raises(ValueError):
        check(tmp_path, config)


@pytest.mark.parametrize(
    "name",
    [
        "checks.json",
        "training.json",
        "predictor.json",
        "convergence.json",
        "fold_3.jsonl",
        "oof_lock.json",
        "partition.json",
        "comparison.json",
        "final/weights.npz",
        "final/dictionary.json",
    ],
)
def test_modified_input_stops_before_export(tmp_path, name):
    config = fixture(tmp_path)
    (tmp_path / name).write_bytes(b"{}")
    with pytest.raises(ValueError):
        check(tmp_path, config)


@pytest.mark.parametrize(
    "field,bad",
    [("training_only", False), ("held_access", True), ("freeze", "1" * 40), ("lock", "0" * 64)],
)
def test_changed_provenance_with_fresh_aggregate(tmp_path, field, bad):
    config = fixture(tmp_path)
    path = tmp_path / "training.json"
    rewrite(path, read(path) | {field: bad})
    guard = tmp_path / "guard.json"
    rewrite(guard, read(guard) | {"training": file_hash(path)})
    with pytest.raises(ValueError):
        check(tmp_path, config)


def test_unverified_fit_prevents_access(tmp_path, monkeypatch):
    import scripts.v6_style_custody as subject

    monkeypatch.setattr(
        subject, "authorize", lambda *args: (_ for _ in ()).throw(ValueError("uncommitted"))
    )
    monkeypatch.setattr(subject, "read_pinned", lambda *args: pytest.fail("annotation opened"))
    with pytest.raises(ValueError, match="uncommitted"):
        release(tmp_path, "a" * 64)


def test_lineage_includes_quarantined_currents(tmp_path):
    rows = {"one": [Bag(question_path="a.wav")], "other": [Bag(question_path="b.wav")]}
    path = tmp_path / "manifest.json"
    meta = {"width": 2, "rate": 16000, "channels": 1, "frames": 2100, "sha256": "1" * 64}
    save(path, {key_for("a.wav"): meta, key_for("b.wav"): meta})
    assert train_records(rows, path, file_hash(path), 2) == {"a.wav": meta, "b.wav": meta}
    with pytest.raises(ValueError):
        train_records(rows, path, "a" * 64, 2)
    rewrite(path, {key_for("a.wav"): meta, key_for("z.wav"): meta})
    with pytest.raises(ValueError):
        train_records(rows, path, file_hash(path), 2)


def test_replaced_fit_and_symlink_rejected(tmp_path):
    config = fixture(tmp_path)
    path = tmp_path / "fold_0.jsonl"
    path.rename(tmp_path / "copy")
    path.symlink_to(tmp_path / "copy")
    with pytest.raises(ValueError):
        check(tmp_path, config)


def test_registration_only_does_not_consume_annotations(monkeypatch, tmp_path, capsys):
    import sys

    import scripts.v6_style_custody as subject

    monkeypatch.setattr(subject, "LOCK", tmp_path / "lock")
    monkeypatch.setattr(subject, "WORK", tmp_path / "work")
    monkeypatch.setattr(
        subject,
        "authorize",
        lambda path, pin: {"primary": "small_soft", "selected": "timing_hard", "predictor": pin},
    )
    monkeypatch.setattr(subject, "read_pinned", lambda *a: pytest.fail("annotation was accessed"))
    monkeypatch.setattr(subject, "release", lambda *a: pytest.fail("release was invoked"))
    monkeypatch.setattr(sys, "argv", ["program", "authorize", "--pin", "b" * 64])
    subject.main()
    assert capsys.readouterr().out.strip() == "b" * 64
    assert not subject.WORK.exists()


@pytest.mark.parametrize("error", ["failed", "nonfinite", "wrong_count", "exceeded"])
def test_convergence_is_independently_verified(tmp_path, error):
    config = fixture(tmp_path)
    file = tmp_path / "convergence.json"
    calls = read(file)
    if error == "failed":
        calls[-1]["success"] = False
    if error == "nonfinite":
        calls[0]["finite"] = False
    if error == "wrong_count":
        calls.pop()
    if error == "exceeded":
        calls[2]["iterations"] = 2401
    rewrite(file, calls)
    train = tmp_path / "training.json"
    run = read(train)
    run["solver_proof"]["sha256"] = file_hash(file)
    rewrite(train, run)
    guard = tmp_path / "guard.json"
    rewrite(guard, read(guard) | {"training": file_hash(train), "convergence": file_hash(file)})
    with pytest.raises(ValueError, match="convergence"):
        check(tmp_path, config)
