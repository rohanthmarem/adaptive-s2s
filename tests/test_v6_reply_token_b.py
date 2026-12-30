from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from scripts import v6_reply_token_b as b
from scripts import v6_reply_token_fit as fit
from scripts import v6_reply_token_run as base
from scripts import v6_reply_token_solver as repair
from scripts.reasoning_direct_store import digest, encode, file_hash, read, save


def sample(n=15, width=19):
    rng = np.random.default_rng(127)
    x = rng.normal(size=(n, 4))
    x[x < .2] = 0.0
    x[:, -1] = 0.
    y = np.column_stack([np.eye(k)[np.arange(n) % k] for k in (5, 3, 3)])
    return x, np.column_stack([y, rng.normal(size=(n, 8))])[:, :width], rng.uniform(.1, 2., n)


def independent(theta, x, y, w):
    beta = theta.reshape(-1, y.shape[1])
    loss = .5 * sum(float(a)**2 for a in beta[1:].ravel())
    for row, target, weight in zip(x, y, w, strict=True):
        logits = beta[0] + row @ beta[1:]
        for left, right in ((0, 5), (5, 8), (8, 11)):
            winning = left + int(np.argmax(target[left:right]))
            loss += weight * (math.log(sum(math.exp(z) for z in logits[left:right])) - logits[winning])
        loss += .5 * weight * sum(float(a-b)**2 for a, b in zip(logits[11:], target[11:], strict=True))
    return float(loss)


@pytest.mark.parametrize("width", [11, 19])
@pytest.mark.parametrize("sparse", [False, True])
def test_dense_and_csr_keep_original_intercept_slopes_loss_and_chain_rule(width, sparse):
    x, y, weights = sample(width=width)
    design = csr_matrix(x) if sparse else x
    scale = repair.scaling(design, width, weights)
    expected = np.empty((5, width))
    for column in range(5):
        power = weights.sum() if column == 0 else weights @ (x[:, column-1] ** 2)
        for j in range(width):
            expected[column, j] = 1. / math.sqrt(float(column > 0) + power * (.25 if j < 11 else 1.))
    np.testing.assert_allclose(scale, expected.ravel(), rtol=1e-13)
    z = np.linspace(-.3, .7, len(scale))
    value, derivative = repair.transformed(z, design, y, weights, scale)
    assert value == pytest.approx(independent(z * scale, x, y, weights), abs=1e-11)
    loss, original = fit.objective(z * scale, design, y, weights)
    assert loss == value
    np.testing.assert_allclose(derivative, original * scale, rtol=1e-13)
    assert len(repair.derivative(design, y, weights, scale)) == 4
    for i in range(len(z)):
        left, right = z.copy(), z.copy()
        left[i] -= 1e-5
        right[i] += 1e-5
        low = independent(left * scale, x, y, weights)
        high = independent(right * scale, x, y, weights)
        assert derivative[i] == pytest.approx((high-low) / 2e-5, abs=1e-7)


def test_small_transformed_gradient_and_success_code_do_not_waive_original_test():
    _, y, _ = sample(n=3000, width=11)
    x = np.zeros((len(y), 2))
    weights = np.ones(len(y))
    weights[0] += .01
    scale = repair.scaling(x, 11, weights)
    result = SimpleNamespace(x=np.zeros_like(scale), nit=1200, status=0, success=True)
    assert max(abs(repair.transformed(result.x, x, y, weights, scale)[1])) < .005
    _, audit = repair.certificate(result, scale, x, y, weights)
    assert audit["max_abs_gradient"] == pytest.approx(.008, abs=1e-9)
    assert audit["optimizer_success"] and not audit["accepted"]
    weights[0] = 1.
    result.success = False
    _, audit = repair.certificate(result, scale, x, y, weights)
    assert audit["accepted"] and audit["max_abs_gradient"] < 1e-9


def test_derivative_audit_detects_bad_original_gradient(monkeypatch):
    x, y, w = sample()
    scale = repair.scaling(x, 19, w)
    original = fit.objective

    def corrupted(*args):
        loss, gradient = original(*args)
        return loss, gradient + 1

    monkeypatch.setattr(fit, "objective", corrupted)
    with pytest.raises(ValueError, match="solver_derivative"):
        repair.derivative(x, y, w, scale)


def test_rejects_nonfinite_or_unweighted_design():
    x, _, w = sample()
    x[0, 0] = math.inf
    with pytest.raises(ValueError, match="solver_scale"):
        repair.scaling(csr_matrix(x), 19, w)
    with pytest.raises(ValueError, match="solver_matrix"):
        repair.scaling(x, 19, np.zeros_like(w))


def toy():
    n = 150
    x = np.random.default_rng(182).normal(size=(n, 99))
    return {
        "features": x.tolist(),
        "roots": [f"component_{i//2}" for i in range(n)],
        "labels": [[i % 5, (i // 2) % 3, (i // 5) % 3] for i in range(n)],
        "contexts": [[21, 4 + i % 7] for i in range(n)],
        "replies": [[8, 9 + i % 5] for i in range(n)],
    }


@pytest.fixture
def prior(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    legacy = base.directory(root / "original")
    (legacy / "lease").touch()
    monkeypatch.setattr(base, "LOCAL", legacy)
    monkeypatch.setattr(base, "PLAN", root / "orig.json")
    monkeypatch.setattr(base, "peak", lambda: 32768)
    monkeypatch.setattr(b, "ROOT", root)
    monkeypatch.setattr(b, "PLAN", root / "repair.json")
    monkeypatch.setattr(b, "REFUSAL", root / "old_stop.json")
    monkeypatch.setattr(b, "STOP", root / "new_stop.json")
    committed = {}

    def pinned(path):
        if file_hash(path) != committed.get(path):
            raise ValueError("uncommitted")
        return file_hash(path)

    def preflight():
        return {"plan": "original", "sources": "frozen", "receipts": {}}

    monkeypatch.setattr(base, "pinned", pinned)
    monkeypatch.setattr(base, "preflight", preflight)
    binding = preflight()
    archive = base.store("train", toy(), binding)
    train = base.path("train")
    save(train, {"study": "P83", "stage": "train", "binding": binding, "archive": archive,
                 "audit": {"held_read": False}, "promotion": False, "deployment": False})
    committed[train] = file_hash(train)
    folder = legacy / "budget" / "cpu"
    scope = {"plan": "original", "sources": "frozen", "engine": "cpu"}
    for stage, elapsed in (("train", 1.5), ("fit", .375)):
        close, stamp, _, _ = base.reserve(folder, 5400, scope, 30)
        save(close, {"open": stamp, "stage": stage, "completed_call": stage == "train", "seconds": elapsed})
    refusal = {"study": "P83", "stage": "fit", "exit_code": 1, "reason": "stationarity",
               "held_panel_opened": False, "checkpoint_accepted": False, "training_receipt": committed[train],
               "budget_close": read(close), "cpu_journal": {p.name: file_hash(p) for p in folder.iterdir()}}
    save(b.REFUSAL, refusal)
    spec = {"training": {"archive": archive}, "pins": {b.REFUSAL.name: file_hash(b.REFUSAL)}}
    monkeypatch.setattr(b, "verify_sources", lambda: (spec, "new_sources"))
    return SimpleNamespace(folder=folder, legacy=legacy, refusal=refusal, scope=scope, committed=committed)


def test_repaired_fit_reuses_original_seals_and_new_receipts_only(prior, monkeypatch):
    saved = (base.LOCAL, base.registration, base.reserve, fit.fit, fit.optimize, base.execute, base.capture)
    with pytest.raises(ValueError, match="repair_stage"):
        b.Continuation().run("train")
    info = b.Continuation().run("preflight")
    assert info["solver"]["journal"] == {"cpu_seconds": 1.875, "tail": digest(prior.refusal["budget_close"])}
    assert info["solver"]["train"] == prior.refusal["training_receipt"]
    assert info["solver"]["study"] == "P83B"
    assert not b.Continuation().folder.exists()
    monkeypatch.setattr(base.data, "train", lambda: pytest.fail("train was called"))
    monkeypatch.setattr(base.data, "development", lambda model: ({"ok": True}, {"mock": True}))
    result = b.Continuation().run("fit")
    assert result["sealed"]
    receipt = read(b.receipt("fit"))
    report = receipt["audit"]
    steps = [*report["acoustic"]["folds"], report["acoustic"]["refit"], report["critic"]]
    assert [step["stage"] for step in steps] == list(repair.STEPS)
    assert all(step["accepted"] and step["max_abs_gradient"] <= .005 for step in steps)
    assert all(len(step["derivative_errors"]) == 4 for step in steps)
    assert receipt["prior_engine_seconds"] == 1.875 and receipt["binding"] == info
    with pytest.raises(ValueError, match="uncommitted"):
        b.Continuation().run("dev")
    prior.committed[b.receipt("fit")] = result["sha256"]
    assert b.Continuation().run("dev")["sealed"]
    dev = read(b.receipt("dev"))
    assert dev["binding"]["receipts"]["fit"] == result["sha256"]
    assert dev["prior_engine_seconds"] > 1.875
    assert {p.name: file_hash(p) for p in prior.folder.iterdir()} == prior.refusal["cpu_journal"]
    assert not base.path("fit").exists() and not base.bank("fit").exists()
    assert (base.LOCAL, base.registration, base.reserve, fit.fit, fit.optimize, base.execute, base.capture) == saved


def test_failed_fit_records_only_diagnostics_and_blocks_retry(prior, monkeypatch):
    def stalled(func, start, **kwargs):
        assert func is repair.transformed and not start.any() and kwargs["jac"] is True
        assert kwargs["method"] == "L-BFGS-B" and kwargs["options"] == repair.OPTIONS
        return SimpleNamespace(x=start, nit=19, status=2, success=False)

    monkeypatch.setattr(repair, "minimize", stalled)
    with pytest.raises(ValueError, match="stationarity"):
        b.Continuation().run("fit")
    stop = read(b.STOP)
    assert not stop["checkpoint_accepted"] and len(stop["reports"]) == 1
    report = stop["reports"][0]
    assert report["stage"] == "oof_0" and report["nit"] == 19 and report["status"] == 2
    assert report["max_abs_gradient"] > .005 and report["loss"] > 0
    assert set(report) == {"stage", "nit", "status", "max_abs_gradient", "loss", "accepted",
                           "optimizer_success", "derivative_errors", "finite"}
    assert not b.receipt("fit").exists() and not (b.Continuation().folder / "fit.npz").exists()
    with pytest.raises(ValueError, match="repair_closed"):
        b.Continuation().run("fit")


@pytest.mark.parametrize("kind", ["late", "missing", "extra", "hash", "link", "stage", "flag", "scope"])
def test_old_prefix_must_be_exact_before_every_new_reservation(prior, kind):
    runner = b.Continuation()
    with runner.installed():
        runner.registration("fit")
        old = prior.folder / "00000.open.json"
        if kind == "late":
            (prior.folder.parent / "mlx").mkdir()
        elif kind == "extra":
            (prior.folder / "00002.open.json").touch()
        elif kind == "missing":
            old.unlink()
        elif kind == "hash":
            old.write_bytes(b"{}")
        else:
            changed = old if kind in ("scope", "link") else prior.folder / "00000.close.json"
            row = read(changed)
            if kind == "scope":
                row["binding"]["engine"] = "mlx"
            elif kind == "link":
                row["prior"] = "fake"
            elif kind == "stage":
                row["stage"] = "fit"
            else:
                row["completed_call"] = False
            changed.write_bytes(encode(row))
            prior.refusal["cpu_journal"][changed.name] = file_hash(changed)
            with pytest.raises(ValueError, match="old_journal_sequence"):
                b.prefix(prior.folder.parent, prior.refusal, prior.scope)
        with pytest.raises(ValueError, match="old_journal"):
            runner.reserve(runner.folder / "budget/cpu", 5400, prior.scope, 10)
        assert not (runner.folder / "budget/cpu").exists()


def test_legacy_cpu_and_interrupted_windows_debit_once_and_mlx_has_its_own_clock(prior):
    runner = b.Continuation()
    with runner.installed():
        binding, _ = runner.registration("fit")
        folder = runner.folder / "budget"
        _, _, spent, left = runner.reserve(folder / "cpu", 5400, prior.scope, 20)
        assert (spent, left) == (1.875, 20)
        first = read(folder / "cpu/00000.open.json")
        assert first["binding"]["solver"] == binding["solver"]
        _, _, spent, left = runner.reserve(folder / "cpu", 5400, prior.scope, 5400)
        assert spent == 21.875 and left == 5400 - spent
        _, _, spent, left = runner.reserve(folder / "mlx", 3000, prior.scope | {"engine": "mlx"}, 3000)
        assert (spent, left) == (0., 3000)
        prior.scope["plan"] = "wrong"
        with pytest.raises(ValueError, match="repair_budget"):
            runner.reserve(folder / "cpu", 5400, prior.scope, 1)


def test_changed_training_bytes_never_reach_solver(prior, monkeypatch):
    protected = base.bank("train")
    protected.write_bytes(b"{}")
    monkeypatch.setattr(repair, "minimize", lambda *a, **kw: pytest.fail("solver called"))
    with pytest.raises(ValueError, match="bank_changed"):
        b.Continuation().run("fit")
    assert not b.receipt("fit").exists()


def test_continuation_rejects_unbound_journal_and_exhaustion(prior):
    runner = b.Continuation()
    with runner.installed():
        runner.registration("fit")
        folder = runner.folder / "budget/cpu"
        close, stamp, spent, remaining = runner.reserve(folder, 5400, prior.scope, 5400)
        assert spent + remaining == 5400
        save(close, {"open": stamp, "seconds": remaining - 1.0})
        with pytest.raises(ValueError, match="time_budget"):
            runner.reserve(folder, 5400, prior.scope, 5400)
        opened = folder / "00000.open.json"
        entry = read(opened)
        del entry["binding"]["solver"]
        opened.write_bytes(encode(entry))
        with pytest.raises(ValueError, match="budget_chain"):
            runner.reserve(folder, 5400, prior.scope, 5400)
