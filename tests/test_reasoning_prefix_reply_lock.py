from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import reasoning_prefix_reply as cli
from scripts import reasoning_prefix_reply_lock as auth
from scripts import reasoning_softprefix as runner


p97 = auth.p97
BASE = "a" * 64
SHA = "b" * 64


def fixture():
    fits = ["g960", "continued384", "g8", "timing", "shuffled"]
    arms = [*fits, "text", "fixed_swap", "no_content"]
    cfg = {
        "fit": {"arms": fits, "steps": 34},
        "evaluation": {"predictions": arms, "parity": {"score_max_abs": 1e-5}},
        "sources": {"cohort_sha256": BASE}, "scope": {"claim": "test"},
    }
    checks = {}
    for arm in arms:
        rows = 142 if arm == "fixed_swap" else 110
        n = rows * (3 if arm in [*fits, "text"] else 1)
        checks[arm] = dict(score_max_abs=0.0, decisions=10 * rows, generations=n, generated_tokens=4 * n)
    stamps = {"g960": {"checkpoint": SHA, "steps": 34, "swaps": 0}}
    statuses = {
        "owner": {"rows_sha": BASE},
        "audit": {"files": {"pack": {"sha": SHA}}},
        "inputs": {"preparation": {"example.py": BASE}, "files": {"pack": {"sha": SHA}},
                   "correction": auth.CORRECTIONS["prepare"], "recovery": auth.CORRECTIONS["recovery"]},
        "preview": {"files": {"pack": SHA}, "sources": BASE, "study": "softprefix"},
        "predictions": {
            "preflight": {"padding_and_words_equal": True, "greedy_replay_equal": True},
            "fits": dict.fromkeys(fits, {"steps": 34}) | stamps, "job": "c" * 32,
            "outputs": {"g960.pt": SHA}, "conditions": dict.fromkeys(arms, {"seconds": 1}),
            "replay": {name: {"score_max_abs": 0.0} for name in arms},
        },
        "verified": {"independent_checks": checks},
        "result": {
            "results": dict.fromkeys(arms, {"primary": {"pairs": 71, "actors": 18}}),
            "contrasts": dict.fromkeys(arms[1:], {"free": {"pairs": 71}}),
            "expressive": dict.fromkeys(set(arms) - {"fixed_swap", "g960"}, {"free": {"pairs": 44}}),
            "scope": cfg["scope"], "synthetic_rule_control": dict.fromkeys([*fits, "text"], {"clips": 110}),
            "whole_exchange": {"free": 2, "both": 9}, "no_content_normalized_changes": 4,
            "gate": {"promotion": False, "all_pass": False, "conditions": dict.fromkeys(auth.GATES, False)},
        },
    }
    return cfg, statuses


def chain(statuses):
    result, prior = [], BASE
    for stage, data in statuses.items():
        if stage == "preview":
            data.setdefault("inputs", prior)
        if stage == "verified":
            data.setdefault("owner_verified", prior)
        record = dict(stage=stage, prior=prior, plan=p97.PLAN_SHA, sources=BASE, utc=p97.now(), result=data)
        prior = p97.fingerprint(record)
        result.append((prior, record))
    return result


def validate(cfg, entries):
    return auth.validate_chain(cfg, BASE, entries, {"example.py": BASE})


def test_verified_nonpromoted_negative_scientific_result_is_usable():
    cfg, records = fixture()
    proof = validate(cfg, chain(records))
    assert proof["g960"] == SHA
    assert proof["scientific_gate"] is proof["promotion"] is False
    assert [name for name, _ in proof["chain"]] == list(p97.CHAIN)


@pytest.mark.parametrize("change", [
    lambda x: x.pop(),
    lambda x: x.reverse(),
    lambda x: x[3][1].update(prior=BASE),
    lambda x: x[4][1].update(stage="preview"),
    lambda x: x[-1][1].update(plan=BASE),
])
def test_missing_reordered_or_stale_receipts(change):
    cfg, records = fixture()
    entries = chain(records)
    change(entries)
    with pytest.raises(ValueError):
        validate(cfg, entries)


@pytest.mark.parametrize("change", [
    lambda x: x["verified"].update(owner_verified=BASE),
    lambda x: x["verified"]["independent_checks"].pop("text"),
    lambda x: x["verified"]["independent_checks"]["g960"].update(generations=110),
    lambda x: x["predictions"]["preflight"].update(greedy_replay_equal=False),
    lambda x: x["predictions"]["outputs"].update({"g960.pt": BASE}),
    lambda x: x["predictions"]["fits"]["g960"].update(swaps=202),
    lambda x: x["predictions"]["replay"]["text"].update(score_max_abs=2e-5),
    lambda x: x["result"]["gate"].update(promotion=True),
    lambda x: x["result"]["results"].update(text={}),
    lambda x: x["result"]["results"].update(g960={"primary": {"actors": 18, "pairs": 70}}),
    lambda x: x["result"]["contrasts"].pop("text"),
    lambda x: x["inputs"].update(recovery=SHA),
    lambda x: x["inputs"].update(preparation={}),
])
def test_intact_hash_chain_does_not_excuse_failed_or_partial_work(change):
    cfg, records = fixture()
    change(records)
    with pytest.raises(ValueError):
        validate(cfg, chain(records))


def test_failed_operator_recheck_never_issues_or_touches_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "BIND", tmp_path / "bind.json")
    monkeypatch.setattr(p97, "committed", lambda *_: SHA)
    monkeypatch.setattr(p97, "read", lambda stage: {"passed": True})
    monkeypatch.setattr(auth, "identity", lambda: {"chain": [["predictions", BASE]]})
    monkeypatch.setattr(runner, "operator_check", lambda digest: {"passed": False})
    with pytest.raises(ValueError, match="Owner replay"):
        auth.bind(SHA)
    assert not auth.BIND.exists()


def test_explicit_authorization_is_one_shot_and_rechecks_files(tmp_path, monkeypatch):
    from inkling_duplex import reasoning_softprefix as speech

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(auth, "BIND", Path("bind.json"))
    receipt = {"chain": [["predictions", BASE], ["result", SHA]], "g960": SHA, "files": {"a.py": BASE}}
    checked = {"owner_verified": BASE}
    loaded = []
    monkeypatch.setattr(auth, "identity", lambda: receipt)
    monkeypatch.setattr(runner, "operator_check", lambda sha: {"owner_verified": sha})
    monkeypatch.setattr(speech, "load_prefix", lambda path, sha: loaded.append((path, sha)))
    monkeypatch.setattr(p97, "committed", lambda path, expected=None: expected or p97.digest(path))
    monkeypatch.setattr(p97, "read", lambda stage: checked)
    issued = auth.bind(SHA)
    assert loaded == [(auth.WEIGHT, SHA)]
    assert auth.authorized() == (issued, receipt)
    with pytest.raises(ValueError, match="already bound"):
        auth.bind(SHA)
    receipt["files"]["a.py"] = SHA
    with pytest.raises(ValueError, match="Stale"):
        auth.authorized()
    assert len(loaded) == 1


def test_missing_or_rewritten_authorization_blocks_before_assets(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli.sys, "path", cli.sys.path.copy())
    monkeypatch.setattr(p97, "one_thread", lambda: None)
    monkeypatch.setattr(auth, "BIND", tmp_path / "bind.json")
    monkeypatch.setattr(cli, "run", lambda *a: pytest.fail("speech was launched"))
    monkeypatch.setitem(cli.sys.modules, "guard_spoken_reasoning", SimpleNamespace(
        environment=lambda: {}, preflight=lambda: pytest.fail("premature preflight")
    ))
    args = ["--file", "missing.wav", "--out", "new", "--control", "text"]
    with pytest.raises(ValueError, match="committed owner"):
        cli.main(args)
    auth.BIND.write_bytes(p97.encoded({"g960": BASE}))
    monkeypatch.setattr(p97, "committed", lambda path, expected: p97.digest(path))
    monkeypatch.setattr(auth, "identity", lambda: {"g960": SHA})
    with pytest.raises(ValueError, match="Stale"):
        cli.main(args)
    assert not (tmp_path / "new").exists()


def test_cli_never_accepts_transcript_checkpoint_or_speech_override():
    base = ["--file", "x.wav", "--out", "run", "--control", "audio"]
    assert cli.options(base).mode == "complete"
    for extra in (["--text", "override"], ["--weights", "other"], ["--mode", "early"],
                  ["--bind", SHA], ["--control", "neutral"]):
        with pytest.raises(SystemExit):
            cli.options(base + extra)
