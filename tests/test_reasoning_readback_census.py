import hashlib
import json
import stat
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import pytest

from scripts import reasoning_readback_census as census
from scripts import reasoning_readback_lock as lock


def synthetic(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    root = lock.ROOT / "release"
    root.mkdir(parents=True)
    plan = {"sources": {"md5": {}}}
    payloads = {
        "json": {"meta/s7.json": json.dumps([{"SPKR": "s7", "COND": "p", "UTTERANCE": "bbaf2n",
                                             "TRANS": "bbaf2n", "secret_key": "private"}])},
        "alignment": {"alignment/s7_p_bbaf2n.align": "0 20 sil\n20 22 bin\n22 30 blue\n",
                      "__MACOSX/alignment/._hidden.align": "unread"},
    }
    for kind, entries in payloads.items():
        path = root / lock.entry_name(kind)
        with ZipFile(path, "w") as zipped:
            for name, data in entries.items():
                zipped.writestr(name, data)
        plan["sources"]["md5"][path.name] = hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
    return plan


def test_schema_without_audio_or_reference_values(tmp_path, monkeypatch):
    plan = synthetic(monkeypatch, tmp_path)
    result = census.evaluate(plan, {})
    assert result["pass"] and not result["audio_accessed"]
    assert result["names"]["alignment"]["format"] == {"p": 1}
    assert result["schema"]["[]/cond"] == {"p": 1}
    assert result["schema"]["[]/trans"] == {"code_digit": 1}
    assert result["alignment"]["tokens"] == {"silence": 1, "grid_word": 2}
    assert result["alignment"]["columns"] == {"3": 3}
    assert set(result["archives"]) == {"json", "alignment"}
    for token in ("bbaf2n", "s7", "bin", "blue", "private", "secret_key"):
        assert token not in json.dumps(result)


def test_digest_before_opening(tmp_path, monkeypatch):
    plan = synthetic(monkeypatch, tmp_path)
    plan["sources"]["md5"][lock.entry_name("alignment")] = "0" * 32
    with pytest.raises(lock.Stop, match="archive_digest"):
        census.evaluate(plan, {})


@pytest.mark.parametrize("name", ["/a.json", "../a.json", "x/../b", r"x\file", "symlink", "CASE"])
def test_member_escapes_links_and_collisions(tmp_path, name):
    with ZipFile(tmp_path / "a", "w") as zipped:
        info = ZipInfo(name)
        if name == "symlink":
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zipped.writestr(info, b"bad")
        zipped.writestr("case", b"ref")
        with pytest.raises(lock.Stop, match="archive_member"):
            lock.members(zipped, "json")


def test_duplicate_fields_fail_closed():
    with pytest.raises(lock.Stop, match="duplicate_json_field"):
        lock.decode(b'{"TRANS":"a","TRANS":"b"}')


def test_stop_receipt_is_exclusive_and_sanitized(tmp_path, monkeypatch):
    plan = synthetic(monkeypatch, tmp_path)
    module = tmp_path / "scripts/reasoning_readback_census.py"
    module.parent.mkdir()
    module.write_bytes(Path(census.__file__).read_bytes())
    monkeypatch.setattr(census, "__file__", str(module))
    monkeypatch.setattr(lock, "chain", lambda stage: (plan, {"stage": stage}, {}))
    monkeypatch.setattr(lock, "single_thread", lambda: None)
    monkeypatch.setattr(lock, "peak", lambda: 4096)
    monkeypatch.setattr(census, "evaluate", lambda *_: (_ for _ in ()).throw(RuntimeError("private material")))
    result = lock.run("census")
    assert not result["pass"] and result["stop"] == "RuntimeError"
    assert json.loads(lock.receipt("census").read_bytes()) == result
    assert "private material" not in json.dumps(result)
    with pytest.raises(lock.Stop, match="stage_already_attempted"):
        lock.run("census")


def test_failed_stage_blocks_next(monkeypatch):
    monkeypatch.setattr(lock, "sources", lambda stage: "test")
    prior = {"study": "P100", "stage": "census", "sources": "test",
             "plan": lock.PLAN_SHA, "previous": lock.PLAN_SHA, "pass": False}
    monkeypatch.setattr(lock, "committed", lambda path, *args: b"{}" if path == lock.PLAN else lock.encoded(prior))
    with pytest.raises(lock.Stop, match="prerequisite_failed"):
        lock.chain("prepare")


def test_pinned_release_scope_and_active_stage_sources():
    plan, bindings, history = lock.chain("census")
    assert not history and bindings["previous"] == lock.PLAN_SHA
    assert set(plan["sources"]["md5"]) == {lock.entry_name(k) for k in lock.ARCHIVES}
    assert plan["sources"]["release"] == "https://zenodo.org/records/3736465/files/"
    assert Path(census.__file__).resolve() == Path.cwd() / "scripts/reasoning_readback_census.py"
