import json

import numpy as np
import pytest

from scripts import reasoning_softprefix_recovery as resume


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return resume.Path("work") / "train" / "0000"


def packet(value=0.2):
    valid = np.array([[True, False]])
    x = np.zeros((1, 2, 964), np.float32)
    x[0, 0, :] = value
    y = np.zeros((1, 2, 8), np.float32)
    y[0, 0] = value * 2
    return {"g960": x, "g8": y, "valid": valid}, {"seconds": 3.5}


def fail():
    pytest.fail("valid captures must survive a restart")


def test_restarts_only_when_complete_with_unchanged_provenance(cache):
    meta = {"script": "x", "pcm": "y", "ticks": 42, "split": "train"}

    def crash():
        raise TimeoutError

    with pytest.raises(TimeoutError):
        resume.batch(cache, meta, crash)
    assert not cache.exists()
    fresh, first = resume.batch(cache, meta, packet)
    reused, second = resume.batch(cache, meta, fail)
    assert first == second and second["timing"] == {"seconds": 3.5}
    for k in fresh:
        np.testing.assert_array_equal(fresh[k], reused[k])
    for key in meta:
        with pytest.raises(ValueError):
            resume.batch(cache, meta | {key: "changed"}, fail)
    with (cache / "batch.npz").open("ab") as f:
        f.write(b"altered")
    with pytest.raises(ValueError):
        resume.batch(cache, meta, fail)


def test_timing_or_array_tampering_fails_closed(cache):
    resume.batch(cache, {"a": 9}, packet)
    record = cache / "receipt.json"
    entry = json.loads(record.read_bytes())
    entry["timing"]["seconds"] = 0
    record.write_bytes(resume.lock.encoded(entry))
    with pytest.raises(ValueError):
        resume.batch(cache, {"a": 9}, fail)


def test_live_and_resumed_rows_cannot_repeat_content_or_score(cache):
    first = packet()[0]
    previous = {"g960": set(), "g8": set()}
    resume.include(first, previous)
    for key in first:
        second = packet(0.77)[0]
        if key == "valid":
            second["valid"][0, 0] = False
        else:
            second[key] = first[key]
        with pytest.raises(ValueError):
            resume.include(second, {k: v.copy() for k, v in previous.items()})


def test_seal_accepts_exact_preexisting_content_only(cache):
    cache.mkdir(parents=True)
    archive = cache / "final.npz"
    a = resume.seal(archive, packet()[0])
    assert a == resume.seal(archive, packet()[0])
    with pytest.raises(ValueError):
        resume.seal(archive, packet(0.6)[0])
    assert a == resume.seal(archive, packet()[0])
    with pytest.raises(ValueError):
        resume.seal(cache / "broken.npz", packet(np.nan)[0])


def test_private_capture_is_never_followed_through_a_link(cache):
    cache.parent.mkdir(parents=True)
    cache.symlink_to("elsewhere", target_is_directory=True)
    with pytest.raises(ValueError):
        resume.batch(cache, {}, packet)


def test_interrupted_capture_matches_uninterrupted_even_across_splits(
    cache, monkeypatch
):
    from scripts import reasoning_softprefix_prepare as original

    calls = []
    clips = [1, 2, 3, 4, 5]
    proxy = np.zeros((5, 2, 388), np.float32)
    proxy[:, 0, -4:] = 1
    monkeypatch.setattr(resume.lock, "ROOT", cache)
    monkeypatch.setattr(
        original.data, "pcm", lambda row: (np.full(1280, row, np.float32), str(row))
    )

    def infer(listener, wave):
        calls.append(int(wave[0]))
        if calls == [1, 2, 3]:
            raise TimeoutError
        dense = np.full((1, 964), wave[0], np.float32)
        dense[0, -4:] = 1
        return dense, np.full((1, 8), wave[0], np.float32)

    monkeypatch.setattr(original.data, "capture", infer)
    expected = {
        "pcm_order": original.cohort.fingerprint(list(map(str, clips))),
        "total_ticks": 5,
    }

    def capture(seen=None, split="train", stamp="one"):
        return resume.partition(
            original,
            None,
            split,
            clips,
            proxy,
            seen or {"g960": set(), "g8": set()},
            expected,
            2,
            stamp,
        )

    with pytest.raises(TimeoutError):
        capture()
    saved = {"g960": set(), "g8": set()}
    result, record = capture(saved)
    assert calls == [1, 2, 3, 3, 4, 5]
    assert record["ticks"] == 5 and record["slots"] == 5 and len(record["blocks"]) == 3
    full, _ = original.extract(
        None, "train", clips, proxy, {"g960": set(), "g8": set()}, expected
    )
    for key in full:
        np.testing.assert_array_equal(full[key], result[key])
    with pytest.raises(ValueError, match="Duplicate"):
        capture(saved, split="test")
    with pytest.raises(ValueError, match="source"):
        capture(stamp="two")
    proxy[0, 0, -1] = 2
    with pytest.raises(ValueError, match="clock"):
        capture()
    clips.reverse()
    with pytest.raises(ValueError, match="PCM"):
        capture()
