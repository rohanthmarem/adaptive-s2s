import copy
import io
import tarfile
import wave

import pytest

from scripts import v6_style_export as export
from scripts.reasoning_direct_store import digest, read, sha
from scripts.reasoning_styletalk_audio import key_for
from scripts.reasoning_styletalk_release import Row


def group(label):
    return [
        Row(
            label,
            "past " + label,
            "now " + label,
            f"choice {k} {label}",
            f"q{label}_{k}.wav",
            f"a{label}_{k}.wav",
        )
        for k in (1, 2)
    ]


def sample(value):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as out:
        out.setparams((1, 2, 16000, 1280, "NONE", ""))
        out.writeframes(value.to_bytes(2, "little") * 1280)
    return stream.getvalue()


def packed(files):
    source = io.BytesIO()
    with tarfile.open(fileobj=source, mode="w:gz") as archive:
        for name, data in files:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return source.getvalue()


def example(tmp_path):
    prior = {"z": group("z")}
    lookup = {
        x.question_path: {
            "rate": 16000,
            "channels": 1,
            "width": 2,
            "frames": 1280,
            "sha256": sha(sample(i)[44:]),
        }
        for i, x in enumerate(prior["z"], 20)
    }
    rows = {k: group(k) for k in "abcd"}
    prefix = "audio/eval/current/"
    files = [
        (prefix + x.answer_path, b"should never use any bytes from here" * 4) for x in rows["a"]
    ]
    files.extend(
        (prefix + x.question_path, sample(n))
        for n, x in enumerate([r for g in rows.values() for r in g], 1)
    )
    path = tmp_path / "archive.tgz"
    path.write_bytes(packed(files))
    return path, prior, lookup, rows, files


def config(path):
    return {
        "archive": {"bytes": path.stat().st_size, "sha256": sha(path.read_bytes())},
        "limits": {
            "expanded_bytes": 1 << 20,
            "headers": 40,
            "member_bytes": 65536,
            "train_bytes": 1 << 20,
            "seconds": 10,
            "disk_reserve": 1,
            "prefixes": ["", "audio/train/current/", "audio/", "./"],
        },
    }


def test_released_audio_is_opaque_and_separate(tmp_path):
    path, train, prior, held, _ = example(tmp_path)
    blind = tmp_path / "blind"
    private = tmp_path / "answers"
    outcome = export.build(path, config(path), train, held, prior, private, blind, 3)
    assert outcome["coverage"]["2"]["kept"] == 4
    assert (private / "ledger.json").is_file()
    roster = read(blind / "roster.json")
    inventory = read(blind / "manifest.json")
    assert sorted(x.name for x in blind.iterdir()) == ["current", "manifest.json", "roster.json"]
    assert len(roster) == len(inventory) == len(list((blind / "current").iterdir())) == 8
    assert digest(roster) == outcome["roster"]
    assert digest(inventory) == outcome["manifest"]
    assert digest(read(private / "ledger.json")) == outcome["ledger"]
    assert not any(
        x.question_path in str(outcome) or key_for(x.question_path) in str(outcome)
        for g in held.values()
        for x in g
    )
    assert [q["key"] for q in roster] == sorted(inventory, key=export.query_order)
    export.verify(blind, outcome)
    for k, m in inventory.items():
        pcm = blind / "current" / (k + ".pcm")
        assert sha(pcm.read_bytes()) == m["sha256"]
    pcm.write_bytes(b"changed")
    with pytest.raises(ValueError):
        export.verify(blind, outcome)
    with pytest.raises((FileExistsError, ValueError)):
        export.build(path, config(path), train, held, prior, private, blind, 3)


@pytest.mark.parametrize(
    "failure", ["digest", "two_paths", "cross_role", "two_keys", "floor", "no_signal", "old_pin"]
)
def test_no_blind_release_on_bad_evidence(tmp_path, failure):
    path, train, prior, held, files = example(tmp_path)
    rules = config(path)
    if failure == "digest":
        rules["archive"]["sha256"] = "0" * 64
    if failure == "two_paths":
        files.append(files[3])
    if failure == "cross_role":
        held["a"][0] = Row(
            "a", "past a", "now a", "choice 1 a", "qa_1.wav", "eval/current/qa_1.wav"
        )
    if failure == "two_keys":
        files[3] = (files[3][0], files[2][1])
    if failure == "floor":
        files.pop()
    if failure == "no_signal":
        files[4] = (files[4][0], sample(0))
    if failure == "old_pin":
        prior.pop(next(iter(prior)))
    if failure != "digest":
        path.write_bytes(packed(files))
        rules = config(path)
    blind = tmp_path / "blind"
    with pytest.raises(ValueError):
        export.build(path, rules, train, held, prior, tmp_path / "answers", blind, 4)
    assert not blind.exists()


def test_missing_clip_counts_whole_dyad_as_zero(tmp_path):
    path, train, prior, held, files = example(tmp_path)
    path.write_bytes(packed(files[:-1]))
    blind = tmp_path / "blind"
    outcome = export.build(path, config(path), train, held, prior, tmp_path / "answers", blind, 3)
    assert outcome["coverage"]["2"]["kept"] == 3 and outcome["coverage"]["2"]["total"] == 4
    assert len(read(blind / "roster.json")) == 6
    assert len(read(tmp_path / "answers" / "ledger.json")) == 4
    extra = copy.deepcopy(outcome)
    extra["roster"] = "a" * 64
    with pytest.raises(ValueError):
        export.verify(blind, extra)
    (blind / "extra").touch()
    with pytest.raises(ValueError):
        export.verify(blind, outcome)
