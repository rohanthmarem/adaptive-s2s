import io
import wave
from collections import defaultdict
from zipfile import ZipInfo

import numpy as np
import pytest

from scripts import v6_listener_mix_transfer as held


def recordings():
    return [
        f"dataset/recordings/sp{i:02}/{label}/sentence_{k}.wav"
        for i in range(1, 11)
        for label in held.ALB["emotion_order"]
        for k in range(1, 7)
    ]


def radio(group):
    meta = held.RADIO
    k = meta["sex_order"].index(group)
    codes = meta["identifiers"]
    n = meta["actors"][k]
    for letter, c in codes.items():
        size = meta["counts"][held.dev.SPEC["order"][c]][k]
        for index in range(size):
            yield f"{group}/inner/{group[0].upper()}{1 + index % n:02}{letter}{1 + index // n:02}.wav"


def test_grids():
    idx = {"albemo": recordings(), **{ar: list(radio(ar)) for ar in held.ORDER[1:]}}
    counts = defaultdict(int)
    for a, names in idx.items():
        rows = [held.parse(a, name) for name in names]
        held.check_grid(a, rows)
        with pytest.raises(ValueError):
            held.check_grid(a, rows[1:])
        with pytest.raises(ValueError):
            held.check_grid(a, [*rows[:-1], rows[0]])
    for language, file, part in held.slices(idx):
        assert len(part) == 60 and file.endswith(".npz")
        counts[language] += 1
    assert counts == {"albemo": 7, "shemo": 50}


def test_published_examples_and_orthography():
    assert held.parse("albemo", "recordings/sp02/trishtim/sentence_4.wav") == ("sp02", 4, 5)
    assert held.parse("albemo", "recordings/sp07/zemërim/sentence_1.wav") == ("sp07", 1, 0)
    assert held.parse("albemo", "recordings/sp07/zeme\u0308rim/sentence_1.wav") == ("sp07", 1, 0)
    assert held.parse("female", "F14A09.wav") == ("F14", 9, 0)
    assert held.parse("male", "M02F01.wav") == ("M02", 1, 2)
    assert held.parse("female", "F03S02.wav") == ("F03", 2, 5)
    assert held.parse("male", "M03W124.WAV") == ("M03", 124, 6)


@pytest.mark.parametrize(
    "archive,filename",
    [
        ("albemo", "docs/sp01/habi/sentence_1.wav"),
        ("albemo", "recordings/sp00/habi/sentence_1.wav"),
        ("albemo", "recordings/sp01/habi/sentence_7.wav"),
        ("albemo", "recordings/sp02/not_known/sentence_1.wav"),
        ("male", "F14A09.wav"),
        ("female", "F03D04.wav"),
        ("male", "M02N04.wav.txt"),
        ("other", "M02A02.wav"),
    ],
)
def test_wrong_identifier(archive, filename):
    with pytest.raises(ValueError):
        held.parse(archive, filename)


class BlindArchive:
    def __init__(self, names):
        self.names = names

    def infolist(self):
        result = [ZipInfo(name) for name in self.names]
        for item in result:
            item.file_size = 12000
        return result

    def read(self, name):
        raise AssertionError("Inventory may not open any member")


def test_inventory_is_header_only_and_ignores_non_audio():
    names = recordings()
    extra = ["evaluations/judge.json", "manual.txt", "__MACOSX/._metadata.wav"]
    assert held.clips(BlindArchive([*extra, *names]), "albemo") == sorted(names)
    for bad in (
        "/shadow",
        "../shadow",
        "other.wav",
        "../../etc",
        "A\\item",
        "recordings/sp10/neutral/sentence_2.wav",
    ):
        with pytest.raises(ValueError):
            held.clips(BlindArchive([*names, bad]), "albemo")


def test_digest_and_filename_contract():
    assert held.archive_url("albemo") == held.ALB["url"]
    assert held.archive_url("female").endswith(held.RADIO["commit"] + "/female.zip")
    with pytest.raises(ValueError):
        held.archive_path("unknown")


def pcm(hz=48000, channels=1, frames=12091):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(hz)
        out.writeframes(np.arange(frames * channels, dtype="<i2").tobytes())
    return buf.getvalue()


def test_whole_ticks_and_rate():
    f = held.features("albemo", pcm())
    assert f.shape == (12, 42) and f.dtype == np.float32
    g = held.features("male", pcm(hz=16000, frames=1281))
    assert g.shape == (4, 42)
    for malformed in (pcm(44100), pcm(channels=2), pcm(frames=320)):
        with pytest.raises(ValueError):
            held.features("albemo", malformed)


def test_duplicate_screen_uses_whole_quantized_rows():
    a = np.ones((8, 42), np.float32)
    ticks = np.array([1, 1])
    collision = held.held_hashes({"frames": a, "ticks": ticks})
    with pytest.raises(ValueError):
        held.reject_overlaps(set(), collision)
    a[-1, 4] = -2
    unique = held.held_hashes({"frames": a, "ticks": ticks})
    known = set()
    held.reject_overlaps(known, unique)
    assert len(known) == 2
    with pytest.raises(ValueError):
        held.reject_overlaps(known, unique[1:])


def test_both_fits_must_be_sealed(monkeypatch):
    seen = []
    monkeypatch.setattr(held.dev, "validate_plan", lambda: None)

    def require(parent):
        seen.append(parent)
        if parent == "wide":
            raise ValueError("unsealed")

    monkeypatch.setattr(held.train, "sources", require)
    with pytest.raises(ValueError, match="unsealed"):
        held.extract()
    assert seen == ["continued", "wide"]


def test_ascii_archive_names_follow_the_approved_albanian_categories():
    folders = ["zemerim", "neveri", "frike", "gezim", "neutral", "trishtim", "habi"]
    for index, folder in enumerate(folders):
        assert held.parse("albemo", f"recordings/sp01/{folder}/sentence_1.wav") == (
            "sp01",
            1,
            index,
        )
    with pytest.raises(ValueError):
        held.parse("albemo", "recordings/sp01/gëzïm/sentence_1.wav")
    with pytest.raises(ValueError):
        held.check_grid(
            "albemo",
            [
                *(held.parse("albemo", name) for name in recordings()),
                held.parse("albemo", "recordings/sp02/gezim/sentence_1.wav"),
            ],
        )
