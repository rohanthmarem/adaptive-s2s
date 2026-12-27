from collections import Counter
from io import BytesIO
from unittest import TestCase
from zipfile import ZipFile

from scripts.reasoning_contrast_events import (
    Change,
    Events,
    Token,
    without_nearby_disfluency,
)
from scripts.reasoning_contrast_source import (
    FRAME,
    Word,
    annotations,
    collides,
    hide_context,
    occupancy,
    read_words,
    replacement,
    target,
)


def trials():
    return [
        {
            "participant": "A",
            "trial": str(i),
            "item": "Z",
            "context": context,
            "rpitch": "NA",
            "rintensity": "3.4",
            "rduration": "0",
            "text": f"{prefix}. A cool  grey chair!",
            "prominence": "hidden",
        }
        for i, (context, prefix) in enumerate(
            [
                ("Alternative", "Warm brown"),
                ("NoAlternative", "short"),
                ("New", "nothing"),
            ]
        )
    ]


class ContrastSources(TestCase):
    def test_context_and_prominence_are_sealed(self):
        data = trials()
        visible, labels, skips = hide_context(data)
        self.assertEqual(len(labels), 3)
        self.assertFalse(skips)
        self.assertEqual(
            set(visible[0]), {"id", "part", "phrase", "pitch", "intensity", "duration"}
        )
        self.assertIsNone(visible[0]["pitch"])
        self.assertEqual({v["phrase"] for v in visible}, {("cool", "grey", "chair")})
        data[0]["context"], data[1]["context"] = data[1]["context"], data[0]["context"]
        data[0]["prominence"] = "changed"
        self.assertEqual(hide_context(data)[0], visible)
        self.assertNotEqual(hide_context(data)[1], labels)

    def test_no_silent_corrections_or_incomplete_triplets(self):
        self.assertEqual(target("So we got an orange cup."), ("orange", "cup"))
        data = trials()
        self.assertEqual(hide_context(data[:2])[2], {"incomplete": 2})
        data[0]["text"] = "A cool green chair."
        self.assertEqual(hide_context(data)[2], {"unequal_target": 3})
        data[0]["context"] = "New"
        with self.assertRaises(ValueError):
            hide_context(data)

    def test_interior_uses_entire_frame_support(self):
        for shift in range(0, FRAME, 319):
            for width in range(6 * FRAME, 20 * FRAME, 5931):
                start = 40 * FRAME + shift
                w = Word("k", "paper", start, start + width, True)
                sl = w.block()
                self.assertEqual(sl.stop - sl.start, 4)
                self.assertGreaterEqual((sl.start - 1) * FRAME, w.start)
                self.assertLessEqual(sl.stop * FRAME, w.end)
                self.assertLessEqual(
                    abs((sl.start - 1 + sl.stop) * FRAME - w.start - w.end), FRAME
                )
        short = Word("k", "short", 9 * FRAME, 15 * FRAME - 1, True)
        self.assertFalse(short.ready)
        with self.assertRaises(ValueError):
            short.block()

    def test_overlap_is_half_open_even_for_generators(self):
        other = occupancy(iter([(100, 200), (101, 110), (300, 400)]))
        self.assertFalse(collides(Word("k", "yes", 200, 300, True), other))
        self.assertTrue(collides(Word("k", "yes", 199, 300, True), other))

    def test_clock_excludes_tokens_beyond_recording_without_clipping(self):
        word = Word("w", "cup", 800000, 1000000, True)
        self.assertTrue(word.recorded({"ticks": 13, "samples": 16000}))
        self.assertFalse(word.recorded({"ticks": 12, "samples": 16000}))
        self.assertFalse(word.recorded({"ticks": 13, "samples": 15999}))

    def test_revision_requires_one_new_word_and_an_old_value(self):
        terms = ["the", "green", "cup", "the", "blue", "cup", "green", "green", "lid"]
        words = [Word(str(i), t, 0, 10, True) for i, t in enumerate(terms)]
        change = replacement([0, 1, 2], [3, 4, 5], words)
        self.assertTrue(change.exact)
        self.assertEqual(change.target, 4)
        self.assertIn(change.stable, {3, 5})
        self.assertIsNone(replacement([0, 1, 2], [3, 4, 8], words))
        self.assertIsNone(replacement([0, 2], [3, 4, 5], words))
        self.assertIsNone(replacement([0, 1], [6, 7], words))
        self.assertIsNone(replacement([3, 4, 5], [0, 1, 2], words))

    def test_identity_and_indexing_survive_nested_annotation(self):
        begin = '<nite:root xmlns:nite="http://nite.sourceforge.net/">'
        raw = "".join(
            f'<w nite:id="x{i}" starttime="{i}" endtime="{i}.4">{v}</w>'
            for i, v in enumerate(["the", "red", "the", "blue", "next", "to", "it"])
        )
        tag = lambda t: (
            f'<nite:pointer role="dsfl-type" href="dsfl-types.xml#id(ami_dsfl_{t})"/>'
        )
        pair = f'<dsfl nite:id="a">{tag(13)}<dsfl nite:id="old">{tag(19)}<nite:child href="s.words.xml#id(x0)..id(x1)"/></dsfl><dsfl nite:id="new">{tag(18)}<nite:pointer role="rm-ref" href="s.disfluency.xml#id(old)"/><nite:child href="s.words.xml#id(x2)..id(x3)"/></dsfl></dsfl>'
        with ZipFile(BytesIO(), "w") as archive:
            archive.writestr("words/s.words.xml", begin + raw + "</nite:root>")
            archive.writestr(
                "disfluency/s.disfluency.xml", begin + pair + "</nite:root>"
            )
            words, positions, _ = read_words(archive, "s")
            blocked, revisions, _ = annotations(
                archive, "s", words, positions, Counter()
            )
            self.assertEqual(blocked, {0, 1, 2, 3})
            self.assertEqual(without_nearby_disfluency(words, blocked), {6})
            self.assertEqual((revisions[0].target, revisions[0].stable), (3, 2))

    def test_matching_requires_literal_speaker_word_and_separation(self):
        tokens = [
            Token("gold", "a", "three", "session", 5_000_000, 190_000),
            Token("different", "b", "three", "session", 1_000_000, 190_000),
            Token("wrong", "a", "four", "session", 1_000_000, 190_000),
            Token("near", "a", "three", "session", 4_000_000, 190_000),
            Token("later", "a", "three", "session", 9_000_000, 180_000),
            Token("long", "a", "three", "session", 12_000_000, 220_000),
        ]
        ev = Events(
            {v.name: v for v in tokens},
            [Change("gold", None, False, True)],
            set(),
            [v.name for v in tokens[1:]],
            Counter(),
        )
        self.assertEqual(list(ev.matches("duration_bin")), [("gold", ["later"])])
        self.assertEqual(
            set(next(iter(ev.matches("uniform", 8)))[1]), {"later", "long"}
        )
