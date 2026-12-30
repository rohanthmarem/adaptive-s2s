import codecs
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from scripts import reasoning_ifadv as reader
from scripts.reasoning_ifadv_grid import parse, recording, roster, schema
from scripts.reasoning_ifadv_support import (
    MARGIN_NS,
    TICK_NS,
    Episode,
    Recording,
    Stop,
    Turn,
    assess,
    function,
    opportunities,
    pair_episodes,
    single_word,
    split,
    support,
)


def speaker(index):
    return ("F" if index < 24 else "M") + "90" + chr(88 + index // 20) + chr(65 + index % 20)


def members(index):
    start = 2 * (index % 17)
    return speaker(start), speaker(start + 1)


def sample_name(index):
    return f"DVA{70 + index}{members(index)[0][3:]}{reader.SUFFIX}"


def fixture_tiers(index, repeat=4):
    left, right = members(index)
    source = []
    target = []
    for i in range(repeat):
        offset = i * 2
        source.extend([
            (offset, offset + 0.16, "Ja!", "r"),
            (offset + 1, offset + 1.24, "ja.", "k"),
        ])
        target.extend([
            (offset + 0.30, offset + 0.5, 'synthetic "reply"', "r"),
            (offset + 1.40, offset + 1.6, "synthetic continuation", "c"),
        ])
    tiers = {}
    for side, key, turns in (("A", left, source), ("B", right, target)):
        for role, column in (("ort", 2), ("fct", 3)):
            name = f"DV{side}{70 + index}{key}2_{role}"
            entries = []
            cursor = 0
            for row in turns:
                if cursor < row[0]:
                    entries.append((cursor, row[0], ""))
                entries.append((*row[:2], row[column]))
                cursor = row[1]
            entries.append((cursor, 900, ""))
            tiers[name] = entries
    return tiers


def grid(tiers, *, long=False):
    header = 'File type = "ooTextFile"' if long else 'File type = "ooTextFile short"'
    lines = [header, 'Object class = "TextGrid"', "", "0", "900", "<exists>", str(len(tiers))]
    if long:
        lines[3:] = ["xmin = 0", "xmax = 900", "tiers? <exists>", f"size = {len(tiers)}", "item []:"]
    for i, (name, entries) in enumerate(tiers.items(), 1):
        if long:
            lines.extend([
                f"item [{i}]:", 'class = "IntervalTier"', f'name = "{name}"',
                "xmin = 0", "xmax = 900", f"intervals: size = {len(entries)}",
            ])
        else:
            lines.extend(['"IntervalTier"', f'"{name}"', "0", "900", str(len(entries))])
        for j, (start, end, text) in enumerate(entries, 1):
            escaped = '"' + text.replace('"', '""') + '"'
            if long:
                lines.extend([
                    f"intervals [{j}]:", f"xmin = {start}", f"xmax = {end}", f"text = {escaped}",
                ])
            else:
                lines.extend([str(start), str(end), escaped])
    return "\n".join(lines).encode()


def fixture_recording(index):
    return recording(parse(grid(fixture_tiers(index))), 70 + index, members(index)[0][3:], Counter())


def turn(start_ms, end_ms, who="a", word="ja", label="c"):
    return Turn(start_ms * 1_000_000, end_ms * 1_000_000, who, word, label)


def sample(*turns):
    return Recording(99, ("a", "b"), turns)


class GridTests(unittest.TestCase):
    def test_formats_quotes_and_tier_order(self):
        tiers = fixture_tiers(0)
        short = parse(grid(tiers))
        self.assertEqual(parse(grid(tiers, long=True)), short)
        self.assertEqual(parse(codecs.BOM_UTF8 + grid(tiers)), short)
        self.assertEqual(parse(grid(tiers).decode().encode("utf-16")), short)
        self.assertIn('synthetic "reply"', [text for t in short for _, _, text in t.intervals])
        stats = Counter()
        got = recording(list(reversed(short)), 70, members(0)[0][3:], stats)
        self.assertEqual(len(got.turns), 16)
        self.assertEqual(stats["matched_spans"], 16)
        self.assertEqual(stats["recognized_function"], 16)
        self.assertEqual(schema(short)["tier_named_function"], 2)

    def test_invalid_grid_stops(self):
        data = grid(fixture_tiers(0))
        for altered in (
            data.replace(b'"TextGrid"', b'"wrong"'),
            data.replace(b"\n900\n", b"\n901\n", 1),
            data.replace(b"\n0.16\n0.16\n", b"\n0.16\n0.17\n", 1),
            data + b"\n1",
            data[:-4],
            b"\xff",
        ):
            with self.subTest(size=len(altered)), self.assertRaises(Stop):
                parse(altered)

    def test_wrong_session_side_or_role_never_guessed(self):
        data = grid(fixture_tiers(0))
        for changed in (
            data.replace(b"DVA70", b"DVA71", 1),
            data.replace(b"DVB70", b"DVA70"),
            data.replace(b"_ort", b"_fct", 1),
            data.replace(b"_fct", b"_awd"),
            data.replace(b"_fct", b"_fct_unbound"),
        ):
            with self.assertRaises(Stop):
                recording(parse(changed), 70, members(0)[0][3:], Counter())
        with self.assertRaises(Stop):
            recording(parse(data), 70, "ZZ", Counter())

    def test_misaligned_or_unlabeled_occupied_spans_block(self):
        tiers = fixture_tiers(0)
        label = next(k for k in tiers if k.endswith("_fct"))
        intervals = tiers[label]
        intervals[0] = (0, 0.15, "r")
        intervals[1] = (0.15, 1, "")
        intervals[2] = (1, 1.24, "")
        stats = Counter()
        result = recording(parse(grid(tiers)), 70, members(0)[0][3:], stats)
        blocked = [t for t in result.turns if t.speaker == members(0)[0] and t.start < 2_000_000_000]
        self.assertEqual([t.act for t in blocked], [None, None])
        self.assertEqual(stats["overlapping_unlinked_spans_merged"], 1)
        self.assertEqual(stats["orthography_only"], 2)
        self.assertEqual(stats["function_only"], 1)

    def test_conflicting_chunk_identifiers(self):
        data = grid(fixture_tiers(0))
        prefix = f"DVA70{members(0)[0]}".encode()
        tagged = data.replace(b'"Ja!"', b'"' + prefix + b'2C Ja!"', 1)
        wrong = tagged.replace(b'"r"', b'"' + prefix + b'3C r"', 1)
        with self.assertRaisesRegex(Stop, "conflicting_chunk"):
            recording(parse(wrong), 70, members(0)[0][3:], Counter())
        duplicate = tagged.replace(b'"ja."', b'"' + prefix + b'2C ja."', 1)
        with self.assertRaisesRegex(Stop, "chunk_reuse"):
            recording(parse(duplicate), 70, members(0)[0][3:], Counter())

    def test_exact_lexical_and_function_labels(self):
        self.assertEqual(single_word(" JA?! "), "ja")
        self.assertEqual(single_word("He\u0301."), "hé")
        for text in ("ja ja", "ja-nou", "j*a", "ja [noise]", "GGG", "xxx.", "...", "‘ja’"):
            self.assertIsNone(single_word(text))
        for value in ("r", "k", "c", "ca", "ru", "kua"):
            self.assertEqual(function(value), value)
        for value in ("", "-", "x", "ur", "r k", "r.", "kr", "u", "a", "unknown"):
            self.assertIsNone(function(value))


class SupportTests(unittest.TestCase):
    def test_blockers_include_nonverbal_and_do_not_skip_ahead(self):
        anchor = turn(0, 100, label="r")
        other = turn(400, 500, "b", label="r")
        for blocker, expected in (
            (turn(160, 300, "b", None, None), "next_other_or_unknown"),
            (turn(160, 300, "a", None, None), "next_same_speaker"),
            (turn(160, 200, "b", None, "r"), "next_short"),
            (turn(160, 300, "b", None, "cu"), "next_other_or_unknown"),
        ):
            count, meaning, action = opportunities(sample(anchor, blocker, other))
            self.assertEqual(len(meaning), 2)
            self.assertEqual(count[expected], 1)
            self.assertEqual(action, [])
        count, _, action = opportunities(sample(anchor, turn(200, 300), turn(200, 300, "b")))
        self.assertEqual(count["next_simultaneous"], 1)
        self.assertEqual(action, [])

    def test_margins_at_complete_ticks(self):
        anchor = turn(0, 80, label="r")
        self.assertEqual(anchor.duration, TICK_NS)
        self.assertEqual(MARGIN_NS, 20_000_000)
        for start in (50, 80, 99, 100, 5000):
            _, meaning, action = opportunities(sample(anchor, turn(start, start + 90, "b")))
            self.assertEqual((len(meaning), len(action)), (1, 1) if start >= 100 else (0, 0))
        self.assertEqual(opportunities(sample(turn(0, 79, label="r")))[1], [])

    def test_panel_definitions_and_mixed_labels(self):
        recording = sample(
            turn(0, 100, label="ru"), turn(200, 300, "b", None, "c"),
            turn(400, 500, label="k"), turn(600, 700, "b", None, "r"),
        )
        _, meaning, action = opportunities(recording)
        self.assertEqual([e.anchor.act for e in meaning], ["k"])
        self.assertEqual(len(pair_episodes(action, "c")[0]), 1)
        self.assertEqual(pair_episodes(action, "c", same_act=True)[0], [])

    def test_row_cannot_serve_as_both_target_and_source_in_panel(self):
        _, _, actions = opportunities(sample(
            turn(0, 100), turn(200, 300, "b", label="r"),
            turn(400, 500), turn(600, 700, "b", label="c"),
        ))
        pairs, flow = pair_episodes(actions, "c")
        self.assertEqual(flow["reused_endpoint"], 1)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(flow["no_counterpart"], 0)

    def test_no_cross_session_speaker_or_word_matching(self):
        a = turn(0, 100, label="r")
        for session, anchor in (
            (98, turn(200, 300, label="k")),
            (99, turn(200, 300, "b", label="k")),
            (99, turn(200, 300, word="nee", label="k")),
        ):
            pair = (Episode(99, a, a), Episode(session, anchor, anchor))
            self.assertEqual(pair_episodes(pair, "k")[0], [])
            with self.assertRaisesRegex(Stop, "lexical_mismatch"):
                assess([pair], {99: (0, 0)})

    def test_connected_components_include_ineligible_bridge(self):
        rows = [Recording(i, actors, ()) for i, actors in enumerate((("a", "b"), ("c", "d"), ("b", "c"), ("e", "f")))]
        assignments, graph = split(rows)
        self.assertEqual(assignments, split(rows[::-1])[0])
        self.assertEqual(assignments[0], assignments[1])
        self.assertEqual(assignments[0], assignments[2])
        self.assertNotEqual(assignments[0][1], assignments[3][1])
        self.assertEqual(graph["components"], 2)
        self.assertEqual(graph["repeated_speakers"], 2)
        self.assertFalse(support(rows)["panels"]["action_any"]["sufficient"])

    def test_panel_support_and_size_gates_are_separate(self):
        rows = [fixture_recording(i) for i in range(20)]
        roster(rows)
        result = support(rows)
        self.assertEqual(result, support(rows[::-1]))
        self.assertEqual(result["graph"]["speakers"], 34)
        self.assertEqual(result["graph"]["sessions_per_fold"], [4] * 5)
        self.assertEqual(result["shared_primary_anchors"], 160)
        for name in ("meaning_ja", "action_any"):
            report = result["panels"][name]
            self.assertTrue(report["sufficient"])
            self.assertEqual(report["pairs"], 80)
            self.assertEqual(report["test_pairs"], [16] * 5)
            self.assertEqual(report["same_source_function_pairs"], 0)
            self.assertEqual(report["duration"]["equal_complete_ticks"], 0)
        self.assertEqual(result["panels"]["action_same_source_function"]["pairs"], 0)
        with self.assertRaisesRegex(Stop, "roster_size"):
            roster(rows[:16])


class InventoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.root = self.home / "raw"
        self.root.mkdir()
        self.urls = "".join(reader.BASE + sample_name(i) + "\n" for i in range(20)).encode()
        self.html = "".join(f'<a href="{sample_name(i)}">.</a>' for i in reversed(range(20))).encode()
        blob = b"blob " + str(len(self.urls)).encode() + b"\0" + self.urls
        pins = patch.multiple(reader, URL_BYTES=len(self.urls), URL_BLOB=hashlib.sha1(blob).hexdigest(), LOCAL=self.home)
        pins.start()
        self.addCleanup(pins.stop)

    def stage(self):
        for i in range(20):
            (self.root / sample_name(i)).write_bytes(grid(fixture_tiers(i)))
        return reader.seal(self.urls, self.root)

    def test_listing_must_match_full_locked_order(self):
        self.assertEqual(reader.public_urls(self.html + b'<a href="other.flac">.</a>'), self.urls)
        for bad in (
            self.html.replace(b"DVA70", b"DVA69", 1),
            self.html.replace(b"DVA70", b"../DVA70", 1),
            self.html * 2,
            self.html[:-40],
            b"x" * (reader.LISTING_LIMIT + 1),
        ):
            with self.assertRaises(Stop):
                reader.public_urls(bad)

    def test_inventory_and_seal_verified_before_parse(self):
        lock = self.stage()
        with patch.object(reader, "parse", side_effect=AssertionError):
            with self.assertRaisesRegex(Stop, "seal_pin"):
                reader.census(self.urls, self.root, lock, "0" * 64)
            last = self.root / sample_name(19)
            last.write_bytes(last.read_bytes() + b"\n")
            with self.assertRaisesRegex(Stop, "seal_changed"):
                reader.census(self.urls, self.root, lock, reader.digest(lock))
            last.write_bytes((self.root / sample_name(0)).read_bytes())
            with self.assertRaisesRegex(Stop, "duplicate_grid"):
                reader.seal(self.urls, self.root)
            last.unlink()
            last.symlink_to(self.root / sample_name(0))
            with self.assertRaisesRegex(Stop, "input_type"):
                reader.seal(self.urls, self.root)
            last.unlink()
            with self.assertRaisesRegex(Stop, "grid_inventory"):
                reader.seal(self.urls, self.root)

    def test_cli_aggregates_only_and_preserves_receipts(self):
        self.stage()
        listing = self.home / "listing"
        listing.write_bytes(self.html)
        urls, lock, results = [self.home / name for name in ("urls", "seal", "results")]
        bundle = ["--root", str(self.root), "--urls", str(urls)]
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(reader.main(["urls", "--listing", str(listing), "--out", str(urls)]), 0)
            self.assertEqual(reader.main(["seal", *bundle, "--out", str(lock)]), 0)
            sha = reader.digest(lock.read_bytes())
            self.assertEqual(reader.main(["census", *bundle, "--seal", str(lock), "--sha256", sha, "--out", str(results)]), 0)
        self.assertEqual(results.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(FileExistsError):
            reader.save(results, b"changed")
        report = json.loads(results.read_bytes())
        self.assertFalse(report["audio_authorized"])
        self.assertEqual(report["audio_eligible_recordings"], 0)
        self.assertEqual(report["status"], "annotation_census")
        for forbidden in ("synthetic", "DVA70", speaker(0), "https://", str(self.home)):
            self.assertNotIn(forbidden, results.read_text() + output.getvalue() + lock.read_text())

    def test_missing_tier_stops_all_panels_with_only_schema_counts(self):
        self.stage()
        path = self.root / sample_name(19)
        path.write_bytes(path.read_bytes().replace(b"_fct", b"_awd"))
        lock = reader.seal(self.urls, self.root)
        report = reader.census(self.urls, self.root, lock, reader.digest(lock))
        self.assertEqual(report["status"], "schema_stop")
        self.assertEqual(report["linked_recordings"], 19)
        self.assertEqual(report["identity_linked_recordings"], 20)
        self.assertEqual(report["graph"]["speakers"], 34)
        self.assertEqual(report["schema"]["tier_named_function"], 38)
        self.assertEqual(report["stop_counts"], {"missing_role": 1})
        self.assertNotIn("panels", report)
        self.assertNotIn("joins", report)

    def test_limits_and_paths(self):
        with self.assertRaises(Stop):
            reader.private_path(self.home.parent / "escape")
        self.stage()
        with patch.object(reader, "TOTAL_LIMIT", 100):
            with self.assertRaisesRegex(Stop, "input_size"):
                reader.seal(self.urls, self.root)
        with patch.object(reader, "GRID_LIMIT", 100):
            with self.assertRaisesRegex(Stop, "input_size"):
                reader.seal(self.urls, self.root)
