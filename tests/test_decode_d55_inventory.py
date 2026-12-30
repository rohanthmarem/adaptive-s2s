from collections import Counter
from unittest import TestCase

from scripts.decode_d55.inventory import fingerprint, rank, schedule, select, validate_assignment


def example():
    files, candidates, seen = {}, {}, []
    for i in range(8):
        team = f"t{i}"
        meeting = f"m{i}"
        files[meeting] = {"pcm": f"{i + 1:064x}", "channels": 1, "frames": 1_000_000}
        clips = []
        for j, kind in enumerate(("long", "long", "brief", "brief")):
            start = j * 180000
            clips.append(dict(meeting=meeting, speaker=f"s{i}", team=team, id=rank(f"{team}.{j}"),
                              kind=kind, start=start, stop=start + (96000 if j < 2 else 24000)))
        candidates[team] = clips
    return files, candidates, seen


def fake(row):
    return row["id"], rank(row["id"])


def rows():
    files, candidates, known = example()
    return select(candidates, files, known, fake)[0]


class InventoryTests(TestCase):
    def test_ranked_before_outcomes(self):
        files, candidates, known = example()
        study = rows()
        self.assertEqual(study, select({t: list(reversed(c)) for t, c in reversed(list(candidates.items()))},
                                       files, known, fake)[0])
        ranked = sorted(candidates, key=rank)
        self.assertEqual([c["team"] for c in study[::2]], ranked)
        for row in study:
            self.assertEqual(row["id"], min((r["id"] for r in candidates[row["team"]]
                                              if row["kind"] == r["kind"]), key=rank))

    def test_prior_alias_excludes_full_intersection(self):
        files, candidates, known = example()
        first = rows()[0]
        files["other"] = files[first["meeting"]].copy()
        known.append(dict(meeting="other", start=first["stop"] - 1, stop=first["stop"] + 10))
        result, counts = select(candidates, files, known, fake)
        self.assertNotEqual(result[0]["id"], first["id"])
        self.assertEqual(counts["overlap"], 1)
        known[0]["start"] += 1
        self.assertEqual(select(candidates, files, known, fake)[0], rows())

    def test_forbidden_float_and_pcm16(self):
        files, candidates, known = example()
        first = rows()[0]
        for key in ("pcm", "float32"):
            result, counts = select(candidates, files, [dict(first, start=750000, stop=751000,
                                                            pcm=first[key], id=rank("other"))], fake)
            self.assertNotEqual(result[0]["id"], first["id"])
            self.assertEqual(counts["pcm"], 1)

    def test_same_source_through_different_name(self):
        files, candidates, known = example()
        for row in candidates["t1"]:
            row["start"] = 0
            row["stop"] = 96000 if row["kind"] == "long" else 24000
        with self.assertRaises(ValueError):
            select(candidates, files, known, fake)

    def test_do_not_backfill_ineligible(self):
        files, candidates, known = example()
        del candidates["t7"][2:]
        with self.assertRaises(ValueError):
            select(candidates, files, known, fake)

    def test_no_backfill_on_changed_input(self):
        files, candidates, known = example()
        def missing(row):
            raise OSError()
        with self.assertRaises(OSError):
            select(candidates, files, known, missing)

    def test_pcm_conversion_and_truncation(self):
        import hashlib
        import struct
        raw = struct.pack("<hhh", -32768, 0, 32767)
        f = struct.pack("<fff", -1.0, 0.0, 32767 / 32768.0)
        self.assertEqual(fingerprint(raw, 3), tuple(hashlib.sha256(v).hexdigest() for v in (raw, f)))
        with self.assertRaises(ValueError):
            fingerprint(raw, 4)

    def test_order_and_cold_balance(self):
        selected = rows()
        validate_assignment(selected)
        planned = [schedule(selected, b) for b in range(1, 5)]
        cold = Counter((selected[x[0][0]]["kind"], x[0][1]) for x in planned)
        self.assertEqual(len(cold), 4)
        self.assertEqual(len({tuple(pair) for block in planned for pair in block}), 32)
        for block in planned:
            self.assertEqual(len(block), 8)
            self.assertEqual([i for i, _ in block[::2]], [i for i, _ in block[1::2]])
            self.assertEqual(len({selected[i]["team"] for i, _ in block}), 2)
            self.assertEqual(len({(selected[i]["kind"], arm) for i, arm in block[::2]}), 4)

    def test_assignment_tampering(self):
        clipped = rows()
        clipped[0]["stop"] = clipped[0]["start"] + 95999
        with self.assertRaises(ValueError):
            validate_assignment(clipped)
        with self.assertRaises(ValueError):
            validate_assignment(rows()[::-1])
        with self.assertRaises(ValueError):
            schedule(rows(), 0)
