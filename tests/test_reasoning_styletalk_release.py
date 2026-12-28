import csv
import io
import json
import unittest
from dataclasses import replace

from scripts.reasoning_direct_store import digest, read
from scripts.reasoning_styletalk_custodian import authorize, count_only, verify_blob
from scripts.reasoning_styletalk_release import (
    FIELDS, PLAN, STYLES, Row, census, components, effective_size, examine, git_blob, parse_rows,
    training_record, usable_path,
)
from scripts.reasoning_styletalk_stage import enforce, window


def pair(name):
    return [
        Row(name, "past " + name, "words " + name, "reply " + name + s,
            name + s + "_q.wav", name + s + "_r.wav") for s in ("1", "2")
    ]


def data(groups, *, flip=False, speed="normal", extra=False):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(FIELDS + STYLES + (("extra",) if extra else ()))
    for records in groups:
        for i, row in enumerate(records):
            writer.writerow([
                row.group, row.history, row.current, records[-1 - i].reply if flip else row.reply,
                row.question_path, row.answer_path, ("cheerful", "sad")[i % 2], speed,
                "normal", "neutral", "normal", "normal", *(["x"] if extra else []),
            ])
    return buffer.getvalue().encode()


def config(held):
    return {
        "custodian": {"source": {"bytes": len(held), "git_blob": git_blob(held)}},
        "decision": {"min_effective_n": 2},
        "axes": {"emotion": ["cheerful", "sad"], "speed": ["normal"], "volume": ["normal"]},
        "train_rows": 3,
        "train_groups": {"1": 1, "2": 1, "3": 0},
    }


class TestRelease(unittest.TestCase):
    def test_exact_shape_and_no_held_labels(self):
        payload = data([pair("a")[:1], pair("b")])
        groups, labels = parse_rows(payload)
        self.assertEqual(labels, {})
        self.assertEqual(census(groups)["arity"]["2"]["clean_groups"], 1)
        record = training_record(payload, config(payload))
        self.assertTrue(record["usable"])
        self.assertEqual(record["training_literals"]["curr_speed"], {"normal": 3})

    def test_literal_drift_is_not_corrected(self):
        payload = data([pair("a")[:1], pair("b")], speed="medium")
        record = training_record(payload, config(payload))
        self.assertFalse(record["usable"])
        self.assertEqual(record["training_literals"]["curr_speed"], {"medium": 3})

    def test_unknown_column(self):
        with self.assertRaisesRegex(ValueError, "release_columns"):
            parse_rows(data([pair("b")], extra=True))

    def test_role_mapping(self):
        grouped, _ = parse_rows(data([pair("a")]))
        self.assertEqual(grouped["a"], pair("a"))

    def test_transitive_ancestors_no_pair_inflation(self):
        a = pair("a")
        b = [replace(row, current="WORDS A!") for row in pair("b")]
        c = [replace(row, history="Past B") for row in pair("c")]
        groups = {"c": c, "b": b, "a": a}
        self.assertEqual(components(groups), dict.fromkeys(groups, "a"))
        self.assertEqual(components(groups), components(dict(reversed(list(groups.items())))))
        result = census(groups)["arity"]["2"]
        self.assertEqual((result["groups"], result["clean_effective_n"]), (3, 1))

    def test_quarantine_spans_component(self):
        a, b = pair("a"), pair("b")
        c = [replace(row, current="words b") for row in pair("c")]
        b[0] = replace(b[0], reply=a[0].reply)
        stats = census({"b": b, "c": c}, {"a": a})["arity"]["2"]
        self.assertEqual(stats["groups"], 2)
        self.assertEqual(stats["clean_groups"], 0)
        self.assertEqual(stats["inherited_only"], 1)
        self.assertEqual(stats["direct_reasons_nonexclusive"], {"prior_reply": 1})

    def test_exact_words_not_the_overlap_normalization(self):
        rows = pair("a")
        rows[1] = replace(rows[1], current="WORDS A!", history="past Other")
        stats = census({"a": rows})["arity"]["2"]
        self.assertEqual(stats["quarantined"], 1)
        self.assertEqual(stats["direct_reasons_nonexclusive"], {"mixed_current": 1, "mixed_history": 1})

    def test_reused_option_and_role_collision(self):
        a = pair("a")
        a[1] = replace(a[1], reply=a[0].reply, answer_path="./" + a[0].question_path)
        _, blocked, _ = examine({"a": a})
        self.assertEqual(blocked["a"], {"repeated_candidate", "shared_path"})

    def test_input_geometry(self):
        for path in ("", "/tmp/f.wav", "../a.wav", "a/../../b.wav", "a\\b.wav", "a.txt"):
            with self.subTest(path=path):
                self.assertFalse(usable_path(path))
        self.assertTrue(usable_path("./abc/Z.wav"))

    def test_unexpected_arity_accounted(self):
        records = pair("a") + pair("b")
        stats = census({"a": records})
        self.assertEqual(stats["arity"]["4"]["quarantined"], 1)
        self.assertEqual(sum(v["rows"] for v in stats["arity"].values()), stats["rows"])

    def test_independent_units(self):
        self.assertEqual(effective_size([]), 0.0)
        self.assertEqual(effective_size([1] * 307), 307)
        self.assertAlmostEqual(effective_size([1, 2, 3]), 36 / 14)


class TestCountOnly(unittest.TestCase):
    def test_readiness_before_input(self):
        record = {"usable": True}
        receipt = {"plan_sha256": "known", "guard": {"ok": True, "schema": digest(record)}, "training": record}
        authorize(receipt, "known")
        for broken in (receipt | {"plan_sha256": "other"}, receipt | {"training": {"usable": False}},
                       receipt | {"training": {"usable": True, "unknown": 1}}):
            with self.assertRaises(ValueError):
                authorize(broken, "known")

    def test_reject_altered_or_incomplete_bytes(self):
        payload = b"first"
        expected = config(payload)["custodian"]["source"]
        for bad in (b"firstx", b"other"):
            with self.assertRaises(ValueError):
                verify_blob(bad, expected)

    def test_counts_do_not_expose_pairing(self):
        prior = data([pair("TRAIN")])
        candidates = [pair("SECRET_A"), pair("SECRET_B")]
        raw = data(candidates)
        changed = data(candidates, flip=True, speed="other")
        first = count_only(prior, raw, config(raw))
        other = count_only(prior, changed, config(changed))
        self.assertEqual(first["counts"], other["counts"])
        self.assertTrue(first["passes_metadata_floor"])
        self.assertEqual(first["denominator"], 2)
        for marker in ("SECRET", "TRAIN", "normal", "sad", ".wav", "reply "):
            self.assertNotIn(marker, json.dumps(first))

    def test_small_or_contaminated_does_not_pass(self):
        payload = data([pair("a"), pair("b")])
        result = count_only(data([pair("b")]), payload, config(payload))
        self.assertEqual(result["denominator"], 2)
        self.assertFalse(result["passes_metadata_floor"])

    def test_original_guards_and_release_window(self):
        limits = read(PLAN)["schema"]
        start, stop = window(limits)
        good = [start, True, 8, 1, 0, 0, 300]
        enforce(limits, *good)
        enforce(limits, start, False, 7, 1, 0, 0, 300)
        for key, value in [(0, start - 0.1), (0, stop), (2, 7.9), (3, 2), (4, 0.01), (5, 1), (6, 301)]:
            inputs = good.copy()
            inputs[key] = value
            with self.assertRaises(ValueError):
                enforce(limits, *inputs)
