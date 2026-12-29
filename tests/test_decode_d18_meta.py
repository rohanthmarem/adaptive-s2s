from __future__ import annotations

import hashlib
import json
import os
import unittest
from copy import deepcopy
from datetime import datetime, timedelta

from scripts import decode_d18_guard as guard
from scripts import decode_d18_launch as launch
from scripts import decode_d18_meta as meta
from scripts.decode_live_asr_gamma.cadence_feasibility import eligibility


def encode(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def fake_row(i, kind, site):
    span, words, packets = {"brief": (22400, 3, 88), "regular": (56000, 4, 154), "long": (94880, 8, 230)}[kind]
    start = 130000 * i
    return {
        "id": f"{i:064x}", "recording": digest([site, i % 9]), "actor": digest(["person", i % 29]),
        "lexical": digest(["group", i % 13]), "kind": kind, "site": site, "start": start,
        "stop": start + packets * 512, "words": words, "speech_span": span, "preceding_gap": 9728,
        "internal_pauses": 0, "short_words": 0, "fillers": 0,
    }


def synthetic_inventory():
    combined, witness = [], []
    for kind, en, other in (("brief", (85, 7), (52, 5)), ("regular", (21, 3), (28, 9)), ("long", (11, 8), (5, 4))):
        for site, (size, excluded) in (("EN", en), ("IN", other)):
            for index in range(size):
                row = fake_row(len(combined) + 1, kind, site)
                combined.append(row)
                if index < excluded:
                    witness.append(row)
    overlaps = [
        r | {"id": f"{i:064x}", "start": r["start"] + 1, "stop": r["stop"] + 1}
        for i, r in enumerate(combined[:4], 203)
    ]
    below = [fake_row(i, "brief", "EN") | {"preceding_gap": 9727} for i in range(207, 241)]
    inventory = combined + overlaps + below
    ids = [r["id"] for r in witness]
    tags = ("original", "gap512", "gap608")
    catalog = {"ami": {"inventory": inventory, "witness_ids": {key: ids.copy() for key in tags}}}
    capacity = {key: {"witness": eligibility.summarize(witness)} for key in tags}
    capacity.update(unique_intervals=240, duplicate_intervals=0)
    capacity["gap608"].update(raw=eligibility.summarize(combined + overlaps), long_first=eligibility.summarize(combined))
    coverage = {
        k: dict(shared_recordings=0, shared_speakers=0, overlapping_windows=0, overlapping_s=0.0)
        for k in ("prior_asr", "gamma_timing_train", "gamma_timing_validation")
    }
    coverage["gamma_ssl"] = {"overlapping_windows": 239}
    census = {
        "scope": "metadata_only", "audio_verified": False, "endpoints_observed": 0, "asr_outputs": 0,
        "icsi": {"evaluated": False}, "catalog_sha256": digest(catalog),
        "ami": {"capacity": capacity, "meetings_train": 18, "train_file_aliases": 0, "coverage": {"candidates": coverage}},
    }
    selection = launch.parse(launch.PROPOSAL.read_bytes())["selection"]
    selection.update(catalog_sha256=digest(catalog), excluded_witness_sorted_ids_sha256=digest(ids),
                     long_first_sorted_ids_sha256=digest([r["id"] for r in combined]))
    return catalog, census, selection


def passing_receipt():
    start = launch.SLOTS["synthetic"][0]
    attempt = dict(start=start, registration_sha256=digest(1), phase="synthetic", prior_sha256=None)
    minima = dict(min_free_inactive_gib=9.9, min_file_backed_gib=5.3, min_free_swap_mib=800)
    observed = dict(stable_s=10, peak_bytes=32 * 2**20, pressure=1, threads=1,
                    initial_swapouts=10, swapouts=10, growth_mib=0, preflight=minima, **minima)
    counts = dict(tests=7, errors=0, failures=0, skipped=0)
    receipt = dict(**attempt, passed=True, catalog_opens=0, guard=observed, counts=counts,
                   step="synthetic", attempt_sha256=digest(attempt),
                   end=(datetime.fromisoformat(start) + timedelta(seconds=11)).isoformat())
    return attempt, receipt


class Panel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = synthetic_inventory()

    def test_exact_selection_without_replacement_and_max_duration(self):
        result = meta.evaluate(*self.inputs)
        self.assertEqual([result[k] for k in ("inventory", "gap608", "disjoint", "excluded_witness", "remaining")],
                         [240, 206, 202, 36, 166])
        self.assertEqual(result["exposure"]["gamma_ssl_panel_overlapping_windows_bounds"], [23, 24])
        self.assertIsNone(result["exposure"]["gamma_ssl_panel_overlap_samples"])
        self.assertFalse(result["exposure"]["verified_clip_pcm_aliases"])
        self.assertEqual(result["panel"]["seconds"], 111.104)
        self.assertEqual(result["panel"]["packets"], 3472)
        self.assertEqual(result["panel"]["samples"], 1777664)
        self.assertEqual(result["panel"]["sites"], {
            "brief": {"EN": 4, "IN": 4}, "regular": {"EN": 5, "IN": 7}, "long": {"EN": 3, "IN": 1},
        })
        ordered = []
        for name, seats in (
            ("A", [8, 9, 91, 92, 141, 142, 168, 169, 170, 171, 195, 196]),
            ("B", [10, 11, 93, 94, 143, 144, 145, 172, 173, 174, 197, 202]),
        ):
            keys = [f"{i:064x}" for i in seats]
            block = result["blocks"][name]
            self.assertEqual(block["sorted_ids_sha256"], digest(keys))
            keys.sort(key=lambda key: (digest(["D18", key]), key))
            self.assertEqual(block["ordered_ids_sha256"], digest(keys))
            ordered.extend(keys)
        self.assertEqual(result["panel"]["ordered_ids_sha256"], digest(ordered))
        exported = json.dumps(result)
        for row in self.inputs[0]["ami"]["inventory"]:
            for key in meta.HASHES:
                self.assertNotIn(row[key], exported)

    def test_half_open_intervals_and_prior_alias(self):
        vectors = launch.parse(launch.VECTORS.read_bytes())["selection_cases"]
        for item in vectors[:2]:
            rows = [dict(id=str(i), recording="same", start=a, stop=b) for i, (a, b) in enumerate(item["spans"])]
            if item["reject"]:
                with self.assertRaisesRegex(ValueError, "within_panel"):
                    meta.disjoint(rows, [])
                with self.assertRaisesRegex(ValueError, "prior_witness"):
                    meta.disjoint(rows[:1], rows[1:])
            else:
                meta.disjoint(rows, [])
                meta.disjoint(rows[:1], rows[1:])
            meta.disjoint(rows[:1], [rows[1] | {"recording": "different"}])
            with self.assertRaisesRegex(ValueError, "repeated_id"):
                meta.disjoint(rows, rows[:1])

    def test_strict_schema_rejects_content_and_bad_geometry(self):
        row = fake_row(1, "brief", "EN")
        for change in (
            {"text": ""}, {"pcm": digest(1)}, {"split": "test"}, {"site": "ES"}, {"kind": "other"},
            {"actor": "name"}, {"lexical": "value"}, {"recording": "0" * 63}, {"words": True}, {"start": -1},
            {"stop": row["stop"] + 1}, {"stop": row["stop"] + 512}, {"speech_span": 22401},
            {"preceding_gap": 6143}, {"internal_pauses": 3}, {"short_words": 4}, {"fillers": 4},
        ):
            with self.assertRaises(ValueError):
                meta.validate_row(row | change)

    def test_catalog_scope_duplicates_and_witness_integrity(self):
        original, census, selection = self.inputs
        for key in ("extra_corpus", "extra_member", "row_order", "duplicate", "alias", "replace", "subset"):
            catalog = deepcopy(original)
            rows = catalog["ami"]["inventory"]
            witnesses = catalog["ami"]["witness_ids"]["gap608"]
            if key == "extra_corpus":
                catalog["other"] = {}
            elif key == "extra_member":
                catalog["ami"]["labels"] = []
            elif key == "row_order":
                rows[0], rows[1] = rows[1], rows[0]
            elif key == "duplicate":
                rows[1]["id"] = rows[0]["id"]
            elif key == "alias":
                rows[1] = rows[0] | {"id": rows[1]["id"]}
            elif key == "replace":
                witnesses[0] = rows[7]["id"]
                witnesses.sort()
            else:
                witnesses.pop()
            with self.assertRaises(ValueError):
                meta.evaluate(catalog, census, selection)

    def test_invalid_source_split_counts_and_missing_seat(self):
        catalog, census, selection = self.inputs
        for patch in (
            {"split": "validation"}, {"catalog_sha256": digest(0)}, {"long_first_sorted_ids_sha256": digest(1)},
            {"excluded_witness_sorted_ids_sha256": digest(2)}, {"max_seconds_per_arm": 111.103},
            {"max_packets_per_arm": 3471}, {"block_B": selection["block_B"] | {"long": {"EN": 0, "IN": 2}}},
            {"remaining": selection["remaining"] | {"regular": {"EN": 17, "IN": 20}}},
        ):
            with self.assertRaises(ValueError):
                meta.evaluate(catalog, census, selection | patch)

    def test_history_must_cover_every_candidate_with_zero_intersection(self):
        catalog, census, selection = self.inputs
        for key in ("prior_asr", "gamma_timing_train", "gamma_timing_validation"):
            for field in ("overlapping_s", "shared_recordings", "overlapping_windows"):
                changed = deepcopy(census)
                changed["ami"]["coverage"]["candidates"][key][field] = 1
                with self.assertRaisesRegex(ValueError, "historical_overlap"):
                    meta.evaluate(catalog, changed, selection)
        with self.assertRaises(ValueError):
            meta.evaluate(catalog, census | {"audio_verified": True}, selection)
        with self.assertRaises(ValueError):
            meta.evaluate(catalog, census | {"icsi": {"evaluated": True}}, selection)

    def test_pinned_in_memory_pipeline_stops_before_inventory_on_bad_provenance(self):
        catalog, census, selection = deepcopy(self.inputs)
        helper = {str(launch.HELPER): digest("fixture")}
        census["metadata_sha256"] = helper
        selection["census_sha256"] = digest(census)
        attempt, receipt = passing_receipt()
        spec = dict(census_sha256=digest(census), catalog_sha256=digest(catalog), files=helper,
                    paired_population_sha256=selection["excluded_witness_sorted_ids_sha256"])
        data = dict(phase="metadata", registration_sha256=digest(1), prior_sha256=digest(receipt))
        objects = {
            launch.ROOT / "synthetic.attempt.json": attempt, launch.ROOT / "synthetic.result.json": receipt,
            launch.CENSUS: census, launch.CATALOG: catalog,
        }
        calls = []

        def memory(path, pin):
            calls.append(path)
            if pin != digest(objects[path]):
                raise ValueError("fixture_pin")
            return encode(objects[path])

        proposal = {"selection": selection}
        for altered in ({"paired_population_sha256": digest(7)}, {"files": {str(launch.HELPER): digest(8)}}):
            with self.assertRaises(ValueError):
                launch.metadata(data, launch.Access("metadata"), spec | altered, proposal, memory)
        with self.assertRaises(PermissionError):
            launch.metadata(data, launch.Access("synthetic"), spec, proposal, memory)
        with self.assertRaises(ValueError):
            launch.metadata(data | {"prior_sha256": digest(3)}, launch.Access("metadata"), spec, proposal, memory)
        self.assertNotIn(launch.CATALOG, calls)
        calls.clear()
        launch.metadata(data, launch.Access("metadata"), spec, proposal, memory)
        self.assertEqual(calls[-2:], [launch.CENSUS, launch.CATALOG])
        self.assertEqual(calls.count(launch.CATALOG), 1)
        self.assertEqual(data["counts"], meta.evaluate(*self.inputs))


class Boundaries(unittest.TestCase):
    def test_closed_input_scope_and_no_import_or_spawn(self):
        for phase in launch.SLOTS:
            access = launch.Access(phase)
            for event, args in (
                ("open", (str(launch.CATALOG), "r", os.O_RDONLY)),
                ("open", ("out/other.json", "r", os.O_RDONLY)),
                ("open", ("data/private.wav", "r", os.O_RDONLY)),
                ("open", (str(launch.PROPOSAL), "w", os.O_WRONLY | os.O_TRUNC)),
                ("os.listdir", ("out",)), ("socket.connect", ()), ("subprocess.Popen", ()),
                ("ctypes.dlopen", ("libmodel.dylib",)), ("import", ("torch",)),
            ):
                with self.assertRaises(PermissionError):
                    access(event, args)
            self.assertEqual(access.catalog_opens, 0)

    def test_no_ambiguous_json_or_unpinned_content(self):
        for blob in (b'{"x":1,"x":1}', b'{"x":NaN}', b'{"x":Infinity}', b'{"x":1e999}'):
            with self.assertRaises(ValueError):
                launch.parse(blob)
        with self.assertRaisesRegex(ValueError, "file_pin"):
            launch.locked(launch.PROPOSAL, "0" * 64)

    def test_window_is_half_open(self):
        for phase, slot in launch.SLOTS.items():
            start, end = map(datetime.fromisoformat, slot)
            self.assertEqual(launch.admit(phase, start), end)
            for invalid in (start - timedelta(microseconds=1), end):
                with self.assertRaises(ValueError):
                    launch.admit(phase, invalid)

    def test_metadata_requires_exact_passing_synthetic_receipt(self):
        attempt, receipt = passing_receipt()
        counts, observed = receipt["counts"], receipt["guard"]
        launch.prior_passed(receipt, attempt, digest(1))
        for change in (
            {"passed": False}, {"stop": {}}, {"registration_sha256": digest(2)}, {"catalog_opens": 1},
            {"counts": counts | {"tests": 0}}, {"counts": counts | {"skipped": 1}},
            {"guard": observed | {"swapouts": 11}}, {"guard": observed | {"stable_s": 9.99}},
            {"end": launch.SLOTS["synthetic"][1]},
        ):
            with self.assertRaises(ValueError):
                launch.prior_passed(receipt | change, attempt, digest(1))

    def test_guard_floor_swap_rebound_and_limits(self):
        sample = guard.Reading(9.9, 5.3, 800, 66, 5, 1, 10 * 2**20, 1)
        for active in (False, True):
            threshold = sample._replace(free_inactive_gib=8.9, file_backed_gib=4) if active else sample
            for change in (
                {"free_inactive_gib": threshold.free_inactive_gib - 0.001},
                {"file_backed_gib": threshold.file_backed_gib - 0.001}, {"free_swap_mib": 799.999},
                {"used_mib": float("nan")},
                {"pressure": 2}, {"thread_count": 2}, {"swapouts": 6}, {"used_mib": 66.0001},
                {"peak_bytes": 96 * 2**20},
            ):
                monitor = guard.Guard(None, None, {})
                monitor.observe(sample, 0)
                monitor.active = active
                monitor.observe(threshold, 10)
                with self.assertRaises(guard.Halt):
                    monitor.observe(threshold._replace(**change), 10.04)
        monitor = guard.Guard(None, None, {})
        monitor.observe(sample, 0)
        monitor.observe(sample._replace(used_mib=65), 1)
        with self.assertRaises(guard.Halt):
            monitor.observe(sample, 2)
