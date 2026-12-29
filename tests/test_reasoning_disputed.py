import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import reasoning_disputed as study
from scripts import reasoning_disputed_input as inputs
from scripts import reasoning_disputed_stage as stage
from scripts.reasoning_audio_repair.common import Rejected, encoded, pin, sha


def caller(text, confidence=0.9):
    return study.Utterance("user", pin(text), text, (confidence,) if text else ())


def signal(number, subtype="PCM_16", rate=16000):
    import numpy as np
    import soundfile as sf

    stream = io.BytesIO()
    samples = np.arange(400, dtype="int32") * (number << 16)
    sf.write(stream, samples, rate, format="FLAC", subtype=subtype)
    return stream.getvalue()


def shard(*, hole=False, width=9, answer=0):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    first = signal(1)
    same = signal(1, "PCM_24")
    second = signal(2)
    other = signal(3)
    rows = [[first, second], [same], [second], [other]]
    if hole:
        rows[0] = [first, None, second]
    schema = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    values = {"id": ["PRIVATE"] * 4, "answer_index": [answer] * 4}
    for i in range(width):
        values[f"audio_{i + 1}"] = pa.array([
            {"bytes": row[i], "path": "PRIVATE"} if i < len(row) else None for row in rows
        ], type=schema)
    for field in ["system_prompt", "task_type", "question", "options", "context"]:
        values[field] = [f"PRIVATE {field} {answer}"] * 4
    stream = io.BytesIO()
    pq.write_table(pa.table(values), stream, row_group_size=2, compression=None)
    return stream.getvalue()


class Response(io.BytesIO):
    status = 206

    def __init__(self, data):
        super().__init__(data)
        self.headers = {"Content-Range": f"bytes 0-{len(data) - 1}/{len(data)}"}

    def open(self, request, timeout):
        self.request = request
        self.timeout = timeout
        return self

    def geturl(self):
        return self.request.full_url


class InputTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        self.path = self.folder / "synthetic.parquet"

    def read(self, data, digest=None):
        self.path.write_bytes(data)
        self.path.chmod(0o600)
        return inputs.census(self.path, self.folder / "signals",
                             {"bytes": len(data), "rows": 4, "sha256": digest or sha(data)})

    def test_opaque_physical_projection(self):
        import pyarrow.parquet as pq

        requests = []
        original = inputs.projected_rows

        class Audit:
            def __init__(self, reader):
                self.reader = reader
                self.metadata = reader.metadata

            def iter_batches(self, **kwargs):
                requests.append(kwargs)
                return self.reader.iter_batches(**kwargs)

        data = shard()
        with pq.ParquetFile(io.BytesIO(data)) as reader:
            rows = list(original(Audit(reader), 4))
        self.assertEqual(len(rows), 4)
        self.assertEqual(requests, [
            {"batch_size": 1, "row_groups": [i], "columns": [f"audio_{j}.bytes" for j in range(1, 10)],
             "use_threads": False} for i in range(2)
        ])

    def test_canonical_pcm_and_transitive_reuse(self):
        private, stats = self.read(shard())
        self.assertEqual([stats[k] for k in ("rows", "clips", "unique_pcm", "unique_flac")], [4, 5, 3, 4])
        self.assertEqual((stats["audio_components"], stats["largest_audio_component"]), (2, 3))
        self.assertEqual((stats["unique_frames"], stats["total_frames"], stats["stored_bytes"]), (1200, 2000, 4800))
        self.assertNotIn("PRIVATE", str(private) + str(stats))
        self.assertEqual(set(private["order"]), {study.row_key(i) for i in range(4)})
        for pcm in private["frames"]:
            data = (self.folder / "signals" / f"{pcm}.pcm").read_bytes()
            self.assertEqual((sha(data), len(data)), (pcm, 1600))

    def test_gold_and_prompts_cannot_change_projection(self):
        self.assertEqual(self.read(shard(answer=0)), self.read(shard(answer=1)))

    def test_bad_digest_prevents_projection(self):
        with patch.object(inputs, "inventory", side_effect=AssertionError):
            with self.assertRaisesRegex(Rejected, "source_digest"):
                self.read(shard(), sha(b"other"))

    def test_unexpected_audio_schema(self):
        with self.assertRaisesRegex(Rejected, "audio_schema"):
            self.read(shard(width=10))

    def test_middle_null_does_not_shift_later_clips(self):
        with self.assertRaisesRegex(Rejected, "noncontiguous_audio"):
            self.read(shard(hole=True))

    def test_reject_invalid_audio(self):
        with self.assertRaisesRegex(Rejected, "flac_envelope"):
            inputs.describe(b"bad")
        with self.assertRaisesRegex(Rejected, "flac_format"):
            inputs.describe(signal(1, rate=8000))

    def test_bounded_immutable_transfer(self):
        raw = b"synthetic"
        response = Response(raw)
        spec = study.SOURCE | {"bytes": len(raw), "sha256": sha(raw)}
        with patch.object(inputs, "available") as budget:
            result = inputs.receive(self.path, response, spec)
        budget.assert_called_once_with(self.folder, inputs.RESERVE + len(raw))
        self.assertEqual(result, {"bytes": len(raw), "sha256": sha(raw), "projected_rows": 0})
        self.assertEqual(response.timeout, 7)
        self.assertIn("/resolve/" + spec["revision"] + "/" + spec["path"], response.request.full_url)
        self.assertEqual(response.request.headers, {"Range": "bytes=0-8", "Accept-encoding": "identity"})
        self.assertEqual(self.path.stat().st_mode & 0o077, 0)
        with self.assertRaisesRegex(Rejected, "occupied_source"):
            inputs.receive(self.path, response, spec)

    def test_bad_transfer_remains_partial(self):
        raw = b"synthetic"
        spec = study.SOURCE | {"bytes": len(raw), "sha256": sha(b"wrong")}
        with patch.object(inputs, "available"), self.assertRaisesRegex(Rejected, "source_digest"):
            inputs.receive(self.path, Response(raw), spec)
        self.assertFalse(self.path.exists())
        self.assertEqual(self.path.with_suffix(".part").read_bytes(), raw)


class EvidenceTest(unittest.TestCase):
    def test_readback_and_text_only_are_not_caller_quotes(self):
        echo = study.Utterance("assistant", pin("echo"), "Wrong detail", (0.05,))
        typed = study.Utterance("user", None, "Private caption", ())
        self.assertIsNone(study.propose([typed, echo, echo, caller("try again")]))

    def test_empty_caller_uses_past_only(self):
        turns = [caller("Please use lane 08"), caller(""), caller("Different", 0.3)]
        target = study.propose(turns)
        self.assertEqual((target.turn, target.pcm), (2, turns[1].pcm))
        self.assertEqual(target.candidates[0], study.Quote(1, 7, "use lane 08", "use lane zero eight"))
        for item in target.candidates:
            self.assertLess(item.turn, target.turn)
            self.assertEqual(turns[item.turn - 1].text[item.start:item.start + len(item.surface)], item.surface)

    def test_already_present_and_no_prior_abstain(self):
        self.assertIsNone(study.propose([caller("Friday"), caller("Friday")]))
        self.assertIsNone(study.propose([caller("only")]))
        self.assertIsNone(study.propose([caller(""), caller("")]))

    def test_avoid_fragments_of_quantities(self):
        for text in ("-23", "9:45", "1.03", "$25", "1,234", "12-15", "12/30", "5%"):
            self.assertIsNone(study.propose([caller(text), caller("")]))
        self.assertIsNone(study.propose([caller("03"), caller("zero three")]))
        self.assertEqual(study.propose([caller("03."), caller("")]).candidates[0].surface, "03")

    def test_no_replacement_or_assistant_vote(self):
        echo = study.Utterance("assistant", None, "Wednesday", ())
        turns = (caller("Monday"), echo, echo, caller("No, Friday."))
        result = study.propose(turns)
        self.assertEqual([q.surface for q in result.candidates], ["Monday"])
        self.assertEqual(turns[-1].text, "No, Friday.")

    def test_probability_order_and_budget(self):
        turns = [caller("One two three four five six seven"), caller("Eight", 0.4), caller("Nine", 0.4)]
        target = study.propose(turns)
        self.assertEqual(target.turn, 3)
        self.assertEqual(len(target.candidates), 6)
        self.assertEqual(target.candidates[0].surface, "Eight")
        self.assertEqual(study.propose(turns + [caller("New", 0.9)]).turn, 3)
        with self.assertRaisesRegex(Rejected, "asr_probability"):
            study.propose([caller("bad", float("nan"))])

    def test_zero_audio_blank_and_off_target_frames(self):
        bank = study.propose([caller("Friday"), caller("")]).candidates
        hits = [("friday", 1, 2)]
        for audible, frames in [(False, [1, 1, 1]), (True, [0, 0, 0]), (True, [1, 0, 0])]:
            self.assertEqual(study.match_flags(bank, hits, frames, audible=audible, aligned=True), (False,))
        self.assertEqual(study.match_flags(bank, hits, [0, 0, 1], audible=True, aligned=False), (False,))
        self.assertEqual(study.match_flags(bank, hits, [0, 0, 1], audible=True, aligned=True), (True,))
        with self.assertRaisesRegex(Rejected, "spotter_output"):
            study.match_flags(bank, [("wrong", 0, 0)], [1], audible=True, aligned=True)
        with self.assertRaisesRegex(Rejected, "spotter_output"):
            study.match_flags(bank, [("friday", 1, 3)], [1, 1, 1], audible=True, aligned=True)

    def test_control_changes_only_acoustic_flags(self):
        target = study.propose([caller("Friday"), caller("Tuesday")])
        arms = study.evidence(target, "tuesday", (True,), (False,))
        self.assertEqual(set(arms), set(study.PLAN["arms"]))
        self.assertEqual(arms["quotes"], {"target_turn": 2, "earlier_quotes": ((1, "Friday"),)})
        self.assertEqual(arms["verified"], arms["greedy"] | {"acoustic_hits": (1,)})
        self.assertEqual(arms["greedy"], arms["donor"])
        with self.assertRaisesRegex(Rejected, "marker_mask"):
            study.evidence(target, "tuesday", (True,), ("donor text",))

    def test_missing_donor_never_suppresses_primary(self):
        target = study.propose([caller("Friday"), caller("")])
        alone = study.evidence(target, "friday", (True,), None)
        matched = study.evidence(target, "friday", (True,), (True,))
        self.assertEqual(alone["donor"], alone["greedy"])
        self.assertNotEqual(alone["donor"], matched["donor"])
        self.assertEqual(alone["verified"], matched["verified"])
        self.assertTrue(all(v is None for v in study.evidence(None, None, None, None).values()))
        with self.assertRaisesRegex(Rejected, "evidence_without_target"):
            study.evidence(None, "extra", None, None)


class InferenceDesignTest(unittest.TestCase):
    def test_dialogue_and_pcm_links_are_transitive(self):
        clips = {"a": [pin("A")], "b": [pin("B"), pin("A")], "c": [pin("C")], "d": [pin("D")]}
        links = {"a": pin(1), "b": pin(2), "c": pin(2), "d": pin(4)}
        groups = study.components(clips, dialogues=links)
        self.assertEqual(groups, {"a": "a", "b": "a", "c": "a", "d": "d"})
        self.assertEqual(len(set(study.components(clips, dialogues=links, donors={"d": "b"}).values())), 1)
        self.assertEqual(study.donor_map(groups, {"a": 10, "b": 20}), {})

    def test_donors_cycle_without_touching_own_component(self):
        data = {"a": 10, "b": 9, "c": 14, "d": 50, "e": 55, "f": 62}
        groups = {"a": "a", "b": "b", "c": "b", "d": "d", "e": "e", "f": "f"}
        self.assertEqual(study.donor_map(groups, data),
                         {"a": "b", "b": "a", "c": "a", "d": "e", "e": "f", "f": "d"})
        self.assertEqual(study.donor_map(groups, dict(reversed(list(data.items())))), study.donor_map(groups, data))

    def test_donor_tie_is_independent_of_traversal(self):
        groups = {"a": "a", "b": "b", "c": "b"}
        self.assertEqual(study.donor_map(groups, {"c": 9, "a": 10, "b": 11}),
                         {"a": "b", "c": "a", "b": "a"})
        with self.assertRaisesRegex(Rejected, "target_frames"):
            study.donor_map(groups, {"a": 0, "b": 12})

    def test_option_order_and_ties(self):
        self.assertEqual(study.unique_choice(study.original_order([0.1, 0.2, 0.7], reverse=True)), 0)
        self.assertEqual(study.unique_choice(study.original_order([0.1, 0.2, 0.7], reverse=False)), 2)
        self.assertIsNone(study.unique_choice((0.5, 0.5)))
        self.assertIsNone(study.unique_choice(None))
        with self.assertRaisesRegex(Rejected, "invalid_probabilities"):
            study.original_order([0.1, 0.2], reverse=True)

    def test_aggregate_only_receipt(self):
        report = {"rows": 400, "clips": 400, "unique_pcm": 2, "unique_flac": 3, "stored_bytes": 80,
                  "unique_frames": 20, "total_frames": 4000, "max_frames": 10, "audio_components": 2,
                  "largest_audio_component": 201, "fields": list(inputs.AUDIO_FIELDS), "index_pin": pin("index")}
        stage.validate_report("census", report, 1)
        with self.assertRaisesRegex(Rejected, "census_keys"):
            stage.validate_report("census", report | {"answer_index": 0}, 1)
        with self.assertRaisesRegex(Rejected, "census_counts"):
            stage.validate_report("census", report | {"rows": 399}, 1)

    def test_chain_requires_exact_successful_synthetic_receipt(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(stage, "WORK", Path(tmp).resolve()):
            identity = "a" * 40
            path = stage.artifact(identity) / "receipt.json"
            path.parent.mkdir(parents=True)
            proof = {"pin": identity, "study": "P32", "stage": "synthetic", "design": "b" * 40,
                     "previous": None, "report": {"tests": 19}, "controller_count": 0, "growth_mib": 0,
                     "new_swapouts": 0, "max_pressure": 1, "ok": True}
            prior = {"pin": identity, "receipt": pin(proof)}
            path.write_bytes(encoded(proof | {"sha256": pin(proof)}))
            stage.predecessor("transfer", prior, proof["design"], 19)
            with self.assertRaisesRegex(Rejected, "receipt_seal"):
                stage.predecessor("transfer", prior | {"receipt": pin(0)}, proof["design"], 19)
            with self.assertRaisesRegex(Rejected, "prior_guard"):
                stage.predecessor("transfer", prior, "c" * 40, 19)
