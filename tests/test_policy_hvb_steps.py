import io
import tempfile
import unittest
import wave
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import policy_hvb as run
from scripts import policy_hvb_data as data
from scripts import policy_hvb_score as score
from scripts import policy_hvb_steps as steps
from scripts import policy_hvb_views as views


def wav(pcm, rate=16000):
    f = io.BytesIO()
    with wave.open(f, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(pcm)
    return f.getvalue()


def fixture(side="train", i=0, n=2):
    issue = f"do-not-publish-{i}"
    return tuple(data.Segment(
        side, (side, i * 100 + j), issue, f"{i}-{j % 2}",
        ("agent", "caller")[j % 2], j % 2, j, j * 1000, 720,
    ) for j in range(n))


class Guard:
    def check(self, force=False):
        return {"seconds": 0, "cumulative": 0}

    def remaining(self):
        return 100


def artificial(pcms, check):
    return np.stack([np.full(660, len(x), np.float32) for x in pcms])


class Preparation(unittest.TestCase):
    def test_end_alignment_no_lookahead_padding_or_repetition(self):
        waveform = np.arange(25600, dtype="<i2")
        pcm, whole = views.suffix(wav(waveform.tobytes()), 1600)
        self.assertEqual(whole, data.digest(waveform.tobytes()))
        self.assertEqual(pcm, waveform[-20480:].tobytes())
        short = waveform[:1401].tobytes()
        cropped, _ = views.suffix(wav(short), 88)
        self.assertEqual(cropped, short)
        padded = views.pad(cropped)
        self.assertEqual(padded.shape, (2560,))
        np.testing.assert_array_equal(padded[:1401], waveform[:1401] / 32768)
        self.assertFalse(padded[1401:].any())
        for content in (wav(short, 8000), wav(short), b"bad"):
            with self.assertRaises(ValueError):
                views.suffix(content, 2000)

    def test_prior_only_before_join(self):
        turns = fixture(n=5)
        a = data.anchor(turns, 3)
        text = {s.loc: f"word{s.index}" for s in turns[:4]}
        prompt = steps.query(a, text)
        extended = steps.query(a, {**text, turns[4].loc: "future"})
        self.assertEqual(prompt, extended)
        self.assertEqual(prompt.current, "word3")
        self.assertEqual(prompt.previous, "word2")
        self.assertEqual([t[1] for t in prompt.history], ["word0", "word1", "word2"])
        self.assertNotIn("future", repr(prompt))
        self.assertNotIn("do-not-publish", repr(prompt))
        self.assertEqual(prompt.gap, 280)
        self.assertNotIn("next", vars(prompt))

    def test_arrow_selection_is_exact_and_checks_membership(self):
        import pyarrow as pa

        batch = pa.record_batch([pa.array([["secret"], ["apology"], ["withheld"]])], names=["dialog_acts"])
        self.assertEqual(list(steps.selected(batch, 10, {11})), [(11, ["apology"])])
        self.assertEqual(list(steps.selected(batch, 10, {13})), [])
        self.assertEqual(list(steps.selected(batch, 10, {9, 10, 12})), [(10, ["secret"]), (12, ["withheld"])])

    def test_collision_counts_and_private_manifest(self):
        anchors = [data.anchor(fixture(i=i), 1) for i in range(4)]
        words = {s.loc: "Confidential" for a in anchors for s in (a.current, a.previous)}
        queries = {side: [steps.query(a, words) for a in group] for side, group in
                   zip(data.SIDES, (anchors[:2], anchors[2:]), strict=True)}
        clips = {a.token: (b"\x01\x00", data.key(i)) for i, a in enumerate(anchors)}
        with tempfile.TemporaryDirectory() as d:
            work = Path(d).resolve()
            result = steps.seal_inputs(work, queries, clips, False)
            self.assertIn("suffix_overlap", result["blocked"])
            self.assertNotIn("Confidential", str(result))
            self.assertNotIn(anchors[0].token, str(result))
            self.assertEqual(result["duplicates"]["full"]["cross"], 0)
            clips = {a.token: (bytes([i, 1]), data.key(i)) for i, a in enumerate(anchors)}
            result = steps.seal_inputs(work, queries, clips, False)
            self.assertFalse(result["blocked"])
            self.assertEqual(result, steps.seal_inputs(work, queries, clips, True))
            with self.assertRaises(ValueError):
                steps.seal_inputs(work, queries, {**clips, anchors[0].token: (b"xx", data.key(101))}, True)

    def test_outcome_rows_requested_only_for_named_partition(self):
        anchors = {name: [data.anchor(fixture(i=i, n=3), 1)] for i, name in enumerate(data.SIDES)}
        outcomes = {name: {a.token: ("agent", fixture(i=i, n=3)[2]) for a in anchors[name]}
                    for i, name in enumerate(data.SIDES)}
        inventory = data.Inventory(anchors, outcomes, {"blocked": []})
        requests = []

        def read(work, name, locations, check):
            self.assertEqual(name, "dialog_acts")
            requests.append(set(locations))
            return {loc: ["apology"] for loc in locations}

        with patch.object(steps, "column", read):
            answers = steps.reference_rows(None, inventory, "fit", Guard().check)
            self.assertEqual(requests, [{("train", 2)}])
            self.assertEqual(answers, [("agent", ["apology"])])
            outcomes["fit"][anchors["fit"][0].token] = ("terminal", None)
            self.assertEqual(steps.reference_rows(None, inventory, "fit", Guard().check), [("terminal", None)])
            self.assertNotIn(("train", 102), set.union(*requests))


class SealedViews(unittest.TestCase):
    def test_resume_previous_shard_recomputed_before_extension_and_mutation_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d).resolve()
            blocks = []
            for i in range(4):
                side = data.SIDES[i // 2]
                blocks.append(views.write_block(work, side, i % 2, [bytes([i, 0]) * (i + 3)], False))
            context = run.Context("small", work, "aa", {}, Guard(), 2)
            paused = views.capture(context, blocks, artificial)
            self.assertTrue(paused["paused"])
            self.assertEqual(paused["complete"], 2)
            with self.assertRaises(ValueError):
                views.capture(replace(context, bound="bb"), blocks, artificial)
            with self.assertRaises(ValueError):
                views.capture(context, blocks, lambda pcms, check: artificial(pcms, check) + 1)
            final = views.capture(context, blocks, artificial)
            self.assertFalse(final.get("paused"))
            self.assertEqual(final["rows"], 4)
            verify = replace(
                context, stage="verify-small",
                records={"small": {"binding": "aa", "result": final}}, limit=None,
            )
            self.assertTrue(views.verify(verify, blocks, artificial)["verified"])
            with self.assertRaises(ValueError):
                views.verify(verify, blocks, lambda pcms, check: artificial(pcms, check) + 1)
            path = views.feature_path(work, "small", 0)
            blob = path.read_bytes()
            path.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
            with self.assertRaises(ValueError):
                views.verify(verify, blocks, artificial)

    def test_resume_bad_pcm_and_nonfinite_vectors_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d).resolve()
            block = views.write_block(work, "fit", 0, [b"\0\0"], False)
            context = run.Context("small", work, "a", {}, Guard(), None)
            with self.assertRaises(ValueError):
                views.capture(context, [block], lambda pcms, check: np.full((1, 660), np.nan, np.float32))
            path = views.pcm_path(work, block)
            path.write_bytes(b"\1\1")
            with self.assertRaises(ValueError):
                views.capture(context, [block], artificial)

    def test_replay_recipe_per_partition(self):
        blocks = [{"side": s} for s in data.SIDES for i in range(8)]
        self.assertEqual(views.audit_indices(blocks), {0, 4, 7, 8, 12, 15})


class SyntheticProtocol(unittest.TestCase):
    def test_blind_stage_order_in_mixed_arrow_page_and_fresh_replay(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        people = data.partition(map(str, range(8)))
        records = []
        expected = {side: set() for side in data.SIDES}
        for i in range(8):
            for side in data.SIDES:
                actors = sorted(people[side])
                for j in range(3):
                    signal = (len(records) + 1).to_bytes(2, "little") * 11520
                    if j == 2:
                        expected[side].add(("train-0.parquet", len(records)))
                    records.append({
                        "issue_id": f"synthetic-{side}-{i}", "speaker_id": actors[(i // 2) % 2 if j == 1 else 2 + i % 2],
                        "channel": j % 2, "role": ("agent", "caller")[j % 2],
                        "utt_index": j, "start_ms": 1000 * j, "duration_ms": 720,
                        "text": ["which card", "the old one", "hidden answer"][j],
                        "dialog_acts": [["question_general", "statement_close"][i % 2]] if j == 2 else ["other"],
                        "intent": "never use", "audio": {"bytes": wav(signal), "path": "unused"},
                    })
        events = []
        original = steps.column

        def watch(root, field, locs, check):
            if field == "dialog_acts":
                events.append(set(locs))
            return original(root, field, locs, check)

        def fake(name, check):
            def encode(pcms, monitor):
                return np.stack([np.full(views.WIDTH[name], pcm[0], dtype="<f4") for pcm in pcms])
            return encode

        with tempfile.TemporaryDirectory() as d:
            work = Path(d).resolve()
            path = work / "source" / "train-0.parquet"
            path.parent.mkdir()
            pq.write_table(pa.Table.from_pylist(records), path)
            synthetic = dict(
                sha256={path.name: data.digest(path.read_bytes())}, rows={"train": len(records)}, bytes=path.stat().st_size,
            )
            with (
                patch.dict(data.PLAN["source"], synthetic),
                patch.dict(data.CONFIG["structural_stop"], people_min=8, selected_each_min=8, immediate_each_min=8,
                           immediate_calls_each_min=8, immediate_per_role_people_each_min=2),
                patch.dict(score.REFERENCE["support_each"], scored=8, calls=8, per_class=4, people_per_role=2,
                           callers_per_class=2),
                patch.dict(score.CONFIG, bootstrap=32, minimum_valid=16),
                patch.object(steps, "column", watch),
                patch.object(views, "listener", fake),
            ):
                census = data.inspect(work, Guard().check).report
                self.assertFalse(census["blocked"])
                all_records = {"census": {"result": census}}
                for stage in run.STAGES[1:]:
                    ctx = run.Context(stage, work, stage, all_records, Guard(), None)
                    if stage == "forecast":
                        with self.assertRaises(ValueError):
                            steps.references(ctx, "held")
                    result = steps.run(ctx)
                    public = data.canonical(result)
                    self.assertNotIn(b"synthetic-", public)
                    self.assertNotIn(b"hidden answer", public)
                    self.assertNotIn(b"the old one", public)
                    self.assertFalse(result.get("blocked"))
                    all_records[stage] = {"binding": stage, "result": result}
                    if stage in ("prepare", "small", "large", "verify-small", "verify-large"):
                        self.assertFalse(events)
                    if stage == "forecast":
                        self.assertEqual(events, [expected["fit"]])
                    if stage == "verify":
                        run.proof(all_records["forecast"]["result"], result)
                        self.assertEqual(events, [expected["fit"]] * 2)
                self.assertEqual(events, [expected["fit"]] * 2 + [expected["held"]] * 2)
                self.assertEqual(all_records["score"]["result"], all_records["replay"]["result"])
                self.assertEqual(all_records["score"]["result"]["forecast_rows"], 8)


if __name__ == "__main__":
    unittest.main()
