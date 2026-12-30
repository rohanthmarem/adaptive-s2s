import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import policy_spokenwoz as run
from scripts import policy_spokenwoz_data as data
from scripts import policy_spokenwoz_reader as reader


def valid(prompt):
    paths = {name: [] for name in data.HEADS}
    paths["forced_choice"] = [0]
    return {
        "status": "ok", "paths": paths, "trace": data.digest(prompt.encoded()),
        "blind": data.digest(prompt.history.encode()), "overlap": [False, False, False],
    }


def prompts(n):
    return tuple(sorted((data.Prompt("room", "which " + "a" * (i + 1)) for i in range(n)), key=data.Prompt.key))


class StageTests(unittest.TestCase):
    def test_training_overlap_requires_the_same_inputs_and_labels_as_the_fit(self):
        row = SimpleNamespace(
            item=data.Prompt("fixture", "which"), source="synthetic",
            label=SimpleNamespace(path=(0,), index=None, signs=None),
        )
        fixture = SimpleNamespace(words=("fixture",), request=("which",), sentence=(0,), signature=lambda: "x")
        step = SimpleNamespace(view=lambda _: fixture, canonical=data.canonical)
        proof = {
            "rows": 1, "unique_masked": 1,
            "training": data.digest(row.item.encoded() + data.canonical(["synthetic", "x", [0], None, None])),
        }
        self.assertEqual(reader.training_views(step, [row], proof)[0], {"x"})
        row.label.path = ()
        with self.assertRaises(ValueError):
            reader.training_views(step, [row], proof)

    def test_six_stages_with_synthetic_text_and_separate_closed_join(self):
        def synthetic():
            def turn(text, role, intent, value):
                return {
                    "text": text, "speaker": role,
                    "metadata": {"hotel": {"semi": {"area": value}}} if role == "SYS" else {},
                    "dialog_act": {"Hotel-" + intent: [["Area", value or "?"]]} if intent else {},
                }

            return [{"log": [
                turn("I need a room", "USER", "", ""),
                turn("Which area", "SYS", "Request", ""),
                turn("West", "USER", "Inform", "west"),
                turn("Done", "SYS", "", "west"),
            ]}]

        def fake_committed(paths):
            return {str(p): p.read_bytes() for p in paths}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with (
                patch.object(run, "WORK", root / "private"),
                patch.object(run, "RESULTS", root / "receipts"),
                patch.object(run, "registration", return_value=({"test": True}, {})),
                patch.object(run, "committed", side_effect=fake_committed),
                patch.object(reader, "Pinned", return_value=valid) as restore,
                patch.object(run, "source", side_effect=synthetic) as source,
            ):
                run.execute("census")
                run.execute("freeze")
                run.execute("predict")
                with self.assertRaises(FileNotFoundError):
                    run.execute("score")
                run.execute("verify")
                self.assertEqual(restore.call_count, 2)
                self.assertEqual(source.call_count, 2)
                report = run.execute("score")
                self.assertEqual(report["result_sha256"], run.execute("replay")["result_sha256"])
                self.assertEqual(source.call_count, 4)
                receipts = list((root / "receipts").glob("*.json"))
                self.assertEqual(len(receipts), 5)
                self.assertNotIn("West", "".join(path.read_text() for path in receipts))
                target = root / "receipts" / "verify.json"
                row = run.json_object(target.read_bytes())
                row["result"]["verified"] = False
                target.write_bytes(data.canonical(row))
                with self.assertRaises(ValueError):
                    run.execute("replay")
                self.assertEqual(source.call_count, 4)

    def test_reader_uses_original_control_entrypoint_without_tags_and_preflights_length(self):
        calls = []

        def item(history, request=""):
            return SimpleNamespace(history=history, request=request)

        def view(row):
            return SimpleNamespace(
                words=data.words(row.history), request=data.words(row.request), signature=lambda: "fixture",
                sentence=tuple(i for i, line in enumerate(row.history.splitlines()) for _ in data.words(line)),
            )

        def capture(row, states, encoder, infer, clocks, *, swap):
            calls.append((row.history, row.request, states, swap))
            decision = SimpleNamespace(
                path=(0,), index=0, auxiliary=(0.0, 0.0), fact_margin=1.0, rule_margin=1.0, check=lambda _: decision,
            )
            return dict.fromkeys(data.HEADS, decision), 0

        model = reader.Pinned.__new__(reader.Pinned)
        model.step = SimpleNamespace(Input=item, view=view, local=SimpleNamespace(words=data.words))
        model.views, model.histories, model.requests = set(), set(), set()
        model.encoder = SimpleNamespace(tokenize=lambda _: None)
        model.predict, model.states, model.infer = capture, "fixture", None
        cell = data.Prompt("I need a room\nWest", "Which area")
        model.histories.add(data.digest(data.canonical((data.words(cell.history), (0, 0, 0, 0, 1)))))
        result = model(cell)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["overlap"], [False, True, False])
        self.assertEqual(model(data.Prompt("word " * 193, "Which area"))["status"], "over_words")
        self.assertEqual(model(data.Prompt("word", ""))["status"], "empty")
        self.assertEqual(calls, [(cell.history, cell.request, "fixture", False)])

    def test_digest_before_json_access_and_private_immutable_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "packet"
            run.publish(path, b"secret")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(run.checked(path, data.digest(b"secret"), 6), b"secret")
            with self.assertRaises(ValueError):
                run.checked(path, data.digest(b"other"), 6)
            with self.assertRaises(ValueError):
                run.checked(path, data.digest(b"secret"), 5)
            with self.assertRaises(FileExistsError):
                run.publish(path, b"replacement")
            self.assertEqual(path.read_bytes(), b"secret")
            redirected = root / "link"
            redirected.symlink_to(path)
            with self.assertRaises(ValueError):
                run.checked(redirected, data.digest(b"secret"), 6)

    def test_starting_an_unapproved_score_never_touches_transcripts(self):
        with patch.object(run, "registration", return_value=({}, {})), \
                patch.object(run, "history", side_effect=ValueError("missing proof")), \
                patch.object(run, "source") as loader:
            with self.assertRaises(ValueError):
                run.execute("score")
            loader.assert_not_called()

    def test_staged_forecast_resumes_only_unwritten_rows_and_verifies_exactly(self):
        cells = prompts(259)
        calls = []

        def fake(prompt):
            calls.append(prompt)
            return valid(prompt)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            first = run.series(root, "predict", "a" * 64, cells, run.Budget(), lambda: fake, limit=1)
            self.assertFalse(first["complete"])
            self.assertEqual((first["seen"], first["total"]), (256, 259))
            with self.assertRaises(ValueError):
                run.collected(root, "predict", "a" * 64, cells, first)
            with self.assertRaises(ValueError):
                run.series(root, "predict", "b" * 64, cells, run.Budget(), lambda: fake)
            full = run.series(root, "predict", "a" * 64, cells, run.Budget(), lambda: fake)
            self.assertEqual(calls, list(cells))
            self.assertTrue(full["complete"])
            table = run.collected(root, "predict", "a" * 64, cells, full)
            self.assertEqual(table, {p: valid(p) for p in cells})
            repeated = run.series(root, "verify", "c" * 64, cells, run.Budget(), lambda: fake, reference=table)
            self.assertTrue(repeated["complete"])
            self.assertEqual(repeated["readouts_sha256"], full["readouts_sha256"])
            self.assertEqual(calls, list(cells) * 2)
            self.assertNotIn("which", str(repeated))
            with self.assertRaises(ValueError):
                run.collected(root, "predict", "a" * 64, cells, full | {"readouts_sha256": "0" * 64})
            with self.assertRaises(ValueError):
                run.collected(root, "predict", "a" * 64, tuple(reversed(cells)), full)

    def test_changed_verification_or_failed_reservation_stops_without_reissuing(self):
        cells = prompts(2)
        table = {p: valid(p) for p in cells}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            table[cells[0]]["trace"] = "9" * 64
            with self.assertRaises(ValueError):
                run.series(root, "verify", "d" * 64, cells, run.Budget(), lambda: valid, reference=table)
            attempted = []
            with self.assertRaises(ValueError):
                run.series(root, "verify", "d" * 64, cells, run.Budget(), lambda: attempted.append, reference=table)
            self.assertFalse(attempted)

    def test_over_budget_hold_precedes_next_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            budget = run.Budget()
            budget.prior = 2399.0
            result = run.series(Path(directory).resolve(), "predict", "b" * 64, prompts(1), budget, lambda: None)
            self.assertFalse(result["complete"])
            self.assertEqual((result["seen"], result["total"]), (0, 1))
            budget.prior = 2400.0
            with self.assertRaises(TimeoutError):
                budget.check()
        with patch.object(run, "peak", return_value=1258291201), self.assertRaises(MemoryError):
            run.Budget().check()

    def test_forecasts_validate_paths_presence_and_blind_invariance(self):
        prompt = data.Prompt("many words here", "which")
        self.assertEqual(reader.paths(prompt, valid(prompt))["shared"], ())
        for offsets in ([True], [-1], [3], [2, 1], [0, 0]):
            record = valid(prompt)
            record["paths"]["shared"] = offsets
            with self.assertRaises(ValueError):
                reader.paths(prompt, record)
        for offsets in ([], [1]):
            record = valid(prompt)
            record["paths"]["shared"] = [0]
            record["paths"]["forced_choice"] = offsets
            with self.assertRaises(ValueError):
                reader.paths(prompt, record)
        for kind in ("empty", "over_words", "over_chars", "alignment", "wordpieces", "layout"):
            missing = reader.invalid(kind)
            self.assertEqual(reader.paths(prompt, missing), dict.fromkeys(data.HEADS, None))
        cells = prompts(2)
        rows = {p: valid(p) for p in cells}
        rows[cells[1]]["blind"] = "7" * 64
        with self.assertRaises(ValueError):
            reader.summarize(rows)

    def test_predict_api_sees_only_masked_cells_and_never_raw_json(self):
        cells = prompts(2)
        with tempfile.TemporaryDirectory() as directory, patch.object(run, "source") as loader:
            records = run.series(Path(directory).resolve(), "predict", "b" * 64, cells, run.Budget(), lambda: valid)
            self.assertTrue(records["complete"])
            loader.assert_not_called()
