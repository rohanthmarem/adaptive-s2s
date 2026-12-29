import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import archive, footer, presence, riff
from .blind import model_messages
from .common import PLAN, Rejected, pin, rank, sha
from .generation import arms, messages, safe_ids
from .grading import packets
from .report import contrast_bounds, score
from .stages import check_controllers
from .template_check import verify
from .test_archive import Projection, parquet
from .test_grading import fixture
from .test_inputs import pairing


class Vocabulary:
    all_special_ids = ()

    def encode(self, text, **kwargs):
        return list(text.encode())

    def apply_chat_template(self, prompt, tokenize, **kwargs):
        rendered = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in prompt)
        rendered += "<|im_start|>assistant\n"
        return self.encode(rendered) if tokenize else rendered


class SparseTest(unittest.TestCase):
    def test_only_known_absence(self):
        users = ["one", "two", "three"]
        for prior in (["ok"], [None, "ok"], [None, None], ["ok", " "], ["ok", ""], ["ok", 0]):
            with self.assertRaises(Rejected):
                archive.history(users, prior, release=True)
        with self.assertRaisesRegex(Rejected, "incomplete_assistant_history"):
            archive.history(users, ["ok", None])

        def previous():
            yield "ok"
            yield None
            raise AssertionError("future access")

        record = archive.history(users, previous(), release=True)
        self.assertEqual(record, {"reference": users, "prior": ["ok", None], "absent_prior": 2})
        for marker in (None, 1, 2.0, True):
            with self.assertRaises(Rejected):
                messages(users, record["prior"], True, marker)
        with self.assertRaises(Rejected):
            messages(users, ["ok", "also ok"], True, 2)

    def test_exact_lengths_and_projection(self):
        data = parquet(fault="sparse", with_criteria=False)
        length = struct.unpack("<I", data[-8:-4])[0]
        summary = footer.inspect(data[-length - 8:])
        with TemporaryDirectory() as temporary, patch.dict(archive.SOURCE, bytes=len(data), sha256=sha(data)):
            folder = Path(temporary)
            path = folder / "synthetic.parquet"
            path.write_bytes(data)
            with archive.verified_archive(path, summary) as reader, patch.object(archive, "WORK", folder), \
                    patch.object(archive, "RESERVE", 0):
                projected = Projection(reader)
                index = archive.census(projected, summary)
                positions = presence.summarize(presence.positions(projected, summary, index))
                expected = riff.inspect(projected, summary, index)
                with self.assertRaisesRegex(Rejected, "incomplete_assistant_history"):
                    archive.prepare(projected, summary, index, expected)
                tasks, _ = archive.prepare(projected, summary, index, expected, positions)
                self.assertEqual(archive.history_counts(tasks), {"user_turns": 600, "null_prior": 1,
                                 "released_prior": 482, "sparse": 1, "complete": 116})
                sparse = tasks[rank("task", "x0")]
                self.assertEqual(sparse["prior"], ["answer 0/1", None])
                self.assertNotIn("future", str(tasks))
                sparse["audio"].pop()
                with self.assertRaisesRegex(Rejected, "history_length"):
                    archive.history_counts(tasks)
                with self.assertRaisesRegex(Rejected, "presence_drift"):
                    archive.prepare(projected, summary, index, expected, {})

    def test_adjacent_user_arms(self):
        task, transcripts = pairing()
        task.update(absent_prior=2, prior=["first reply", None])
        views = arms(task, transcripts)
        for source in ("reference", "asr"):
            full = views[source + "_history"]
            self.assertEqual([m["role"] for m in full], ["system", "user", "assistant", "user", "user"])
            self.assertEqual(views[source + "_current"], [full[0], full[-1]])
        self.assertEqual(views["asr_history"][-2]["content"], "")
        self.assertEqual(views["reference_history"][-2]["content"], "second")

    def test_role_round_trip(self):
        result = verify(Vocabulary())
        self.assertEqual((result["prompts"], result["adjacent"]), (96, 24))
        prompt = messages(["one", "two", "two"], ["reply", None], True, 2)
        for changed in (prompt[:-1], prompt + prompt[-1:], prompt[:-1] + [{"role": "assistant", "content": "two"}]):
            with patch.object(Vocabulary, "apply_chat_template",
                              return_value=Vocabulary().apply_chat_template(changed, False)), self.assertRaises(Rejected):
                safe_ids(Vocabulary(), prompt)

    def test_blind_context_and_bounds(self):
        tasks, answers, rubrics = fixture()
        key, other = tasks
        tasks[key].update(prior=["past", None], absent_prior=2)
        answers[key]["asr_history"]["output"]["text"] = ""
        for audit in ([key, other], [other], [key], []):
            mapping, batches = packets(tasks, answers, rubrics, audit, pin("mask"))
            item = next(x for x in batches["primary"]["items"] if x["id"] == mapping[key]["main"]["reference_current"])
            self.assertEqual([m["content"] for m in item["dialogue"]], ["first", "past", "second", "last"])
            self.assertNotIn("absent_prior", str(item))
            malformed = item["dialogue"][:]
            malformed[1] = {"role": "user", "content": "past"}
            with self.assertRaisesRegex(ValueError, "invalid_turn"):
                model_messages("grade", dict(item, dialogue=malformed))
            grades = {name: {row["id"]: {"attempt": True, "met": [True] * len(row["criteria"])}
                             for row in batch["items"]} for name, batch in batches.items()}
            with patch.dict(PLAN["hypothesis"]["bootstrap"], draws=12):
                result = score(answers, rubrics, mapping, grades)
            self.assertEqual(result["primary"]["delta"], 0.5)
            sensitivity = result["history_sensitivity"]
            self.assertEqual(sensitivity["complete"]["primary"]["delta"], 1)
            self.assertEqual(sensitivity["complete"]["primary"]["tasks"], 1)
            self.assertEqual(sensitivity["full_mean_bounds"]["utility"]["asr"], [0, 1])
            self.assertEqual(sensitivity["full_mean_bounds"]["utility"]["gain_difference"], [-0.5, 1.5])
            if audit:
                self.assertEqual(sensitivity["audit_mean_bounds"]["grouped"],
                                 [0, 1] if len(audit) == 2 else [-1, 1] if key in audit else [1, 1])
        self.assertEqual(contrast_bounds(1, 116, 117), [115 / 117, 1])
        self.assertEqual(contrast_bounds(-2, 116, 117, 2), [-2, -230 / 117])

    def test_controller_identity_state_and_parent(self):
        def identity(row):
            pid, parent, group, body = row.strip().split(None, 3)
            return {"pid": int(pid), "parent": int(parent), "group": int(group),
                    "bytes": len(body.encode()), "sha256": sha(body.encode())}

        lines = ["20 9 9 S+ python -m scripts.run_v6_trial --launch",
                 "21 20 9 S python /bin/colab-pool run --session example-123 --gpu T4 --upload synthetic"]
        chain = [identity(lines[0].replace(" S+ ", " ")), identity(lines[1].replace(" S ", " "))]
        self.assertEqual(check_controllers(lines, chain), 2)
        self.assertEqual(check_controllers(["19 1 1 S unrelated"], []), 0)
        wrapper = "9 1 9 Ss /bin/zsh -c python -m scripts.run_v6_trial --launch"
        shell = identity(wrapper.replace(" Ss ", " "))
        self.assertEqual(check_controllers([wrapper, *lines], [shell, *chain]), 3)
        for bad in (wrapper.replace("Ss", "R"), wrapper.replace("-c", "-x"), wrapper.replace("9 1", "9 7")):
            with self.assertRaises(Rejected):
                check_controllers([bad, *lines], [shell, *chain])
        for bad in (lines[:1], lines + ["45 1 42 S colab-pool run --gpu T4"],
                    lines + ["88 1 9 R /bin/zsh -c unrelated"],
                    lines + ["22 1 22 S python -m scripts.run_v6_trial --launch"],
                    [lines[0], lines[1].replace("example-123", "example-124")],
                    [lines[0], lines[1].split(" --upload")[0]],
                    [lines[0], lines[1] + " --unknown"],
                    [lines[0], lines[1].replace("21 20", "21 1")],
                    [lines[0].replace("9 9", "9 8"), lines[1]],
                    [lines[0].replace("S+", "R+"), lines[1]],
                    [lines[0].replace("trial", "wrong"), lines[1]]):
            with self.assertRaises(Rejected):
                check_controllers(bad, chain)
