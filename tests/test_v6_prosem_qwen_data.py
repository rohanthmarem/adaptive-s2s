import unittest

import numpy as np

from scripts import v6_prosem_qwen_data as qd


class ProsemPackingTests(unittest.TestCase):
    @staticmethod
    def render(prompt, text, count):
        start, pad, end = qd.CFG["audio_start_pad_end"]
        slots = [start] + [pad] * count + [end] if count else []
        return [999, len(prompt)] + slots + list(map(ord, text)) + [3, 4]

    def test_same_script_is_indistinguishable_without_audio(self):
        texts = ["누가 가요", "누가 가요", "어떤 걸 타요"]
        data = qd.prompts(texts, self.render)
        self.assertEqual(set(data), {"text", "audio", "first", "second"})
        for name, batch in data.items():
            np.testing.assert_array_equal(batch[0], batch[1])
            self.assertFalse(np.array_equal(batch[0], batch[2]))
            self.assertEqual((batch[0] == qd.CFG["audio_start_pad_end"][1]).sum(), 0 if name == "text" else 8)
            self.assertEqual(batch[0, -1], qd.CFG["pad"])

    def test_held_inputs_cannot_contain_group_ids(self):
        texts = ["언제 와", "언제 와", "어떻게 해"]
        rows = qd.prompts(texts, self.render)
        data = {
            **rows, "small": np.zeros((3, 8, 320), "f"), "contour": np.zeros((3, 8, 10), "f"),
            "pq": np.zeros((3, 8, 8), "B")
        }
        qd.check(data, "test", 3)
        for patch in [
            {"groups": np.arange(3)}, {"labels": np.arange(3)},
            {"pq": data["pq"].astype("f")}, {"pq": data["pq"] + 128},
            {"small": data["small"][:, :7]},
            {"audio": data["text"]},
            {"text": data["audio"]},
        ]:
            with self.assertRaises(ValueError):
                qd.check({**data, **patch}, "test", 3)

    def test_renderer_must_respect_count_and_padding(self):
        with self.assertRaises(ValueError):
            qd.prompts(["가요"], lambda *args: [1, 2, 3])
        with self.assertRaises(ValueError):
            qd.prompts(["가요"], lambda *args: [qd.CFG["pad"]])
