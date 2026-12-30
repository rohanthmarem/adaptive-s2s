import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import run_v6_free_reply as job


class ReplyWorkerTests(unittest.TestCase):
    def test_opaque_uploads_and_role_separation(self):
        names = set(job.FILES)
        self.assertEqual(
            {k for k in names if not k.endswith(".py")},
            {"readers.pt", "train.npz", "dev.npz"},
        )
        for term in ("_score", "_data", "_inputs", "_judge", "_report"):
            self.assertFalse(any(term in name for name in names))
        for bad in ("", "f" * 31, "../", "A" * 32, "0" * 32 + "/foo"):
            with self.assertRaises(ValueError):
                job.folder(bad)

    def test_seal_staged_folder_rejects_substitution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            files = {}
            for i, name in enumerate(job.FILES):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(str(i).encode())
                files[name] = job.sha(path)
            with patch.dict(job.ASSETS, {k: files[k] for k in job.ASSETS}):
                proof = job.header(files)
                marker = root / "source.json"
                marker.write_text(json.dumps(proof))
                digest = job.sha(marker)
                self.assertEqual(job.verify(root, digest, job.STUDY), proof)
                with self.assertRaises(ValueError):
                    job.verify(root, digest, "bad")
                with self.assertRaises(ValueError):
                    job.verify(root, digest[:-1], job.STUDY)
                with self.assertRaises(ValueError):
                    job.header(files | {"extra.py": "0" * 64})
                with self.assertRaises(ValueError):
                    job.header(files | {"train.npz": files["dev.npz"]})
                (root / "train.npz").write_bytes(b"modified")
                with self.assertRaises(ValueError):
                    job.verify(root, digest, job.STUDY)

    def test_labels_are_never_accepted_on_dev(self):
        arrays = {"ids": np.zeros((512, 192), np.int64)}
        arrays.update({k: np.zeros((512, 192), bool) for k in ("current", "prior")})
        arrays.update({k: np.zeros((512, 256), np.int64) for k in job.PROMPTS})
        arrays["cue"] = np.zeros(512, np.int64)
        view = job.reader_inputs(arrays, "dev")
        self.assertEqual(set(view), {"ids", "current", "prior", "cue"})
        for bad in (
            arrays | {"target": arrays["cue"]},
            arrays | {"targets": np.zeros((512, 2, 48), np.int64)},
            arrays | {"cue": arrays["cue"].astype(float)},
            arrays | {"permission": arrays["plain"][:12]},
        ):
            with self.assertRaises(ValueError):
                job.reader_inputs(bad, "dev")

    def test_tie_hints_are_predicted_and_do_not_reorder(self):
        data = {
            "permission": np.arange(12).reshape(3, 4),
            "direct": np.arange(20, 32).reshape(3, 4),
        }
        flags = np.array([False, True, False])
        np.testing.assert_array_equal(
            job.hinted(data, flags),
            np.array([[20, 21, 22, 23], [4, 5, 6, 7], [28, 29, 30, 31]]),
        )
        with self.assertRaises(ValueError):
            job.hinted(data, flags[:1])
        with self.assertRaises(ValueError):
            job.hinted(data, flags.astype(int))
