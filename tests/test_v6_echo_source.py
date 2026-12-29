import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import v6_echo_source as echo


def artificial_case(i):
    row = {"case_id": i, "spoken_info": "secret cue", "topic": "secret topic"}
    for role in ("target", "neutral", "alternative"):
        row[f"{role}_audio_info"] = {
            f"{role}_input_audio_file": f"secret_actor/{i}_{role}.wav"
        }
    return row


def pin(raw):
    blob = b"blob %d\0" % len(raw) + raw
    return {
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "git_blob": hashlib.sha1(blob, usedforsecurity=False).hexdigest(),
    }


class EchoSourceTest(unittest.TestCase):
    def test_only_verified_bytes_are_parsed(self):
        raw = b'[{"case_id": 0}]'
        expected = pin(raw)
        self.assertEqual(echo.decode(raw, expected), [{"case_id": 0}])
        for field in expected:
            with self.subTest(field=field), self.assertRaises(ValueError):
                echo.decode(raw, expected | {field: 0})
        with self.assertRaisesRegex(ValueError, "integrity"):
            echo.decode(b"!" * len(raw), expected)

    def test_bad_json_never_surfaces_content(self):
        for raw in (
            b'[{"secret":1,"secret":2}]',
            b'[{"secret":NaN}]',
            b'[{"secret":1e999}]',
            b'[{"secret":"\xff"}]',
            b'[{"secret":]',
        ):
            with self.assertRaises(ValueError) as error:
                echo.decode(raw, pin(raw))
            self.assertNotIn("secret", str(error.exception))
        for rows in ([], {}, [None], [{"case_id": 0}, []]):
            with self.assertRaises(ValueError):
                echo.inspect(rows)

    def test_schema_only_masks_free_keys_and_never_echoes_values(self):
        rows = [artificial_case(1), artificial_case(2)]
        for row in rows:
            row["references"] = [{"text": "secret reply"}, {"text": "  "}]
            row["secret_identifier"] = {"secret sentence": "secret user words"}
        rows[0]["text"] = "secret script"
        rows[1]["text"] = None
        result = echo.inspect(rows)
        rendered = json.dumps(result)
        self.assertNotIn("secret", rendered)
        self.assertNotIn(".wav", rendered)
        fields = result["schema"]
        self.assertEqual(fields["references"]["array_lengths"], {"2": 2})
        self.assertEqual(fields["references[].text"]["cases"], 2)
        self.assertEqual(fields["references[].text"]["types"], {"string": 4})
        self.assertEqual(fields["references[].text"]["nonblank"], 2)
        self.assertEqual(fields["text"]["types"], {"string": 1, "null": 1})
        self.assertIn("*.*", fields)

    def test_role_presence_is_not_audio_or_actor_verification(self):
        a, b, c = map(artificial_case, range(3))
        del b["neutral_audio_info"]
        c["neutral_audio_info"]["neutral_input_audio_file"] = None
        c["alternative_audio_info"]["alternative_input_audio_file"] = "other/clip.wav"
        facts = echo.inspect([a, b, c])
        self.assertEqual(facts["cases"], 3)
        self.assertEqual(facts["case_ids"], {"valid": 3, "distinct": 3})
        self.assertEqual(
            facts["role_sets"], {"target+neutral+alternative": 1, "target+alternative": 2}
        )
        self.assertEqual(facts["audio_references"]["neutral"]["usable"], 1)
        pair = facts["role_pairs"]["target+alternative"]
        self.assertEqual(pair["both"], 3)
        self.assertEqual(pair["same_first_directory"], 2)
        self.assertEqual(pair["same_path"], 0)
        self.assertFalse(facts["audio_verified"])
        self.assertFalse(facts["actor_verified"])
        self.assertFalse(facts["reply_mapping_verified"])

    def test_reuse_and_unsafe_references_are_counted_without_following_them(self):
        a, b, c = map(artificial_case, range(3))
        b["case_id"] = a["case_id"]
        a["neutral_audio_info"]["neutral_input_audio_file"] = "secret_actor/0_target.wav"
        b["target_audio_info"]["target_input_audio_file"] = "secret_actor/0_target.wav"
        c["target_audio_info"]["target_input_audio_file"] = "../secret.wav"
        c["neutral_audio_info"]["neutral_input_audio_file"] = "https://secret.invalid"
        c["alternative_audio_info"] = []
        facts = echo.inspect([a, b, c])
        self.assertEqual(facts["case_ids"]["distinct"], 2)
        self.assertEqual(facts["audio_references"]["target"]["distinct"], 1)
        self.assertEqual(facts["role_pairs"]["target+neutral"]["same_path"], 1)
        self.assertEqual(facts["role_sets"]["none"], 1)
        self.assertEqual(facts["paths_shared_across_cases"], 1)
        self.assertNotIn("secret", json.dumps(facts))

    def test_cli_round_trip_is_local_write_once_and_recomputes(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            root = Path(folder).resolve()
            raw = json.dumps([artificial_case(7)]).encode()
            source, plan, output = root / "source", root / "plan", root / "output"
            plan.write_text(json.dumps({"release": pin(raw)}))
            source.write_bytes(raw)
            stack.enter_context(patch.multiple(echo, SOURCE=source, PLAN=plan, OUTPUT=output))
            stack.enter_context(patch("socket.socket", side_effect=AssertionError))
            stdout = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            echo.main([])
            receipt = output.read_bytes()
            echo.main(["--verify"])
            self.assertEqual(receipt, output.read_bytes())
            self.assertNotIn("secret", stdout.getvalue() + receipt.decode())
            alias = root / "alias"
            alias.symlink_to(source)
            with patch.object(echo, "SOURCE", alias), self.assertRaises(ValueError):
                echo.main(["--verify"])
            with self.assertRaises(FileExistsError):
                echo.main([])
            output.write_bytes(receipt + b" ")
            with self.assertRaises(ValueError):
                echo.main(["--verify"])
            output.write_bytes(receipt)
            source.write_bytes(raw + b" ")
            with self.assertRaises(ValueError):
                echo.main(["--verify"])
            self.assertEqual(output.read_bytes(), receipt)
