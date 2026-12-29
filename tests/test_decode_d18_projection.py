from __future__ import annotations

import unittest
from array import array
from dataclasses import replace

from scripts import decode_d18_capture as capture
from scripts import decode_d18_projection as project
from scripts import decode_d18_shadow_contract as contract


class Array:
    def __init__(self, dtype, shape, byte=0):
        self.dtype = dtype
        self.shape = shape
        self.byte = byte

    def tobytes(self):
        return bytes([self.byte])


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.wave = array("f", [0.1] * 34496)
        frozen = capture.capture("test", 1, 13632, 48128, 38400, self.wave)
        self.request = contract.Request(frozen, "one two")
        self.parts = {
            "prompt": Array("int64", (1, 50)), "slots": Array("float32", (1, 7, 772)),
            "embedding": Array("float16", (1, 7, 12)), "mask": Array("bool", (1, 7)),
            "end": Array("float32", (1, 7)), "clock": Array("float32", (1, 7, 2)),
            "offset": 5,
        }
        self.identity = project.Identity("a", "b", (9,), 72, "checkpoint", 12)

    def bind(self, **overrides):
        return self.identity.bind(self.request, self.wave, **(self.parts | overrides))

    def test_00_opaque_fingerprints(self):
        value = self.bind()
        self.assertEqual(value, self.bind())
        self.assertEqual(tuple(dict(value.fields)), contract.FIELDS)
        self.assertNotIn("one two", repr(value))
        for name, part in self.parts.items():
            if name == "offset":
                continue
            changed = Array(part.dtype, part.shape, byte=1)
            self.assertNotEqual(value, self.bind(**{name: changed}), name)
        self.assertNotEqual(value, self.bind(offset=6))

    def test_01_wrong_shapes_types_or_positions(self):
        for key, value in (
            ("offset", -1), ("offset", 44), ("mask", Array("bool", (7,))),
            ("prompt", Array("float32", (1, 50))), ("slots", Array("float32", (1, 7, 771))),
            ("embedding", Array("float16", (1, 7, 11))), ("clock", Array("float32", (1, 7, 1))),
            ("end", Array("float32", (1, 6))),
        ):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                self.bind(**{key: value})

    def test_02_entire_wave_and_ignored_tail(self):
        value = self.bind()
        self.wave[-1] *= -1
        with self.assertRaises(RuntimeError):
            self.bind()
        new = replace(self.request.capture, pcm_sha256=capture.pcm_digest(self.wave))
        self.request = replace(self.request, capture=new)
        self.assertNotEqual(dict(value.fields)["ignored_pcm_tail"], dict(self.bind().fields)["ignored_pcm_tail"])

    def test_03_change_each_constant(self):
        value = self.bind()
        for field, changed in (("tokenizer", "c"), ("template", "d"), ("stops", (7,)), ("limit", 71),
                               ("checkpoint", "other")):
            identity = replace(self.identity, **{field: changed})
            self.assertNotEqual(value, identity.bind(self.request, self.wave, **self.parts), field)
