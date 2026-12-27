import unittest

import numpy as np

from scripts import v6_prosem_slots as slots


class AcousticInputs(unittest.TestCase):
    def setUp(self):
        self.data = {
            "frames": np.zeros((24, 42), np.float32),
            "lengths": np.array([4, 12, 8]),
            "keys": np.array(["a"*64, "b"*64, "f"*64]),
        }

    def test_contour_has_no_spectral_bands_or_unvoiced_pitch(self):
        x = self.data["frames"]
        x[:, 0:35] = 0.4
        x[4:, 36] = 1
        contour = slots.direct("contour", self.data)
        self.assertEqual(contour.shape, (3, 8, 10))
        np.testing.assert_array_equal(contour[0, :, 1:4], 0)
        np.testing.assert_allclose(contour[1, :, 1], 0.4)
        np.testing.assert_allclose(slots.direct("frames", self.data)[0, :, 33], 0.4)

    def test_duration_baseline_is_stationary_across_slots(self):
        raw = np.arange(15).reshape((3, 5)).astype("f")
        stats = slots.control({"values": raw, "keys": self.data["keys"]}, self.data)
        self.assertEqual(stats.shape, (3, 8, 5))
        np.testing.assert_array_equal(stats[:, 2], raw)
        np.testing.assert_array_equal(stats[:, 2], stats[:, -1])
        with self.assertRaises(ValueError):
            slots.control({"values": raw, "keys": self.data["keys"][::-1]}, self.data)

    def test_held_data_always_uses_opposite_codebook(self):
        for speaker in ("FEMALE", "MALE"):
            self.assertEqual(slots.source(speaker, "dev"), speaker)
            self.assertEqual(slots.source(speaker, "train"), speaker)
            self.assertNotEqual(slots.source(speaker, "test"), speaker)
        with self.assertRaises(ValueError):
            slots.source("FEMALE", "fake")

    def test_feature_schema_rejects_identifiers_and_bad_dimensions(self):
        keys = self.data["keys"]
        encoded = {"keys": keys, "values": np.zeros((3, 8, 3), np.float32)}
        slots.validate(encoded, keys)
        for patch in [
            {"labels": np.zeros(3)}, {"keys": keys[::-1]},
            {"values": encoded["values"][:, 1:]},
            {"values": np.full((3, 8, 2), np.nan, "f")},
        ]:
            with self.assertRaises(ValueError):
                slots.validate({**encoded, **patch}, keys)
