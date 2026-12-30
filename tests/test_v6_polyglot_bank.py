import hashlib
import json
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from scripts import v6_gated_lineage as lineage
from scripts import v6_gated_pool as gated
from scripts import v6_polyglot_bank as bank
from scripts import v6_polyglot_reader as reader
from scripts import v6_rav_ratings_data as locks
from scripts.v6_cache import digest, save

pool = reader.pool
portable = bank.portable


def pin(path):
    return hashlib.sha256(str(path).encode()).hexdigest()


def native(split):
    return {"split": split, "pins": {}, "reference": {}, "torch": "x", "numpy": "y"}


def remote(split):
    return native(split) | {"provider": bank.PROVIDER, "export": pin(bank.receipt(split))}


class Packets(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        enter = self.stack.enter_context
        self.root = Path(enter(TemporaryDirectory()))
        enter(patch.object(portable, "ROOT", self.root / "portable"))
        enter(patch.object(gated, "ROOT", self.root / "gated"))
        enter(patch.object(bank, "pin", side_effect=pin))
        enter(patch.object(pool.inputs, "guard", return_value=({}, {})))
        cpu = SimpleNamespace(
            get_num_threads=lambda: 1,
            backends=SimpleNamespace(mkldnn=SimpleNamespace(enabled=False)),
            __version__="test",
        )
        enter(patch.object(bank, "torch", cpu))
        self.shared = {k: np.full((5, 3), i, np.float32) for i, k in enumerate(pool.SHARED)}
        self.features = {
            k: np.arange(5 * 1536, dtype=np.float32).reshape(5, 1536) + i
            for i, k in enumerate(("raw4", "raw8", "raw12", "poly4", "poly8", "poly12"))
        }
        self.reference = gated.ROOT / pool.DEV / "wf"
        self.wf = {"inputs": {"branch": "wf"}, "parts": {}, "rows": 5}
        self.seal = {"inputs": {"split": pool.DEV}, "blocks": [], "rows": 5}
        self.export = {"receipt": pin(bank.receipt(pool.DEV)), "blocks": []}
        for i, (group, lo, hi) in enumerate(((0, 0, 2), (0, 2, 3), (1, 3, 5))):
            n = hi - lo
            order = {
                "group": group,
                "offset": lo,
                "ticks": list(range(1, n + 1)),
                "rows": pin(f"group-{group}-start-{lo}"),
            }
            path = portable.packet(portable.directory(pool.DEV), lo)
            save(path, order | {"source": self.seal["inputs"]}, {"ticks": np.array(order["ticks"])})
            self.seal["blocks"].append(
                {
                    "group": group,
                    "lo": lo,
                    "hi": hi,
                    "local": digest(path.with_suffix(".json")),
                    "sha": digest(path),
                    "ticks": sum(order["ticks"]),
                }
            )
            anchor = self.reference / path.name
            save(anchor, order | self.wf["inputs"], {"wf4": self.shared["wf4"][lo:hi]})
            self.wf["parts"][path.name] = digest(anchor)
            packet = self.root / f"artifact_{i}.npz"
            np.savez(packet, **{k: v[lo:hi] for k, v in self.features.items()})
            self.export["blocks"].append((lo, hi, packet, digest(packet)))
        self.prior = {
            "original": {"parent": 1},
            "parts": {"wf": self.wf},
            "hashes": {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in self.shared.items()},
            "rows": 5,
        }
        self.records = {gated.INPUTS: self.prior}
        enter(patch.object(bank, "committed", side_effect=self.records.__getitem__))
        enter(patch.object(portable, "frozen", return_value=self.seal))
        self.fetch = enter(patch.object(bank, "exported", return_value=self.export))
        self.original = enter(
            patch.object(gated.existing, "sources", return_value=(self.shared, {"parent": 1}))
        )
        wf = {k: v for k, v in self.shared.items() if k.startswith("wf")}
        self.collect = enter(patch.object(gated, "collect", return_value=(wf, self.wf)))

    def test_round_trip_every_view_and_frozen_receipt(self):
        data, report = bank.combine(pool.DEV)
        self.fetch.assert_called_once_with(pool.DEV)
        self.collect.assert_called_once_with(pool.DEV, "wf")
        self.assertEqual(report["inputs"]["export"], self.export["receipt"])
        path = portable.receipt(pool.DEV)
        self.assertEqual(report["inputs"]["pins"][str(path)], pin(path))
        self.assertEqual(report["rows"], 5)
        self.assertEqual(list(report["parts"]), ["00000.npz", "00002.npz", "00003.npz"])
        self.assertNotIn(str(self.root), json.dumps(report))
        expected = self.shared | self.features
        self.assertEqual(set(data), set(expected))
        self.records[pool.INPUTS] = report
        replay = bank.development()
        for key, array in expected.items():
            self.assertEqual(report["hashes"][key], hashlib.sha256(array.tobytes()).hexdigest())
            np.testing.assert_array_equal(data[key], array)
            np.testing.assert_array_equal(replay[key], array)
        report["hashes"]["poly4"] = "0" * 64
        with self.assertRaises(ValueError):
            bank.development()

    def test_seal_once_and_verify_on_disk(self):
        with (
            patch.object(pool, "INPUTS", self.root / "features.json"),
            patch.object(pool, "FIT", self.root / "fit.json"),
            patch.object(pool, "PRED", self.root / "pred.json"),
            patch.object(pool.parity, "native_cpu"),
            patch("builtins.print"),
            patch.object(sys, "argv", ["bank", "seal"]),
        ):
            bank.main()
            self.records[pool.INPUTS] = json.loads(pool.INPUTS.read_bytes())
            with self.assertRaises(ValueError):
                bank.main()
            sys.argv[1] = "verify"
            bank.main()
            self.assertEqual(self.fetch.call_count, 2)

    def test_unverified_export_never_falls_back(self):
        with patch.object(pool, "combine") as local:
            self.export["receipt"] = "a" * 64
            with self.assertRaises(ValueError):
                bank.combine(pool.DEV)
            self.fetch.side_effect = ValueError("No calibration")
            with self.assertRaisesRegex(ValueError, "No calibration"):
                bank.combine(pool.DEV)
            self.original.assert_not_called()
            local.assert_not_called()

    def test_block_coverage_and_identity(self):
        a, b, c = self.export["blocks"]
        for blocks in (
            [a, b],
            [a, b, c, c],
            [c, b, a],
            [a, b, (3, 5, *a[2:])],
            [a, (1, 3, *b[2:]), c],
            [a, b, (3, 5, c[2], a[3])],
            [(False, 2, *a[2:]), b, c],
        ):
            with self.subTest(blocks=blocks), self.assertRaises(ValueError):
                bank.assemble(pool.DEV, self.seal, self.wf, self.reference, blocks)

    def test_same_shape_but_different_recording_order_or_duration(self):
        path = self.reference / "00000.json"
        old = json.loads(path.read_bytes())
        for field, changed in (("rows", pin("reordered")), ("ticks", [2, 1]), ("group", 1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                path.write_text(json.dumps(old | {"inputs": old["inputs"] | {field: changed}}))
                bank.combine(pool.DEV)
        path.write_text(json.dumps(old))
        marker = portable.packet(portable.directory(pool.DEV), 0).with_suffix(".json")
        marker.write_bytes(marker.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            bank.combine(pool.DEV)

    def test_original_anchors_and_wavlm_must_match(self):
        self.collect.return_value = ({}, self.wf | {"rows": 4})
        with self.assertRaises(ValueError):
            bank.combine(pool.DEV)
        self.original.return_value = (self.shared, {"parent": 2})
        with self.assertRaises(ValueError):
            bank.combine(pool.DEV)
        self.original.return_value = (self.shared, {"parent": 1})
        self.collect.return_value = ({k: self.shared[k] for k in pool.SHARED[2:]}, self.wf)
        self.shared["small"][0, 1] = 9
        with self.assertRaises(ValueError):
            bank.combine(pool.DEV)

    def test_no_silent_cast_reshape_or_foreign_members(self):
        path = self.root / "bad.npz"
        x = self.features["poly4"]
        for altered in (
            self.features | {"id": x},
            {k: v for k, v in self.features.items() if k != "raw4"},
            self.features | {"poly4": x.astype(np.float64)},
            self.features | {"raw8": x[:, :-1]},
            self.features | {"poly12": np.full_like(x, np.nan)},
        ):
            np.savez(path, **altered)
            with self.assertRaises(ValueError):
                bank.load_block(path, digest(path), 5)
        link = self.root / "link.npz"
        link.symlink_to(self.export["blocks"][0][2])
        with self.assertRaises(ValueError):
            bank.load_block(link, digest(link), 2)

    def test_held_requires_matching_exported_fit_before_fetch(self):
        pins = {str(p): pin(p) for p in (*bank.SOURCES, pool.INPUTS)}
        self.records[pool.FIT] = {"metadata": {"reader": pins}}
        self.records[pool.INPUTS] = {"inputs": remote(pool.DEV)}
        bank.require_fit()
        for spec in (native(pool.DEV), remote(pool.DEV) | {"export": pin("other")}):
            self.records[pool.INPUTS] = {"inputs": spec}
            with self.assertRaises(ValueError):
                bank.combine("cremad")
        self.records[pool.INPUTS] = {"inputs": remote(pool.DEV)}
        pins[str(pool.INPUTS)] = pin("stale")
        with self.assertRaises(ValueError):
            bank.combine("italian")
        self.fetch.assert_not_called()
        portable.frozen.assert_not_called()


class Dispatch(unittest.TestCase):
    def test_development_keeps_the_same_fits_and_pins_provider_only_for_exports(self):
        cfg = {"rank": 192, "names": ["self", "foreign", "empty", "repeated_current"]}
        base = SimpleNamespace(
            CFG=cfg,
            design=lambda: cfg,
            signature=lambda: {"baseline": pin("baseline")},
            pool=SimpleNamespace(FIT=Path("earlier.json"), ROOT=Path("earlier")),
            pca=SimpleNamespace(basis=Mock()),
            prior=SimpleNamespace(src=SimpleNamespace(development=lambda: {"train": "mask"})),
        )
        for backend, declaration in ((pool, native), (bank, remote)):
            records = {
                pool.INPUTS: {"inputs": declaration(pool.DEV)},
                base.pool.FIT: {"metadata": base.signature() | {"projection": {}}},
            }
            with (
                self.subTest(provider=backend.__name__),
                patch.object(pool.inputs, "guard", return_value=(reader.mix.PLAN, {})),
                patch("scripts.v6_prosem.committed", side_effect=pin),
                patch.object(locks, "committed", side_effect=records.__getitem__),
                patch.object(reader, "digest", side_effect=pin),
                patch.object(backend, "development", return_value={}) as fetch,
                patch.object(reader, "projections", return_value=({}, {})),
                patch.object(reader, "reduce", return_value=[]),
                patch.object(reader, "calibrate", return_value={}) as fit,
            ):
                result, _ = reader.training(base)
                fetch.assert_called_once_with()
                self.assertEqual(set(result["models"]), set(reader.mix.ARMS))
                self.assertEqual([c.args[1] for c in fit.call_args_list], list(reader.mix.ARMS))
                self.assertTrue(all(c.args[-1] is False for c in fit.call_args_list))
                pins = result["metadata"]["reader"]
                self.assertEqual(pins[str(pool.INPUTS)], pin(pool.INPUTS))
                for path in bank.SOURCES:
                    self.assertEqual(pins.get(str(path)), pin(path) if backend is bank else None)

    def test_only_exact_providers_and_same_partition(self):
        self.assertIs(reader.provider(pool.DEV, native(pool.DEV)), pool)
        self.assertIs(reader.provider(pool.DEV, remote(pool.DEV)), bank)
        for spec in (
            remote("ravdess"),
            native("cremad"),
            native(pool.DEV) | {"export": pin("stale")},
            remote(pool.DEV) | {"provider": "new"},
            remote(pool.DEV) | {"export": "missing"},
            native(pool.DEV) | {"provider": bank.PROVIDER},
        ):
            with self.assertRaises(ValueError):
                reader.provider(pool.DEV, spec)

    def test_changed_feature_seal_before_replay(self):
        with (
            patch.object(locks, "committed", return_value={"inputs": remote(pool.DEV)}),
            patch.object(reader, "digest", return_value="other"),
            self.assertRaises(ValueError),
        ):
            reader.registered({"reader": {str(pool.INPUTS): "initial"}})

    def test_every_arm_binds_the_same_provider_in_capture_and_replay(self):
        domains = ("cremad", "ravdess", "italian")
        parts = {d: {"actors": [1, 2]} for d in domains}
        models = {arm: {} for arm in reader.mix.ARMS}
        trained = {"metadata": {}, "models": models}
        base = SimpleNamespace(DOMAINS=domains, pool=SimpleNamespace(sha=pin), seal=Mock())
        base.seal.return_value = {"sha": pin("predictions")}
        for backend, declaration, other in ((pool, native, remote), (bank, remote, native)):
            sources = {d: {"inputs": declaration(d), "hashes": {}, "rows": 2} for d in domains}
            with (
                self.subTest(provider=backend.__name__),
                patch.object(pool, "FIT", Path(__file__)),
                patch.object(pool, "PRED", Path(__file__).with_suffix(".unused")),
                patch.object(locks, "committed", return_value=trained),
                patch.object(reader, "training", return_value=(trained, {})),
                patch.object(reader, "registered", return_value=backend),
                patch.object(lineage, "deep", return_value={"fit": pin("fit")}),
                patch.object(backend, "combine", side_effect=lambda d: ({}, sources[d])),
                patch.object(reader, "reduce", return_value=[]),
                patch.object(reader, "predict", return_value="logits"),
            ):
                base.seal.reset_mock()
                capture = reader.predictions(base, parts, True)
                self.assertEqual(capture, reader.predictions(base, parts))
                self.assertEqual(set(capture["arrays"]), set(models))
                self.assertEqual(base.seal.call_count, 2 * len(domains) * len(models))
                for call in base.seal.call_args_list:
                    spec = call.args[1]
                    if backend is pool:
                        self.assertNotIn("provider", spec)
                        self.assertNotIn("export", spec)
                    else:
                        self.assertEqual(spec["provider"], bank.PROVIDER)
                        self.assertEqual(spec["export"], pin(bank.receipt(spec["domain"])))
                sources["ravdess"]["inputs"] = other("ravdess")
                with self.assertRaisesRegex(ValueError, "feature providers"):
                    reader.predictions(base, parts)
