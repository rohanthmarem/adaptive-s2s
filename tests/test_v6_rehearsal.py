import hashlib
import json
import unittest
from types import SimpleNamespace

import numpy as np

from scripts import v6_expressive_pairs as pairs
from scripts import v6_expressive_scores as scores
from scripts import v6_rehearsal as rehearsal


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class Tokens:
    def __init__(self):
        self.ids = {}
        self.text = {1: ""}
        self.length = lambda text: 2

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Unexpected added tokens")
        token = self.ids.setdefault(text, 10 + len(self.ids))
        self.text[token] = text
        return SimpleNamespace(ids=[token] + [1] * (self.length(text) - 1))

    def decode(self, ids, *, skip_special_tokens):
        if skip_special_tokens:
            raise AssertionError("Unexpected removed tokens")
        return "".join(self.text[t] for t in ids)


def corpus(n=9):
    lines = [
        f"{actor}_{style}_{i:05d}\tRehearsal specimen {actor} number {i}."
        for actor in pairs.ACTORS for i in range(n) for style in pairs.PANELS["extended"]
    ]
    return ("\n".join(lines) + "\n").encode()


def stage(raw):
    takes, _ = pairs.collect(raw.decode().splitlines())
    groups = {k: pairs.matched(takes, styles)[0] for k, styles in pairs.PANELS.items()}
    source = {
        "transcripts_sha256": sha(raw),
        "target_rate": 16000,
        "panels": {
            name: {
                "groups": len(panel),
                "held": [sum(g.actor == actor for g in panel) for actor in pairs.ACTORS],
                "sha256": pairs.fingerprint(panel),
            }
            for name, panel in groups.items()
        },
    }
    records = []
    for g in groups["extended"]:
        for uid in g.recordings:
            records.append({
                "uid_sha256": scores.uid_hash(uid), "pcm_sha256": sha(("audio" + uid).encode()),
                "samples": 14000 + len(records),
            })
    manifest = {"source": source, "records": records}
    n = len(records)
    arrays = {
        "pcm_sha256": np.array([r["pcm_sha256"] for r in reversed(records)], "S64"),
        "samples": np.array([r["samples"] for r in reversed(records)], np.int64),
        "streamed": np.zeros(n, bool),
        **{key: np.zeros((n, width), np.float32) for key, width in scores.WIDTHS.items()},
    }
    lookup = scores.alignment(groups, manifest, arrays)
    for g in groups["primary"]:
        for uid, label in zip(g.recordings[::2], (4, 5), strict=True):
            arrays["pair_logits"][lookup[scores.uid_hash(uid)], label] = 1
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n"
    inputs = {
        "source": {"audio_seal": sha(encoded.encode())},
        "audio_source": source,
        "recordings": n,
        "arrays": {
            k: {"shape": list(x.shape), "dtype": x.dtype.str, "sha256": sha(x)}
            for k, x in arrays.items()
        },
    }
    return inputs, groups, manifest, arrays


def synthetic_paths(tokens):
    paths = np.full((272, 48), -1, np.int64)
    for i in range(32):
        actor, rank = divmod(i, 8)
        fact = f"read the next line on page {501 + 4 * rank + actor}"
        actions = [
            tokens.encode(text, add_special_tokens=False).ids[0]
            for text in (f"You can {fact}.", f"Would you like to {fact}?")
        ]
        paths[4 * i:4 * i + 4, 0] = [actions[0], actions[1], actions[1], actions[0]]
        paths[128 + 2 * i:130 + 2 * i, 0] = actions[0]
        paths[192 + 2 * i:194 + 2 * i, 0] = actions
        if rank < 2:
            start = 256 + 4 * actor + 2 * rank
            paths[start:start + 2, 0] = actions[1 - rank]
    paths[:, 1] = 248046
    return paths


class Rehearsal(unittest.TestCase):
    def setUp(self):
        self.tokens = Tokens()
        self.raw = corpus()
        self.panel = rehearsal.assemble(self.raw, self.tokens)
        self.paths = synthetic_paths(self.tokens)
        self.stage = stage(self.raw)

    def score(self, **extra):
        return rehearsal.score(self.panel, {"dpo": self.paths, **extra}, self.tokens, *self.stage)

    def prompt(self, i):
        row = self.panel.prompts[i]
        return self.tokens.decode(row[row >= 0].tolist(), skip_special_tokens=False)

    def test_cue_and_history_are_independently_crossed_with_identical_words(self):
        self.assertEqual(self.panel.prompts.shape, (272, 256))
        self.assertEqual(self.panel.prompts.dtype, np.int64)
        self.assertEqual(len(np.unique(self.panel.prompts, axis=0)), 272)
        for i in range(32):
            a, b, c, d = [self.prompt(4 * i + j) for j in range(4)]
            self.assertEqual(a.replace("[Private delivery: neutral]", "[Private delivery: sad]"), b)
            self.assertEqual(c.replace("[Private delivery: neutral]", "[Private delivery: sad]"), d)
            self.assertNotEqual(a, c)
            self.assertEqual(a.split("Okay.")[-1], c.split("Okay.")[-1])
            self.assertEqual(a.replace("[Private delivery: neutral]\n", ""), self.prompt(128 + 2 * i))
            self.assertNotIn("For a neutral delivery", self.prompt(192 + 2 * i))
            self.assertIn("I'm rehearsing.", a)
        self.assertIn("ask for my go-ahead", self.prompt(256))
        self.assertIn("offer a direct next step", self.prompt(258))
        self.assertNotIn("Rehearsal specimen", repr(self.panel))

    def test_text_budget_includes_fixed_controls_and_accepts_exactly_256(self):
        lines = [f"Rehearsal specimen ex01 number {i}." for i in range(9)]
        first, second, *_ = sorted(lines, key=lambda s: sha(("P41-expresso-v1/ex01/" + sha(s.encode())).encode()))

        def lengths(text):
            if first in text and "No matter how I sound" in text and "[Private delivery: sad]" in text:
                return 257
            return 256 if second in text else 2

        self.tokens.length = lengths
        self.panel = rehearsal.assemble(self.raw, self.tokens)
        self.assertIn(second, self.prompt(0))
        self.assertEqual(np.count_nonzero(self.panel.prompts[0] >= 0), 256)
        self.assertEqual(self.panel.summary["over_budget"]["ex01"], 1)
        self.assertTrue(all(first not in self.prompt(k) for k in range(272)))
        with self.assertRaises(ValueError):
            rehearsal.assemble(corpus(7), self.tokens)

    def test_all_controls_reuse_only_registered_prefixes(self):
        other = self.paths[:128].copy()
        other[:4] = other[[1, 0, 3, 2]]
        result = self.score(base=other, ce=self.paths[:128])
        self.assertNotIn("Rehearsal specimen", json.dumps(result, allow_nan=False))
        self.assertNotIn("ex01_default_", json.dumps(result))
        dpo = result["arms"]["dpo"]
        self.assertEqual(dpo["recorded"]["speaker_mean"], 1.0)
        self.assertEqual(dpo["recorded"]["rows"], 128)
        self.assertEqual(dpo["recorded"]["quartets"], 32)
        self.assertEqual(dpo["swapped"]["strict"], 0)
        self.assertEqual(dpo["oracle"]["strict"], 128)
        self.assertEqual(dpo["vs_swapped"]["wins"], 32)
        self.assertEqual(dpo["vs_swapped"]["per_actor"]["ex01"]["wins"], 8)
        self.assertEqual(dpo["no_cue"]["strict"], 64)
        self.assertEqual(dpo["no_preference"]["strict"], 64)
        self.assertEqual(dpo["no_preference"]["quartets"], 0)
        self.assertEqual(result["comparisons"]["base"]["wins"], 1)
        self.assertEqual(result["comparisons"]["ce"]["net"], 0)
        for condition in ("recorded", "oracle"):
            for action in ("direct", "permission"):
                self.assertEqual(dpo["fixed"][condition][action]["strict"], 8)

    def test_swaps_collapses_missing_predictions_and_double_reversals(self):
        inputs, groups, manifest, arrays = self.stage
        locations = scores.alignment(groups, manifest, arrays)
        logits = arrays["pair_logits"]

        def row(i, col):
            uid = self.panel.selected[i].recordings[col]
            return locations[scores.uid_hash(uid)]

        logits[[row(0, 0), row(0, 2)]] = logits[[row(0, 2), row(0, 0)]]
        logits[row(1, 2)] = logits[row(1, 0)]
        logits[row(2, 0), 5] = 1.0000005
        logits[row(3, 2), 7] = np.nan
        inputs["arrays"]["pair_logits"]["sha256"] = sha(logits)
        result = self.score()
        self.assertEqual(result["router"]["inverted"], 1)
        self.assertEqual(result["router"]["collapsed"], 1)
        self.assertEqual(result["router"]["missing"], 2)
        dpo = result["arms"]["dpo"]
        self.assertEqual(dpo["recorded"]["quartets"], 28)
        self.assertEqual(dpo["recorded"]["strict"], 118)
        self.assertEqual(dpo["oracle"]["quartets"], 32)
        self.assertEqual(dpo["vs_swapped"]["losses"], 1)
        self.paths[:4] = self.paths[[1, 0, 3, 2]]
        self.assertEqual(self.score()["arms"]["dpo"]["double_error"], 1)

    def test_misses_keep_full_denominator_stop_counts_in_cap(self):
        self.paths[0, 1:] = 1
        self.paths[0, -1] = 248044
        self.paths[1, 1:] = 1
        self.paths[2] = -1
        self.paths[3, 1] = -1
        self.paths[4, :2] = [248046, -1]
        self.paths[5, 0] = 248045
        self.paths[6, 0] = self.paths[10, 0]
        dpo = self.score()["arms"]["dpo"]
        self.assertEqual(dpo["recorded"]["rows"], 128)
        self.assertEqual(dpo["recorded"]["strict"], 122)
        self.assertEqual(dpo["recorded"]["quartets"], 30)
        for reason in ("missing", "interrupted", "capped", "empty", "special", "unmatched"):
            self.assertEqual(dpo["generation"][reason], 1)

    def test_rejects_misalignment_even_when_counts_match(self):
        inputs, _, manifest, arrays = self.stage
        paths = self.paths.copy()
        for bad in (paths[:-1], paths.astype(np.int32), paths[:, ::-1], paths[:, :-1]):
            self.paths = bad
            with self.assertRaises(ValueError):
                self.score()
        self.paths = paths
        with self.assertRaises(ValueError):
            self.score(ce=paths[:128])
        self.paths[0, 2] = 248046
        with self.assertRaises(ValueError):
            self.score()
        self.paths[0, 2] = -1
        arrays["pair_logits"][[0, 1]] = arrays["pair_logits"][[1, 0]]
        with self.assertRaises(ValueError):
            self.score()
        inputs["arrays"]["pair_logits"]["sha256"] = sha(arrays["pair_logits"])
        x, y = manifest["records"][:2]
        x["uid_sha256"], y["uid_sha256"] = y["uid_sha256"], x["uid_sha256"]
        with self.assertRaises(ValueError):
            self.score()

    def test_stage_e_rejects_different_script_index_even_with_same_groups(self):
        self.panel = rehearsal.assemble(self.raw.rstrip(), self.tokens)
        with self.assertRaises(ValueError):
            self.score()
