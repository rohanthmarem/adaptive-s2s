import unittest
from dataclasses import asdict, replace

from scripts import policy_apptek_data as data


def packet(index=0, speaker="first", partner="second", accent="en-AU"):
    base = f"audio/sample_{index}"
    people = [
        (2, "customer", speaker, "female", "I’m here"),
        (1, "agent", partner, "male", "All right. Next response."),
    ]
    info = {"accent": accent, "domain": "retail"}
    channels = [
        {**info, "file_name": f"{base}_channel{n}.wav", "speaker_id": person, "role": role,
         "gender": gender, "text": text}
        for n, role, person, gender, text in people
    ]
    segments = []
    for lo, hi, text, channel in ((0, 0.5, "All right.", 1), (1, 2, "I'm here.", 0), (2.5, 3, "Next response.", 1)):
        metadata = {k: channels[channel][k] for k in ("speaker_id", "role", "gender")}
        segments.append({**metadata, "start": lo, "end": hi, "text": text})
    merged = {**info, "file_name": base + ".wav", "segments": segments, "duration": 6.0}
    return accent, channels, [merged]


def call(*args, **kwargs):
    return data.calls(*packet(*args, **kwargs))[0]


class Metadata(unittest.TestCase):
    def test_binds_people_via_metadata_even_when_agent_comes_first(self):
        original = call()
        self.assertEqual(original.channels, {"agent": 1, "customer": 2})
        self.assertEqual(original.rate, 16000)
        self.assertEqual(original.frames, 96000)
        self.assertEqual(original.segments[1], data.Segment("customer", 16000, 32000, "i'm here"))
        accent, lines, mixed = packet()
        mixed[0]["segments"].reverse()
        self.assertEqual(data.calls(accent, lines[::-1], mixed), [original])
        self.assertEqual(data.words(" #uh <lang:xx>Hi</lang:xx> (( )) (um) Hi~. "), "uh hi um hi")

    def test_paths_with_internal_spaces_and_ambiguous_aliases(self):
        accent, channels, merged = packet()
        for row in channels + merged:
            row["file_name"] = row["file_name"].replace("sample", "Home Service")
        self.assertEqual(data.calls(accent, channels, merged)[0].issue, "Home Service_0")
        merged[0]["segments"][1]["speaker_id"] = "FIRST"
        with self.assertRaises(ValueError):
            data.calls(accent, channels, merged)

    def test_no_inference_or_auto_repair(self):
        for field, value in (("role", "agent"), ("speaker_id", "second"), ("speaker_id", "unknown"),
                             ("accent", "en-IE"), ("domain", "food"), ("text", "All right"),
                             ("file_name", "../audio/sample_0_channel2.wav"), ("gender", "male")):
            accent, lines, mixed = packet()
            lines[0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                data.calls(accent, lines, mixed)
        for field, value in (("start", -1), ("end", 42), ("start", True), ("start", float("nan")),
                             ("speaker_id", "third"), ("role", "assistant"), ("text", "replaced")):
            accent, lines, mixed = packet()
            mixed[0]["segments"][1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                data.calls(accent, lines, mixed)
        accent, lines, mixed = packet()
        for a, b in ((lines[:1], mixed), (lines * 2, mixed), (lines, mixed * 2), (lines, [])):
            with self.assertRaises(ValueError):
                data.calls(accent, a, b)

    def test_selection_never_reuses_an_actor_with_a_different_partner(self):
        first, second = call(), call(1)
        a = data.choose([second, first], ("en-AU",))
        self.assertEqual(len(a), 2)
        self.assertEqual(a, data.choose([first, second], ("en-AU",)))
        with self.assertRaises(ValueError):
            data.choose([first, call(2, "extra", "first")], ("en-AU",))
        with self.assertRaises(ValueError):
            data.choose([first, second, call(2, "third", "second", "en-IE"),
                         call(3, "third", "second", "en-IE")], ("en-AU", "en-IE"))
        more = call(4, "new", "other")
        panel = data.choose([first, second, more], ("en-AU",))
        changed = [replace(c, segments=(), frames=3) for c in (more, first, second)]
        self.assertEqual([c.issue for c in panel], [c.issue for c in data.choose(changed, ("en-AU",))])


class Clock(unittest.TestCase):
    def test_only_prefix_changes_the_question(self):
        c = call()
        q = data.anchor(c, 1)
        self.assertEqual(q.current, "i'm here")
        self.assertEqual(q.previous, "all right")
        self.assertEqual(q.history, (("agent", "all right"),))
        self.assertEqual((q.duration, q.gap, q.previous_gap), (1000, 500, 500))
        self.assertNotIn("next", str(asdict(q)))
        changed = replace(c.segments[-1], start=35201, end=80000, role="customer", text="new unseen tail")
        future = replace(c, segments=(*c.segments[:2], changed), frames=200000)
        self.assertEqual(q, data.anchor(future, 1))
        self.assertEqual(q, data.anchor(replace(c, segments=c.segments[:2], frames=35200), 1))
        self.assertEqual(data.outcome(c, q), "agent")
        self.assertEqual(data.outcome(future, q), "self")
        self.assertNotIn("frames", asdict(q))

    def test_cut_is_inclusive_horizon_is_inclusive(self):
        c = call()
        q = data.anchor(c, 1)
        for at in (16000, 30000, 32000, 35199, 35200):
            late = replace(c.segments[2], start=at)
            self.assertIsNone(data.anchor(replace(c, segments=(*c.segments[:2], late)), 1))
        for at, expected in ((35201, "agent"), (51200, "agent"), (51201, "quiet")):
            late = replace(c.segments[2], start=at, end=at + 200)
            self.assertEqual(data.outcome(replace(c, segments=(*c.segments[:2], late)), q), expected)
        empty = replace(c, segments=c.segments[:2])
        self.assertEqual(data.outcome(replace(empty, frames=51200), q), "quiet")
        self.assertEqual(data.outcome(replace(empty, frames=51199), q), "censored")
        tie = replace(c.segments[-1], role="customer")
        self.assertEqual(data.outcome(replace(c, segments=(*c.segments, tie)), q), "tie")
        first = replace(c.segments[-1], role="customer", start=36000, end=38000)
        self.assertEqual(data.outcome(replace(c, segments=(*c.segments[:2], first, c.segments[-1])), q), "self")

    def test_history_and_guards(self):
        c = call()
        self.assertIsNone(data.anchor(c, 0))
        self.assertIsNone(data.anchor(replace(c, segments=c.segments[1:]), 0))
        self.assertIsNone(data.anchor(replace(c, segments=c.segments[:2], frames=35199), 1))
        for segment in (replace(c.segments[1], text=""), replace(c.segments[1], end=17279)):
            self.assertIsNone(data.anchor(replace(c, segments=(c.segments[0], segment)), 1))
        burst = tuple(data.Segment("customer", 8000 + i * 800, 8500 + i * 800, "uh") for i in range(8))
        row = data.anchor(replace(c, segments=(c.segments[0], *burst, c.segments[1])), 9)
        self.assertEqual(len(row.history), 6)
        self.assertEqual(row.previous, "all right")

    def test_label_free_exact_matching_and_permutation(self):
        q = data.anchor(call(), 1)
        r = data.anchor(call(1, "third", "fourth"), 1)
        xs = [
            q, replace(q, token="a", duration=q.duration + 250), replace(q, token="b", current="here"),
            r, replace(r, token="c", duration=r.duration + 251), replace(r, token="d", current="there"),
        ]
        self.assertEqual(data.match(xs), [(0, 1)])
        order = data.permutation(xs)
        self.assertEqual(sorted(order), list(range(6)))
        self.assertTrue(all(xs[i].dyad != xs[j].dyad for i, j in enumerate(order)))
        good = replace(q, issue="other", token="e")
        self.assertEqual(data.match([q, good]), [(0, 1)])
        self.assertEqual(data.match([q, good, xs[1]]), [(0, 2)])
        self.assertEqual(data.match([q, replace(good, caller="other")]), [])
        self.assertEqual(data.match([q, replace(good, dyad="other")]), [])
        with self.assertRaises(ValueError):
            data.permutation(xs[:5])
