import itertools
import json
import unittest
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from unittest.mock import patch
from xml.etree import ElementTree as ET

from scripts import policy_ami_yeah as study
from scripts import policy_ami_yeah_guard as guard


def word(key, start, stop, text="yeah", person="a"):
    return study.floor.Word(key, person, text, start, stop)


def xml(data):
    return ET.fromstring(f'<root xmlns:nite="http://nite.sourceforge.net/">{data}</root>')


def act(key, code, *children):
    pointer = f'<nite:pointer role="da-aspect" href="types.xml#id(ami_da_{code})"/>'
    spans = "".join(f'<nite:child href="{ref}"/>' for ref in children)
    return f'<d nite:id="{key}">{pointer}{spans}</d>'


def row(team, meeting, speaker, part="fit", split="train"):
    return {"team": team, "meeting": meeting, "speakers": {"A": speaker}, "part": part, "split": split}


class Cohort(unittest.TestCase):
    def test_only_exact_lexical_tokens_and_all_losses_are_counted(self):
        source = xml(
            '<w nite:id="t0" starttime="0.20" endtime="0.51"> Yeah </w>'
            '<w nite:id="t1" starttime="0.60" endtime="0.62">yeah-</w>'
            '<w nite:id="t2" starttime="0.70" endtime="0.83">yep</w>'
            '<w nite:id="t3" punc="true">yeah</w>'
            '<w nite:id="t4" endtime="1.1">Yeah</w>'
            '<vocalsound nite:id="t5" starttime="1.2" endtime="1.5"/>'
        )
        observed = Counter()
        keys, events, exact = study.channel(source, "A", observed)
        self.assertEqual(keys, [f"t{i}" for i in range(6)])
        self.assertEqual(exact, {"t0"})
        self.assertEqual([e.key for e in events], ["t0", "t1", "t2", "t5"])
        self.assertEqual([observed[k] for k in ("all_words", "exact", "normalized_only", "invalid_exact")], [4, 2, 1, 1])

    def test_duplicate_word_ids_abort(self):
        with self.assertRaises(ValueError):
            study.channel(xml('<w nite:id="a"/><w nite:id="a"/>'), "a", Counter())

    def test_onset_gate_sees_only_prior_valid_activity(self):
        target = word("y", 9_000_000, 9_300_000)
        own = word("self", 8_600_000, 8_800_000, "prior")
        other = word("prior", 500_000, 1_000_001, "", "b")
        simultaneous = word("now", target.start, target.end, "reply", "c")
        future = word("later", target.end, 9_900_000, "word")
        for items, reason in (
            ([own, target], "no_recent_partner"),
            ([own, target, simultaneous], "no_recent_partner"),
            ([other, own, target, simultaneous, future], "admitted"),
            ([other, word("x", 8_600_000, 8_800_001), target], "ongoing_self"),
            ([word("x", 0, 1_000_000, "", "b"), own, target], "no_recent_partner"),
        ):
            result = list(study.triggers(items, {"y"}))
            self.assertEqual([(w.key, why) for w, why in result], [("y", reason)])

    def test_longer_act_membership_and_short_or_long_offsets_do_not_change_admission(self):
        previous = word("last", 0, 200_000, "previous", "b")
        for end in (305_000, 420_000, 1_600_000):
            current = word("now", 300_000, end)
            later = word("continues", end, end + 120_000, "more")
            self.assertEqual(list(study.triggers([previous, current, later], {"now"})), [(current, "admitted")])

    def test_landmark_has_no_end_dependent_tick_or_later_overlap(self):
        outputs = []
        for end in (1_165_000, 1_298_000, 2_800_000):
            item = word("y", 1_005_000, end)
            future = word("z", 1_165_000, 4_000_000, "future", "b")
            outputs.append(study.observe(item, [item, future], 250, "landmark"))
        self.assertEqual(len(set(outputs)), 1)
        p = outputs[0]
        self.assertEqual((p.cut, p.first, p.stop, p.overlap, p.issue), (1_165_000, 52, 58, False, None))
        short = word("y", 1_005_000, 1_164_999)
        self.assertIsNone(study.observe(short, [short], 250, "landmark"))

    def test_endpoint_caps_incomplete_frames_and_ignores_successor(self):
        target = word("y", 1_000_000, 1_299_999)
        next_word = word("later", target.end, 1_600_000)
        point = study.observe(target, [target, next_word], 80, "offset")
        self.assertEqual((point.first, point.stop, point.issue), (51, 64, None))
        self.assertLessEqual(point.stop * 20_000, target.end)
        self.assertGreaterEqual((point.first - 1) * 20_000, target.start)
        self.assertEqual(study.observe(target, [target], 80, "trim").stop, 62)

    def test_missing_support_other_voice_and_same_voice_conflict(self):
        target = word("y", 0, 161_000)
        self.assertEqual(study.observe(target, [target], 7, "offset").issue, "outside_audio")
        tiny = word("y", 1, 39_999)
        self.assertEqual(study.observe(tiny, [tiny], 8, "offset").issue, "no_complete_frame")
        other = word("x", 160_000, 260_000, "other", "b")
        self.assertTrue(study.observe(target, [target, other], 8, "offset").overlap)
        self.assertFalse(study.observe(target, [target, other], 8, "landmark").overlap)
        self.assertEqual(study.observe(target, [target, word("x", 159_000, 240_000)], 8, "offset").issue, "self_conflict")

    def test_clocks_reject_delayed_windows(self):
        with self.assertRaises(ValueError):
            study.observe(word("y", 0, 300_000), [], 8, "offset_plus_160")

    def test_an_event_spanning_the_onset_is_not_lost_to_a_shorter_word(self):
        items = [word("other", 0, 1_500_000, "before", "b"),
                 word("short", 900_000, 950_000, "", "c"),
                 word("y", 1_000_000, 1_260_000)]
        [(_, reason, points)] = study.anchors(items, {"y"}, 80, 20_000)
        self.assertEqual(reason, "admitted")
        self.assertTrue(points["offset"].overlap)
        self.assertIsNone(points["landmark"].issue)
        self.assertEqual(points["offset"].issue, "outside_audio")

    def test_landmark_admission_cannot_see_a_different_tail(self):
        previous = word("b0", 0, 480_000, "prior", "b")
        values = []
        for length in (160_000, 1_500_000):
            target = word("a0", 500_000, 500_000 + length)
            next_word = word("a1", 660_001, 700_001, "later")
            [(_, why, points)] = study.anchors([previous, target, next_word], {"a0"}, 128, 50_000)
            values.append((why, points["landmark"]))
        self.assertEqual(values[0], values[1])


class Custody(unittest.TestCase):
    def test_all_children_inclusive_range_and_different_act_functions(self):
        acts = xml(
            act("da", 1, "m.A.words.xml#id(a)", "m.A.words.xml#id(c)..id(d)")
            + act("db", 9, "m.A.words.xml#id(b)")
            + act("dc", 4, "m.A.words.xml#id(e)")
        )
        roles = study.links(acts, list("abcdef"), "m.A")
        self.assertEqual([roles.get(k, "missing") for k in "abcdef"],
                         ["backchannel", "assessment", "backchannel", "backchannel", "other", "missing"])

    def test_ambiguous_act_is_never_negative_or_other(self):
        ref = "m.A.words.xml#id(a)"
        acts = xml(act("d1", 9, ref) + act("d2", 1, ref) + act("d3", "?", "m.A.words.xml#id(b)"))
        self.assertEqual(study.links(acts, ["a", "b"], "m.A"), {"a": "ambiguous", "b": "invalid_role"})

    def test_session_local_reference_is_bound_to_the_current_channel(self):
        self.assertEqual(study.links(xml(act("d", 9, "#id(a)")), ["a"], "m.A"), {"a": "assessment"})
        with self.assertRaises(ValueError):
            study.links(xml(act("d", 1, "#id(b)")), ["a"], "m.A")

    def test_cross_channel_reversed_and_missing_reference_fail_closed(self):
        for ref in ("m.B.words.xml#id(a)", "m.A.words.xml#id(b)..id(a)", "m.A.words.xml#id(z)"):
            with self.assertRaises(ValueError):
                study.links(xml(act("d", 1, ref)), ["a", "b"], "m.A")

    def test_unreleased_dialogue_files_cannot_be_opened(self):
        class Empty:
            def read(self, path):
                raise AssertionError(path)

        for part in ("calibration", "evaluation"):
            with self.assertRaises(ValueError):
                study.fit_roles(Empty(), row("g", "m", "a", part), {"A": ["x"]})

    def test_isolate_speakers_teams_and_sessions(self):
        first = row("team", "meeting", "person")
        other = row("held", "new", "stranger", "evaluation", "validation")
        study.disjoint([first, other])
        for edit in ({"meeting": "meeting"}, {"team": "team"}, {"speakers": {"B": "person"}},
                     {"speakers": {"B": ""}}, {"split": "test"}):
            with self.assertRaises(ValueError):
                study.disjoint([first, other | edit])
        with self.assertRaises(ValueError):
            study.disjoint([first | {"split": "validation"}])

    def test_prior_offsets_must_replay_before_cached_comparison(self):
        previous = word("previous", 10, 700_000, "test", "b")
        target = word("y", 1_005_000, 1_298_000)
        record = row("g", "m", "a")
        record["samples"] = 100000
        expected = study.floor.window(record, target)
        for shift in (0, 4):
            stream = BytesIO(study.floor.line(expected | {"start_frame": expected["start_frame"] + shift}).encode())
            if shift:
                with self.assertRaises(ValueError):
                    study.replay(record, [previous, target], stream)
            else:
                self.assertEqual(study.replay(record, [previous, target], stream), {"y"})

    def test_synthetic_join_binds_both_clocks_without_opening_sealed_roles(self):
        class Archive:
            def read(self, name):
                return ET.tostring(xml(self.docs[name]))

        source = Archive()
        source.docs = {
            "words/m.A.words.xml": '<w nite:id="a" starttime="1.0" endtime="1.28">yeah</w>',
            "words/m.B.words.xml": '<w nite:id="b" starttime="0.2" endtime="0.7">prior</w>',
        }
        for part in ("calibration", "evaluation", "fit"):
            record = row("g", "m", "a", part)
            record["speakers"]["B"] = "b"
            record["samples"] = 32000
            if part == "fit":
                source.docs["dialogueActs/m.A.dialog-act.xml"] = act("r", 9, "m.A.words.xml#id(a)")
                source.docs["dialogueActs/m.B.dialog-act.xml"] = act("s", 4, "m.B.words.xml#id(b)")
            expected = study.floor.window(record, word("a", 1_000_000, 1_280_000))
            stream = BytesIO(study.floor.line(expected).encode())
            counts = Counter()
            support = defaultdict(set)
            with patch.object(study, "frame_count", return_value=100):
                study.meeting(source, record, stream, counts, sha256(), support)
            spec = {"split": {part: {"prior_windows": 1}}}
            study.reconcile(counts, part, spec)
            self.assertEqual(support["admitted_speakers"], {"a"})
            self.assertEqual(support["landmark_usable_teams"], {"g"})
            self.assertEqual(counts["fit_role_assessment"], int(part == "fit"))
            self.assertEqual([counts[f"{key}_usable"] for key in study.CLOCKS], [1, 1, 1])
            self.assertEqual(counts["guided_usable"], 1)
            counts["exact"] += 1
            with self.assertRaises(ValueError):
                study.reconcile(counts, part, spec)

    def test_pairs_share_episode_speaker_overlap_and_duration_without_reuse(self):
        examples = [
            ("b", "m", "s", False, 240_000, "assessment"),
            ("a", "m", "s", False, 242_000, "assessment"),
            ("c", "m", "s", False, 279_999, "backchannel"),
            ("d", "m", "s", False, 280_000, "backchannel"),
            ("e", "m", "s", True, 240_000, "backchannel"),
            ("f", "n", "s", False, 240_000, "backchannel"),
            ("g", "m", "t", False, 240_000, "backchannel"),
            ("h", "m", "s", False, 242_000, "other"),
        ]
        for data in (examples, reversed(examples)):
            self.assertEqual(list(study.pairs(data)), [("a", "c")])
        self.assertEqual(len(set(itertools.chain.from_iterable(study.pairs(examples)))), 2)

    def test_registration_forbids_held_head_inputs_and_timing_shortcuts(self):
        spec = json.loads(study.PLAN.read_text())
        self.assertEqual(spec["split"]["evaluation"]["teams"], 7)
        self.assertEqual(spec["clocks"]["offset"], "oracle_word_end_no_added_tick")
        self.assertEqual(spec["analysis"]["primary_comparison"], ["combined", "context"])
        self.assertIn("endpoint_for_landmark", spec["features"]["prohibited"])


class Limits(unittest.TestCase):
    def test_readiness_and_running_thresholds(self):
        values = dict(initial=True, available=9, pressure=1, peak=90, cap=100, growth=0, outs=0, seconds=12)
        self.assertIsNone(guard.stop(**values))
        self.assertIsNone(guard.stop(**(values | {"initial": False, "available": 7})))
        for changes in ({"available": 8.99}, {"pressure": 2}, {"growth": 0.01}, {"outs": 1},
                        {"peak": 100}, {"seconds": 1}, {"initial": False, "available": 6.99}):
            self.assertIsNotNone(guard.stop(**(values | changes)))

    def test_busy_even_when_controller_is_idle(self):
        self.assertTrue(guard.occupied("python -B -u -m scripts.run_v6_other --launch"))
        self.assertTrue(guard.occupied("/bin/colab-pool run --account auto"))
        self.assertTrue(guard.occupied("/opt/bin/llama-server --port 3000"))
        self.assertFalse(guard.occupied("/usr/bin/other"))

    def test_only_utc_intervals_are_accepted(self):
        self.assertEqual(guard.utc("2026-12-29T04:19:30Z") - guard.utc("2026-12-29T04:18:00Z"), 90)
        with self.assertRaises(ValueError):
            guard.utc("2026-12-29T04:18:00")


class Host(unittest.TestCase):
    def setUp(self):
        self.listing = ["1 0 1 S 0.0 80 /bin/init"]
        self.policy = {"meetings_helpers": [], "remote_groups": [[], []]}
        groups = self.policy["remote_groups"]
        data = [
            (self.policy["meetings_helpers"], 101, 99, 99, "python /p/scripts/meetings_mcp_entrypoint.py"),
            (groups[0], 151, 17, 151, "python /x/scripts/run_cremad_l4_remote.py"),
            (groups[0], 152, 151, 151, "python colab-pool run --account vm"),
            (groups[1], 251, 24, 251, "zsh /s/start"),
            (groups[1], 252, 251, 251, "python -m scripts.run_v6_native_code --launch"),
        ]
        for group, pid, parent, pgid, command in data:
            group.append([pid, parent, pgid, command.split()[0], sha256(command.encode()).hexdigest()])
            self.listing.append(f"{pid} {parent} {pgid} Ss+ 0.0 120 {command}")

    def inspect(self, rows):
        with patch.object(guard.os, "getpid", return_value=501):
            return guard.audit_host("\n".join(rows), self.policy)

    def test_groups_are_individually_intact_or_absent(self):
        self.assertEqual(self.inspect(self.listing), {"helpers": 1, "groups": [151, 251]})
        self.assertEqual(self.inspect(self.listing[:2]), {"helpers": 1, "groups": []})
        self.assertEqual(self.inspect(self.listing[:4])["groups"], [151])
        self.assertEqual(self.inspect(self.listing[:2] + self.listing[4:])["groups"], [251])

    def test_abort_on_pid_reuse_parent_change_transfer_activity_and_new_worker(self):
        for change in (
            self.listing[1].replace("meetings_mcp_entrypoint", "different"),
            self.listing[1].replace("101 99", "101 100"),
            self.listing[1].replace("0.0", "0.1"),
            self.listing[1].replace("Ss+", "R+"),
            self.listing[1].replace("120", "102400"),
            self.listing[1].replace("101 99", "102 99"),
        ):
            with self.assertRaises(ValueError):
                self.inspect([self.listing[0], change])
        for rows in (
            self.listing[:-1],
            self.listing[:2] + self.listing[3:],
            self.listing + ["153 152 151 S 0.0 1 /bin/transfer"],
            self.listing + ["153 152 154 S 0.0 1 /bin/transfer"],
            self.listing + ["162 155 162 S 0.0 1 python -m scripts.other --launch"],
            self.listing[:3] + [self.listing[3].replace("0.0", "0.1")],
        ):
            with self.assertRaises(ValueError):
                self.inspect(rows)
