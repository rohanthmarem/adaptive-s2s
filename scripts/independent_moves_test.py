import io
import json
import unittest
from collections import Counter
from unittest.mock import patch
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import independent_moves as moves


def nxt(xml):
    return ET.fromstring('<root xmlns:nite="http://nite.sourceforge.net/">' + xml + "</root>")


def fixture(session, duplicate=False):
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:

        def write(name, body):
            root = nxt(body)
            archive.writestr(
                "MATCHcorpus/" + name, ET.tostring(root[0] if name.startswith("ontologies/") else root)
            )

        for role, values in zip(
            moves.ONTOLOGIES,
            (("suggest", "accept_info_yes"), ("slot", "slot"), ("suggest_slot", "accept_slot_yes")),
            strict=True,
        ):
            write(
                "ontologies/" + moves.ONTOLOGIES[role],
                '<type nite:id="root" name="root">'
                + "".join(
                    f'<type nite:id="{k}" name="{name}"/>' for k, name in zip("WP", values, strict=True)
                )
                + "</type>",
            )
        turns = []
        for role, word, start, end in (("W", "10:30", 0, 1), ("P", "Yes", 1.2, 1.5)):
            base = session + "." + role
            file = base + ".words.xml"
            write(
                "transcript/" + file,
                f'<w nite:id="w1" starttime="{start}" endtime="{end}">{word}</w>'
                '<w nite:id="w8" punc="true">?</w>',
            )
            link = f'<nite:child href="{file}#id(w1)..id(w8)"/>'
            write("transcript/" + base + ".segments.xml", '<segment nite:id="s">' + link + "</segment>")
            pointers = "".join(
                f'<nite:pointer role="{kind}" href="{path}#id({role})"/>'
                for kind, path in moves.ONTOLOGIES.items()
            )
            write("dialogueActs/" + base + ".dialog-act.xml", "<dact>" + pointers + link + "</dact>")
            turns.append(
                f'<turn speaker="{moves.ROLES[role]}" agent="{role}"><nite:child href="{base}.segments.xml#id(s)"/></turn>'
            )
        write("turns/" + session + ".turns.xml", "".join(turns) + (turns[-1] if duplicate else ""))
    return ZipFile(stream)


class BlindSplitTests(unittest.TestCase):
    def test_frozen_counts_reconcile_and_controls_cannot_replace_the_primary_contrast(self):
        result = json.loads((moves.STUDY / "independent_moves_inventory.json").read_bytes())
        self.assertEqual(result["protocol_sha256"], moves.digest(moves.PROTOCOL))
        rows = result["train"]
        self.assertEqual(
            rows["participant_turns"], rows["eligible_turns"] + sum(rows["excluded_turns"].values())
        )
        self.assertEqual(rows["eligible_turns"], sum(rows["eligible_by_label"].values()))
        self.assertEqual(rows["primary_before_context_time_and_length_checks"]["pairs"], 0)
        matches = rows["literal_matches"]
        self.assertEqual(matches["accepted_vs_declined"]["reply"]["pairs"], 0)
        self.assertGreater(matches["accepted_vs_confirm_pos"]["reply"]["pairs"], 0)
        self.assertEqual(matches["accepted_vs_confirm_pos"]["reply_task_prompt"]["pairs"], 0)

    def test_only_listed_included_participants_with_media_and_complete_metadata(self):
        people = {f"{g}{i}" for g in "OY" for i in range(301, 323)}
        chooser = people | {"Y900"}
        roster = nxt(
            "".join(
                f'<participant nite:id="{p}" include="{int(p != "Y900")}"/>'
                for p in sorted(chooser | {"O900"})
            )
        )
        sessions = {f"match_woz_subj_{p}_A{i}" for p in chooser | {"O900"} for i in range(1, 10)}
        absent_file = "match_woz_subj_O301_A1"
        absent_media = "match_woz_subj_Y301_A2"

        class RosterOnly:
            def read(self, path):
                if path != "MATCHcorpus/corpusResources/participants.xml":
                    raise AssertionError("Read a transcript while assigning participants")
                return ET.tostring(roster)

            def namelist(self):
                return [
                    "MATCHcorpus/" + path for s in sessions - {absent_file} for path in moves.member_names(s)
                ]

        signals = {s + ".mix.wav" for s in sessions - {absent_media}}
        with patch.dict(
            moves.SPEC["split"],
            participant_split_sha256="511fe54b55990001dded1837d4bf1acd4667dfd842b50bbe26a23c88040f91d7",
        ):
            plan, stats = moves.blind_split(RosterOnly(), chooser, signals)
            self.assertEqual(plan, moves.blind_split(RosterOnly(), chooser, signals)[0])
            with self.assertRaises(ValueError):
                moves.partition((people - {"O301"}) | {"O999"})
        self.assertEqual(len(plan), 394)
        self.assertEqual(stats["excluded_sessions"], {"missing_signal": 1, "missing_annotation": 1})
        self.assertNotIn(absent_file, plan)
        self.assertNotIn(absent_media, plan)
        speakers = {s.split("_")[3]: p for s, p in plan.items()}
        self.assertEqual(speakers.keys(), people)
        self.assertEqual(Counter(speakers.values()), {"train": 24, "dev": 8, "test": 12})
        for s, p in plan.items():
            self.assertEqual(speakers[s.split("_")[3]], p)
        self.assertEqual(moves.digest(moves.manifest(plan)), stats["manifest_sha256"])

    def test_held_files_do_not_have_to_exist_for_the_inventory(self):
        session = "match_woz_subj_O999_A1"
        with fixture(session) as archive:
            summary = moves.inventory(archive, {session: "train", "absent_dev": "dev", "absent_test": "test"})
            turns, _ = moves.dialogue(archive, session, moves.ontology(archive))
        self.assertEqual(summary["eligible_by_label"]["accepted"], 1)
        self.assertEqual(sum(summary["eligible_by_label"].values()), 1)
        self.assertEqual(turns[0].literal, ("10:30",))
        self.assertEqual(turns[1].literal, ("yes",))
        self.assertEqual(turns[1].end - turns[1].start, 300)
        self.assertNotIn(session, str(summary))
        self.assertNotIn("10:30", str(summary))

    def test_duplicate_turn_does_not_inflate_counts(self):
        session = "match_woz_subj_O999_A1"
        with fixture(session, duplicate=True) as archive:
            summary = moves.inventory(archive, {session: "train"})
        self.assertEqual(summary["invalid_sessions"], {"InvalidLink": 1})
        self.assertEqual(summary["participant_turns"], 0)

    def test_source_drift_stops_before_parsing(self):
        with (
            patch.object(moves, "urlopen", return_value=io.BytesIO(b"changed")),
            self.assertRaisesRegex(ValueError, "Source changed"),
        ):
            moves.metadata(None)


class AnnotationTests(unittest.TestCase):
    def test_no_cross_file_or_reversed_references(self):
        for href in ["foreign#id(a)", "f#id(b)..id(a)", "f#id(a)..id(x)", "f#id(a)noise"]:
            with self.subTest(href=href), self.assertRaises(moves.InvalidLink):
                moves.children(nxt(f'<nite:child href="{href}"/>'), "f", {"a": 0, "b": 1})

    def test_no_lexical_or_dialogue_shortcuts(self):
        accept = moves.Act("accept_info_yes", "slot", "accept_slot_yes")
        decline = moves.Act("reject_info_no", "slot", "reject_slot_no")
        ask = moves.Act("suggest_implicit", "slot", "suggest_slot_implicit")
        self.assertEqual(moves.outcome(accept, ask), "accepted")
        self.assertEqual(moves.outcome(decline, ask), "declined")
        self.assertEqual(
            moves.outcome(accept, moves.Act("suggest_2", "slot", "suggest_slot_2")), "multiple_options"
        )
        for prior in (
            None,
            moves.Act("confirm_yes", "slot", "confirm_slot_yes"),
            moves.Act("suggest", "hp", "suggest_hp"),
            ask._replace(dialogue="suggest_slot"),
        ):
            self.assertEqual(moves.outcome(accept, prior), "other")
        for unknown in (
            accept._replace(dialogue="reject_slot"),
            moves.Act("accept_info_null", "slot", "accept_slot_null"),
        ):
            self.assertEqual(moves.outcome(unknown, ask), "other")
        for act in (
            moves.Act("confirm_pos", "hp", "confirm_hp_pos"),
            moves.Act("confirm_neg", "slot", "confirm_slot_neg"),
            moves.Act("request_info", "clarification", "request_clarification"),
            moves.Act("acknowledgement", "null", "acknowledgement"),
        ):
            self.assertEqual(moves.outcome(act, ask), act.speech)
            self.assertEqual(moves.outcome(act._replace(dialogue="other"), ask), "other")

    def test_mixed_act_turn_never_becomes_a_single_action(self):
        node = nxt('<nite:child href="session.P.segments.xml#id(s1)..id(s2)"/>')
        words = list(
            nxt('<w starttime="1.2" endtime="1.5">yes</w><w starttime="1.5" endtime="1.8">please</w>')
        )
        act = moves.Act("accept_info_yes", "slot", "accept_slot_yes")
        track = moves.Track(
            words,
            {"s1": 0, "s2": 1},
            [(0,), (1,)],
            {(0,): act, (1,): moves.Act("social", "polite", "social_polite")},
        )
        turn = moves.read_turn(node, "session", "P", track, set())
        self.assertIsNone(turn.act)
        self.assertEqual(turn.literal, ("yes", "please"))
        words[1].set("starttime", "1.499")
        self.assertEqual(moves.read_turn(node, "session", "P", track, set()).invalid, "invalid_time")
        words[1].attrib.pop("starttime")
        self.assertEqual(moves.read_turn(node, "session", "P", track, set()).invalid, "invalid_time")
        words[1].set("trunc", "true")
        self.assertEqual(moves.read_turn(node, "session", "P", track, set()).invalid, "nonlexical")

    def test_partial_turn_or_overlap_is_excluded(self):
        prompt = moves.Turn("W", None, ("ready",), 0, 500)
        reply = moves.Turn("P", moves.Act("acknowledgement", "null", "acknowledgement"), ("ok",), 500, 750)
        following = prompt._replace(start=750, end=1000)
        self.assertIsNone(moves.exclusion(reply, prompt, following))
        self.assertEqual(
            moves.exclusion(reply._replace(act=None), prompt, following), "not_one_annotated_act"
        )
        self.assertEqual(moves.exclusion(reply, prompt._replace(end=501), following), "overlap")
        self.assertEqual(moves.exclusion(reply, prompt, following._replace(start=749)), "overlap")
        self.assertEqual(
            moves.exclusion(reply, prompt, following._replace(invalid="invalid_time")),
            "uncertain_next_boundary",
        )

    def test_exact_no_reuse_and_confounds(self):
        positive = moves.Reply("P", "accepted", ("right",), "hp", ("doctor",), 210)
        negative = positive._replace(outcome="declined")
        contrast = ["accepted", "declined"]
        replies = [
            positive,
            negative,
            negative,
            negative._replace(participant="Q"),
            negative._replace(literal=("right", "then")),
        ]
        self.assertEqual(moves.pairs(replies, contrast), {"pairs": 1, "participants": 1})
        self.assertEqual(moves.pairs([positive, *replies[3:]], contrast)["pairs"], 0)
        for other in (negative._replace(prompt=("nurse",)), negative._replace(task="slot")):
            self.assertEqual(moves.pairs([positive, other], contrast, context=True)["pairs"], 0)
        self.assertEqual(
            moves.pairs([positive, negative._replace(duration=240)], contrast, duration=True)["pairs"], 0
        )
        self.assertEqual(
            moves.pairs([positive, negative._replace(duration=239)], contrast, duration=True)["pairs"], 1
        )


if __name__ == "__main__":
    unittest.main()
