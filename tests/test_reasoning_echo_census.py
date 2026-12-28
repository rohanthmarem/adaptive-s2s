import itertools
import json
import os
import random
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from scripts import reasoning_echo as echo
from scripts import reasoning_echo_census as c
from scripts import reasoning_echo_offline as job
from scripts.reasoning_styletalk_stage import enforce


def fake(key, line):
    item = dict(case_id=key, speak_A=line, topic="common synthetic topic", role_A=key + " guest",
                role_B=key + " host", spoken_info="mock-toned expressive voice", speaker_gender="shared attribute")
    for role, cue in zip(c.ROLES, ("mock-toned expressive voice", "plain", "other-toned expressive voice")):
        item[role + "_audio_info"] = {role + "_input_audio_file": key + "/" + role + ".wav",
                                      role + "_response_audio_file": key + "/reply-" + role + ".wav",
                                      "tts_prompt": cue}
        item[role + "_response"] = [role + " output number " + str(i) for i in range(5)]
    return item


def meta(token):
    return {"size": 7, "git_blob": echo.git_blob(token.encode())}


def inventory(source, entries):
    result = {}
    for row in entries:
        for role in c.ROLES:
            name = row[role + "_audio_info"][role + "_input_audio_file"]
            path = f"data_{source}/audio/{name}"
            result[path] = meta(path)
    return result


def prepare(humans, synthesis):
    docs = {"human": humans, "synthesis": synthesis}
    return docs, {s: inventory(s, data) for s, data in docs.items()}


def distance(left, right):
    scores = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        row = [i]
        for j, b in enumerate(right, 1):
            row.append(min(row[j - 1] + 1, scores[j] + 1, scores[j - 1] + (a != b)))
        scores = row
    return scores[-1]


class Similarity(unittest.TestCase):
    def test_nfc_casefold_words_and_numbers(self):
        self.assertEqual(c.words("CAFÉ, can't!"), c.words("cafe\u0301 CAN’T"))
        self.assertEqual(c.scrub(c.words("row twenty-first")), c.scrub(c.words("Row 21st")))
        self.assertEqual(c.scrub(c.words("platform 8")), c.scrub(c.words("Platform ninety-six")))
        self.assertNotEqual(c.words("row 1"), c.words("row 2"))
        self.assertEqual(c.words(None), ())

    def test_band_matches_full_edit_distance(self):
        tokens = [t for n in range(5) for t in itertools.product(("x", "y"), repeat=n)]
        for left, right in itertools.product(tokens, repeat=2):
            oracle = distance(left, right)
            for limit in range(4):
                self.assertEqual(c.within(left, right, limit), oracle <= limit)

    def test_index_is_complete_against_independent_all_pairs(self):
        rng = random.Random(1)
        strings = {tuple(rng.choices("abcde", k=rng.randint(1, 14))) for _ in range(70)}
        strings.update({tuple("abb"), tuple("bb"), tuple("ba"), tuple("a" * 13), tuple("a" * 11)})
        expected = set()
        for left, right in itertools.combinations(strings, 2):
            longest = max(len(left), len(right))
            if longest >= 3 and distance(left, right) <= max(1, longest // 5):
                expected.add(frozenset((left, right)))
        pairs = list(c.neighbors(strings))
        self.assertEqual(len(pairs), len(expected))
        self.assertEqual({frozenset(x) for x in pairs}, expected)


class Linkage(unittest.TestCase):
    def test_multihop_protection_and_role_sensitivity(self):
        seed = fake("seed", "draft was accepted")
        first = fake("violet", "wind travels west slowly")
        first["case_id"] = seed["case_id"]
        second = fake("iris", "wind travels east slowly")
        third = fake("daisy", "bikes reach the summit")
        fourth = fake("willow", "open your bag")
        fourth["role_A"], fourth["role_B"] = third["role_B"], third["role_A"]
        fifth = fake("tulip", "dark clouds gather")
        fifth["role_A"] = fourth["role_A"]
        last = fake("moss", "send new socks")
        docs, trees = prepare([seed], [first, second, third, fourth, fifth, last])
        tree = trees["synthesis"]
        tree["data_synthesis/audio/daisy/neutral.wav"] = tree["data_synthesis/audio/iris/target.wav"]
        report = c.report(docs, trees)
        graph = report["overlap"]
        self.assertEqual(graph["script_or_input"]["direct_synthesis_rows"], 1)
        self.assertEqual(graph["script_or_input"]["additional_transitive_rows"], 2)
        self.assertEqual(graph["scenario_or_role_pair"]["unlinked_rows"], 2)
        self.assertEqual(graph["any_recurring_role"]["unlinked_rows"], 1)
        self.assertEqual(graph["topic_sensitivity"]["unlinked_rows"], 0)
        self.assertEqual(graph["human_case_but_no_exact_words"], 1)
        self.assertEqual(report["coverage"]["unlinked_any_recurring_role"]["all"]["scripts"], 1)
        docs["synthesis"].reverse()
        self.assertEqual(c.report(docs, trees), report)

    def test_exclude_before_filtering_bad_human_roles(self):
        held = fake("red", "meet near six")
        sibling = fake("blue", "meet near 23")
        scene = fake("green", "weather ruined everything")
        held["scenario_id"] = scene["scenario_id"] = "undisclosed"
        docs, trees = prepare([held], [sibling, scene])
        del held["neutral_audio_info"]
        report = c.report(docs, trees)
        self.assertEqual(report["overlap"]["direct_synthesis_rows_per_key"]["numbers"], 1)
        self.assertEqual(report["overlap"]["any_recurring_role"]["unlinked_rows"], 0)
        self.assertEqual(report["coverage"]["human"]["all"]["target_neutral"]["script_candidates"], 0)
        self.assertEqual(report["coverage"]["human"]["all"]["target_alternative"]["script_candidates"], 1)

    def test_path_or_payload_protects_independent_of_metadata(self):
        held = fake("pine", "bring coffee back")
        path = fake("elm", "the museum closed")
        content = fake("oak", "keep this card")
        path["alternative_audio_info"]["alternative_input_audio_file"] = "pine/neutral.wav"
        docs, trees = prepare([held], [path, content])
        for s, p in [("human", "pine/target.wav"), ("synthesis", "oak/alternative.wav")]:
            trees[s][f"data_{s}/audio/" + p]["lfs_sha256"] = "c" * 64
        report = c.report(docs, trees)
        keys = report["overlap"]["direct_synthesis_rows_per_key"]
        self.assertEqual((keys["object"], keys["relative_path"]), (1, 1))
        self.assertEqual(report["overlap"]["script_or_input"]["unlinked_rows"], 0)
        self.assertEqual(report["coverage"]["human"]["all"]["triple"]["globally_unreused_objects"], 0)

    def test_case_duplicates_and_conflicts_stay_quarantined(self):
        h = fake("pine", "same script")
        a = fake("elm", "same script")
        b = fake("ash", "same script")
        a["case_id"] = b["case_id"] = h["case_id"]
        u = fake("maple", "one unknown claim")
        v = fake("oak", "different unrelated speech")
        v["case_id"] = u["case_id"]
        docs, trees = prepare([h], [a, b, u, v])
        report = c.report(docs, trees)["overlap"]
        self.assertEqual(report["human_exact_case_and_words_multiple_matches"], 1)
        self.assertEqual(report["synthesis_case_nonunique_within_source"], 4)
        self.assertEqual(report["synthesis_case_conflicting_words"], 2)
        self.assertEqual(report["any_recurring_role"]["additional_unresolved_rows"], 2)

    def test_cross_source_exact_match_not_two_training_rows(self):
        h = fake("amber", "I’m back")
        s = fake("amber", "IM BACK!")
        graph = c.report(*prepare([h], [s]))["overlap"]
        self.assertEqual(graph["human_exact_case_and_words_one_synthesis_match"], 1)
        self.assertEqual(graph["of_one_match_same_target_annotation"], 1)
        self.assertEqual(graph["script_or_input"]["unlinked_rows"], 0)

    def test_protect_shared_response_and_script_as_response(self):
        held = fake("mint", "look at this synthetic reply")
        rows = [fake("jade", "cold fog"), fake("lilac", "birds flew home"), fake("lime", "check in online")]
        for row in rows:
            for role in c.ROLES:
                row[role + "_response"] = [row["case_id"] + " " + x for x in row[role + "_response"]]
        rows[0]["target_response"][0] = held["alternative_response"][2]
        rows[1]["alternative_response"][1] = held["speak_A"]
        graph = c.report(*prepare([held], rows))["overlap"]
        self.assertEqual(graph["any_recurring_role"]["unlinked_rows"], 3)
        self.assertEqual(graph["response_isolated"]["unlinked_rows"], 1)
        self.assertEqual(graph["topic_sensitivity"]["unlinked_rows"], 0)

    def test_unknown_identifiers_do_not_coalesce_or_qualify(self):
        rows = [fake("shell", "another sentence"), fake("spoon", "lost something")]
        rows[0]["case_id"] = ""
        rows[1]["role_B"] = None
        graph = c.report(*prepare([fake("ocean", "start walking")], rows))["overlap"]
        self.assertEqual(graph["synthesis_missing_key"], 2)
        self.assertEqual(graph["script_or_input"]["human_connected_synthesis_rows"], 0)
        self.assertEqual(graph["script_or_input"]["additional_unresolved_rows"], 2)


class Evidence(unittest.TestCase):
    def setUp(self):
        self.item = fake("cobalt", "private synthetic phrase")
        self.docs, self.trees = prepare([self.item], [])
        self.tree = self.trees["human"]

    def panel(self, arm="triple"):
        return c.report(self.docs, self.trees)["coverage"]["human"]["all"][arm]

    def test_same_script_gender_and_prompts_do_not_verify_reader(self):
        self.item["speaker_id"] = "root only"
        report = c.report(self.docs, self.trees)
        arm = report["coverage"]["human"]["target_emotion_pattern"]["triple"]
        self.assertEqual(arm["script_candidates"], 1)
        self.assertEqual(arm["alternative_tone_explicitly_different"], 1)
        self.assertEqual(arm["distinct_requests_and_disjoint_references"], 1)
        self.assertEqual(arm["same_words_declared_separately_per_role"], 0)
        self.assertEqual(arm["missing_or_ambiguous_reader"], 1)
        self.assertEqual(arm["matching_reader_fields"], 0)
        self.assertFalse(report["reader_holdout_established"])
        self.assertEqual(report["assigned_to_training"], 0)

    def test_conflicting_and_same_declared_reader_are_separate(self):
        for role in c.ROLES:
            self.item[role + "_audio_info"].update(speaker_id="reader", transcript=self.item["speak_A"])
        arm = self.panel()
        self.assertEqual(arm["matching_reader_fields"], 1)
        self.assertEqual(arm["same_words_declared_separately_per_role"], 1)
        self.assertEqual(arm["same_reader_verified"], 0)
        self.item["neutral_audio_info"]["speaker_id"] = "someone else"
        self.assertEqual(self.panel()["reader_fields_disagree"], 1)
        self.item["neutral_audio_info"]["reader_id"] = "conflicting"
        self.assertEqual(self.panel()["missing_or_ambiguous_reader"], 1)
        self.item["alternative_audio_info"]["transcript"] = "new words"
        self.assertEqual(self.panel()["contradicted_by_role_transcript"], 1)
        self.assertEqual(self.panel()["script_candidates"], 0)

    def test_role_name_does_not_imply_a_cue(self):
        self.item["alternative_audio_info"]["tts_prompt"] = "a different request"
        self.assertEqual(self.panel()["alternative_tone_explicitly_different"], 0)
        self.assertEqual(self.panel()["different_request_strings_all_roles"], 1)
        self.item["alternative_audio_info"]["tts_prompt"] = self.item["target_audio_info"]["tts_prompt"]
        self.assertEqual(self.panel()["alternative_tone_explicitly_different"], 0)
        self.assertEqual(self.panel()["different_request_strings_all_roles"], 0)
        self.item["spoken_info"] = "other category"
        report = c.report(self.docs, self.trees)
        self.assertEqual(report["coverage"]["human"]["target_emotion_pattern"]["triple"]["script_candidates"], 0)

    def test_distinct_reader_ids_and_conflicting_transcript_aliases(self):
        self.item["target_audio_info"]["speaker_id"] = "Demo"
        self.item["neutral_audio_info"]["speaker_id"] = "demo"
        self.assertEqual(self.panel("target_neutral")["reader_fields_disagree"], 1)
        self.item["target_audio_info"]["speaker_id"] = 4
        self.item["neutral_audio_info"]["speaker_id"] = "4"
        self.assertEqual(self.panel("target_neutral")["reader_fields_disagree"], 1)
        self.item["target_audio_info"].update(transcript=self.item["speak_A"], input_transcript="other content")
        self.assertEqual(self.panel()["script_candidates"], 0)

    def test_reference_shape_overlap_and_missing(self):
        self.item["target_response"] = "single"
        arm = self.panel()
        self.assertEqual(arm["script_candidates"], 1)
        self.assertEqual(arm["five_distinct_reference_texts_per_role"], 0)
        self.item["target_response"] = list(self.item["neutral_response"])
        arm = self.panel()
        self.assertEqual(arm["five_distinct_reference_texts_per_role"], 1)
        self.assertEqual(arm["any_shared_normalized_reference"], 1)
        self.assertEqual(arm["five_distinct_and_disjoint_per_role"], 0)
        self.assertEqual(c.references(["same"] * 5)[0], "duplicate")
        self.assertEqual(c.references(None)[0], "missing")

    def test_missing_zero_invalid_unlisted_and_response_collision(self):
        neutral = self.item["neutral_audio_info"]
        name = "neutral_input_audio_file"
        for path, expected in [(None, "absent"), ("../role", "malformed"), ("missing.wav", "unlisted"),
                               ("x//y", "malformed"), ("/absolute", "malformed"), ("x%2fy", "malformed")]:
            neutral[name] = path
            report = c.report(self.docs, self.trees)
            self.assertEqual(report["sources"]["human"]["roles"]["neutral"]["input_counts"], {expected: 1})
            self.assertEqual(self.panel()["script_candidates"], 0)
        neutral[name] = "cobalt/neutral.wav"
        self.tree["data_human/audio/cobalt/neutral.wav"]["size"] = 0
        self.assertEqual(self.panel()["positive_size_all_roles"], 0)
        self.tree["data_human/audio/cobalt/neutral.wav"]["size"] = 8
        neutral["neutral_response_audio_file"] = neutral[name]
        self.assertEqual(self.panel()["globally_unreused_objects"], 0)
        self.assertEqual(self.panel("target_alternative")["script_candidates"], 1)
        neutral[name] = "cobalt/target.wav"
        self.assertEqual(self.panel()["distinct_objects_within_row"], 0)

    def test_exact_inventory_and_redaction(self):
        withheld = ["cobalt", "private synthetic phrase", "common synthetic topic", "mock-toned", "neutral.wav",
                    "output number", "shared attribute", "leaking", "private hidden payload"]
        self.item["leaking"] = "private hidden payload"
        self.tree["data_human/audio/extra.wav"] = meta("extra")
        report = c.report(self.docs, self.trees)
        human = report["sources"]["human"]
        self.assertEqual((human["inventory_entries"], human["positive_input_slots"], human["unreferenced_paths"]),
                         (4, 3, 1))
        raw = json.dumps(report)
        for value in withheld + [item["git_blob"] for item in self.tree.values()]:
            self.assertNotIn(value, raw)

    def test_numeric_leaves_and_hidden_identity_fields(self):
        self.item["speaker_alias_private"] = "synthetic"
        report = c.report(self.docs, self.trees)
        self.assertEqual(report["identity_schema"]["human"]["other_identity_like_key_occurrences"], 1)
        self.assertNotIn("speaker_alias_private", json.dumps(report))
        for forbidden in [{"key": ["text"]}, {"key": "text"}, {"key": -1}, {"value.txt": 1}]:
            with self.assertRaises(echo.Stop):
                c.validate_aggregate(forbidden)


class Isolation(unittest.TestCase):
    def test_audit_refuses_files_network_process_and_writes(self):
        allowed = Path("/fake/file")
        guard = job.restrict([allowed])
        guard("open", (str(allowed), "r", os.O_RDONLY))
        for event, args in (("open", ("other", "rb", os.O_RDONLY)), ("open", (allowed, "w", os.O_RDWR)),
                            ("socket.connect", ()), ("os.system", ()), ("subprocess.Popen", ()),
                            ("os.scandir", ()), ("os.mkdir", ())):
            with self.assertRaises(echo.Stop):
                guard(event, args)

    def test_wall_and_all_live_floors(self):
        start, end = [datetime.fromisoformat(t).timestamp() for t in job.WINDOW]
        job.check_time(start)
        job.check_time(end - 63)
        for stamp in [start - 1, end - 62, end]:
            with self.assertRaisesRegex(echo.Stop, "window"):
                job.check_time(stamp)
        for launch in [False, True]:
            base = [9, 1, 0, 0, 250]
            enforce(job.LIMITS, start, launch, *base)
            for index, value in enumerate([8.99, 2, 0.01, 1, 250.01]):
                trial = base.copy()
                trial[index] = value
                with self.assertRaises(ValueError):
                    enforce(job.LIMITS, start, launch, *trial)

    def test_unattended_or_unpinned_job_refused(self):
        with patch.dict(os.environ, {"ECHO_OFFLINE_PARENT": "0"}):
            with self.assertRaisesRegex(echo.Stop, "supervisor"):
                job.worker("0" * 40)
        with self.assertRaisesRegex(echo.Stop, "protocol"):
            job.validate_plan("0" * 40)

    def test_cache_chain_and_digest_recheck(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(echo.COUNTS, {"human": 1, "synthesis": 1}):
            root = Path(tmp).resolve()
            prior, listing = root / "prior", root / "listing"
            prior.mkdir()
            listing.mkdir()
            paths = job.inputs(prior, listing)
            original, current = {"ok": False}, {"ok": True, "sources": {}}
            docs, trees = prepare([fake("left", "fiction")], [fake("right", "story")])
            for name, rows in docs.items():
                raw = json.dumps(rows).encode()
                digest = echo.save(paths[name], raw)
                summary = {"count": 1, "size": len(raw), "sha256": digest, "git_blob": echo.git_blob(raw)}
                tree_digest = echo.save(paths[name + "_tree"], trees[name])
                summary["inventory"] = {"sha256": tree_digest, "files": len(trees[name])}
                current["sources"][name] = summary | echo.read_schema(rows)
            echo.save(paths["first"], original)
            echo.save(paths["second"], current)
            self.assertEqual(job.read_cache(paths, current, original), (docs, trees))
            with self.assertRaisesRegex(echo.Stop, "chain"):
                job.read_cache(paths, current, {"ok": True})
            paths["human_tree"].write_bytes(b"{}")
            with self.assertRaisesRegex(echo.Stop, "inventory_digest"):
                job.read_cache(paths, current, original)
