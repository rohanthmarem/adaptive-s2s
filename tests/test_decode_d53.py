import importlib.util
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from scripts import decode_d51, decode_d53
from scripts.decode_d51 import digest
from scripts.decode_d51.guard import pressure_ok
from scripts.decode_d51.score import read_ort
from scripts.decode_d53 import configuration, decision, mode
from scripts.decode_d53.build import OBJECT, commands, verify_copy, verify_proof
from scripts.decode_d53.hooks import HEADER, SITE, attach, extend
from scripts.decode_d53.score import summarize
from scripts.decode_d53.worker import clock_lines, observer, options


SPEC = importlib.util.spec_from_file_location("stub_d51", "tests/test_decode_d51.py")
FIXTURE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FIXTURE)
MS = 10**6
BINARY = FIXTURE.BINARY
PLAIN = configuration("staged")
PARK = configuration("parked_staged")


def later(*failed):
    checks = {arm: {"failed": [], "identity": True} for arm in ("wheel", "rebuilt", "parked", "staged")}
    checks["staged"].update(failed=list(failed), identity="identity" not in failed)
    return {"study": "D52", "exposed_inputs": 4, "asr_only": True, "promotion": False,
            "qualified": not failed, "comparisons": checks}


def time_pair(start, duration):
    return struct.pack("<ff", start, duration).hex()


def evidence(trace, active):
    rows = [53, int(active), 1, 1, trace["samples"], 1]
    p = emitted = 0
    for index, update in enumerate(trace["updates"]):
        received, final = update["received"], update["stop"]
        vad = received // 512 * 512
        update["line_clock"] = [[0, time_pair(0, vad / 16000)]]
        if vad <= p:
            continue
        c = vad // 1280 * 1280
        f = c // 1280 * 4
        stable = f if final else max(f - 5, 0)
        eligible = active and not final and received % (26 * 1280) == 13 * 1280
        data = [index + 1, received, vad, p, c, int(final), int(index == 0), f * 4, f,
                emitted, emitted, emitted, 1, 5, max(0, emitted - 16), stable - emitted,
                stable, stable, stable, 1, 500000, 1, 1]
        if eligible:
            rows.extend([1, index + 1, c, c, *data[3:]])
        rows.extend([3 if eligible else 2, *data])
        p, emitted = c, stable
    return rows


def late(trace, index, duration):
    calls = trace["lane"]["calls"]
    calls[index][2] = calls[index][1] + duration
    delay = max(0, calls[index][2] - calls[index + 1][1])
    calls[index + 1][1] += delay
    calls[index + 1][2] += delay


def panel(plan=PLAIN):
    records = []
    for i, (arm, *indices) in enumerate(plan["qualification"]["workers"]):
        native, choice, expected = mode(plan, arm)
        runs = []
        for j in indices:
            trace = FIXTURE.simulated(plan["qualification"]["ordered"][j], native)
            trace.update(variant=arm, frontend=expected)
            rows = evidence(trace, arm == "early")
            if native != "wheel":
                trace["preview"] = rows
            if native == "staged" and arm != "early":
                for k in range(12, len(trace["blocks"]) - 1, 26):
                    late(trace, k, 87 * MS)
                trace["turn_cpu"] = (2060 if choice == "park" else 2110) * MS
            runs.append(trace)
        binary = {"library": BINARY["stock" if native == "wheel" else "library"], "ort": read_ort(plan)}
        records.append(dict(index=i, arm=arm, binary=binary, status="complete", threads=1, runs=runs,
                            cpu_ns=sum(r["turn_cpu"] for r in runs) + 500 * MS, import_ns=100,
                            wall_ns=20_000 * MS, peak_bytes=500))
    return records


def trial(workers, arm="early"):
    return next(w for w in workers if w["arm"] == arm)["runs"][0]


def screen(workers, plan=PLAIN):
    return summarize(plan, workers, BINARY)


class Controls(unittest.TestCase):
    def test_resolution_does_not_open_mixed_manifest(self):
        real = Path.open

        def filtered(path, *args, **kwargs):
            self.assertNotEqual(path.absolute(), decode_d51.PANELS.absolute())
            return real(path, *args, **kwargs)

        with patch.object(Path, "open", filtered):
            current = decode_d53.registration()
        self.assertEqual(current["reference"], "wheel")
        self.assertEqual(current["branch"]["matched"], "staged")
        self.assertEqual(current["qualification"]["arms"], ["wheel", "rebuilt", "staged", "early"])

    def test_observer_is_isolated(self):
        from scripts.decode_d51 import observe

        before = (observe.Observed, observe.API)
        local = observer()
        self.assertEqual(local.API, decode_d53.API)
        self.assertIsNot(local.Observed, before[0])
        self.assertEqual((observe.Observed, observe.API), before)

    def test_selection(self):
        self.assertEqual(decision(later()), ("parked_staged", "parked_staged", "qualified"))
        self.assertEqual(decision(later("misses", "paired")), ("wheel", "parked_staged", "rejected_diagnostic"))
        for gate in ("turn_cpu", "identity", "worst", "worst_eof", "foreground"):
            self.assertEqual(decision(later(gate)), ("wheel", "staged", "rejected_diagnostic"))
        self.assertEqual(decision(None, terminal=True), ("wheel", "staged", "rejected_diagnostic"))

    def test_incomplete_or_inconsistent_evidence_holds(self):
        missing = later()
        del missing["comparisons"]["wheel"]
        for response in (None, missing, later() | {"qualified": False}, later("identity") | {"qualified": True},
                         later() | {"promotion": True}, later("unknown")):
            with self.assertRaises(ValueError):
                decision(response)

    def test_balanced_slots_and_caps(self):
        for plan, n, seconds in ((PLAIN, 4, 180), (PARK, 6, 255)):
            q = plan["qualification"]
            self.assertEqual(q["ordered"], FIXTURE.DEV["ordered"])
            self.assertEqual(len(q["arms"]), n)
            self.assertEqual(q["workers"], [[a, 0, 1] for a in q["arms"]] + [[a, 2, 3] for a in reversed(q["arms"])])
            self.assertEqual(plan["limits"]["asr"], {"mib": 2560, "seconds": seconds})
            self.assertEqual(plan["limits"]["build"], {"mib": 2048, "seconds": 90})

    def test_pressure_and_swap_floors(self):
        l = PARK["limits"]
        base, initial = dict(ram=5810, diskpages=2810, out=42), [2, 810, 1]
        self.assertTrue(pressure_ok(l, 2560, base, initial, base, initial, True))
        for delta in ({"out": 43}, {"ram": 5809}, {"diskpages": 2809}):
            self.assertFalse(pressure_ok(l, 2560, base, initial, base | delta, initial, True))
        for now in ([3, 810, 1], [2, 809, 1], [2, 810, 2]):
            self.assertFalse(pressure_ok(l, 2560, base, initial, base, now, False))

    def test_no_extra_options_in_controls(self):
        self.assertEqual(options(PLAIN, "wheel", {}), {})
        self.assertEqual(options(PLAIN, "early", {}), {"D53_EARLY": "1"})
        self.assertEqual(options(PARK, "early", {}), {"D53_EARLY": "1", "D52_FRONTEND": "park"})
        self.assertEqual(options(PARK, "staged", {}), {"D53_EARLY": "0", "D52_FRONTEND": "stock"})
        self.assertEqual(options(PARK, "parked_staged", {}), {"D53_EARLY": "0", "D52_FRONTEND": "park"})
        for key in ("D53_EARLY", "D52_FRONTEND", "MOONSHINE_ORT_SINGLE_THREAD"):
            with self.assertRaises(ValueError):
                options(PARK, "wheel", {key: ""})
        with self.assertRaises(ValueError):
            mode(PLAIN, "parked")

    def test_patch_is_unique_and_preserves_decoder_body(self):
        source = "\n".join(left for left, _ in SITE) + "\nTOKEN_BOUNDARY"
        edited = attach(source)
        self.assertTrue(edited.endswith("TOKEN_BOUNDARY"))
        self.assertEqual(edited.count(".prepare("), 1)
        self.assertEqual(edited.count(".encode("), 1)
        self.assertIn("d53_read", edited)
        for before, _ in SITE:
            for extra in ("", before + "\n" + before):
                with self.assertRaises(ValueError):
                    attach(source.replace(before, extra))
        stage = Path("scripts/decode_d51/stage.hpp").read_text()
        self.assertIn("ahead_state()", extend(stage))
        for before, _ in HEADER:
            with self.assertRaises(ValueError):
                extend(stage.replace(before, ""))

    def test_link_and_copy_identity(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            parent, proof = root / "parent", root / "proof"
            parent.write_bytes(b"source")
            proof.write_bytes(parent.read_bytes())
            pin = digest(parent)
            verify_copy(parent, proof, pin)
            verify_proof(proof, pin)
            proof.write_bytes(b"other")
            with self.assertRaises(ValueError):
                verify_proof(proof, pin)
            with self.assertRaises(ValueError):
                verify_copy(parent, proof, pin)
            proof.unlink()
            proof.symlink_to(parent)
            with self.assertRaises(ValueError):
                verify_copy(parent, proof, pin)

    def test_relink_preserves_order_and_performs_no_other_compile(self):
        proof, sign, compile_one, candidate, sign_again = commands()
        self.assertEqual(sign, sign_again)
        self.assertEqual(sign[:4], ["/usr/bin/codesign", "--force", "--sign", "-"])
        self.assertEqual(compile_one[-2], "-c")
        self.assertTrue(compile_one[-1].endswith("/unit/transcriber.cpp"))
        self.assertEqual(len(proof), len(candidate))
        changed = [(a, b) for a, b in zip(proof, candidate, strict=True) if a != b]
        self.assertEqual(changed, [(OBJECT, compile_one[compile_one.index("-o") + 1])])

    def test_relative_line_identity_and_real_duration(self):
        lines = [SimpleNamespace(line_id=812, start_time=0, duration=1.024)]
        seen = {}
        self.assertEqual(clock_lines(lines, seen), [[0, time_pair(0, 1.024)]])
        lines[0].line_id = 813
        self.assertEqual(clock_lines(lines, seen)[0][0], 1)
        self.assertEqual(clock_lines(lines, {})[0][0], 0)


class Scoring(unittest.TestCase):
    def test_all_arms_and_disjoint_counts(self):
        for plan in (PLAIN, PARK):
            report = screen(panel(plan), plan)
            self.assertTrue(report["qualified"])
            self.assertEqual(set(report["pairs"]), set(plan["qualification"]["arms"]) - {"early"})
            trial_row = report["aggregate"]["early"]
            self.assertEqual((trial_row["deadlines"], trial_row["packets"]), (392, 396))
            self.assertEqual([trial_row["groups"][g]["n"] for g in ("eligible", "anterior", "other")], [15, 15, 362])
            self.assertEqual(trial_row["events"], dict(private=15, committed=15, discarded=0, additional_encodes=0))
            self.assertEqual(trial_row["workers_cpu_ns"], 9000 * MS)
            self.assertEqual(report["exposed_inputs"], 4)
            self.assertFalse(report["promotion"])

    def test_late_work_cannot_be_hidden_on_previous_packet(self):
        rows = panel()
        late(trial(rows), 11, 80 * MS + 500)
        report = screen(rows)
        self.assertFalse(report["qualified"])
        self.assertLess(report["aggregate"]["early"]["misses"], report["aggregate"]["staged"]["misses"])
        self.assertFalse(report["pairs"]["staged"]["gates"]["anterior"])

    def test_displaced_stall_and_short_last_interval(self):
        for i in (9, -2):
            rows = panel()
            trace = trial(rows)
            arrival = trace["blocks"][i + 1][0]
            late(trace, i, arrival - trace["lane"]["calls"][i][1] + 1)
            report = screen(rows)
            self.assertFalse(report["pairs"]["staged"]["gates"]["other"])
            self.assertEqual(report["aggregate"]["early"]["groups"]["other"]["excess_ns"], 1)

    def test_equal_deadlines_are_not_missed(self):
        rows = panel()
        trace = trial(rows)
        late(trace, 11, trace["blocks"][12][0] - trace["lane"]["calls"][11][1])
        self.assertTrue(screen(rows)["qualified"])

    def test_foreground_cost_and_either_clock(self):
        rows = panel()
        trace = trial(rows)
        trace["blocks"][10][2] = trace["blocks"][11][0] + 1
        row = screen(rows)
        self.assertFalse(row["pairs"]["staged"]["gates"]["foreground"])
        self.assertEqual(row["aggregate"]["early"]["either_misses"], 1)

    def test_total_cpu_and_worker_cpu_have_distinct_vetoes(self):
        for key in ("turn_cpu", "workers_cpu"):
            rows = panel()
            worker = next(w for w in rows if w["arm"] == "early")
            if key == "turn_cpu":
                worker["runs"][0]["turn_cpu"] += 480 * MS
            else:
                worker["cpu_ns"] += 480 * MS
            report = screen(rows)
            self.assertFalse(report["qualified"])
            self.assertFalse(report["pairs"]["staged"]["gates"][key])
            self.assertTrue(report["pairs"]["rebuilt"]["gates"][key])

    def test_parked_absolute_and_staged_direct_controls(self):
        for arm in ("parked", "rebuilt", "wheel", "staged"):
            rows = panel(PARK)
            trial(rows, arm)["turn_cpu"] = 500 * MS
            report = screen(rows, PARK)
            self.assertFalse(report["pairs"][arm]["gates"]["turn_cpu"])
            self.assertFalse(report["qualified"])

    def test_endpoint_veto(self):
        rows = panel()
        record = trial(rows)
        for name in ("recognized", "closed"):
            record[name] += 26 * MS
        for i in (0, 1):
            record["lane"]["stages"]["close"][i] += 26 * MS
        result = screen(rows)
        self.assertFalse(result["pairs"]["staged"]["gates"]["worst_eof"])
        self.assertTrue(result["pairs"]["staged"]["gates"]["median_eof"])

    def test_mismatch_retains_denominator_and_cpu(self):
        for kind in ("text", "words", "clock", "stop", "partial", "alignment"):
            rows = panel()
            t = trial(rows)
            if kind == "text":
                t["text"] = "a" * 64
            elif kind == "words":
                t["words"] = t["lane"]["words_sha256"] = "4" * 64
            elif kind == "clock":
                t["updates"][0]["line_clock"][0][1] = time_pair(0, .96)
            elif kind == "alignment":
                t["error"] = "alignment_extent"
            else:
                t["updates"][-1 if kind == "stop" else 0]["lines"][0][0] = "8" * 64
            result = screen(rows)
            self.assertFalse(result["qualified"])
            self.assertFalse(result["pairs"]["staged"]["gates"]["identity"])
            self.assertEqual(result["aggregate"]["early"]["deadlines"], 392)
            self.assertEqual(result["aggregate"]["early"]["turn_cpu_ns"], 8000 * MS)

    def test_nonuse_is_a_negative(self):
        rows = panel()
        trace = trial(rows)
        log = trace["preview"]
        log[6 + 24] = 2
        del log[6:30]
        report = screen(rows)
        self.assertFalse(report["qualified"])
        self.assertEqual(report["aggregate"]["early"]["events"]["committed"], 14)

    def test_discard_keeps_both_encoder_calls(self):
        rows = panel()
        log = trial(rows)["preview"]
        log[30] = 2
        log[30:30] = [4, *log[7:30]]
        report = screen(rows)
        self.assertFalse(report["qualified"])
        self.assertFalse(report["substitution"])
        self.assertEqual(report["aggregate"]["early"]["events"],
                         dict(private=15, committed=14, discarded=1, additional_encodes=1))

    def test_no_matched_misses_is_inconclusive(self):
        rows = panel()
        for worker in rows:
            if worker["arm"] == "staged":
                for trace in worker["runs"]:
                    for call in trace["lane"]["calls"]:
                        call[2] = min(call[2], call[1] + 65 * MS)
        report = screen(rows)
        self.assertFalse(report["qualified"])
        self.assertTrue(report["inconclusive"])

    def test_malformed_generation_and_line_clock(self):
        for index in range(6):
            rows = panel()
            trial(rows)["preview"][index] += 1
            with self.assertRaises(ValueError):
                screen(rows)
        rows = panel()
        trial(rows)["updates"][0]["line_clock"][0][1] = time_pair(0, float("nan"))
        with self.assertRaises(ValueError):
            screen(rows)

    def test_out_of_order_and_future_evidence_rejected(self):
        for index in (0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 22, 23):
            rows = panel()
            trace = trial(rows)
            trace["preview"][6 + index] += 1
            with self.assertRaises(ValueError, msg=str(index)):
                screen(rows)

    def test_prepare_receipt_requires_prior_owner_budget(self):
        rows = panel()
        trial(rows)["preview"][6 + 21] = 90 * MS
        with self.assertRaises(ValueError):
            screen(rows)

    def test_bad_identity_and_missing_work(self):
        for tag in ("binary", "owner", "variant", "wrong_option", "missing", "prefix", "clock"):
            rows = panel()
            t = trial(rows)
            if tag == "binary":
                rows[1]["binary"]["library"] = BINARY["stock"]
            elif tag == "owner":
                t["lane"]["joined"] = False
            elif tag == "variant":
                t["variant"] = "rebuilt"
            elif tag == "wrong_option":
                t["frontend"] = 2
            elif tag == "missing":
                rows.pop()
            elif tag == "prefix":
                t["pcm"] = t["lane"]["pcm_sha256"] = "b" * 64
            else:
                t["updates"][0]["line_clock"] = []
            with self.assertRaises(ValueError, msg=tag):
                screen(rows)
