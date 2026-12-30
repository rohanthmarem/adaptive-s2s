import base64
import io
import json
import subprocess
import unittest
from contextlib import contextmanager, nullcontext, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from inkling_duplex.sentence_preview import GAP, STOPS, OnsetKokoro, OnsetSession, Revocation
from inkling_duplex.turn_encoder import TurnEncoder
from scripts import decode_d45 as cli
from scripts import decode_d45_delivery as delivery
from scripts import decode_d45_stage as stages
from scripts import v6_attention_reply as app
from scripts import v6_call as calls
from scripts.v6_tone_generate import TokenEvent


TRANSCRIPT = "  Where is the map?  "
ANSWER = "Time to go. Bring the map."
IDS = (1, 2, 3, 4, STOPS[0])
PROMPT = [12, 13]
WAVE = np.full(2567, 0.25, np.float32)
LOGITS = np.eye(8, dtype=np.float32)[[5]]


def chunk(text):
    return np.array([0, len(text) / 100, -0.25], np.float32)


PCM = np.concatenate((chunk("Time to go."), np.zeros(GAP, np.float32), chunk("Bring the map.")))
EXPECTED = {
    "input_pcm_sha256": app.pcm_sha256(WAVE), "input_samples": len(WAVE),
    "prompt_sha256": delivery._ids(PROMPT), "prompt_tokens": 2,
    "speech_sha256": app.pcm_sha256(LOGITS), "code": 2,
    "token_sha256": delivery._ids(IDS), "generated_count": len(IDS),
    "status": "candidate", "limited": False, "incomplete": False,
    "pcm_sha256": app.pcm_sha256(PCM), "samples": len(PCM), "rate": 24000,
}
APPROVED = EXPECTED | {"asr_sha256": delivery.digest(TRANSCRIPT)} | delivery.identity(ANSWER)


class Vocabulary:
    all_special_ids = (*STOPS, 999)

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        if skip_special_tokens or clean_up_tokenization_spaces:
            raise AssertionError("Changed decoding options")
        pieces = {1: "Time", 2: " to go.", 3: " Bring", 4: " the map.", 5: " the map.", 6: " <think>"}
        return "".join(pieces[i] for i in ids)


class Generator:
    def __init__(self, ids=IDS, before_stop=None):
        self.ids = ids
        self.before_stop = before_stop
        self.closed = 0
        self.invalidated = False

    def invalidate(self):
        self.invalidated = True

    @contextmanager
    def stream(self, prompt, code, stops, cap):
        if (prompt, code, stops, cap) != (PROMPT, 2, STOPS, 192):
            raise AssertionError("Changed P40 generation")
        try:
            yield self.events()
        finally:
            self.closed += 1

    def events(self):
        for i, token in enumerate(self.ids):
            stop = token in STOPS
            if stop and self.before_stop:
                self.before_stop()
            yield TokenEvent(token, i, stop, "stop" if stop else None, 0.1, 0.2, 0.15, 0.01)


class Voice(OnsetKokoro):
    def __init__(self, *, cpu_bundle=None, cpu_threads=1):
        self._load_lock = Lock()
        self._run_lock = Lock()
        self._run = SimpleNamespace(terminate=False)
        self._model = SimpleNamespace(create=self.create)
        self.calibrate = False
        self.ready = Event()
        self.created = []

    def create(self, sentence, **kwargs):
        self.created.append(sentence)
        return chunk(sentence), 24000

    def render(self, work):
        super().render(work)
        self.ready.set()

    def cancel(self):
        self._run.terminate = True


def reader():
    events = []
    stream = SimpleNamespace(
        push=lambda x: events.append(("push", len(x))),
        finish=lambda x: events.append(("finish", len(x))) or LOGITS.copy(),
    )
    source = TurnEncoder(SimpleNamespace(stream=lambda: stream))
    text = SimpleNamespace(status="ok", speech=SimpleNamespace(text=TRANSCRIPT))
    backend = SimpleNamespace(
        begin=lambda: SimpleNamespace(push=lambda _: None, finish=lambda: text),
        close=lambda: events.append(("close", 0)),
    )
    return source, backend, events


def agent(generator):
    return app.AttentionReplies(
        None, {}, generator, None, Vocabulary(), STOPS, None, control="audio", audit=True
    )


class Listener(unittest.TestCase):
    def test_finish_measured_stream_before_close_and_separate_replay(self):
        for replay in (False, True):
            source, backend, events = reader()
            report = {}
            text = stages.capture(source, backend, WAVE, replay, report)
            self.assertEqual(text, TRANSCRIPT)
            pushes = [("push", 2560)] if replay else [("push", 1280)] * 2
            self.assertEqual(events, pushes + [("finish", 7), ("close", 0)])
            cue = report["cue"]
            self.assertEqual(cue["tick_source"], "replay" if replay else "stream")
            cli.exact(cue, APPROVED, ("asr_sha256", "code", "input_pcm_sha256", "speech_sha256"))
            self.assertNotIn(TRANSCRIPT, json.dumps(report))

    def test_unintended_encoder_fallback_stops_and_closes(self):
        source, backend, events = reader()
        source.take = lambda *_: (source.runtime.stream(), "replay")
        with self.assertRaisesRegex(ValueError, "clock"):
            stages.capture(source, backend, WAVE, False, {})
        self.assertEqual(events[-1], ("close", 0))

    def test_invalid_turn_never_drives_language(self):
        source, backend, events = reader()
        with self.assertRaisesRegex(ValueError, "Unusable"):
            stages.capture(source, backend, WAVE * 0, False, {})
        self.assertEqual(events[-1], ("close", 0))

    def test_exact_prompt_and_raw_transcript(self):
        render = Mock(return_value=PROMPT)
        args = (render, "system", TRANSCRIPT, APPROVED, EXPECTED)
        self.assertEqual(delivery.prompt_for(*args), (PROMPT, 2))
        render.assert_called_once_with(
            system_prompt="system", history=[], user_text=TRANSCRIPT.strip(), num_audio_tokens=0
        )
        with self.assertRaisesRegex(ValueError, "recognized"):
            delivery.prompt_for(render, "system", TRANSCRIPT.strip(), APPROVED, EXPECTED)
        render.return_value = [12, 14]
        with self.assertRaisesRegex(ValueError, "prompt"):
            delivery.prompt_for(*args)


class Decode(unittest.TestCase):
    def test_native_complete_requires_exact_stop_ids_and_text(self):
        generator = Generator()
        answer, row = delivery.complete(agent(generator), PROMPT, 2, EXPECTED)
        self.assertEqual(answer, ANSWER)
        self.assertEqual(row["decoder_active_s"], 0.15)
        self.assertEqual(row["decoder_elapsed_s"], 0.2)
        self.assertEqual(generator.closed, 1)
        for key in ("text_sha256", "token_sha256", "sentence_sha256", "eligible", "generated_count"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                delivery.complete(agent(generator), PROMPT, 2, APPROVED | {key: None})
        self.assertNotIn(ANSWER, json.dumps(row))

    def test_blocked_or_abandoned_token_stream_never_returns_a_partial_approval(self):
        for ids in ((1, 2, 999, STOPS[0]), (1, 2, 6, STOPS[0]), (1, 2), (1, STOPS[1])):
            generator = Generator(ids)
            with self.subTest(ids=ids), self.assertRaises((ValueError, RuntimeError)):
                delivery.complete(agent(generator), PROMPT, 2, EXPECTED)
            self.assertEqual(generator.closed, 1)

    def test_repeated_trigram_keeps_complete_but_holds_preview(self):
        ids = (1, 2, 3, 4, 3, 4, 3, STOPS[0])
        anchor = EXPECTED | {"token_sha256": delivery._ids(ids), "generated_count": len(ids)}
        _, row = delivery.complete(agent(Generator(ids)), PROMPT, 2, anchor)
        self.assertEqual(row["status"], "candidate")
        self.assertEqual(row["repeated_trigrams"], 1)
        self.assertFalse(row["eligible"])

    def test_actual_whole_split_preview_assembly_and_identical_gaps(self):
        voice, generator, report = Voice(), Generator(), {}
        pcm = delivery.compare(agent(generator), voice, PROMPT, 2, APPROVED, cli.ORDER, report)
        self.assertEqual(pcm.tobytes(), PCM.tobytes())
        self.assertEqual(generator.closed, len(cli.ORDER))
        self.assertEqual(report["output_run_index"], 3)
        self.assertEqual([r["mode"] for r in report["runs"]], list(cli.ORDER))
        for row in report["runs"]:
            self.assertEqual(row["audio"]["pcm"], APPROVED["pcm_sha256"])
            self.assertEqual(row["audio"]["frames"], len(PCM))
            self.assertGreaterEqual(row["audio"]["release_ns"][0], row["decision_ns"])
            self.assertEqual(row["work"][0]["preview"], row["mode"] == "preview")
        self.assertNotIn(ANSWER, json.dumps(report))

    def test_prepared_private_pcm_discarded_on_token_drift_or_revocation(self):
        for revoked in (True, False):
            turn, voice = Revocation(), Voice()

            def before_stop():
                self.assertTrue(voice.ready.wait(2))
                if revoked:
                    turn.cancel()

            generator = Generator((1, 2, 3, 5, STOPS[0]), before_stop)
            with OnsetSession(generator, Vocabulary(), voice) as session:
                session.agent = agent(generator)
                trial = delivery.ApprovedRequest(session, "preview", APPROVED, turn)
                row, pcm = trial.measure(PROMPT, 2)
            self.assertEqual(row["status"], "cancelled" if revoked else "signature_mismatch")
            self.assertIsNone(pcm)
            self.assertIsNone(row["audio"])
            self.assertFalse(row["work"][0]["released"])
            self.assertGreater(row["work"][0]["generated_frames"], 0)
            self.assertIsNotNone(row["work"][0]["discard_ns"])
            self.assertEqual(voice.created, ["Time to go."])

    def test_unapproved_head_never_reaches_kokoro(self):
        voice, generator = Voice(), Generator()
        changed = APPROVED | {"sentence_sha256": ["0" * 64]}
        with OnsetSession(generator, Vocabulary(), voice) as session:
            session.agent = agent(generator)
            trial = delivery.ApprovedRequest(session, "preview", changed)
            row, pcm = trial.measure(PROMPT, 2)
        self.assertEqual(row["status"], "unapproved_head")
        self.assertIsNone(pcm)
        self.assertFalse(voice.created)

    def test_changed_pcm_stops_at_first_comparison(self):
        voice, generator, report = Voice(), Generator(), {}
        with self.assertRaisesRegex(ValueError, "verified"):
            delivery.compare(
                agent(generator), voice, PROMPT, 2,
                APPROVED | {"pcm_sha256": "0" * 64}, cli.ORDER, report,
            )
        self.assertEqual(generator.closed, 1)
        self.assertEqual(report["runs"][0]["status"], "pcm_mismatch")


class Pipeline(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.out = Path(root.name)
        self.order = []
        self.generator = Generator()
        self.enterContext(patch.object(calls, "speech_environment", nullcontext))
        self.enterContext(patch.object(stages, "verify_voice", return_value="voice"))
        self.enterContext(patch.object(cli.prior, "decoder_context", self.decoder_context))
        self.enterContext(patch.object(app, "language", self.language))
        self.voice = self.enterContext(patch("inkling_duplex.speech.KokoroOnnxVoice"))
        self.voice.return_value.synthesize.return_value = PCM
        self.enterContext(patch("inkling_duplex.sentence_preview.OnsetKokoro", Voice))

    @contextmanager
    def decoder_context(self, backend):
        self.assertEqual(backend, "mlx")
        proof = {}
        try:
            yield self.generator, proof
        finally:
            self.assertTrue(self.generator.invalidated)
            self.order.append("decoder_closed")
            proof["limit_restored"] = True

    def language(self, *, load_decoder):
        generator = load_decoder("mlx")
        return generator, lambda **_: PROMPT, Vocabulary(), STOPS, "system", {"checkpoint": "synthetic"}

    def pipeline(self, change=None, early=False, replay=False):
        info = {"mode": "early" if early else "complete", "stages": {}}
        args = SimpleNamespace(mode=info["mode"], file="unused", out=self.out, replay=replay)

        def run(name, job):
            self.order.append(name)
            row = info["stages"][name] = {}
            if name == "listen":
                source, backend, _ = reader()
                row["runtime"] = "voice"
                result = stages.capture(source, backend, WAVE, job["replay"], row)
                self.order.append("listener_closed")
            elif name == "decode":
                result = stages.decode(job, row)
            else:
                self.assertTrue(self.generator.invalidated)
                result = stages.synthesize(job, row)
            if change:
                change(name, row)
            return result

        cli.pipeline(args, APPROVED if early or replay else EXPECTED, info, run)
        return info

    def test_serial_complete_produces_only_checked_float_wav(self):
        report = self.pipeline()
        self.assertEqual(self.order, [
            "listen", "listener_closed", "decode", "decoder_closed", "synthesize",
        ])
        self.voice.assert_called_once_with(voice="af_heart", speed=1.0, cpu_threads=1)
        self.voice.return_value.synthesize.assert_called_once_with(ANSWER)
        self.assertEqual(report["signature"], APPROVED)
        self.assertGreater(report["after_recognition_ns"]["first_nonzero_pcm"], 0)
        for secret in (TRANSCRIPT, ANSWER):
            self.assertNotIn(secret, json.dumps(report))
        pcm, rate = sf.read(self.out / "reply.wav", dtype="float32")
        self.assertEqual(rate, 24000)
        self.assertEqual(pcm.tobytes(), PCM.tobytes())

    def test_replay_keeps_original_signature(self):
        report = self.pipeline(replay=True)
        self.assertEqual(report["signature"], APPROVED)
        self.assertEqual(report["stages"]["listen"]["cue"]["tick_source"], "replay")

    def test_early_isolated_from_listener_and_separate_synthesis(self):
        report = self.pipeline(early=True)
        self.assertEqual(report["signature"], APPROVED)
        self.assertEqual(self.order, ["listen", "listener_closed", "decode", "decoder_closed"])
        self.voice.assert_not_called()

    def test_mismatches_stop_before_the_next_stage(self):
        for name, field in (("listen", "speech_sha256"), ("decode", "token_sha256")):
            self.order.clear()

            def changed(stage, row):
                if stage == name:
                    row["cue" if name == "listen" else "request"][field] = "f" * 64

            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                self.pipeline(changed)
            if name == "listen":
                self.assertNotIn("decode", self.order)
            self.assertNotIn("synthesize", self.order)
            self.assertFalse((self.out / "reply.wav").exists())

    def test_pcm_mismatch_never_published(self):
        self.voice.return_value.synthesize.return_value = -PCM
        with self.assertRaisesRegex(ValueError, "PCM"):
            self.pipeline()
        self.assertFalse((self.out / "reply.wav").exists())

    def test_body_or_pcm_changed_in_transit_never_published(self):
        job = {"text": "Changed.", "identity": delivery.identity(ANSWER)}
        with self.assertRaisesRegex(ValueError, "text_sha256"):
            stages.synthesize(job, {})
        self.voice.assert_not_called()
        with self.assertRaisesRegex(ValueError, "PCM"):
            cli.write_audio(self.out, base64.b64encode((-PCM).tobytes()), EXPECTED, {})
        self.assertFalse((self.out / "reply.wav").exists())


class Registration(unittest.TestCase):
    def test_public_committed_anchor(self):
        plan, anchor = cli.protocol()
        self.assertEqual(len(plan), 64)
        self.assertEqual(anchor["generated_count"], 69)
        self.assertEqual(anchor["samples"], 436896)
        self.assertEqual(anchor["input_pcm_sha256"], cli.prior.SMOKE)
        self.assertEqual(set(anchor), set(cli.REQUEST + cli.AUDIO))

    def test_default_and_reference_requirements(self):
        base = ["--file", "unused", "--out", "unused"]
        default = cli.options(base)
        self.assertEqual(default.mode, "complete")
        self.assertFalse(default.replay)
        for extra in (["--mode", "early"], ["--replay"], ["--reference", "other"],
                      ["--replay", "--mode", "early"], ["--control", "neutral"]):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.options(base + extra)

    def test_reference_requires_digest_identical_approval_and_correct_predecessor(self):
        prior = {
            "study": "D45", "status": "matched", "plan_sha256": "plan", "replay": False,
            "mode": "complete", "signature": APPROVED,
        }

        def check(data, mode="complete", pin=None):
            raw = json.dumps(data).encode()
            args = SimpleNamespace(mode=mode, reference_sha256=pin or cli.sha(raw))
            return cli.reference(raw, args, "plan", EXPECTED)

        self.assertEqual(check(prior), APPROVED)
        self.assertEqual(check(prior | {"replay": True}, "early"), APPROVED)
        with self.assertRaises(ValueError):
            check(prior, pin="0" * 64)
        with self.assertRaises(ValueError):
            check(prior, "early")
        for key in cli.REQUEST + cli.AUDIO:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(prior | {"signature": APPROVED | {key: None}})
        for key in ("replay", "study", "status", "plan_sha256", "mode"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(prior | {key: None})
        with self.assertRaises(ValueError):
            check(prior | {"replay": True, "signature": APPROVED | {"eligible": False}}, "early")

    def test_child_failure_and_cutoff_never_launch_a_successor(self):
        for error in (KeyboardInterrupt(), None):
            with patch.object(subprocess, "Popen") as popen:
                child = popen.return_value.__enter__.return_value
                child.returncode, child.pid = 1, 100
                child.communicate.side_effect = error
                child.communicate.return_value = (b'{"report":{"pid":100},"error":"ValueError"}', None)
                info = {"stages": {}}
                with self.assertRaises(KeyboardInterrupt if error else RuntimeError):
                    cli.stage("listen", {"transcript": TRANSCRIPT}, info, 9)
                self.assertEqual(popen.call_count, 1)
                self.assertEqual(popen.call_args.kwargs["pass_fds"], (9,))
                self.assertFalse(popen.call_args.kwargs.get("start_new_session"))
                self.assertNotIn(TRANSCRIPT, str(popen.call_args))
                self.assertNotIn(TRANSCRIPT, json.dumps(info))
                if error:
                    child.kill.assert_called_once()
                    child.wait.assert_called_once()
