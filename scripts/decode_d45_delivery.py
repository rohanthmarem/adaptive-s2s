from __future__ import annotations

import hashlib
from time import perf_counter_ns

import numpy as np

from inkling_duplex.first_sentence import _head, native_sentences
from inkling_duplex.sentence_preview import (
    CAP,
    STOPS,
    OnsetSession,
    Revocation,
    _Request,
    _assemble,
    _event,
    _ids,
    _pcm,
)
from scripts import v6_attention_reply as app
from scripts.decode_d45 import exact


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def identity(text):
    sentences = native_sentences(text)
    if not sentences:
        raise ValueError("No spoken sentences")
    eligible = len(sentences) > 1 and _head(text) == sentences[0]
    return {
        "text_sha256": digest(text),
        "sentence_sha256": [digest(s) for s in sentences],
        "eligible": eligible,
    }


def prompt_for(render, system, transcript, sealed, expected):
    if digest(transcript) != sealed["asr_sha256"]:
        raise ValueError("Changed recognized text")
    exact(sealed, expected, ("input_pcm_sha256", "speech_sha256", "code"))
    cue = app.hard_cue("audio", sealed["code"])
    prompt = render(system_prompt=system, history=[], user_text=transcript.strip(), num_audio_tokens=0)
    if (
        not 1 <= len(prompt) <= 224 or len(prompt) != expected["prompt_tokens"]
        or _ids(prompt) != expected["prompt_sha256"]
    ):
        raise ValueError("Changed P40 prompt")
    return prompt, cue


def checked_events(stream):
    for index, event in enumerate(stream):
        _event(event, index)
        yield event


def accepted(prompt, code, tokens, text, row, expected):
    if (
        not tokens or tokens[-1] not in STOPS or not text or row["status"] != "candidate"
        or row["limited"] or row["incomplete"] or row["phrases"] != 1
    ):
        raise ValueError("No completed P40 candidate")
    signature = {
        "prompt_sha256": _ids(prompt), "prompt_tokens": len(prompt), "code": code,
        "token_sha256": _ids(tokens), "generated_count": len(tokens),
    }
    exact(signature, expected, signature)
    signature.update(identity(text))
    triples = [tuple(tokens[i:i + 3]) for i in range(len(tokens) - 3)]
    signature["repeated_trigrams"] = len(triples) - len(set(triples))
    if signature["repeated_trigrams"]:
        signature["eligible"] = False
    if "text_sha256" in expected:
        exact(signature, expected, ("text_sha256", "sentence_sha256", "eligible"))
    return signature


def complete(agent, prompt, code, expected):
    row = {"status": "revoked", "phrases": 0}
    tokens = []
    start = perf_counter_ns()
    with agent.generator.stream(prompt, code, STOPS, CAP) as stream:
        text = agent._consume(checked_events(stream), tokens, row, start / 1e9, lambda: True, None)
    row["decision_ns"] = perf_counter_ns() - start
    row.update(accepted(prompt, code, tokens, text, row, expected))
    return text, row


class ApprovedRequest(_Request):
    def __init__(self, session, mode, expected, turn=None):
        super().__init__(session, mode, turn if turn is not None else Revocation())
        self.expected = expected
        self.matches = False
        self.unknown_head = False

    def _submit(self, text, preview=False):
        if preview:
            if not self.expected["eligible"] or digest(text) != self.expected["sentence_sha256"][0]:
                self.unknown_head = True
                return False
        elif not self.matches:
            raise ValueError("No verified terminal decision")
        return super()._submit(text, preview)

    def _decode(self, prompt, code):
        exact({"prompt_sha256": _ids(prompt), "code": code}, self.expected, ("prompt_sha256", "code"))
        status = super()._decode(prompt, code)
        if self.unknown_head:
            return "unapproved_head"
        if status == "accepted":
            try:
                self.native.update(accepted(prompt, code, self.observed, self.text, self.native, self.expected))
            except ValueError:
                return "signature_mismatch"
            self.matches = True
        return status

    def measure(self, prompt, code):
        row = self.run(prompt, code)
        row["decoder"] = self.native
        row["origin_ns"] = self.start
        row["private_first_nonzero_ns"] = next((
            work.end - self.start for work in self.works
            if work.samples is not None and work.samples.any()
        ), None)
        if row["status"] != "accepted" or not self.matches:
            return row, None
        pcm = _assemble(self.queue)
        if _pcm(pcm) != self.expected["pcm_sha256"] or len(pcm) != self.expected["samples"]:
            row["status"] = "pcm_mismatch"
            return row, None
        return row, pcm


def compare(agent, voice, prompt, code, expected, order, report):
    if not expected["eligible"] or not expected["sentence_sha256"]:
        raise ValueError("No safe confirmed first sentence")
    with OnsetSession(agent.generator, agent.vocab, voice) as session:
        session.agent = agent
        start = perf_counter_ns()
        session.warm()
        report["voice_warm_ns"] = perf_counter_ns() - start
        report["runs"] = []
        preview = None
        for index, mode in enumerate(order):
            trial = ApprovedRequest(session, mode, expected)
            row, pcm = trial.measure(prompt, code)
            row["warmup"] = index == 0
            report["runs"].append(row)
            if pcm is None:
                raise ValueError("No verified D45 speech")
            if mode == "preview":
                if row["offer_after"] is None:
                    raise ValueError("No private preview offer")
                if preview is None:
                    preview = pcm
                    report["output_run_index"] = index
        if preview is None:
            raise ValueError("No approved preview run")
        report["request"] = report["runs"][report["output_run_index"]]["decoder"]
        return np.ascontiguousarray(preview)
