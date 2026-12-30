from __future__ import annotations

import hashlib
import io
import json
from collections import Counter
from dataclasses import dataclass
from threading import Lock
from types import SimpleNamespace

import numpy as np

from adaptive_s2s.tts import SAMPLE_RATE, KokoroTTS
from adaptive_s2s.types import VoiceControls
from inkling_duplex.first_sentence import CAP, FirstSentence, Proposal, native_sentences
from inkling_duplex.tone_reply import ToneReplies


P40 = "7dc00d782882620853199f15d19320d6fee810882e92213f37481d64f63d6011"
P40_JOB = "95745f20da32487683e621aaece0aa69"
STOPS = (248046, 248044)
CUTS = (1, 16, 32, 64, 128)


class _SentenceCalls(KokoroTTS):
    def __init__(self):
        self._run_lock = Lock()
        self._run = SimpleNamespace(terminate=False)
        self.calibrate = False
        self.calls = []

    def _load(self):
        return self

    def create(self, sentence, *, voice, speed, lang):
        if (voice, speed, lang) != ("af_heart", 1.0, "en-us"):
            raise ValueError("Changed native voice")
        self.calls.append(sentence)
        return np.ones(1, np.float32), SAMPLE_RATE


def _verify_calls(text):
    expected = native_sentences(text)
    trace = _SentenceCalls()
    markers, rate = trace.synthesize(text, VoiceControls())
    if (
        tuple(trace.calls) != expected
        or rate != 24000
        or markers.size != len(expected) + max(0, len(expected) - 1) * 4320
        or not np.array_equal(np.flatnonzero(markers), np.arange(len(expected)) * 4321)
    ):
        raise ValueError("Native sentence boundaries or pause schedule changed")
    return expected


@dataclass(frozen=True, slots=True)
class _Trial:
    status: str
    consumed: int
    proposal: Proposal | None
    sentences: tuple[str, ...]
    repeats: int
    content: int
    natural: bool

    @property
    def target(self):
        return len(self.sentences) >= 2 and self.repeats == 0

    @property
    def disposition(self):
        if self.proposal is None:
            return "no_proposal"
        if self.status != "candidate":
            return self.status
        if len(self.sentences) < 2:
            return "no_native_pair"
        if self.sentences[0] != self.proposal.sentence:
            return "changed_head"
        if self.repeats:
            return "repeated_trigram"
        return "matched"


def _trial(row, agent, cancel_after=None):
    ids = row[row != -1].tolist()
    natural = ids[-1] in STOPS
    content = ids[:-1] if natural else ids
    triples = list(zip(content, content[1:], content[2:]))
    observed = []
    offer = None
    predictor = FirstSentence(agent.vocab)
    record = {"status": "cancelled", "phrases": 0}

    def current():
        return cancel_after is None or len(observed) < cancel_after

    def events():
        nonlocal offer
        for index, token in enumerate(ids, 1):
            stop = token in STOPS
            reason = "stop" if stop else "length" if index == CAP else None
            if current() and reason is None and offer is None:
                offer = predictor.observe(token)
            yield SimpleNamespace(token_id=token, is_stop=stop, finish_reason=reason)

    try:
        text = agent._consume(events(), observed, record, 0.0, current, None)
    finally:
        predictor.cancel()
    if (text is not None) != (record["status"] == "candidate"):
        raise ValueError("Complete reply gate disagrees with the returned text")
    sentences = () if text is None else _verify_calls(text)
    return _Trial(
        record["status"], len(observed), offer, sentences,
        len(triples) - len(set(triples)), len(content), natural,
    )


def _tail(turns):
    sizes = sorted(min(t.consumed, t.content) - t.proposal.after_ids for t in turns)
    return {
        "n": len(sizes),
        "zero": sizes.count(0),
        "total": sum(sizes),
        "p50": float(np.median(sizes)) if sizes else None,
        "p95": sizes[(95 * len(sizes) - 1) // 100] if sizes else None,
        "max": sizes[-1] if sizes else None,
    }


def _validate(ids, vocab):
    if (
        not isinstance(ids, np.ndarray)
        or np.ma.isMaskedArray(ids)
        or ids.dtype != np.int64
        or ids.ndim != 3
        or ids.shape[1:] != (4, CAP)
        or len(ids) == 0
        or ids.min() < -1
        or ids.max() >= 248320
    ):
        raise ValueError("Expected complete int64 prediction quartets")
    pad = ids == -1
    terminal = pad | np.isin(ids, STOPS)
    if pad[..., 0].any() or not np.array_equal(pad[..., 1:], terminal[..., :-1]):
        raise ValueError("Only a full cap or one natural stop followed by padding is valid")
    if not set(STOPS).issubset(vocab.all_special_ids):
        raise ValueError("Unexpected decoder stops")


def _screen(ids, vocab):
    _validate(ids, vocab)
    agent = ToneReplies(None, None, None, None, vocab, STOPS, None, control="text")
    turns = [_trial(row, agent) for group in ids for row in group]
    proposed = [t for t in turns if t.proposal is not None]
    hits = [t for t in proposed if t.disposition == "matched"]
    discarded = [t for t in proposed if t.disposition != "matched"]
    useful = [
        (i // 4, t.sentences) for i, t in enumerate(turns)
        if t.disposition == "matched" and t.content > t.proposal.after_ids
    ]
    distinct = len({sentences for _, sentences in useful})
    situations = len({query for query, _ in useful})
    return {
        "situations": len(ids),
        "replies": len(turns),
        "natural_stops": sum(t.natural for t in turns),
        "capped": sum(not t.natural for t in turns),
        "trigrams": sum(max(0, t.content - 2) for t in turns),
        "repeated_trigrams": sum(t.repeats for t in turns),
        "native_status": dict(Counter(t.status for t in turns)),
        "native_calls_checked": sum(len(t.sentences) for t in turns),
        "native_multi": sum(len(t.sentences) >= 2 for t in turns),
        "eligible_retrospective": sum(t.target for t in turns),
        "predicted": len(proposed),
        "matched": len(hits),
        "false_positives": len(discarded),
        "false_negatives": sum(t.target for t in turns) - len(hits),
        "would_discard": dict(Counter(t.disposition for t in discarded)),
        "remaining_content_ids": {"matched": _tail(hits), "discarded": _tail(discarded)},
        "cancel_after_ids": {
            str(k): {
                "still_running": sum(t.consumed > k for t in turns),
                "would_discard": sum(t.proposal.after_ids <= k < t.consumed for t in proposed),
            }
            for k in CUTS
        },
        "usable": len(useful),
        "usable_distinct_replies": distinct,
        "usable_situations": situations,
        "meets_share": len(useful) * 5 >= len(turns) and distinct >= 3 and situations >= 2,
    }


def screen_p40(receipt: bytes, archive: bytes, vocab) -> dict:
    if type(receipt) is not bytes or hashlib.sha256(receipt).hexdigest() != P40:
        raise ValueError("Expected the original P40 attention prediction receipt")
    record = json.loads(receipt)
    worker = record.get("worker", {})
    if (
        record.get("job") != P40_JOB
        or worker.get("job") != P40_JOB
        or worker.get("study") != "tone_attention"
    ):
        raise ValueError("Expected the original P40 attention job")
    expected = worker["outputs"]["context.npz"]
    if type(archive) is not bytes or hashlib.sha256(archive).hexdigest() != expected:
        raise ValueError("Expected the frozen P40 context archive")
    with np.load(io.BytesIO(archive), allow_pickle=False) as pack:
        if sorted(pack.files) != ["generated", "token_logp"]:
            raise ValueError("Unexpected P40 context fields")
        ids = pack["generated"]
    if ids.shape != (73, 4, CAP):
        raise ValueError("Expected every P40 validation situation")
    report = _screen(ids, vocab)
    counts = ("natural_stops", "capped", "trigrams", "repeated_trigrams")
    if tuple(report[key] for key in counts) != (264, 28, 30001, 2375):
        raise ValueError("Divergence from the frozen P40 validation report")
    return {
        "study": "D37_eligibility",
        "version": 2,
        "job": P40_JOB,
        "source": "tone_attention",
        "arm": "context",
        "predictions_sha256": P40,
        "archive_sha256": expected,
        "acoustic_evidence": False,
        "audio_rendered": False,
        "timing_measured": False,
        **report,
    }
