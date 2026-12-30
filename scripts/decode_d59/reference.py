from __future__ import annotations

import gc
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns, process_time_ns

import numpy as np

from scripts import decode_d45_results as audit
from scripts import decode_d49_seal as seal
from scripts.reasoning_audio_repair.common import encoded, pin, require, sha

from .audio import GAP, RATE, compare, describe
from .contract import OUTPUT, prior, protocol, raw, read
from .metrics import screen


def language_signature(trace, contract):
    from scripts import decode_d45 as original

    decoder, cue = trace["decoder"], trace["cue"]
    signature = contract.baseline | dict(asr_sha256=cue["asr_sha256"],
                                         **{k: decoder[k] for k in original.IDENTITY[1:]})
    require(signature["eligible"] is True and pin(signature) == contract.signature, "language_authority")
    original.exact(cue, signature, ("code", "input_samples", "input_pcm_sha256", "speech_sha256"))
    audit.request(decoder, signature, trace["delivery"]["decision_ns"])
    return signature


def proposal(choice, language):
    note = choice.note()
    require(note["natural_after"] == 34
            and note["natural_sha256"] == language["sentence_sha256"][0], "natural_proposal")
    if choice.route == "clause":
        require(choice.pieces[0] + " " + choice.pieces[1] == choice.natural.sentence
                and note["pieces_sha256"][0] == note["prefix_sha256"]
                and note["pieces_sha256"][2:] == language["sentence_sha256"][1:], "rejoin")
    else:
        require(note["pieces_sha256"] == language["sentence_sha256"], "natural_fallback")
    return note


def render(pieces, folder):
    import soundfile as sf

    from adaptive_s2s.types import VoiceControls
    from inkling_duplex.sentence_preview import OnsetKokoro, _check, _Work
    from scripts.decode_d49 import inspect_engine

    start, cpu = perf_counter_ns(), process_time_ns()
    require(len(pieces) == 5 and seal.binary(seal.CONTROL / seal.LIBRARY) == seal.CONTROL_SHA, "stock_oracle")
    voice = OnsetKokoro(cpu_bundle=seal.CONTROL, cpu_threads=1)
    chunks, parts = [], []
    with ThreadPoolExecutor(max_workers=1) as pool:
        warm, rate = pool.submit(voice.synthesize, "Ready.", VoiceControls()).result()
        require(rate == RATE, "warm_rate")
        _check(warm)
        handle = inspect_engine(voice)
        warm_ns = perf_counter_ns() - start
        for text in pieces:
            job = _Work(text, False)
            pool.submit(voice.render, job).result()
            _check(job.samples)
            require(len(job.calls) == 1 and job.calls[0].sentence == text
                    and job.calls[0].samples.tobytes() == job.samples.tobytes(), "native_oracle")
            if chunks:
                chunks.append(np.zeros(GAP, np.float32))
            chunks.append(job.samples)
            parts.append(dict(frames=len(job.samples), pcm=sha(job.samples),
                              leading_zeros=int(np.argmax(job.samples != 0)), text=sha(text.encode())))
    del voice
    gc.collect()
    require(handle() is None, "reference_release")
    pcm = np.concatenate(chunks)
    with (folder / "oracle.wav").open("x+b") as stream:
        sf.write(stream, pcm, RATE, format="WAV", subtype="FLOAT")
    data = raw(folder / "oracle.wav", cap=8 << 20)
    check = dict(samples=len(pcm), pcm_sha256=sha(pcm), rate=RATE)
    require(audit.audio(data, check).tobytes() == pcm.tobytes(), "reference_readback")
    return dict(audio=describe(pcm, parts), parts=parts, wave_sha256=sha(data), library_sha256=seal.CONTROL_SHA,
                warm_ns=warm_ns, cpu_ns=process_time_ns() - cpu, wall_ns=perf_counter_ns() - start, disposed=True)


def decide(report, stock, reference):
    outcome = report["upper"]
    if not outcome["passed"]:
        return dict(decision="ineligible" if not outcome["pairs"] else "bound_veto",
                    pace_allowed=False, audio_check=None)
    score = compare(stock, reference["audio"], protocol())
    return dict(decision="eligible" if score["passed"] else "audio_veto",
                pace_allowed=score["passed"], audio_check=score)


def check(report, contract):
    folder = OUTPUT / "screen" / "replies"
    require(len(report["runs"]) == 1, "screen_count")
    trial = report["runs"][0]
    audit.match(trial, variant="control", signature_sha256=contract.signature)
    language = language_signature(trial, contract)
    audit.match(trial["delivery"], offer_after=34, status="accepted", terminal="stop",
                tokens=language["token_sha256"], text=language["text_sha256"])
    note = report["selection"]
    audit.match(note, natural_after=34, natural_sha256=language["sentence_sha256"][0])
    if note["route"] == "clause":
        require(note["prefix_sha256"] == note["pieces_sha256"][0]
                and note["pieces_sha256"][2:] == language["sentence_sha256"][1:], "oracle_sentence_order")
    else:
        audit.match(note, route="natural", pieces_sha256=language["sentence_sha256"])
    upper = screen(note, read(prior.RESULT), protocol())
    require(encoded(upper) == encoded(report["upper"]), "bound_replay")
    data = raw(folder / "0-preview.wav")
    audit.match(trial, wave_sha256=sha(data))
    head = trial["delivery"]["audio"]
    pcm = audit.audio(data, language)
    audit.segments(head, pcm, language)
    stock = describe(pcm, head["segments"])
    reference = report.get("reference")
    require((reference is not None) == upper["passed"], "untimed_reference_gate")
    if reference is not None:
        audit.match(reference, disposed=True, library_sha256=seal.CONTROL_SHA)
        require([p["text"] for p in reference["parts"]] == note["pieces_sha256"]
                and 0 < reference["warm_ns"] < reference["wall_ns"] and reference["cpu_ns"] > 0, "reference_order")
        data = raw(folder / "oracle.wav", cap=8 << 20)
        audit.match(reference, wave_sha256=sha(data))
        desc = reference["audio"]
        pcm = audit.audio(data, dict(samples=desc["frames"], pcm_sha256=desc["pcm_sha256"], rate=RATE))
        require(encoded(describe(pcm, reference["parts"])) == encoded(desc), "oracle_metrics")
    for k, value in decide(report, stock, reference).items():
        require(encoded(report[k]) == encoded(value), "screen_replay")
    return reference


def render_signature(language, note, reference):
    require(note["route"] == "clause" and note["pieces_sha256"] == [p["text"] for p in reference["parts"]],
            "render_sequence")
    return language | dict(samples=reference["audio"]["frames"],
                           pcm_sha256=reference["audio"]["pcm_sha256"], sentence_sha256=note["pieces_sha256"])


def delivery_view(trace, signature):
    require(trace["signature_sha256"] == pin(signature), "render_signature")
    return trace | {"decoder": trace["decoder"] | {"sentence_sha256": signature["sentence_sha256"]}}
