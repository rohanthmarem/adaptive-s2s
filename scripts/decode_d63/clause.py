from __future__ import annotations

from scripts import decode_d45_results as audit
from scripts.decode_d59 import reference
from scripts.decode_d59.audio import compare, describe, without_new_pause
from scripts.decode_d59.dispatch import ClauseRequest, Delivery
from scripts.reasoning_audio_repair.common import pin, require, sha

from .contract import OFFER


class ClipClauseRequest(ClauseRequest):
    def __init__(self, session, mode, turn=None):
        super().__init__(session, mode, Delivery() if turn is None else turn)
        self.preview_retire_calls = 0

    @property
    def offer_ns(self):
        if not self.works or not self.works[0].preview:
            return None
        return self.works[0].issued - self.start


def segment_keys(segments):
    return [{k: part[k] for k in ("frames", "pcm", "leading_zeros")} for part in segments]


def verify_clause_delivery(trace, trial, prompt, pcm, contract):
    from scripts.decode_d45_delivery import accepted

    row, cue = trace["delivery"], trace["cue"]
    audit.match(cue, tick_source="stream")
    decoder = trial.native.copy()
    decoder.update(accepted(prompt, cue["code"], trial.observed, trial.text, decoder, contract.baseline))
    trace["decoder"] = decoder
    language = reference.language_signature(trace, contract)
    note = trace["selection"] = reference.proposal(trial.choice, language)
    trace["natural_marker_ns"] = trial.natural_marker_ns
    require(
        note["route"] == "clause"
        and note["reason"] == "clause"
        and type(note["prefix_after"]) is int
        and 0 < note["prefix_after"] < note["natural_after"] == OFFER
        and trial.turn.count == len(trial.works) == 5,
        "clause_selection",
    )
    render_sig = language | {
        "samples": len(pcm),
        "pcm_sha256": sha(pcm),
        "sentence_sha256": note["pieces_sha256"],
    }
    audit.preview.check_trial(row | {"row": trace["index"]}, (trace["index"], cue["code"], "preview"))
    audit.match(
        row,
        status="accepted",
        native_status="candidate",
        terminal="stop",
        offer_after=note["prefix_after"],
        prompt=render_sig["prompt_sha256"],
        tokens=render_sig["token_sha256"],
        text=render_sig["text_sha256"],
        generated=render_sig["generated_count"],
    )
    audit.segments(row["audio"], pcm, render_sig)
    require(segment_keys(row["audio"]["segments"][2:]) == segment_keys(contract.segments[1:]), "tail_sentence_mismatch")
    audio_desc = describe(pcm, row["audio"]["segments"])
    stall_no_pause = without_new_pause(row["audio"]["release_ns"], audio_desc["parts"])
    trace["audio_desc"] = audio_desc
    trace["stall_without_new_pause_ns"] = stall_no_pause
    trace["signature_sha256"] = contract.signature
    trace["render_signature_sha256"] = pin(render_sig)
    return render_sig


def clause_audio_check(stock_audio, clause_audio, policy):
    result = compare(stock_audio, clause_audio, policy)
    baseline = result["head_before"]
    total = stock_audio["frames"]
    result["total_duration_change_percent"] = 100.0 * abs(result["delta_frames"]) / total
    result["head_duration_change_percent"] = 100.0 * abs(result["delta_frames"]) / baseline
    return result
