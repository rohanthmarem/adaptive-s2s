from time import perf_counter_ns

import onnxruntime as ort
from reasoning_gap_data import checked, require
from reasoning_gap_external_audio import PACKET, RATE
from reasoning_gap_external_data import CONTROL, MODEL
from reasoning_gap_external_gate import decode_vad, schedule
from reasoning_gap_trigger import FIRST, track

from inkling_duplex.speech import TURN_SECONDS, OnnxTurnEnd
from inkling_duplex.turns import TurnSettings, TurnTaker

STEP = PACKET / RATE


def forbidden(*args):
    raise ValueError("Audio-only endpoints must never request text")


class LocalSmart(OnnxTurnEnd):
    def __init__(self):
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        from transformers import WhisperFeatureExtractor

        checked(MODEL, CONTROL["smart_sha256"])
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.enable_cpu_mem_arena = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.log_severity_level = 4
        self.session = ort.InferenceSession(
            str(MODEL), options, providers=CONTROL["providers"]
        )
        require(
            self.session.get_providers() == CONTROL["providers"], "Wrong Smart provider"
        )
        self.extractor = WhisperFeatureExtractor(chunk_length=TURN_SECONDS)


def infer(audio, probabilities, probability, timing):
    require(len(audio) == len(probabilities) * PACKET, "Smart and gate clocks differ")
    settings = TurnSettings()
    events, limits, _ = track(list(map(float, probabilities)))
    matched = {event.frame: event for event in events}
    releases, calls, scores, first_checks = [], [], [], []
    cache = {}

    def evaluate(start, end, key):
        left = int(start * RATE)
        right = int(end * RATE)
        require(0 <= left < right <= i * PACKET, "Smart read beyond current packet")
        if (left, right) not in cache:
            began = perf_counter_ns()
            value = float(probability(audio[left:right]))
            timing[key].append(perf_counter_ns() - began)
            require(0 <= value <= 1, "Invalid Smart probability")
            cache[left, right] = value
        return cache[left, right]

    def live(start, end):
        stop = round(taker.last_voice / STEP)
        if not calls or calls[-1][0] != stop:
            require(i - stop == FIRST, "Unexpected Smart initial silence")
            first_checks.append(i)
        p = evaluate(start, end, "smart_check")
        calls.append([stop, i, int(start * RATE), p])
        return p

    taker = TurnTaker(settings, forbidden, live)
    for i, vad in enumerate(probabilities, start=1):
        cache.clear()
        end = i * PACKET / RATE
        began = perf_counter_ns()
        actions = taker.step(end, float(vad), STEP, False)
        timing["smart_step"].append(perf_counter_ns() - began)
        for action in actions:
            require(
                action.kind == "endpoint" and action.t == end, "Unexpected Smart action"
            )
            releases.append(i * 32)
        if i in matched:
            start = max(
                0.0, (matched[i].start + 1) * PACKET / RATE - STEP - settings.prefix_s
            )
            scores.append(evaluate(start, end, "smart_extra"))
    waits = [FIRST if p >= settings.turn_threshold else 94 for p in scores]
    stops = [event.stop for event in events]
    return {
        "smart_calls": calls,
        "first_checks": first_checks,
        "matched_p": scores,
        "waits": {"smart_once": waits},
        "releases_ms": {
            "smart": releases,
            "smart_once": schedule(stops, limits, waits),
        },
    }


def replay(audio, trace, model, timing):
    probabilities = decode_vad(trace["vad"])
    result = infer(audio, probabilities, model.probability, timing)
    require(
        len(result["matched_p"]) == len(trace["stops"]), "Smart check count mismatch"
    )
    return result
