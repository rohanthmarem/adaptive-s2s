import math
import re
from dataclasses import dataclass

SYSTEM = "<|message_system|>"
USER = "<|message_user|>"
MODEL = "<|message_model|>"
TEXT = "<|content_text|>"
THINKING = "<|content_thinking|>"
END = "<|end_message|>"
END_SAMPLING = "<|content_model_end_sampling|>"
STOP = (END_SAMPLING, END, USER, MODEL)
MARKERS = (*STOP, SYSTEM, TEXT, THINKING)
PREFIX = re.compile(r"^\W*answer\s*:\s*", re.I)
HIDDEN = re.compile(r"<\||</?(?:think|analysis|reasoning)>", re.I)
ARMS = ("literal", "factual")


class InvalidSignal(ValueError):
    pass


def prompt(system, transcript):
    if not transcript.strip() or not system.strip():
        raise InvalidSignal("missing_prompt")
    if re.search(r"</?(?:think|analysis|reasoning)>", transcript, re.I):
        raise InvalidSignal("unsafe_input")
    user = transcript.replace("<|", "< |")
    return (
        f"{SYSTEM}{TEXT}{system}{END}{SYSTEM}{TEXT}Thinking effort level: 0{END}"
        f"{USER}{TEXT}{user}{END}{MODEL}{TEXT}"
    )


def integer(value):
    return type(value) is int and value >= 0


def checked_markers(ids):
    if (
        set(ids) != set(MARKERS)
        or any(not integer(x) for x in ids.values())
        or len(set(ids.values())) != len(MARKERS)
    ):
        raise InvalidSignal("marker_tokenization")


def body(text, markers, config, lora, *, probabilities=True):
    checked_markers(markers)
    if not text.endswith(MODEL + TEXT) or THINKING in text:
        raise InvalidSignal("unsafe_prompt")
    return {
        "prompt": text,
        "id_slot": 0,
        "stream": True,
        "return_tokens": True,
        "n_predict": config["n_predict"],
        "temperature": 0,
        "top_p": 0.95,
        "cache_prompt": False,
        "backend_sampling": False,
        "n_probs": config["n_probs"] if probabilities else 0,
        "post_sampling_probs": False,
        "stop": list(STOP),
        "logit_bias": [[markers[THINKING], False]],
    } | ({"lora": lora} if lora is not None else {})


def log_probability(item):
    value = item.get("logprob")
    if (
        "prob" in item or "top_probs" in item or type(value) not in (int, float)
        or not math.isfinite(value) or value > 0 or math.exp(value) == 0
    ):
        raise InvalidSignal("invalid_logprob")
    return value


def confidence(chosen, count, banned):
    if not isinstance(chosen, dict) or not integer(chosen.get("id")):
        raise InvalidSignal("invalid_token_id")
    alternatives = chosen.get("top_logprobs")
    if type(alternatives) is not list or len(alternatives) != count or count < 2:
        raise InvalidSignal("expected_top_k")
    ids = set()
    probs = []
    best = None
    observed = None
    previous = math.inf
    for item in alternatives:
        if not isinstance(item, dict):
            raise InvalidSignal("invalid_candidate")
        index = item.get("id")
        value = log_probability(item)
        if not integer(index) or index in ids or value > previous:
            raise InvalidSignal("malformed_ranking")
        ids.add(index)
        previous = value
        if best is None and index != banned:
            best = value
        if index == chosen["id"]:
            if item.get("bytes") != chosen.get("bytes"):
                raise InvalidSignal("mismatched_piece")
            observed = value
        probs.append(math.exp(value))
    emitted = log_probability(chosen)
    if observed != emitted or best != emitted or chosen["id"] == banned:
        raise InvalidSignal("ungrounded_greedy_choice")
    total = math.fsum(probs)
    if total > 1.001 or probs[0] == probs[-1] or total <= probs[0]:
        raise InvalidSignal("degenerate_probabilities")
    entropy = -math.fsum((p / total) * math.log(p / total) for p in probs)
    return max(0.0, min(1.0, 1.0 - entropy / math.log(count))), emitted


@dataclass(frozen=True)
class Piece:
    start: int
    end: int
    first: float
    logprob: float


def summarize(text, pieces):
    prefix = PREFIX.match(text)
    first = prefix.end() if prefix else 0
    content = [
        piece for piece in pieces
        if any(c.isalnum() for c in text[max(first, piece.start):piece.end])
    ]
    if not content:
        raise InvalidSignal("no_answer_tokens")
    return {
        "first": content[0].first,
        "minimum": min(p.logprob for p in content),
        "content_tokens": len(content),
    }


def parse(chunks, markers, count, limit):
    checked_markers(markers)
    pieces = []
    text = ""
    stop = False
    terminated = False
    timing = {}
    for packet in chunks:
        if (
            stop or not isinstance(packet, dict) or "error" in packet
            or any(packet.get(k) for k in ("reasoning_content", "reasoning", "analysis", "truncated"))
        ):
            raise InvalidSignal("unsafe_stream")
        slot = packet.get("id_slot", 0)
        if type(slot) is not int or (slot != 0 and not (slot == -1 and packet.get("stop") is False)):
            raise InvalidSignal("unexpected_slot")
        chunk = packet.get("content", "")
        ids = packet.get("tokens", [])
        stop = packet.get("stop") is True
        if packet.get("timings"):
            timing = packet["timings"]
        if packet.get("stop_type") == "limit" or packet.get("stopped_limit"):
            raise InvalidSignal("truncated_answer")
        if not isinstance(chunk, str) or not isinstance(ids, list) or not all(integer(i) for i in ids):
            raise InvalidSignal("invalid_chunk")
        if markers[THINKING] in ids:
            raise InvalidSignal("unexpected_control")
        if len(ids) == 1 and ids[0] in {markers[k] for k in STOP}:
            if chunk not in ("", *STOP):
                raise InvalidSignal("unexpected_stop_payload")
            terminated = True
            continue
        if not chunk:
            if not stop and (ids or packet.get("completion_probabilities")):
                raise InvalidSignal("unmatched_chunk")
            continue
        if terminated or HIDDEN.search(text + chunk):
            raise InvalidSignal("unexpected_control")
        if len(ids) != 1 or ids[0] in markers.values():
            raise InvalidSignal("missing_token_alignment")
        if count:
            records = packet.get("completion_probabilities")
            if not isinstance(records, list) or len(records) != 1:
                raise InvalidSignal("missing_probabilities")
            selected = records[0]
            if (
                not isinstance(selected, dict)
                or selected.get("id") != ids[0]
                or selected.get("bytes") != list(chunk.encode("utf-8"))
                or selected.get("token") != chunk
            ):
                raise InvalidSignal("invalid_token_alignment")
            signal, logprob = confidence(selected, count, markers[THINKING])
            pieces.append(Piece(len(text), len(text) + len(chunk), signal, logprob))
        text += chunk
    n = timing.get("predicted_n")
    size = timing.get("prompt_n")
    if (
        not stop or not integer(n) or not 0 < n < limit or timing.get("cache_n") != 0
        or not integer(size) or size == 0 or not any(c.isalnum() for c in text)
    ):
        raise InvalidSignal("missing_or_non_cold_completion")
    if re.search(r"(?im)^\s*(?:analysis|reasoning|thoughts?|chain of thought)\s*:", text):
        raise InvalidSignal("unexpected_control")
    result = {"answer": text.strip(), "output_tokens": n, "prompt_tokens": size}
    if count:
        result.update(summarize(text, pieces))
    return result
