import math
import re
from bisect import bisect_left


def _word(words, number):
    if type(number) is not int or not 1 <= number <= len(words):
        raise ValueError("Word reference outside transcript")
    return {"word": number, "text": words[number - 1]["text"].strip()}


def _position(alert, words, starts, at):
    i = alert["word_index"]
    if i is not None:
        if type(i) is not int:
            raise ValueError("Invalid alert word")
        item = _word(words, i + 1)
        if alert["event"] == "filled_pause" and re.fullmatch(
            r"(?:u+h*m+|u+h+|e+r+(?:m+)?)", item["text"].casefold().strip(".,!?…;:")
        ):
            return item
        return {"near_word": i + 1}
    right = bisect_left(starts, at)
    if (
        0 < right < len(words)
        and starts[right] - at <= 480
        and 0 <= at - words[right - 1]["end"] * 1000 <= 480
    ):
        return {"after_word": right, "before_word": right + 1}
    return {}


def _windows(words):
    latest = {}
    for row in words:
        tone = row.get("tone_prefix")
        if not tone or tone["count"] < 8:
            continue
        end = tone["target_end_ms"]
        top, score = max(tone["probs"].items(), key=lambda item: item[1])
        if not 0 <= score <= 1 or not 0 < tone["count"] * 80 <= end:
            raise ValueError("Invalid tone prefix")
        latest[(end - 1) // 2560] = {
            "start_ms": end - tone["count"] * 80,
            "end_ms": end,
            "top": top,
            "score": round(score, 3),
        }
    return list(latest.values())


def view(note, *, include_tone=False):
    words = note["words"]
    starts = [w["start"] * 1000 for w in words]
    cues = []
    for alert in note.get("alerts", []):
        if (
            alert["event"] not in ("filled_pause", "laugh")
            or not 0 <= alert["start_ms"] < alert["end_ms"] <= note["audio_ms"]
        ):
            raise ValueError("Unexpected audible interval")
        at = (alert["start_ms"] + alert["end_ms"]) // 2
        cues.append(
            {"cue": alert["event"], "at_ms": at, **_position(alert, words, starts, at)}
        )
    for mark in note["highlights"]:
        item = _word(words, mark["word"])
        src = words[mark["word"] - 1]
        if any(
            mark[k] != src[k] for k in ("start", "end", "text")
        ) or not math.isfinite(mark["end"]):
            raise ValueError("Word emphasis does not match transcript")
        at = round(500 * (mark["start"] + mark["end"]))
        cues.append({"cue": "emphasis", "at_ms": at, **item})
    result = {
        "transcript": note["text"],
        "delivery": sorted(cues, key=lambda row: row["at_ms"]),
    }
    if include_tone:
        result["model_tone"] = _windows(words)
    return result
