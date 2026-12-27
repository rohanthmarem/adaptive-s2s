from __future__ import annotations

from contextlib import ExitStack
from statistics import mean, median
from time import perf_counter


def candidate(segments, tokenizer, prepend, append):
    ids = [i for segment in segments for i in segment["tokens"] if i < tokenizer.eot]
    words, _ = tokenizer.split_to_word_tokens([*ids, tokenizer.eot])
    units = []
    for word in reversed(words[:-1]):
        if units and word.startswith(" ") and word.strip() in prepend:
            units[-1] = word + units[-1]
        else:
            units.append(word)
    joined = []
    for word in reversed(units):
        if joined and not joined[-1].endswith(" ") and word in append:
            joined[-1] += word
        else:
            joined.append(word)
    return " ".join(w.strip() for w in joined if w.strip())


def milliseconds():
    return 1000 * perf_counter()


def profile(model, recognize, clock=milliseconds):
    from unittest.mock import patch

    totals = {
        "encode_ms": 0.0,
        "search_ms": 0.0,
        "alignment_ms": 0.0,
        "find_alignment_ms": 0.0,
        "preview_ms": 0.0,
    }
    searches = alignments = 0
    complete = False
    proposed = ""
    ready = None
    encode = model.encode
    search = model.generate_with_fallback
    split = model._split_segments_by_timestamps
    align = model.add_word_timestamps
    find = model.find_alignment

    def timed(key, method, *args, **kwargs):
        started = clock()
        result = method(*args, **kwargs)
        totals[key] += clock() - started
        return result

    def generate(*args, **kwargs):
        nonlocal searches
        searches += 1
        return timed("search_ms", search, *args, **kwargs)

    def boundaries(*args, **kwargs):
        nonlocal complete
        result = split(*args, **kwargs)
        complete = result[2]
        return result

    def timestamp(groups, tokenizer, output, frames, prepend, append, **kwargs):
        nonlocal alignments, proposed, ready
        alignments += 1
        if (
            searches == alignments == 1
            and complete
            and len(groups) == 1
            and groups[0]
            and groups[0][0]["seek"] == 0
        ):
            proposed = timed("preview_ms", candidate, groups[0], tokenizer, prepend, append)
            if proposed:
                ready = clock()
        return timed("alignment_ms", align, groups, tokenizer, output, frames, prepend, append, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(model, "encode", lambda *a, **k: timed("encode_ms", encode, *a, **k))
        )
        stack.enter_context(patch.object(model, "generate_with_fallback", generate))
        stack.enter_context(patch.object(model, "_split_segments_by_timestamps", boundaries))
        stack.enter_context(
            patch.object(model, "find_alignment", lambda *a, **k: timed("find_alignment_ms", find, *a, **k))
        )
        stack.enter_context(patch.object(model, "add_word_timestamps", timestamp))
        start = clock()
        actual = recognize()
        end = clock()
    hit = ready is not None and searches == alignments == 1 and proposed == actual.text and bool(actual.words)
    return actual, {
        **totals,
        "asr_ms": end - start,
        "searches": searches,
        "alignments": alignments,
        "offered": ready is not None,
        "hit": hit,
        "preview_at_ms": ready - start if ready is not None else None,
        "lead_ms": end - ready if hit else 0.0,
    }


def summarize(records, prompt_ms):
    if not records or not prompt_ms:
        raise ValueError("Missing ASR or prompt timings")
    hits = sum(r["hit"] for r in records)
    offers = sum(r["offered"] for r in records)
    gross = mean(min(r["lead_ms"], prompt) for r in records for prompt in prompt_ms)
    overhead = mean(r["preview_ms"] for r in records)
    net = gross - overhead - 40 * (offers - hits) / len(records)
    return {
        "n": len(records),
        "offers": offers,
        "hits": hits,
        "alignment_median_ms": round(median(r["alignment_ms"] for r in records), 4),
        "uncapped_mean_lead_ms": round(mean(r["lead_ms"] for r in records), 4),
        "mean_preview_overhead_ms": round(overhead, 4),
        "gross_ms": round(gross, 4),
        "net_40ms_miss": round(net, 4),
        "net_75pct_route_match_40ms_miss": round(
            0.75 * gross - overhead - 40 * (offers - 0.75 * hits) / len(records), 4
        ),
        "alignment_only_ceiling_under_100ms": gross < 100,
    }
