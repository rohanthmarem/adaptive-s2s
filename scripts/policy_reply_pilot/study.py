from collections import Counter

from policy_reply_pilot import stamp
from policy_reply_pilot.render import canonical, distribution, render


def duration_matched(a, b):
    return max(a["frames"], b["frames"]) * 4 <= min(a["frames"], b["frames"]) * 5


def clean(a, b):
    return max(a["overlap_frames"], b["overlap_frames"]) == 0


def context_equal(a, b):
    return a["prior"] == b["prior"]


def exchange(a, b):
    return a["next_status"] == b["next_status"] == "partner"


def counts(pairs):
    frequency = Counter(a["text"] for a, _ in pairs)
    return {
        "pairs": len(pairs), "wordings": len(frequency),
        "top_two_wordings": sum(v for _, v in frequency.most_common(2)),
        "speakers": len({a["speaker"] for a, _ in pairs}),
        "dialogues": len({t["dialogue"] for pair in pairs for t in pair}),
        "groups": len({t["group"] for pair in pairs for t in pair}),
    }


def funnel(pairs, filters):
    remaining = list(pairs)
    result = {}
    for name, keep in filters:
        remaining = [(a, b) for a, b in remaining if keep(a, b)]
        result[name] = counts(remaining)
    return result, remaining


def routes(views):
    return {
        "source": dict(Counter(t["source"] for t in views)),
        "prompt_tokens": distribution([t["tokens"] for t in views if t["source"] == "model"]),
        "over_budget": sum(not t.get("fits", True) for t in views),
    }


def follow_up(pairs):
    return {
        "partner_on_both": sum(exchange(a, b) for a, b in pairs),
        "both_next_moves_classified": sum(a["next_reply"] is not None and b["next_reply"] is not None for a, b in pairs),
        "query_next_answer_ack_next_ack": sum((a["next_reply"], b["next_reply"]) == (1, 0) for a, b in pairs),
        "query_next_ack_ack_next_answer": sum((a["next_reply"], b["next_reply"]) == (0, 1) for a, b in pairs),
        "query_next_speaker": dict(Counter(a["next_status"] for a, _ in pairs)),
        "ack_next_speaker": dict(Counter(b["next_status"] for _, b in pairs)),
        "verified_reply_preferences": 0,
    }


def initial(pairs):
    rows = [t for pair in pairs for t in pair]
    conditions = [
        ("no_overlap", clean), ("matched_duration", duration_matched),
        ("same_dialogue", lambda a, b: a["dialogue"] == b["dialogue"]),
        ("usable_contours", lambda a, b: a["usable_contour"] and b["usable_contour"]),
        ("both_model", lambda a, b: a["transcript"].get("fits") and b["transcript"].get("fits")),
        ("both_partner_next", exchange),
        ("identical_context", context_equal),
    ]
    frequency = Counter(a["text"] for a, _ in pairs)
    dominant = {k for k, _ in frequency.most_common(2)}
    duration = [r["duration_ms"] for r in rows]
    return {
        "all": counts(pairs),
        "action_classes": dict(Counter(r["act"] for r in rows)),
        "frequency_without_raw_phrases": sorted(frequency.values(), reverse=True),
        "effective_wordings": round(len(pairs) ** 2 / sum(n ** 2 for n in frequency.values()), 3),
        "exclude_top_two": counts([(a, b) for a, b in pairs if a["text"] not in dominant]),
        "seconds": round(sum(duration) / 1000, 4),
        "duration_ms": distribution(duration),
        "overlapping_clips": sum(t["overlap_frames"] > 0 for t in rows),
        "usable_cached_contour_clips": sum(t["usable_contour"] for t in rows),
        "multiple_tokens_in_one_interval": sum(len(t["word_spans"]) != len({tuple(x) for x in t["word_spans"]}) for t in rows),
        "text_only": routes([t["transcript"] for t in rows]),
        "separate": {name: counts([(a, b) for a, b in pairs if condition(a, b)]) for name, condition in conditions},
        "cumulative": funnel(pairs, conditions)[0],
        "partner_observations_only": follow_up(pairs),
    }


def speech_checks(pairs):
    def transcript(t):
        return t["actual"]["text"]

    def correct(t):
        return canonical(transcript(t)) == canonical(t["text"])

    def same(a, b):
        return bool(transcript(a)) and transcript(a) == transcript(b)

    return {
        "clips": sum(bool(transcript(t)) for pair in pairs for t in pair),
        "correct_words_clips": sum(correct(t) for pair in pairs for t in pair),
        "both_nonempty": sum(bool(transcript(a) and transcript(b)) for a, b in pairs),
        "same_verbatim": sum(same(a, b) for a, b in pairs),
        "same_verbatim_but_wrong": sum(same(a, b) and not correct(a) for a, b in pairs),
        "same_words_including_wrong": sum(
            bool(canonical(transcript(a))) and canonical(transcript(a)) == canonical(transcript(b)) for a, b in pairs
        ),
        "both_correct_words": sum(correct(a) and correct(b) for a, b in pairs),
        "both_correct_and_verbatim": sum(same(a, b) and correct(a) for a, b in pairs),
    }


def identify(pairs, arm, settings):
    def both(test):
        return lambda a, b: test(a[arm]) and test(b[arm])

    def identical(a, b):
        return a[arm]["text"] == b[arm]["text"]

    def distinct(a, b):
        return a[arm]["full"]["id"] != b[arm]["full"]["id"]

    def informative(a, b):
        return a[arm]["markers"] != b[arm]["markers"]

    def source_pair(a, b):
        return arm in a and arm in b and bool(a[arm]["text"] and b[arm]["text"])

    views = [t[arm] for pair in pairs for t in pair if arm in t]
    steps = [
        ("both_nonempty", source_pair), ("identical_text", identical),
        ("correct_words", lambda a, b: canonical(a[arm]["text"]) == canonical(a["text"])),
        ("both_valid", both(lambda r: r["valid"])), ("both_good", both(lambda r: r["good"])),
        ("both_model", both(lambda r: r["full"]["source"] == "model")),
        ("both_in_budget", both(lambda r: r["full"]["fits"])),
        ("distinct_prompts", distinct),
    ]
    main, candidates = funnel(pairs, steps)
    for a, b in candidates:
        x, y = a[arm], b[arm]
        if x["plain"] != y["plain"] or x["plain"]["source"] != "model":
            raise ValueError("Unmatched transcript-only control")
        for left, right in ((x, y), (y, x)):
            source, prompt = render(settings, left["text"], right["cue"])
            if source != "model" or stamp(prompt) != right["full"]["prompt"]:
                raise ValueError("Swapping the cue must swap the rendered input")
    restricted, survivors = funnel(candidates, [("matched_duration", duration_matched), ("no_overlap", clean)])
    return {
        "arm": arm, "clips": len(views), "evidence": dict(Counter(t["evidence"] for t in views)),
        "full": routes([t["full"] for t in views]), "plain": routes([t["plain"] for t in views]),
        "individual_valid": sum(t["valid"] for t in views), "individual_reliable": sum(t["good"] for t in views),
        "independent_both_good": sum(both(lambda t: t["good"])(a, b) for a, b in pairs if source_pair(a, b)),
        "funnel": main | restricted,
        "exchange_and_drop_verified": len(candidates),
        "different_check_or_event_marker": counts([(a, b) for a, b in survivors if informative(a, b)]),
        "same_context": counts([(a, b) for a, b in survivors if context_equal(a, b)]),
        "same_dialogue": counts([(a, b) for a, b in survivors if a["dialogue"] == b["dialogue"]]),
        "partner_observations_only": follow_up(survivors),
    }
