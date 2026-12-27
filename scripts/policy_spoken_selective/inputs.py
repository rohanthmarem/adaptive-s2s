import json
from collections import Counter, defaultdict
from types import SimpleNamespace

from adaptive_s2s.focus_cue import mark
from inkling_duplex.engine import join_user_fragments
from inkling_duplex.llm import Turn, render_prompt
from policy_spoken_data import BASE, ROOT, read
from policy_spoken_question.screen import CASES, DESIGN, DIR, control_settings, delivery, request
from policy_spoken_question.transfer import POLICY, public_input
from policy_spoken_selective import RELATION, selective_question, unmarked
from stress_understanding_source import WORK, counterparts, stress_test

EXP = BASE / "selective"
ASR = ROOT / "out/synthesis/spoken_reasoning/held/asr.jsonl"
AMI = ROOT / "out/policy/checks/frozen"
PROBES = read(EXP / "probes.json")
VARIANTS = ("broad", "unmarked_only", "relation_only", "combined")
TIMINGS = ("v6_raw", "v6_realigned", "v6_aligned")
MARKED = {
    "rise": ("fall", "rise"),
    "drawn_out": ("usual", "long"),
    "brief": ("usual", "short"),
    "slow": ("stable", "slower"),
    "fast": ("stable", "faster"),
    **{s: ("neutral", s) for s in ("calm", "happy", "sad", "angry", "fearful", "surprised", "disgusted")},
    **{s: ("tone=neutral", s) for s in (
        "energy=quiet", "energy=loud", "valence=pos", "valence=neg", "arousal=low", "arousal=high",
        "appeal=high", "uncertain=likely", "hesitation=high", "urgency=high", "inhale=likely",
        "cutoff=likely", "filler=likely",
    )},
    **{s: ("evidence=good", f"evidence=good {s}") for s in ("heard=laugh@750ms", "heard=filled_pause@300ms")},
}


def choices(settings, user, prior=()):
    history = [*prior, user]
    trace = {}
    selected = selective_question(settings, history, enabled=True, local_delivery=True, decision=trace)
    turns = join_user_fragments(selected.turns) if settings.join_unspoken else selected.turns
    prompt = "" if selected.direct else render_prompt(settings.system, turns, effort=settings.effort)
    combined = {**trace, "prompt": prompt, "direct": selected.direct}
    _, baseline = request(settings, history, "baseline")
    path, broad = request(settings, history)
    if path == "plain":
        if broad != request(settings, [Turn("user", user.text)], "baseline")[1] or prior:
            raise ValueError("A third prompt or a history change")
    elif baseline != broad:
        raise ValueError("Invalid simulated or archived cue")
    ordinary = path == "plain" and unmarked(user)
    relation = path == "plain" and RELATION.fullmatch(user.text) is not None
    if combined != (broad if ordinary and relation else baseline):
        raise ValueError("Callback disagrees with declared intervention")
    return {
        "guarded": baseline, "broad": broad, "unmarked_only": broad if ordinary else baseline,
        "relation_only": broad if relation else baseline, "combined": combined,
    }


def marked(text, signal):
    if signal in DESIGN["signals"]:
        return delivery(text, signal)
    cue = delivery(text, "ordinary")
    if signal in ("first", "last"):
        parts = text.split()
        index = 1 if signal == "first" else len(parts)
        word = parts[index - 1].rstrip("?")
        return cue + f" emphasis=w{index}({word})"
    prefix, tail = cue.rsplit('" ', 1)
    return prefix + '" ' + tail.replace(*MARKED[signal])


def counts(settings, texts, signal="ordinary", prior=()):
    result = Counter(dict.fromkeys((*VARIANTS, "n", "direct", "silent"), 0))
    for text in texts:
        result["n"] += 1
        if not text:
            result["silent"] += 1
            continue
        jobs = choices(settings, Turn("user", text, marked(text, signal)), prior)
        result["direct"] += bool(jobs["guarded"]["direct"])
        for variant in VARIANTS:
            result[variant] += jobs[variant] != jobs["guarded"]
    return dict(result)


def challenge():
    settings = control_settings()
    facts = PROBES["facts"]
    by_kind = {key: counts(settings, PROBES[key]) for key in ("language", *DESIGN["protected"], "ambiguous")}
    same_words = {s: counts(settings, facts, s) for s in (*DESIGN["signals"], *MARKED, "first", "last")}
    previous = {
        str(i): counts(settings, facts + PROBES["ambiguous"], prior=(Turn("user", t), Turn("assistant", "Okay.")))
        for i, t in enumerate(PROBES["prior"])
    }
    injection = Counter({"failed": 0})
    for text in (facts[0], PROBES["social"][0], PROBES["language"][0]):
        user = Turn("user", text)
        for tail in (*PROBES["adversarial_tail"], *CASES["tamper"]):
            history = [Turn("user", text, json.dumps(text) + " " + tail)]
            path = selective_question(settings, history, enabled=True, local_delivery=True)
            injection["malformed"] += 1
            injection["failed"] += path.turns != [user] or path.route != "no_trusted_cue"
        for signal in DESIGN["signals"]:
            path = selective_question(settings, [Turn("user", text, delivery(text, signal))], enabled=True)
            injection["unattested"] += 1
            injection["failed"] += path.turns != [user] or path.route != "no_trusted_cue"
    return {"fresh": by_kind, "same_words": same_words, "prior": previous, "injection": dict(injection)}


def asr_cases():
    settings = control_settings()
    with ASR.open() as lines:
        numeric = counts(settings, (json.loads(line)["heard"] for line in lines))
    result = {"synthetic_numeric_asr": numeric}
    for name, split in (("punctuation", "scene_test"), ("inform_vs_elicit", "scene_function")):
        groups = defaultdict(Counter)
        with (AMI / (split + ".jsonl")).open() as lines:
            for row in map(json.loads, lines):
                groups[row["speaker"], row["text"]][row["target"]] += 1
        matched = [text + "?" for (_, text), labels in groups.items() if len(labels) == 2]
        result[name] = {
            "cross_label_pairs": sum(c[0] * c[1] for c in groups.values()),
            "speaker_wordings": len(matched),
            **{s: counts(settings, matched, s) for s in ("ordinary", "check")},
            "all_positive_questions": counts(settings, (t + "?" for (_, t), c in groups.items() if c[1])),
        }
    return result


def stress(timing):
    seen = {}
    settings = control_settings()
    with (WORK / (timing + ".jsonl")).open() as lines:
        for row in map(json.loads, lines):
            words = [w | {"focus_id": w.get("focus_id") or 0} for w in row["words"]]
            text = " ".join(w["text"].strip() for w in words)
            if not text or row["id"] in seen:
                raise ValueError("Empty or duplicate stress record")
            span = SimpleNamespace(word_start=1, word_end=len(words), evidence="good")
            emphasis = mark(text, words, [span], 0)
            cue = delivery(text, "ordinary") + (f" {emphasis}" if emphasis else "")
            jobs = choices(settings, Turn("user", text, cue))
            seen[row["id"]] = (text, emphasis, jobs)
    questions = stress_test()
    pairs = [(seen[a], seen[b]) for a, b in counterparts(questions).items() if a < b]
    if seen.keys() != {q.id for q in questions} or len(pairs) != 99 or len(seen) != 218:
        raise ValueError("Unexpected coverage of locked stress records")
    eligible = [(a, b) for a, b in pairs if a[1] and b[1] and a[1].partition("(")[0] != b[1].partition("(")[0]]
    identical = [(a, b) for a, b in eligible if a[0] == b[0]]

    def distinct(left, right):
        return bool(left and right and left != right)

    return {
        "n": len(seen), "marked": sum(bool(item[1]) for item in seen.values()),
        "pairs": len(pairs), "equal_asr_pair": sum(a[0] == b[0] for a, b in pairs),
        "both_marked_different_focus": len(eligible),
        "both_marked_different_focus_and_identical_text": len(identical),
        "distinct_prompt_retained": {
            v: sum(distinct(a[2][v]["prompt"], b[2][v]["prompt"]) for a, b in identical)
            for v in ("guarded", *VARIANTS)
        },
        "cue_removals": {v: sum(jobs[v] != jobs["guarded"] for _, _, jobs in seen.values()) for v in VARIANTS},
    }


def regressions():
    settings = control_settings()
    transfer = read(DIR / "transfer.json")
    old = defaultdict(Counter)

    def record(group, text, prior=(), cue=None):
        jobs = choices(settings, Turn("user", text, cue or delivery(text, "ordinary")), prior)
        old[group]["n"] += 1
        old[group]["direct"] += bool(jobs["guarded"]["direct"])
        for key in VARIANTS:
            old[group][key] += int(jobs[key] != jobs["guarded"])

    for source in ("grounding_scope_cases", "grounding_scope_paraphrases"):
        data = read(POLICY / (source + ".json"))
        for name, items in data.items():
            if isinstance(items, list):
                for t in items:
                    if name.endswith("_prior"):
                        record(name, data["followup"], (Turn("user", t), Turn("assistant", "Okay.")))
                    else:
                        record(name, t)
    for _, question, context, *_ in read(POLICY / "grounding_cases.json")["audit"]:
        record("absent", question)
        for role in ("user", "assistant"):
            record(role + "_source", question, (Turn(role, context),))
    for panel in read(ROOT / "scripts/phase5_extra_scenarios.json").values():
        for row in panel:
            record("phase5", row["user_text"], (Turn("assistant", row["context"]),))
            record("phase5_without_context", row["user_text"])
    path = ROOT / read(POLICY / "grounding_protocol.json")["legacy"]["q2"][0]
    with path.open() as rows:
        for row in map(json.loads, rows):
            cue = row["cue_suffix"]
            record("phase4", json.JSONDecoder().raw_decode(cue)[0], cue=cue)
    return {
        "old": {name: dict(total) for name, total in old.items()},
        **{key: counts(settings, data) for key, data in (
            ("observed", (f"{q} {f}?" for q in CASES["observed_stems"] for f in CASES["observed_formats"])),
            ("ifeval", (json.loads(line)["prompt"] for line in public_input("ifeval").splitlines())),
        )},
        **{
            name: {group: counts(settings, src[group]) for group in ("facts", *DESIGN["protected"])}
            for name, src in (("development", CASES), ("transfer", transfer))
        },
    }
