import argparse
import difflib
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import finetune_data as fd

SCENARIOS = ROOT / "scripts/tone_counterfactual_scenarios.json"
WORK = ROOT / "out/finetune/tone_cf"
PILOT = fd.OUT
CUSTOM = "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit"
DESIGN = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit"
USER_VOICES = {
    "ryan": {"model": CUSTOM, "speaker": "ryan"},
    "deep_man": {"model": DESIGN, "description": "A man in his forties with a deep, natural American voice"},
    "woman_thirties": {"model": DESIGN, "description": "A woman in her thirties with a natural American accent"},
    "young_woman": {"model": DESIGN, "description": "A young woman in her twenties with a light, clear American voice"},
}
AGENT_VOICES = {"serena": {"model": CUSTOM, "speaker": "serena"}, "aiden": {"model": CUSTOM, "speaker": "aiden"}}
VOICES = {**USER_VOICES, **AGENT_VOICES}
TONES = {"tone": ("sad", "angry", "happy", "neutral"), "sarcasm": ("sarcastic", "sincere")}
GATED = ("sad", "angry", "happy")
CONTEXT_TURNS = 5
EVAL_IDS = {"t06", "t12", "t18", "t24", "t30", "t36", "t42", "t48", "s06", "s12"}
TARGET_TAKES = 3
MAX_TAKES = 7
RETAKE_STEP = 2
MAX_WER = 0.25
TARGET_MAX_WER = 0.1
GATE_MARGIN = 0.3
VOICE_PROMPT_TEXT = ("Hi, it's really nice to talk with you. I've been looking forward to catching up all week, "
                     "so tell me everything that's been going on with you lately.")
VOICE_PROMPT_DIRECTION = "a relaxed, warm, friendly conversational tone"
GAP_S = (0.2, 0.8)
OVERLAP_CHANCE = 0.15
OVERLAP_S = (0.08, 0.25)
LEAD_S = (0.4, 1.2)
TAIL_S = (1.0, 2.0)
MIN_SAMPLE_S, MAX_SAMPLE_S = 20.0, 60.0
LEVEL_RMS = 0.06
EDGE_PAD_S = 0.08
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def stable_int(text, digits=6):
    return int(hashlib.sha1(text.encode()).hexdigest()[:digits], 16)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=1))


def sentence_count(text):
    return len(re.findall(r"[.!?]+(?=\s|$)", text.strip()))


def check_scenarios(doc):
    problems = []
    ids = [s["id"] for s in doc["scenarios"]]
    if len(set(ids)) != len(ids):
        problems.append("duplicate scenario ids")
    seen_text = Counter()
    for scenario in doc["scenarios"]:
        tones = TONES[scenario["kind"]]
        if len(scenario["context"]) != CONTEXT_TURNS:
            problems.append(f"{scenario['id']}: context must have {CONTEXT_TURNS} turns")
        if set(scenario["replies"]) != set(tones):
            problems.append(f"{scenario['id']}: replies must cover {tones}")
        for tone in tones:
            if tone not in doc["user_tones"] or tone not in doc["reply_styles"]:
                problems.append(f"{scenario['id']}: no direction for {tone}")
        for reply in scenario["replies"].values():
            if not 1 <= sentence_count(reply) <= 3 or len(reply.split()) > 22:
                problems.append(f"{scenario['id']}: reply too long: {reply}")
        if len(set(scenario["replies"].values())) != len(scenario["replies"]):
            problems.append(f"{scenario['id']}: duplicate replies")
        for text in scenario["context"] + [scenario["target"]] + list(scenario["replies"].values()):
            if not text.isascii():
                problems.append(f"{scenario['id']}: non ascii text {text}")
            seen_text[text] += 1
    for text, count in seen_text.items():
        if count > 1 and len(text.split()) > 4:
            problems.append(f"text reused across scenarios: {text}")
    return problems


def make_plan(doc, eval_ids=EVAL_IDS):
    plan = {}
    user_pool, agent_pool = list(USER_VOICES), list(AGENT_VOICES)
    for kind in TONES:
        members = [s for s in doc["scenarios"] if s["kind"] == kind]
        for index, scenario in enumerate(members):
            plan[scenario["id"]] = {"kind": kind, "split": "eval" if scenario["id"] in eval_ids else "train",
                                    "user_voice": user_pool[index % len(user_pool)],
                                    "agent_voice": agent_pool[(index // 2) % len(agent_pool)],
                                    "tones": list(TONES[kind])}
    return plan


def instruction(voice, direction):
    spec = VOICES[voice]
    if "speaker" in spec:
        return f"Speak with {direction}."
    return f"{spec['description']}, speaking with {direction}."


def clip_specs(doc, plan):
    specs = []
    for voice in AGENT_VOICES:
        specs.append({"key": f"voice/{voice}", "role": "voice_prompt", "text": VOICE_PROMPT_TEXT, "voice": voice,
                      "instruct": instruction(voice, VOICE_PROMPT_DIRECTION), "takes": 1})
    for scenario in doc["scenarios"]:
        entry = plan[scenario["id"]]
        user, agent = entry["user_voice"], entry["agent_voice"]
        for index, text in enumerate(scenario["context"]):
            voice = agent if index % 2 == 0 else user
            specs.append({"key": f"{scenario['id']}/ctx{index}", "role": "context", "scenario": scenario["id"], "index": index,
                          "text": text, "voice": voice, "instruct": instruction(voice, doc["context_direction"]), "takes": 1})
        for tone in entry["tones"]:
            specs.append({"key": f"{scenario['id']}/target_{tone}", "role": "target", "scenario": scenario["id"], "tone": tone,
                          "text": scenario["target"], "voice": user, "instruct": instruction(user, doc["user_tones"][tone]),
                          "takes": TARGET_TAKES})
            specs.append({"key": f"{scenario['id']}/reply_{tone}", "role": "reply", "scenario": scenario["id"], "tone": tone,
                          "text": scenario["replies"][tone], "voice": agent,
                          "instruct": instruction(agent, doc["reply_styles"][tone]["direction"]), "takes": 1})
    return specs


def take_path(work, key, take):
    return Path(work) / "renders" / f"{key}_k{take}.wav"


def request_of(spec, take):
    return {"model": VOICES[spec["voice"]]["model"], "voice": spec["voice"], "text": spec["text"], "instruct": spec["instruct"],
            "seed": stable_int(spec["key"]) + 1000 * take}


def rendered_takes(work, spec):
    takes = []
    for take in range(MAX_TAKES):
        path = take_path(work, spec["key"], take)
        meta = path.with_suffix(".json")
        if path.exists() and meta.exists() and read_json(meta) == request_of(spec, take):
            takes.append(take)
    return takes


def takes_wanted(spec, alignment, work, gate_result=None):
    have = rendered_takes(work, spec)
    wanted = spec["takes"]
    if alignment is not None and len(have) >= wanted:
        good = [t for t in have if (alignment.get(str(take_path(work, spec["key"], t))) or {}).get("wer", 1.0) <= wer_limit(spec)]
        checked = all(str(take_path(work, spec["key"], t)) in alignment for t in have)
        if checked and not good:
            wanted = min(MAX_TAKES, len(have) + 1)
    if gate_result is not None and spec["role"] == "target" and spec["tone"] in GATED and len(have) >= wanted:
        verdict = gate_result["scenarios"].get(spec["scenario"], {}).get("verdict", {}).get(spec["tone"], {})
        if verdict and not verdict["pass"]:
            wanted = min(MAX_TAKES, len(have) + RETAKE_STEP)
    return [t for t in range(wanted) if t not in have]


def load_doc(path):
    doc = read_json(path)
    problems = check_scenarios(doc)
    if problems:
        sys.exit("scenario problems:\n" + "\n".join(problems))
    return doc


def scripts_mode(args):
    doc = load_doc(args.scenarios)
    plan = make_plan(doc)
    write_json(Path(args.work) / "plan.json", plan)
    counts = Counter((v["kind"], v["split"]) for v in plan.values())
    print(json.dumps({f"{k}:{s}": n for (k, s), n in sorted(counts.items())}))
    print(f"{len(clip_specs(doc, plan))} clips planned, voices {Counter(v['user_voice'] for v in plan.values())}")


def render(args):
    import mlx.core as mx
    from mlx_audio.tts.utils import load_model

    doc = load_doc(args.scenarios)
    plan = read_json(Path(args.work) / "plan.json")
    alignment_path = Path(args.work) / "align.json"
    alignment = read_json(alignment_path) if alignment_path.exists() else None
    gate_path = Path(args.work) / "gate.json"
    gate_result = read_json(gate_path) if args.retake and gate_path.exists() else None
    jobs = defaultdict(list)
    for spec in clip_specs(doc, plan):
        if args.only and spec.get("scenario", "voice") not in args.only and spec["key"] not in args.only:
            continue
        for take in takes_wanted(spec, alignment, args.work, gate_result):
            jobs[VOICES[spec["voice"]]["model"]].append((spec, take))
    total = sum(len(v) for v in jobs.values())
    print(f"{total} takes to render", flush=True)
    done = 0
    for model_id, model_jobs in jobs.items():
        model = load_model(model_id)
        for spec, take in model_jobs:
            request = request_of(spec, take)
            mx.random.seed(request["seed"])
            options = {"voice": VOICES[spec["voice"]]["speaker"]} if "speaker" in VOICES[spec["voice"]] else {}
            audio = np.concatenate([np.array(chunk.audio) for chunk in model.generate(
                text=spec["text"], instruct=spec["instruct"], lang_code="english", **options)])
            if model.sample_rate != fd.SAMPLE_RATE:
                sys.exit(f"unexpected TTS rate {model.sample_rate}")
            path = take_path(args.work, spec["key"], take)
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(path, audio.astype(np.float32), fd.SAMPLE_RATE)
            write_json(path.with_suffix(".json"), request)
            done += 1
            if done % 25 == 0:
                print(f"rendered {done}/{total}", flush=True)
        del model
    print(f"rendered {done}/{total}", flush=True)


def number_words(n):
    if n < 20:
        return [ONES[n]]
    if n < 100:
        return [TENS[n // 10]] + ([ONES[n % 10]] if n % 10 else [])
    if n < 1000:
        return [ONES[n // 100], "hundred"] + (number_words(n % 100) if n % 100 else [])
    if n < 10000:
        return number_words(n // 1000) + ["thousand"] + (number_words(n % 1000) if n % 1000 else [])
    return [str(n)]


def normal_tokens(text):
    out = []
    for raw in text.replace("-", " ").split():
        token = re.sub(r"[^a-z0-9']", "", raw.lower().replace("’", "'"))
        if not token:
            continue
        if token.isdigit():
            out.extend(number_words(int(token)))
        else:
            out.append(token)
    return out


def match_words(known_text, heard):
    known = known_text.split()
    known_norm = [" ".join(normal_tokens(w)) for w in known]
    heard_norm, heard_times = [], []
    for word, start, end in heard:
        for token in normal_tokens(word):
            heard_norm.append(token)
            heard_times.append((start, end))
    expanded_known, owner = [], []
    for index, token in enumerate(known_norm):
        for piece in token.split() or [""]:
            expanded_known.append(piece)
            owner.append(index)
    times = [None] * len(known)
    errors = 0
    matcher = difflib.SequenceMatcher(None, expanded_known, heard_norm, autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op != "equal":
            errors += max(i2 - i1, j2 - j1)
        if op in ("equal", "replace") and j2 > j1:
            span_start, span_end = heard_times[j1][0], heard_times[j2 - 1][1]
            members = sorted({owner[i] for i in range(i1, i2)})
            if op == "equal":
                for offset, i in enumerate(range(i1, i2)):
                    start, end = heard_times[j1 + offset]
                    current = times[owner[i]]
                    times[owner[i]] = (start, end) if current is None else (min(current[0], start), max(current[1], end))
            else:
                weights = np.array([max(1, len(known[m])) for m in members], dtype=float)
                edges = span_start + np.concatenate([[0], np.cumsum(weights)]) / weights.sum() * (span_end - span_start)
                for m, a, b in zip(members, edges[:-1], edges[1:]):
                    if times[m] is None:
                        times[m] = (float(a), float(b))
    wer = errors / max(1, len(expanded_known))
    return fill_missing(known, times), round(wer, 3)


def fill_missing(known, times):
    if all(t is None for t in times):
        return None
    filled = list(times)
    index = 0
    while index < len(filled):
        if filled[index] is not None:
            index += 1
            continue
        stop = index
        while stop < len(filled) and filled[stop] is None:
            stop += 1
        left = filled[index - 1][1] if index > 0 else max(0.0, filled[stop][0] - 0.25 * (stop - index))
        right = filled[stop][0] if stop < len(filled) else left + 0.25 * (stop - index)
        right = max(right, left + 0.04 * (stop - index))
        step = (right - left) / (stop - index)
        for k in range(index, stop):
            filled[k] = (left + step * (k - index), left + step * (k - index + 1))
        index = stop
    words, previous_start = [], 0.0
    for word, (start, end) in zip(known, filled):
        start = max(start, previous_start)
        end = max(end, start + 0.02)
        words.append([word, round(start, 3), round(end, 3)])
        previous_start = start
    return words


def speech_bounds(audio, rate=fd.SAMPLE_RATE, frame=480):
    usable = len(audio) // frame * frame
    if usable == 0:
        return 0.0, len(audio) / rate
    db = 10 * np.log10(np.mean(audio[:usable].reshape(-1, frame).astype(np.float64) ** 2, axis=1) + 1e-12)
    active = np.flatnonzero(db > max(db.max() - 35.0, -65.0))
    if len(active) == 0:
        return 0.0, len(audio) / rate
    start = max(0.0, active[0] * frame / rate - EDGE_PAD_S)
    end = min(len(audio) / rate, (active[-1] + 1) * frame / rate + EDGE_PAD_S)
    return round(start, 3), round(end, 3)


def to_16k(audio):
    from scipy.signal import resample_poly

    return resample_poly(audio, 2, 3).astype(np.float32)


def align(args):
    from adaptive_s2s.asr import WhisperASR

    doc = load_doc(args.scenarios)
    plan = read_json(Path(args.work) / "plan.json")
    out_path = Path(args.work) / "align.json"
    results = read_json(out_path) if out_path.exists() else {}
    asr = WhisperASR(args.asr_model)
    specs = clip_specs(doc, plan)
    done = 0
    for spec in specs:
        for take in rendered_takes(args.work, spec):
            path = take_path(args.work, spec["key"], take)
            stamp = path.stat().st_mtime
            if str(path) in results and results[str(path)].get("mtime") == stamp:
                continue
            audio, rate = sf.read(path, dtype="float32")
            transcript = asr.transcribe(to_16k(audio))
            heard = [(w.text, float(w.start), float(w.end)) for w in transcript.words]
            words, wer = match_words(spec["text"], heard)
            results[str(path)] = {"key": spec["key"], "take": take, "mtime": stamp, "heard": transcript.text, "wer": wer if words else 1.0,
                                  "words": words, "bounds": speech_bounds(audio)}
            done += 1
            if done % 50 == 0:
                write_json(out_path, results)
                print(f"aligned {done}", flush=True)
    write_json(out_path, results)
    bad = [(v["key"], v["take"], v["wer"], v["heard"]) for v in results.values() if v["wer"] > MAX_WER]
    print(f"aligned {done} new takes, {len(results)} total, {len(bad)} over WER {MAX_WER}")
    for row in bad[:20]:
        print("  high WER", row)


def emotion_mixture(score, path):
    from judge_panel import EMOTIONS, load_16k

    return dict(zip(EMOTIONS, (round(float(x), 4) for x in score(load_16k(str(path)))["mixture"])))


def wer_limit(spec):
    return TARGET_MAX_WER if spec["role"] == "target" else MAX_WER


def good_takes(work, spec, alignment):
    out = []
    for take in rendered_takes(work, spec):
        row = alignment.get(str(take_path(work, spec["key"], take)))
        if row and row["wer"] <= wer_limit(spec) and row["words"]:
            out.append(take)
    return out


def tone_verdict(choices):
    verdict = {}
    neutral = choices.get("neutral")
    for tone in GATED:
        choice = choices.get(tone)
        if choice is None or neutral is None:
            verdict[tone] = {"pass": False, "reason": "no_word_accurate_take"}
            continue
        mix = choice["mixture"]
        top = max(mix, key=mix.get)
        margin = mix[tone] - neutral["mixture"][tone]
        verdict[tone] = {"pass": top == tone or margin >= GATE_MARGIN, "top": top, "share": mix[tone],
                         "neutral_share": neutral["mixture"][tone], "margin": round(margin, 4)}
    return verdict


def gate(args):
    from judge_panel import emotion2vec_scorer

    doc = load_doc(args.scenarios)
    plan = read_json(Path(args.work) / "plan.json")
    alignment = read_json(Path(args.work) / "align.json")
    cache_path = Path(args.work) / "emotion2vec.json"
    cache = read_json(cache_path) if cache_path.exists() else {}
    score = None
    specs = clip_specs(doc, plan)
    by_scenario = defaultdict(dict)
    for spec in specs:
        if "scenario" in spec:
            by_scenario[spec["scenario"]][spec["key"].split("/", 1)[1]] = spec
    voice_takes = {spec["voice"]: good_takes(args.work, spec, alignment) for spec in specs if spec["role"] == "voice_prompt"}
    result = {"voice_prompts": {v: (t[0] if t else None) for v, t in voice_takes.items()}, "scenarios": {}}
    for scenario_id, clips in sorted(by_scenario.items()):
        entry = plan[scenario_id]
        chosen, problems, choices = {}, [], {}
        for name, spec in clips.items():
            takes = good_takes(args.work, spec, alignment)
            if not takes:
                problems.append(f"{name}:no_word_accurate_take")
                continue
            if spec["role"] != "target":
                chosen[name] = takes[0]
                continue
            scored = []
            for take in takes:
                path = str(take_path(args.work, spec["key"], take))
                if path not in cache:
                    if score is None:
                        score = emotion2vec_scorer()
                    cache[path] = emotion_mixture(score, path)
                scored.append((take, cache[path]))
            want = spec["tone"] if spec["tone"] in GATED or spec["tone"] == "neutral" else None
            take, mixture = max(scored, key=lambda item: item[1][want]) if want else scored[0]
            chosen[name] = take
            choices[spec["tone"]] = {"take": take, "mixture": mixture, "all_takes": {str(t): m for t, m in scored}}
        verdict = tone_verdict(choices) if entry["kind"] == "tone" else {}
        passed = not problems and all(v["pass"] for v in verdict.values())
        result["scenarios"][scenario_id] = {"kind": entry["kind"], "split": entry["split"], "pass": passed, "problems": problems,
                                            "verdict": verdict, "chosen": chosen,
                                            "target_mixtures": {t: c["mixture"] for t, c in choices.items()}}
    write_json(cache_path, cache)
    result["summary"] = gate_summary(result["scenarios"])
    write_json(Path(args.work) / "gate.json", result)
    print(json.dumps(result["summary"], indent=1))


def gate_summary(scenarios):
    tone_rows = [s for s in scenarios.values() if s["kind"] == "tone"]
    summary = {"tone_scenarios": len(tone_rows), "tone_scenarios_passed": sum(s["pass"] for s in tone_rows),
               "per_tone_pass_rate": {}, "neutral_top1_rate": None,
               "sarcasm_scenarios": sum(s["kind"] == "sarcasm" for s in scenarios.values()),
               "sarcasm_word_accurate": sum(s["kind"] == "sarcasm" and s["pass"] for s in scenarios.values()),
               "sarcasm_gate": "not gated: emotion2vec has no sarcasm class"}
    for tone in GATED:
        rows = [s["verdict"][tone]["pass"] for s in tone_rows if tone in s["verdict"]]
        summary["per_tone_pass_rate"][tone] = {"passed": sum(rows), "of": len(rows), "rate": round(sum(rows) / max(1, len(rows)), 3)}
    neutral = [s["target_mixtures"]["neutral"] for s in tone_rows if "neutral" in s["target_mixtures"]]
    if neutral:
        summary["neutral_top1_rate"] = round(sum(max(m, key=m.get) == "neutral" for m in neutral) / len(neutral), 3)
    summary["problem_counts"] = dict(Counter(p.split(":", 1)[1] for s in scenarios.values() for p in s["problems"]))
    return summary


def load_clip(work, key, take, alignment):
    path = take_path(work, key, take)
    audio, _ = sf.read(path, dtype="float32")
    row = alignment[str(path)]
    start, end = row["bounds"]
    first, last = row["words"][0][1], row["words"][-1][2]
    start, end = min(start, max(0.0, first - EDGE_PAD_S)), max(end, min(len(audio) / fd.SAMPLE_RATE, last + EDGE_PAD_S))
    a, b = int(start * fd.SAMPLE_RATE), int(end * fd.SAMPLE_RATE)
    words = [[w, round(max(0.0, s - start), 3), round(min(end - start, e - start), 3)] for w, s, e in row["words"]]
    return fd.fade(audio[a:b], 120), words


def rms(audio):
    return float(np.sqrt(np.mean(audio.astype(np.float64) ** 2) + 1e-12))


def timeline(scenario_id):
    rng = random.Random(stable_int(f"timeline:{scenario_id}"))
    lead = rng.uniform(*LEAD_S)
    steps = []
    for _ in range(CONTEXT_TURNS):
        if rng.random() < OVERLAP_CHANCE:
            steps.append(-rng.uniform(*OVERLAP_S))
        else:
            steps.append(rng.uniform(*GAP_S))
    reply_gap = rng.uniform(*GAP_S)
    tail = rng.uniform(*TAIL_S)
    return {"lead": lead, "steps": steps, "reply_gap": reply_gap, "tail": tail}


def derangement(items, seed):
    rng = random.Random(seed)
    while True:
        order = list(items)
        rng.shuffle(order)
        if all(a != b for a, b in zip(items, order)):
            return dict(zip(items, order))


def place(track, audio, start_s):
    a = int(round(start_s * fd.SAMPLE_RATE))
    track[a:a + len(audio)] += audio[:max(0, len(track) - a)]


def build_variant(scenario, entry, clips, user_tone, reply_tone, times, doc):
    agent_voice, user_voice = entry["agent_voice"], entry["user_voice"]
    segments, cursor = [], times["lead"]
    for index in range(CONTEXT_TURNS):
        audio, words = clips[f"ctx{index}"]
        speaker = fd.AGENT if index % 2 == 0 else fd.USER
        segments.append({"name": f"ctx{index}", "speaker": speaker, "start": cursor, "audio": audio, "words": words})
        cursor = max(cursor + 0.05, cursor + len(audio) / fd.SAMPLE_RATE + times["steps"][index])
    target_audio, target_words = clips[f"target_{user_tone}"]
    segments.append({"name": "target", "speaker": fd.USER, "start": cursor, "audio": target_audio, "words": target_words})
    cursor += len(target_audio) / fd.SAMPLE_RATE + times["reply_gap"]
    reply_audio, reply_words = clips[f"reply_{reply_tone}"]
    segments.append({"name": "reply", "speaker": fd.AGENT, "start": cursor, "audio": reply_audio, "words": reply_words})
    end = cursor + len(reply_audio) / fd.SAMPLE_RATE + times["tail"]
    padded = max(0.0, MIN_SAMPLE_S - end)
    total = int(np.ceil(max(end, MIN_SAMPLE_S) * fd.SAMPLE_RATE))
    tracks = {fd.AGENT: np.zeros(total, np.float32), fd.USER: np.zeros(total, np.float32)}
    alignments, target_span = [], None
    for segment in segments:
        place(tracks[segment["speaker"]], segment["audio"], segment["start"])
        for word, s, e in segment["words"]:
            alignments.append([word, [round(segment["start"] + s, 3), round(segment["start"] + e, 3)], segment["speaker"]])
        if segment["name"] == "target":
            target_span = (segment["start"], segment["start"] + len(segment["audio"]) / fd.SAMPLE_RATE)
    alignments.sort(key=lambda a: (a[1][0], a[1][1]))
    turns = fd.group_turns(alignments)
    for turn in turns:
        is_target = turn["speaker"] == fd.USER and abs(turn["start"] - target_span[0]) < 0.5
        turn["emotion"] = user_tone if is_target else None
    style = doc["reply_styles"][reply_tone]["style"]
    base = f"tcf-{scenario['id']}"
    origin = {"kind": "synthetic_counterfactual" if user_tone == reply_tone else "synthetic_shuffled_control",
              "dataset": "tone_counterfactual", "scenario": scenario["id"], "scenario_kind": entry["kind"],
              "episode_id": f"tone_cf:{scenario['id']}", "split_group": f"tone_cf:{scenario['id']}", "split": entry["split"],
              "agent_speaker": f"tts:{agent_voice}", "user_speaker": f"tts:{user_voice}",
              "target_span_s": [round(target_span[0], 3), round(target_span[1], 3)],
              "target_start_sample": int(round(target_span[0] * fd.SAMPLE_RATE)), "padded_tail_s": round(padded, 3)}
    counterfactual = {"base_sample": base, "user_tone": user_tone, "reply_tone": reply_tone, "target_reply_style": style,
                      "tts_voice": {"user": user_voice, "agent": agent_voice},
                      "tts_model": {"user": VOICES[user_voice]["model"], "agent": VOICES[agent_voice]["model"]},
                      "target_text": scenario["target"], "reply_text": scenario["replies"][reply_tone],
                      "variants": [f"{base}-{t}" for t in entry["tones"]]}
    sidecar = {"alignments": alignments, "turns": turns, "text_prompt": fd.TEXT_PROMPT,
               "voice_prompt": f"../voice/syn-{agent_voice}.wav", "origin": origin, "counterfactual": counterfactual}
    return tracks, sidecar


def scenario_clips(work, scenario, entry, chosen, alignment):
    clips, gains = {}, {}
    for name, take in chosen.items():
        clips[name] = load_clip(work, f"{scenario['id']}/{name}", take, alignment)
    for parity, label in ((0, "agent"), (1, "user")):
        levels = [rms(clips[f"ctx{i}"][0]) for i in range(CONTEXT_TURNS) if i % 2 == parity]
        gains[label] = LEVEL_RMS / float(np.median(levels))
    scaled = {}
    for name, (audio, words) in clips.items():
        is_user = name.startswith("target") or (name.startswith("ctx") and int(name[3:]) % 2 == 1)
        scaled[name] = (audio * gains["user" if is_user else "agent"], words)
    peak = max(float(np.max(np.abs(a))) for a, _ in scaled.values())
    if peak > 0.98:
        scaled = {n: (a * (0.98 / peak), w) for n, (a, w) in scaled.items()}
    return scaled


def write_voice_prompts(work, root, gate_result, alignment):
    for voice, take in gate_result["voice_prompts"].items():
        if take is None:
            sys.exit(f"no usable voice prompt for {voice}")
        audio, _ = load_clip(work, f"voice/{voice}", take, alignment)
        audio = audio[:int(fd.VOICE_PROMPT_S * fd.SAMPLE_RATE)]
        audio = audio * (LEVEL_RMS / rms(audio))
        sf.write(Path(root) / "voice" / f"syn-{voice}.wav", fd.fade(np.clip(audio, -0.98, 0.98)), fd.SAMPLE_RATE, subtype="PCM_16")


def assemble_dataset(doc, plan, gate_result, alignment, work, root, seed=0):
    root = Path(root)
    for sub in ("synthetic", "synthetic_control", "voice", "manifests"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("synthetic", "synthetic_control"):
        for old in (root / sub).glob("tcf-*"):
            old.unlink()
    write_voice_prompts(work, root, gate_result, alignment)
    records = {"train_synthetic": [], "eval_synthetic": [], "train_synthetic_shuffled": []}
    durations = []
    for scenario in doc["scenarios"]:
        verdict = gate_result["scenarios"].get(scenario["id"])
        if not verdict or not verdict["pass"]:
            continue
        entry = plan[scenario["id"]]
        clips = scenario_clips(work, scenario, entry, verdict["chosen"], alignment)
        times = timeline(scenario["id"])
        tones = entry["tones"]
        pairings = [("synthetic", t, t) for t in tones]
        if entry["split"] == "train":
            mapping = derangement(tones, stable_int(f"derange:{scenario['id']}"))
            pairings += [("synthetic_control", t, mapping[t]) for t in tones]
        for folder, user_tone, reply_tone in pairings:
            tracks, sidecar = build_variant(scenario, entry, clips, user_tone, reply_tone, times, doc)
            sample_id = f"tcf-{scenario['id']}-{user_tone}" if folder == "synthetic" else f"tcf-{scenario['id']}-{user_tone}-reply-{reply_tone}"
            wav = root / folder / f"{sample_id}.wav"
            fd.write_stereo(wav, tracks[fd.AGENT], tracks[fd.USER])
            wav.with_suffix(".json").write_text(json.dumps(sidecar))
            record = fd.index_record(sample_id, wav, sidecar)
            record.update({"user_tone": user_tone, "reply_tone": reply_tone, "scenario": scenario["id"], "scenario_kind": entry["kind"]})
            durations.append(record["duration"])
            if folder == "synthetic_control":
                records["train_synthetic_shuffled"].append(record)
            else:
                records["train_synthetic" if entry["split"] == "train" else "eval_synthetic"].append(record)
    rng = random.Random(seed)
    for name, rows in records.items():
        order = sorted(rows, key=lambda r: r["id"])
        rng.shuffle(order)
        fd.write_jsonl(root / "manifests" / fd.MANIFESTS[name], [{"path": r["path"], "duration": r["duration"]} for r in order])
    fd.write_jsonl(root / "synthetic_samples.jsonl", [r for rows in records.values() for r in rows])
    return records


def summary_stats(records, gate_result=None):
    out = {}
    for name, rows in records.items():
        per_tone = defaultdict(lambda: {"samples": 0, "seconds": 0.0})
        for r in rows:
            per_tone[r["user_tone"]]["samples"] += 1
            per_tone[r["user_tone"]]["seconds"] += r["duration"]
        out[name] = {"samples": len(rows), "scenarios": len({r["scenario"] for r in rows}),
                     "hours": round(sum(r["duration"] for r in rows) / 3600, 4),
                     "duration_s": [round(min((r["duration"] for r in rows), default=0), 2), round(max((r["duration"] for r in rows), default=0), 2)],
                     "per_user_tone": {t: {"samples": v["samples"], "minutes": round(v["seconds"] / 60, 2)} for t, v in sorted(per_tone.items())}}
    if gate_result:
        out["gate"] = gate_result["summary"]
    return out


def assemble(args):
    doc = load_doc(args.scenarios)
    plan = read_json(Path(args.work) / "plan.json")
    gate_result = read_json(Path(args.work) / "gate.json")
    alignment = read_json(Path(args.work) / "align.json")
    records = assemble_dataset(doc, plan, gate_result, alignment, args.work, args.root, args.seed)
    stats = summary_stats(records, gate_result)
    write_json(Path(args.work) / "summary.json", stats)
    print(json.dumps(stats, indent=1))


def validate(args):
    report = fd.validate_dataset(args.root, verbose=False)
    synthetic = {k: v for k, v in report["manifests"].items() if "synthetic" in k}
    print(json.dumps({"ok": report["ok"], "failures": report["failures"], "synthetic_manifests": synthetic,
                      "other_manifests": {k: v["samples"] for k, v in report["manifests"].items() if k not in synthetic}}, indent=1))
    write_json(Path(args.work) / "validate.json", report)
    if not report["ok"]:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["scripts", "render", "align", "gate", "assemble", "validate"])
    parser.add_argument("--scenarios", type=Path, default=SCENARIOS)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--root", type=Path, default=PILOT)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--asr-model", default="small.en")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--retake", action="store_true")
    args = parser.parse_args()
    {"scripts": scripts_mode, "render": render, "align": align, "gate": gate, "assemble": assemble, "validate": validate}[args.mode](args)


if __name__ == "__main__":
    main()
