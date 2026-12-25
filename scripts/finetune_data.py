import argparse
import glob
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "out/bench/raw"
SOURCES = {"emotional": RAW / "trelis-duplex-emotional", "podcasts": RAW / "trelis-duplex-podcasts"}
OUT = ROOT / "out/finetune/pilot"
SNAPSHOT = Path.home() / ".cache/huggingface/hub/models--nvidia--personaplex-7b-v1/snapshots/fdaf4090a61cb315c138a1faee287ffd6c716309"
MIMI_WEIGHTS = SNAPSHOT / "tokenizer-e351c8d8-checkpoint125.safetensors"
SPM_MODEL = SNAPSHOT / "tokenizer_spm_32k_3.model"

SAMPLE_RATE = 24000
FRAME_RATE = 12.5
SAMPLES_PER_FRAME = 1920
DECODE_WINDOW = 2500
DECODE_WARMUP = 250
CONTEXT_FRAMES = 2048
DURATION_SEC = 120.0
PROMPT_BUDGET_FRAMES = 140
SILENCE_FRAMES = 6
MAX_PIECE_S = 105.0
MIN_PIECE_S = 30.0
CUT_GAP_S = 0.4
TURN_GAP_S = 0.6
VOICE_PROMPT_S = 7.5
MIN_WORDS_PER_SPEAKER = 10
AGENT, USER = "SPEAKER_BROKER", "SPEAKER_CLIENT"
TEXT_PROMPT = "You enjoy having a good conversation."
KINDS = ("real", "shuffled_control", "synthetic_counterfactual", "synthetic_shuffled_control")
SYNTHETIC_KINDS = ("synthetic_counterfactual", "synthetic_shuffled_control")
MANIFESTS = {"train": "train.jsonl", "eval": "eval.jsonl", "train_shuffled": "train_shuffled.jsonl",
             "train_synthetic": "train_synthetic.jsonl", "eval_synthetic": "eval_synthetic.jsonl",
             "train_synthetic_shuffled": "train_synthetic_shuffled.jsonl"}
SYNTHETIC_MANIFEST_KIND = {"train_synthetic": "synthetic_counterfactual", "eval_synthetic": "synthetic_counterfactual",
                           "train_synthetic_shuffled": "synthetic_shuffled_control"}
CALM_LABELS = {"neutral", "none", None}
ENERGY_FRAME = 480
MIN_OWN_ACTIVE = 0.5
MIN_OWN_MARGIN = 0.15
CONTROL_ATTEMPTS = 6


def short_hash(text, length=10):
    return hashlib.sha1(text.encode()).hexdigest()[:length]


def load_rows(source):
    import pyarrow.parquet as pq

    rows = []
    for path in sorted(glob.glob(str(SOURCES[source] / "*/*.parquet"))):
        for row in pq.read_table(path).to_pylist():
            row["folder"] = Path(path).parent.name
            row["source_name"] = source
            rows.append(row)
    return rows


def usable(row):
    tracks = row.get("tracks") or []
    if (row.get("separation") or {}).get("status") != "ok" or (row.get("stats") or {}).get("speakers") != 2:
        return False
    if (row.get("tokens") or {}).get("status") != "ok" or len(tracks) != 2 or any(t.get("status") != "ok" for t in tracks):
        return False
    if (row.get("music_fraction") or 0) > 0.02 or row["seconds"] < MIN_PIECE_S + 10:
        return False
    for track in tracks:
        share = (track.get("quality") or {}).get("other_speaker_share") or [0.0]
        if float(np.mean(share)) > 0.05 or len(track.get("words") or []) < MIN_WORDS_PER_SPEAKER:
            return False
    shares = [s["value"] for s in row["stats"].get("speech_share") or []]
    return len(shares) == 2 and min(shares) >= 0.2


def expressiveness(row):
    seconds = row.get("emotion_seconds") or {}
    loud = sum(v or 0.0 for k, v in seconds.items() if k not in CALM_LABELS)
    return loud / max(row["seconds"], 1e-6)


def select_spans(rows, split, target_s, per_episode_s, podcast_share):
    budgets = {"podcasts": target_s * podcast_share, "emotional": target_s * (1 - podcast_share)}
    chosen = []
    for source, budget in budgets.items():
        pool = [r for r in rows if r["source_name"] == source and r["split"] == split and usable(r)]
        pool.sort(key=lambda r: (-expressiveness(r), r["recording_id"], r["span_index"]))
        used, per_episode = 0.0, defaultdict(float)
        for row in pool:
            if used >= budget:
                break
            if per_episode[row["episode_id"]] + row["seconds"] > per_episode_s or used + row["seconds"] > budget * 1.1:
                continue
            chosen.append(row)
            used += row["seconds"]
            per_episode[row["episode_id"]] += row["seconds"]
    return chosen


def span_words(row):
    words = []
    for number, track in enumerate(row["tracks"], 1):
        for w in track["words"] or []:
            text = str(w["word"]).strip()
            start, end = float(w["start_s"]), float(w["end_s"])
            if text and end > start:
                words.append({"word": text, "start": start, "end": end, "track": number})
    words.sort(key=lambda w: (w["start"], w["end"]))
    return words


def cut_points(words, seconds):
    cuts, reach = [0.0], 0.0
    for current, following in zip(words, words[1:]):
        reach = max(reach, current["end"])
        if following["start"] - reach >= CUT_GAP_S:
            cuts.append((reach + following["start"]) / 2)
    if words:
        cuts.append(min(seconds, max(reach, words[-1]["end"]) + CUT_GAP_S / 2))
    return cuts


def pieces(words, seconds, max_s=MAX_PIECE_S, min_s=MIN_PIECE_S):
    cuts = cut_points(words, seconds)
    out, index = [], 0
    while index < len(cuts) - 1:
        start = cuts[index]
        reachable = [j for j in range(index + 1, len(cuts)) if min_s <= cuts[j] - start <= max_s]
        if reachable:
            out.append((start, cuts[reachable[-1]]))
            index = reachable[-1]
        else:
            index = next((j for j in range(index + 1, len(cuts)) if cuts[j] - start > max_s), len(cuts))
    return out


def group_turns(alignments):
    turns = []
    for word, (start, end), speaker in sorted(alignments, key=lambda a: a[1][0]):
        last = next((t for t in reversed(turns) if t["speaker"] == speaker), None)
        if last is not None and last is turns[-1] and start - last["end"] < TURN_GAP_S:
            last["end"] = max(last["end"], end)
            last["words"].append(word)
        else:
            turns.append({"speaker": speaker, "start": start, "end": end, "words": [word]})
    return [{"index": i, "speaker": t["speaker"], "start": round(t["start"], 3), "end": round(t["end"], 3),
             "text": " ".join(t["words"])} for i, t in enumerate(turns)]


def turn_emotion(row, speaker_label, start, end, offset):
    windows = row.get("emotion_windows")
    if windows and windows.get("scores"):
        width = float(windows.get("seconds") or 6)
        first, last = int((start + offset) // width), int((end + offset) // width)
        picked = [s for s in windows["scores"][first:last + 1] if s]
        if picked:
            totals = Counter()
            for scores in picked:
                for label, value in scores.items():
                    if label not in ("<unk>", "other") and value is not None:
                        totals[label] += value
            return totals.most_common(1)[0][0] if totals else None
    tags = Counter()
    for u in row.get("utterances") or []:
        emotion = u.get("emotion") or {}
        if u["speaker"] == speaker_label and emotion.get("status") == "ok" and u["start_s"] < end + offset and u["end_s"] > start + offset:
            tags[emotion.get("tag")] += 1
    return tags.most_common(1)[0][0] if tags else None


def voice_window(words, agent_track, piece, seconds, length=VOICE_PROMPT_S):
    own = [w for w in words if w["track"] == agent_track]
    best, best_score = None, -1.0
    for w in own:
        start = w["start"]
        end = start + length
        if end > seconds:
            continue
        covered = sum(max(0.0, min(end, o["end"]) - max(start, o["start"])) for o in own if o["end"] > start and o["start"] < end)
        outside = end <= piece[0] or start >= piece[1]
        score = covered / length + (1.0 if outside else 0.0)
        if score > best_score:
            best, best_score = (start, end), score
    return best


def fade(audio, samples=240):
    audio = audio.copy()
    n = min(samples, len(audio) // 2)
    if n:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        audio[:n] *= ramp
        audio[-n:] *= ramp[::-1]
    return audio


def write_stereo(path, agent, user):
    stereo = np.stack([agent, user], axis=1)
    sf.write(path, np.clip(stereo, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")


def decode_tracks(new_codec, tokens, row):
    audio = []
    for track in row["tracks"]:
        codes = tokens[track["tokens"]["key"]].astype(np.uint32)[None]
        audio.append(decode_codes(new_codec, codes))
    return audio


def decode_codes(new_codec, codes):
    blocks = []
    for start in range(0, codes.shape[-1], DECODE_WINDOW):
        lead = min(start, DECODE_WARMUP)
        window = np.ascontiguousarray(codes[:, :, start - lead:start + DECODE_WINDOW])
        decoded = np.asarray(new_codec().decode(window))[0, 0]
        blocks.append(decoded[lead * SAMPLES_PER_FRAME:])
    return np.concatenate(blocks).astype(np.float32)


def convert_row(row, new_codec, tokens, root, split):
    words = span_words(row)
    tracks = decode_tracks(new_codec, tokens, row)
    seconds = min(row["seconds"], min(len(t) for t in tracks) / SAMPLE_RATE)
    words = [w for w in words if w["end"] <= seconds]
    conversation = short_hash(row["recording_id"])
    records = []
    for k, (start, end) in enumerate(pieces(words, seconds)):
        inside = [w for w in words if w["start"] >= start and w["end"] <= end]
        if min(sum(w["track"] == t for w in inside) for t in (1, 2)) < MIN_WORDS_PER_SPEAKER:
            continue
        a, b = int(round(start * SAMPLE_RATE)), int(round(end * SAMPLE_RATE))
        for agent_track in (1, 2):
            user_track = 3 - agent_track
            sample_id = f"{row['source_name'][:3]}-{conversation}-s{row['span_index']}-p{k}-a{agent_track}"
            alignments = [[w["word"], [round(w["start"] - start, 3), round(w["end"] - start, 3)],
                           AGENT if w["track"] == agent_track else USER] for w in inside]
            turns = group_turns(alignments)
            speaker_of = {AGENT: row["tracks"][agent_track - 1]["speaker"], USER: row["tracks"][user_track - 1]["speaker"]}
            for turn in turns:
                turn["emotion"] = turn_emotion(row, speaker_of[turn["speaker"]], turn["start"], turn["end"], start)
            sidecar = {"alignments": alignments, "turns": turns, "text_prompt": TEXT_PROMPT,
                       "origin": {"kind": "real", "dataset": row["source_name"], "folder": row["folder"],
                                  "recording_id": row["recording_id"], "episode_id": row["episode_id"],
                                  "split_group": row["split_group"], "trelis_split": row["split"], "split": split,
                                  "span_index": int(row["span_index"]), "piece": k, "piece_start_s": round(start, 3),
                                  "agent_track": agent_track, "agent_speaker": f"{conversation}:{speaker_of[AGENT]}",
                                  "user_speaker": f"{conversation}:{speaker_of[USER]}",
                                  "span_expressiveness": round(expressiveness(row), 4)},
                       "counterfactual": None}
            window = voice_window(words, agent_track, (start, end), seconds)
            if window is not None:
                v0, v1 = int(window[0] * SAMPLE_RATE), int(window[1] * SAMPLE_RATE)
                sf.write(root / "voice" / f"{sample_id}.wav", fade(tracks[agent_track - 1][v0:v1]), SAMPLE_RATE, subtype="PCM_16")
                sidecar["voice_prompt"] = f"../voice/{sample_id}.wav"
                sidecar["origin"]["voice_prompt_span_s"] = [round(window[0], 3), round(window[1], 3)]
            wav = root / "stereo" / f"{sample_id}.wav"
            write_stereo(wav, tracks[agent_track - 1][a:b], tracks[user_track - 1][a:b])
            (root / "stereo" / f"{sample_id}.json").write_text(json.dumps(sidecar))
            records.append(index_record(sample_id, wav, sidecar))
    return records


def index_record(sample_id, wav, sidecar):
    origin = sidecar["origin"]
    return {"id": sample_id, "path": str(wav.absolute()), "duration": sf.info(str(wav)).duration, "kind": origin["kind"],
            "split": origin["split"], "conversation": origin["episode_id"], "split_group": origin["split_group"],
            "agent_speaker": origin["agent_speaker"], "user_speaker": origin["user_speaker"]}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, records):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in records))


def convert(args):
    import rustymimi

    root = Path(args.root)
    for sub in ("stereo", "voice", "control", "manifests"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    rows = [r for source in SOURCES for r in load_rows(source)]
    plan = {"train": select_spans(rows, "train", args.train_hours * 3600, args.per_episode_minutes * 60, args.podcast_share),
            "eval": select_spans(rows, "validation", args.eval_hours * 3600, args.per_episode_minutes * 60, args.podcast_share)}
    new_codec = lambda: rustymimi.Tokenizer(str(MIMI_WEIGHTS), num_codebooks=8)
    tokens, records = {}, []
    for split, chosen in plan.items():
        print(f"{split}: {len(chosen)} spans, {sum(r['seconds'] for r in chosen) / 3600:.2f} h before chunking", flush=True)
        for number, row in enumerate(chosen, 1):
            key = (row["source_name"], row["folder"])
            if key not in tokens:
                tokens[key] = np.load(SOURCES[row["source_name"]] / row["folder"] / "tokens.npz")
            made = convert_row(row, new_codec, tokens[key], root, split)
            records.extend(made)
            print(f"  {split} {number}/{len(chosen)} {row['recording_id'][:40]} span {row['span_index']}: {len(made)} samples", flush=True)
    write_jsonl(root / "samples.jsonl", records)
    print(f"wrote {len(records)} real samples")
    gate(args)


def sample_files(record):
    wav = Path(record["path"])
    return [wav, wav.with_suffix(".json"), wav.parent.parent / "voice" / wav.name]


def piece_of(sample_id):
    return sample_id.rsplit("-a", 1)[0]


def gate(args):
    root = Path(args.root)
    tokenizer = load_tokenizer()
    records = read_jsonl(root / "samples.jsonl")
    failing = {}
    for record in records:
        if record["kind"] != "real":
            continue
        problems, _ = check_sample(record["path"], tokenizer, int(math.ceil(DURATION_SEC * FRAME_RATE)), PROMPT_BUDGET_FRAMES)
        if problems:
            failing[piece_of(record["id"])] = problems
    kept = []
    for record in records:
        if record["kind"] == "real" and piece_of(record["id"]) in failing:
            for path in sample_files(record):
                path.unlink(missing_ok=True)
        else:
            kept.append(record)
    write_jsonl(root / "samples.jsonl", kept)
    for piece, problems in sorted(failing.items()):
        print(f"gate dropped {piece}: {problems}")
    print(f"gate kept {sum(r['kind'] == 'real' for r in kept)} real samples, dropped {len(records) - len(kept)}")


def manifests(args):
    root = Path(args.root)
    records = [r for r in read_jsonl(root / "samples.jsonl") if r["kind"] == "real"]
    by_split = defaultdict(list)
    for r in records:
        by_split[r["split"]].append(r)
    train_groups = {r["conversation"] for r in by_split["train"]} | {r["split_group"] for r in by_split["train"]}
    leaked = [r["id"] for r in by_split["eval"] if r["conversation"] in train_groups or r["split_group"] in train_groups]
    if leaked:
        sys.exit(f"eval samples share a conversation or feed with train: {leaked[:5]}")
    rng = random.Random(args.seed)
    for split in ("train", "eval"):
        chosen = sorted(by_split[split], key=lambda r: r["id"])
        rng.shuffle(chosen)
        write_jsonl(root / "manifests" / MANIFESTS[split], [{"path": r["path"], "duration": r["duration"]} for r in chosen])
        print(f"{MANIFESTS[split]}: {len(chosen)} samples, {sum(r['duration'] for r in chosen) / 3600:.2f} h")


def user_turn_segments(sidecar):
    out = []
    for turn in sidecar["turns"]:
        if turn["speaker"] != USER:
            continue
        words = [a for a in sidecar["alignments"] if a[2] == USER and a[1][0] >= turn["start"] - 1e-6 and a[1][1] <= turn["end"] + 1e-6]
        if words:
            out.append({"start": turn["start"], "end": turn["end"], "words": words})
    return out


def fit_donor(donor_turn, slot_length):
    fitted = [w for w in donor_turn["words"] if w[1][1] - donor_turn["start"] <= slot_length]
    if not fitted:
        return None, 0.0
    return fitted, min(slot_length, fitted[-1][1][1] - donor_turn["start"] + 0.1)


def build_control(base, donor, root):
    base_side = json.loads(Path(base["path"]).with_suffix(".json").read_text())
    donor_side = json.loads(Path(donor["path"]).with_suffix(".json").read_text())
    base_audio, _ = sf.read(base["path"], dtype="float32", always_2d=True)
    donor_audio, _ = sf.read(donor["path"], dtype="float32", always_2d=True)
    user = np.zeros(len(base_audio), dtype=np.float32)
    donor_turns = user_turn_segments(donor_side)
    unused = list(range(len(donor_turns)))
    placed, reused = [], 0
    for slot in user_turn_segments(base_side):
        slot_length = slot["end"] - slot["start"] + 0.1
        words = None
        if not unused:
            unused, reused = list(range(len(donor_turns))), reused + 1
        ranked = sorted(unused, key=lambda i: (abs((donor_turns[i]["end"] - donor_turns[i]["start"]) - slot_length), i))
        for choice in ranked[:8]:
            words, length = fit_donor(donor_turns[choice], slot_length)
            if words:
                break
        if not words:
            continue
        unused.remove(choice)
        source = donor_turns[choice]
        s0 = int(round(source["start"] * SAMPLE_RATE))
        t0 = int(round(slot["start"] * SAMPLE_RATE))
        n = min(int(round(length * SAMPLE_RATE)), len(donor_audio) - s0, len(user) - t0)
        if n <= 0:
            continue
        user[t0:t0 + n] += fade(donor_audio[s0:s0 + n, 1])
        shift = slot["start"] - source["start"]
        limit = (t0 + n) / SAMPLE_RATE
        for word, (ws, we), _ in words:
            if we + shift <= limit + 1e-6:
                placed.append([word, [round(ws + shift, 3), round(we + shift, 3)], USER])
    alignments = sorted([a for a in base_side["alignments"] if a[2] == AGENT] + placed, key=lambda a: (a[1][0], a[1][1]))
    sample_id = f"ctl-{base['id']}"
    origin = dict(base_side["origin"], kind="shuffled_control", base_sample=base["id"], donor_sample=donor["id"],
                  donor_episode_id=donor_side["origin"]["episode_id"], donor_split_group=donor_side["origin"]["split_group"],
                  user_speaker=donor_side["origin"]["user_speaker"], donor_turns_reused=reused)
    sidecar = {"alignments": alignments, "turns": group_turns(alignments), "text_prompt": base_side["text_prompt"],
               "origin": origin, "counterfactual": None}
    if base_side.get("voice_prompt"):
        sidecar["voice_prompt"] = base_side["voice_prompt"]
    wav = root / "control" / f"{sample_id}.wav"
    write_stereo(wav, base_audio[:, 0], user)
    wav.with_suffix(".json").write_text(json.dumps(sidecar))
    return index_record(sample_id, wav, sidecar)


def shuffle(args):
    root = Path(args.root)
    (root / "control").mkdir(parents=True, exist_ok=True)
    records = read_jsonl(root / "samples.jsonl")
    real = [r for r in records if r["kind"] == "real"]
    train = sorted([r for r in real if r["split"] == "train"], key=lambda r: r["id"])
    rng = random.Random(args.seed)
    tokenizer = load_tokenizer()
    controls = []
    for old in root.glob("control/*"):
        old.unlink()
    for base in train:
        donors = [d for d in train if d["conversation"] != base["conversation"] and d["split_group"] != base["split_group"]]
        donors = donors or [d for d in train if d["conversation"] != base["conversation"]]
        rng.shuffle(donors)
        for attempt, donor in enumerate(donors[:CONTROL_ATTEMPTS], 1):
            control = build_control(base, donor, root)
            problems, _ = check_sample(control["path"], tokenizer, int(math.ceil(DURATION_SEC * FRAME_RATE)), PROMPT_BUDGET_FRAMES)
            if not problems:
                break
            print(f"control for {base['id']} with donor {donor['id']} failed {problems}, attempt {attempt}")
        controls.append(control)
    write_jsonl(root / "samples.jsonl", real + controls + [r for r in records if r["kind"] == "synthetic_counterfactual"])
    order = controls[:]
    rng.shuffle(order)
    write_jsonl(root / "manifests" / MANIFESTS["train_shuffled"], [{"path": r["path"], "duration": r["duration"]} for r in order])
    print(f"{MANIFESTS['train_shuffled']}: {len(controls)} samples, {sum(r['duration'] for r in controls) / 3600:.2f} h")


def prompt_frames(sidecar, wav_path, tokenizer):
    frames = 2 * SILENCE_FRAMES
    if sidecar.get("text_prompt") is not None:
        wrapped = f"<system> {sidecar['text_prompt'].strip()} <system>"
        frames += len(tokenizer(wrapped)) if tokenizer else len(wrapped) // 2 + 4
    if sidecar.get("voice_prompt"):
        voice = (Path(wav_path).parent / sidecar["voice_prompt"]).resolve()
        if voice.exists():
            frames += math.ceil(sf.info(str(voice)).frames / SAMPLES_PER_FRAME)
    return frames


def load_tokenizer():
    try:
        import sentencepiece

        if SPM_MODEL.exists():
            spm = sentencepiece.SentencePieceProcessor(model_file=str(SPM_MODEL))
            return lambda text: spm.encode(text)
    except ImportError:
        pass
    return None


def channel_activity(channel):
    usable_length = len(channel) // ENERGY_FRAME * ENERGY_FRAME
    frames = channel[:usable_length].reshape(-1, ENERGY_FRAME)
    db = 10 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-10)
    floor, peak = np.percentile(db, 10), np.percentile(db, 99)
    return db > max(floor + 10.0, peak - 40.0)


def word_coverage(active, words):
    hits = total = 0
    rate = SAMPLE_RATE / ENERGY_FRAME
    for _, (start, end), _ in words:
        a, b = int(start * rate), max(int(start * rate) + 1, int(math.ceil(end * rate)))
        span = active[a:b]
        hits += int(span.sum())
        total += len(span)
    return hits / total if total else 0.0


def check_sample(wav_path, tokenizer, duration_frames, budget_frames, expected_duration=None):
    problems = []
    wav = Path(wav_path)
    sidecar_path = wav.with_suffix(".json")
    if not wav.exists():
        return ["missing_wav"], None
    if not sidecar_path.exists():
        return ["missing_sidecar"], None
    info = sf.info(str(wav))
    if info.channels != 2:
        problems.append("not_stereo")
    if info.samplerate != SAMPLE_RATE:
        problems.append("not_24k")
    if problems:
        return problems, None
    sidecar = json.loads(sidecar_path.read_text())
    audio, _ = sf.read(str(wav), dtype="float32", always_2d=True)
    duration = len(audio) / SAMPLE_RATE
    if expected_duration is not None and abs(expected_duration - duration) > 0.05:
        problems.append("manifest_duration_mismatch")
    left, right = audio[:, 0], audio[:, 1]
    if np.array_equal(left, right) or (np.std(left) > 0 and np.std(right) > 0 and np.corrcoef(left, right)[0, 1] > 0.98):
        problems.append("channels_identical")
    alignments = sidecar.get("alignments") or []
    if not alignments:
        problems.append("no_alignments")
    if any(not str(a[0]).strip() for a in alignments):
        problems.append("empty_word")
    if any(a[2] not in (AGENT, USER) for a in alignments):
        problems.append("unknown_speaker_label")
    if any(a[1][0] < 0 or a[1][1] > duration + 1e-3 for a in alignments):
        problems.append("alignment_outside_audio")
    if any(a[1][1] < a[1][0] for a in alignments):
        problems.append("word_ends_before_start")
    starts = [a[1][0] for a in alignments]
    if any(b < a for a, b in zip(starts, starts[1:])):
        problems.append("alignments_not_sorted")
    for label in (AGENT, USER):
        own = [a for a in alignments if a[2] == label]
        own_starts = [a[1][0] for a in own]
        if any(b < a for a, b in zip(own_starts, own_starts[1:])):
            problems.append(f"{label}_not_monotonic")
        if len(own) < 1:
            problems.append(f"{label}_has_no_words")
    activity = {AGENT: channel_activity(left), USER: channel_activity(right)}
    coverage = {}
    for label, other in ((AGENT, USER), (USER, AGENT)):
        own = [a for a in alignments if a[2] == label]
        if not own:
            continue
        mine, theirs = word_coverage(activity[label], own), word_coverage(activity[other], own)
        coverage[label] = (round(mine, 3), round(theirs, 3))
        if mine < MIN_OWN_ACTIVE or mine - theirs < MIN_OWN_MARGIN:
            problems.append(f"{label}_words_not_on_own_channel")
    if sidecar.get("voice_prompt"):
        voice = (wav.parent / sidecar["voice_prompt"]).resolve()
        if not voice.exists():
            problems.append("missing_voice_prompt")
        else:
            vinfo = sf.info(str(voice))
            if vinfo.samplerate != SAMPLE_RATE or vinfo.channels != 1:
                problems.append("voice_prompt_format")
    prompt = prompt_frames(sidecar, wav, tokenizer)
    if prompt > budget_frames:
        problems.append("prompt_over_budget")
    if prompt + math.ceil(duration * FRAME_RATE) > min(duration_frames, CONTEXT_FRAMES):
        problems.append("over_context")
    origin = sidecar.get("origin") or {}
    if origin.get("kind") not in KINDS:
        problems.append("unknown_kind")
    counterfactual = sidecar.get("counterfactual") or {}
    if origin.get("kind") in SYNTHETIC_KINDS:
        if not all(counterfactual.get(k) for k in ("base_sample", "user_tone", "target_reply_style", "tts_voice")):
            problems.append("synthetic_missing_counterfactual_fields")
        paired = counterfactual.get("reply_tone") == counterfactual.get("user_tone")
        if paired != (origin["kind"] == "synthetic_counterfactual"):
            problems.append("synthetic_reply_pairing_wrong_for_kind")
    return problems, {"duration": duration, "origin": origin, "prompt_frames": prompt, "coverage": coverage,
                      "counterfactual": counterfactual}


def pairing_failures(facts_by_manifest):
    failures = defaultdict(list)
    for name, facts in facts_by_manifest.items():
        if name not in SYNTHETIC_MANIFEST_KIND:
            continue
        by_base = defaultdict(list)
        for path, fact in facts:
            if fact["origin"].get("kind") != SYNTHETIC_MANIFEST_KIND[name]:
                failures[f"{name}:wrong_kind"].append(Path(path).name)
            counterfactual = fact.get("counterfactual") or {}
            by_base[counterfactual.get("base_sample")].append((counterfactual.get("user_tone"), counterfactual.get("reply_tone")))
        for base, pairs in sorted(by_base.items(), key=lambda item: str(item[0])):
            users = [u for u, _ in pairs]
            replies = [r for _, r in pairs]
            if len(set(users)) != len(users):
                failures[f"{name}:duplicate_user_tone"].append(base)
            if name == "train_synthetic_shuffled":
                if sorted(map(str, users)) != sorted(map(str, replies)):
                    failures[f"{name}:replies_not_a_permutation"].append(base)
                if any(u == r for u, r in pairs):
                    failures[f"{name}:not_a_derangement"].append(base)
    return failures


def validate_dataset(root, duration_sec=DURATION_SEC, budget_frames=PROMPT_BUDGET_FRAMES, verbose=True):
    root = Path(root)
    tokenizer = load_tokenizer()
    duration_frames = int(math.ceil(duration_sec * FRAME_RATE))
    failures, seen, stats = defaultdict(list), {}, {}
    if duration_frames > CONTEXT_FRAMES:
        failures["config"].append(f"duration_sec {duration_sec} exceeds {CONTEXT_FRAMES} frames")
    present = {name: root / "manifests" / file for name, file in MANIFESTS.items() if (root / "manifests" / file).exists()}
    for required in ("train", "eval"):
        if required not in present:
            failures["manifest"].append(f"missing {MANIFESTS[required]}")
    groups = defaultdict(lambda: {"conversation": set(), "split_group": set(), "path": set()})
    facts_by_manifest = defaultdict(list)
    for name, manifest in present.items():
        entries = read_jsonl(manifest)
        summary = {"samples": 0, "seconds": 0.0, "conversations": set(), "speakers": set(), "feeds": set(), "kinds": Counter(),
                   "prompt_frames_max": 0, "duration_max_s": 0.0}
        for entry in entries:
            path = entry.get("path")
            if not path or not Path(path).exists():
                failures[f"{name}:path_missing"].append(str(path))
                continue
            if path not in seen:
                seen[path] = check_sample(path, tokenizer, duration_frames, budget_frames, entry.get("duration"))
            problems, facts = seen[path]
            for problem in problems:
                failures[f"{name}:{problem}"].append(Path(path).name)
            if facts is None:
                continue
            origin = facts["origin"]
            facts_by_manifest[name].append((path, facts))
            summary["samples"] += 1
            summary["seconds"] += facts["duration"]
            summary["conversations"].add(origin.get("episode_id"))
            summary["feeds"].add(origin.get("split_group"))
            summary["speakers"].update({origin.get("agent_speaker"), origin.get("user_speaker")})
            summary["kinds"][origin.get("kind")] += 1
            summary["prompt_frames_max"] = max(summary["prompt_frames_max"], facts["prompt_frames"])
            summary["duration_max_s"] = max(summary["duration_max_s"], round(facts["duration"], 2))
            groups[name]["conversation"].add(origin.get("episode_id"))
            groups[name]["split_group"].add(origin.get("split_group"))
            groups[name]["path"].add(str(Path(path).resolve()))
            if origin.get("kind") == "shuffled_control" and origin.get("donor_episode_id") == origin.get("episode_id"):
                failures[f"{name}:donor_same_conversation"].append(Path(path).name)
            if name == "train_shuffled" and origin.get("kind") != "shuffled_control":
                failures["train_shuffled:not_control"].append(Path(path).name)
            if name in ("train", "eval") and origin.get("kind") != "real":
                failures[f"{name}:not_real"].append(Path(path).name)
        stats[name] = {"samples": summary["samples"], "hours": round(summary["seconds"] / 3600, 3),
                       "conversations": len(summary["conversations"]), "feeds": len(summary["feeds"]),
                       "speakers": len(summary["speakers"]), "kinds": dict(summary["kinds"]),
                       "prompt_frames_max": summary["prompt_frames_max"], "duration_max_s": summary["duration_max_s"]}
    for evaluation, names in (("eval", ("train", "train_shuffled", "train_synthetic", "train_synthetic_shuffled")),
                              ("eval_synthetic", ("train", "train_shuffled", "train_synthetic", "train_synthetic_shuffled"))):
        for name in names:
            if name in groups and evaluation in groups:
                for key in ("conversation", "split_group", "path"):
                    shared = groups[name][key] & groups[evaluation][key]
                    if shared:
                        prefix = f"{name}_eval_overlap" if evaluation == "eval" else f"{name}_{evaluation}_overlap"
                        failures[f"{prefix}:{key}"].extend(sorted(map(str, shared)))
    for control, base in (("train_shuffled", "train"), ("train_synthetic_shuffled", "train_synthetic")):
        if control in stats and base in stats and stats[control]["samples"] != stats[base]["samples"]:
            failures[f"{control}:size_mismatch"].append(f"{stats[control]['samples']} vs {stats[base]['samples']}")
    for key, values in pairing_failures(facts_by_manifest).items():
        failures[key].extend(values)
    report = {"root": str(root), "duration_sec": duration_sec, "prompt_budget_frames": budget_frames,
              "tokenizer": "sentencepiece" if tokenizer else "estimate", "manifests": stats,
              "failures": {k: {"count": len(v), "examples": v[:5]} for k, v in failures.items()},
              "ok": not failures}
    if verbose:
        print(json.dumps(report, indent=1))
    return report


def validate(args):
    report = validate_dataset(args.root, args.duration_sec, args.prompt_budget_frames)
    Path(args.root, "validate.json").write_text(json.dumps(report, indent=1))
    if not report["ok"]:
        sys.exit(1)


MIXES = {"mix_real": ("train", "train_synthetic"), "mix_control": ("train", "train_synthetic_shuffled")}
MODEL_CONFIG = "personaplex_config.json"


def config_yaml(root, train_manifest, run_name, run_dir, eval_manifest=MANIFESTS["eval"], max_steps=64):
    import yaml

    model_config = Path(root, "configs", MODEL_CONFIG)
    moshi_paths = {"hf_repo_id": "nvidia/personaplex-7b-v1", **({"config_path": str(model_config)} if model_config.exists() else {})}
    config = {
        "data": {"train_data": str(Path(root, "manifests", train_manifest)), "eval_data": str(Path(root, "manifests", eval_manifest)), "shuffle": True},
        "moshi_paths": moshi_paths,
        "system_prompt": {"enable": True, "audio_silence_frames": SILENCE_FRAMES, "prompt_budget_frames": PROMPT_BUDGET_FRAMES},
        "puppeteer": {"enable": False},
        "full_finetuning": False,
        "lora": {"enable": True, "rank": 64, "scaling": 2.0, "ft_embed": False, "skip_depformer": True},
        "first_codebook_weight_multiplier": 4.0,
        "text_padding_weight": 0.0,
        "audio_loss_weight": 0.5,
        "lora_l2_weight": 1.0e-3,
        "duration_sec": DURATION_SEC,
        "batch_size": 8,
        "num_microbatches": 1,
        "max_steps": max_steps,
        "gradient_checkpointing": True,
        "optim": {"lr": 2.0e-6, "weight_decay": 0.1, "pct_start": 0.05},
        "seed": 0,
        "log_freq": 1,
        "eval_freq": 16,
        "do_eval": True,
        "skip_zero_eval": False,
        "do_ckpt": True,
        "ckpt_freq": 16,
        "num_ckpt_keep": None,
        "save_adapters": True,
        "run_dir": str(Path(run_dir, run_name)),
        "overwrite_run_dir": False,
        "wandb": {"project": None, "run_name": run_name},
        "gen_eval": {"enable": False},
    }
    return yaml.safe_dump(config, sort_keys=False)


def write_configs(args):
    root = Path(args.root).absolute()
    run_dir = Path(args.run_dir).absolute() if args.run_dir else root / "runs"
    (root / "configs").mkdir(parents=True, exist_ok=True)
    for name, manifest in (("pilot_real", MANIFESTS["train"]), ("pilot_shuffled", MANIFESTS["train_shuffled"])):
        path = root / "configs" / f"{name}.yaml"
        path.write_text(config_yaml(root, manifest, name, run_dir))
        print(f"wrote {path}")
    for name, parts in MIXES.items():
        sources = [root / "manifests" / MANIFESTS[part] for part in parts]
        if not all(source.exists() for source in sources):
            continue
        write_jsonl(root / "manifests" / f"train_{name}.jsonl", [entry for source in sources for entry in read_jsonl(source)])
        path = root / "configs" / f"{name}.yaml"
        path.write_text(config_yaml(root, f"train_{name}.jsonl", name, run_dir, MANIFESTS["eval_synthetic"], 96))
        print(f"wrote {path}")


def relocate(args):
    root = Path(args.root).absolute()
    for manifest in (root / "manifests").glob("*.jsonl"):
        entries = read_jsonl(manifest)
        for entry in entries:
            entry["path"] = str(root / Path(entry["path"]).parent.name / Path(entry["path"]).name)
        write_jsonl(manifest, entries)
    records = read_jsonl(root / "samples.jsonl")
    for record in records:
        record["path"] = str(root / Path(record["path"]).parent.name / Path(record["path"]).name)
    write_jsonl(root / "samples.jsonl", records)
    write_configs(args)
    print(f"relocated manifests under {root}")


def run_all(args):
    convert(args)
    manifests(args)
    shuffle(args)
    write_configs(args)
    validate(args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["convert", "gate", "manifests", "shuffle", "validate", "config", "relocate", "all"])
    parser.add_argument("--root", default=str(OUT))
    parser.add_argument("--train-hours", type=float, default=1.6)
    parser.add_argument("--eval-hours", type=float, default=0.2)
    parser.add_argument("--podcast-share", type=float, default=0.25)
    parser.add_argument("--per-episode-minutes", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--duration-sec", type=float, default=DURATION_SEC)
    parser.add_argument("--prompt-budget-frames", type=int, default=PROMPT_BUDGET_FRAMES)
    parser.add_argument("--run-dir", default=None)
    args = parser.parse_args()
    {"convert": convert, "gate": gate, "manifests": manifests, "shuffle": shuffle, "validate": validate, "config": write_configs,
     "relocate": relocate, "all": run_all}[args.mode](args)


if __name__ == "__main__":
    main()
