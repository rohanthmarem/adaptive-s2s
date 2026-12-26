from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from tarfile import open as open_tar

import numpy as np
import soundfile as sf
import soxr

from adaptive_s2s.delivery_model import RATE

AMI_ROOT = Path("data/conversation")
SBC_ROOT = Path("data/conversation/sbc")
PILOT_PATH = Path("experiments/ranking/astra_ami_pilot.json")
OUT_ROOT = Path("out/ranking_dataset")


def ensure_sbc_wavs(sbc_root: Path = SBC_ROOT) -> Path:
    audio_dir = sbc_root / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((sbc_root / "manifest.json").read_text())
    needed = {row["meeting"] for row in manifest}
    missing = {name for name in needed if not (audio_dir / f"{name}.wav").is_file()}
    if not missing:
        return audio_dir
    archive = sbc_root / "SBCSAE.tar.gz"
    with open_tar(archive, "r|gz", bufsize=524288) as tf:
        for member in tf:
            if not member.isfile():
                continue
            m = re.fullmatch(r"WAV/(SBC\d{3})\.wav", member.name, re.IGNORECASE)
            if not m:
                continue
            name = m[1].upper()
            if name not in missing:
                continue
            raw, sr = sf.read(io.BytesIO(tf.extractfile(member).read()), dtype="float32", always_2d=True)
            mono = soxr.resample(raw.mean(axis=1), sr, RATE).astype(np.float32)
            tmp = audio_dir / f".{name}.wav.tmp"
            sf.write(tmp, mono, RATE, format="WAV", subtype="PCM_16")
            tmp.replace(audio_dir / f"{name}.wav")
            missing.discard(name)
            print(f"[sbc] extracted {name}.wav ({len(mono) / RATE:.1f}s)", flush=True)
    if missing:
        raise RuntimeError(f"Missing SBC wavs: {sorted(missing)}")
    return audio_dir


def _has_overlap(t0: float, t1: float, speaker: str, intervals: list[tuple[float, float, str]], pad: float = 0.05) -> bool:
    for s, e, who in intervals:
        if who == speaker:
            continue
        if s < t1 + pad and e > t0 - pad:
            return True
        if s >= t1 + pad:
            break
    return False


def _overlaps_any(span: tuple[float, float], forbidden: list[tuple[float, float]]) -> bool:
    a, b = span
    return any(not (b <= fa or a >= fb) for fa, fb in forbidden)


def extract_ami_turns(ami_root: Path, pilot_path: Path | None = PILOT_PATH) -> tuple[dict, dict]:
    meetings = json.loads((ami_root / "manifest.json").read_text())
    split_speakers: dict[str, set[str]] = defaultdict(set)
    for row in meetings:
        split_speakers[row["split"]].update(row["speakers"].values())
    for a in ("train", "validation", "test"):
        for b in ("train", "validation", "test"):
            if a < b:
                shared = split_speakers[a] & split_speakers[b]
                if shared:
                    raise ValueError(f"AMI speaker overlap between {a} and {b}: {sorted(shared)}")

    pilot_spans: dict[str, list[tuple[float, float]]] = defaultdict(list)
    if pilot_path is not None and pilot_path.is_file():
        pilot = json.loads(pilot_path.read_text())
        for p in pilot["pairs"]:
            for sp in p["spans"]:
                pilot_spans[p["meeting"]].append((float(sp[0]), float(sp[1])))

    timelines: dict[str, list[dict]] = {}
    candidates: dict[str, dict[tuple[str, str], list[dict]]] = defaultdict(lambda: defaultdict(list))

    for row in meetings:
        meeting = row["meeting"]
        split = row["split"]
        valid_speakers = set(row["speakers"].values())
        wav_path = ami_root / "audio" / f"{meeting}.Mix-Headset.wav"
        duration_s = sf.info(wav_path).duration
        events = [json.loads(line) for line in (ami_root / f"{meeting}.jsonl").read_text().splitlines() if line.strip()]
        all_intervals = sorted((float(e[0]), float(e[1]), str(e[3])) for e in events)
        by_speaker: dict[str, list[tuple[float, float, str, str]]] = defaultdict(list)
        for s, e, kind, spk, word in events:
            if spk in valid_speakers:
                by_speaker[spk].append((float(s), float(e), str(kind), str(word)))

        for spk, evs in sorted(by_speaker.items()):
            turns: list[dict] = []
            cur: list[tuple[float, float, str, str]] = []

            def flush_cur() -> None:
                if not cur:
                    return
                t0, t1 = cur[0][0], cur[-1][1]
                s0 = round(max(0.0, t0 - 0.08), 3)
                s1 = round(min(duration_s, t1 + 0.08), 3)
                if s1 - s0 < 0.4:
                    return
                if _has_overlap(t0, t1, spk, all_intervals):
                    return
                words = [x[3] for x in cur if x[2] != "laugh"]
                has_laugh = any(x[2] == "laugh" for x in cur)
                n_fillers = sum(1 for x in cur if x[2] == "filler")
                turn = {
                    "turn_index": len(turns),
                    "start": s0,
                    "end": s1,
                    "text": " ".join(words).strip(),
                    "n_words": len(words),
                    "n_fillers": n_fillers,
                    "has_laugh": has_laugh,
                    "words": [[x[3], round(max(0.0, x[0] - s0), 3), round(max(0.0, x[1] - s0), 3)] for x in cur if x[2] != "laugh"],
                }
                turns.append(turn)

            for ev in evs:
                if cur and (ev[0] - cur[-1][1] > 0.85 or ev[1] - cur[0][0] > 6.2):
                    flush_cur()
                    cur = []
                cur.append(ev)
            flush_cur()

            key = f"ami:{meeting}:{spk}"
            timelines[key] = turns
            for t in turns:
                dur = t["end"] - t["start"]
                if not (1.5 <= dur <= 6.5) or t["n_words"] < 4 or t["has_laugh"]:
                    continue
                if split == "train" and _overlaps_any((t["start"], t["end"]), pilot_spans[meeting]):
                    continue
                candidates[split][(meeting, spk)].append(t)

    return timelines, candidates


def extract_sbc_turns(sbc_root: Path) -> tuple[dict, dict]:
    manifest = json.loads((sbc_root / "manifest.json").read_text())
    split_speakers: dict[str, set[str]] = defaultdict(set)
    for row in manifest:
        split_speakers[row["split"]].update(row["speakers"])
    for a in ("train", "validation", "test"):
        for b in ("train", "validation", "test"):
            if a < b:
                shared = split_speakers[a] & split_speakers[b]
                if shared:
                    raise ValueError(f"SBC speaker overlap between {a} and {b}: {sorted(shared)}")

    timelines: dict[str, list[dict]] = {}
    candidates: dict[str, dict[tuple[str, str], list[dict]]] = defaultdict(lambda: defaultdict(list))

    for row in manifest:
        meeting = row["meeting"]
        split = row["split"]
        wav_path = sbc_root / "audio" / f"{meeting}.wav"
        duration_s = sf.info(wav_path).duration
        units = [json.loads(line) for line in (sbc_root / f"{meeting}.jsonl").read_text().splitlines() if line.strip()]
        all_intervals = sorted((float(u["start"]), float(u["end"]), str(u["speaker"])) for u in units)
        by_speaker: dict[str, list[dict]] = defaultdict(list)
        for u in units:
            if u["speaker"] is not None:
                by_speaker[str(u["speaker"])].append(u)

        for spk_idx, us in sorted(by_speaker.items()):
            spk_id = f"{meeting}_s{spk_idx}"
            turns: list[dict] = []
            cur: list[dict] = []

            def flush_cur() -> None:
                if not cur:
                    return
                t0, t1 = float(cur[0]["start"]), float(cur[-1]["end"])
                s0 = round(max(0.0, t0 - 0.08), 3)
                s1 = round(min(duration_s, t1 + 0.08), 3)
                if s1 - s0 < 0.4:
                    return
                if _has_overlap(t0, t1, spk_idx, all_intervals):
                    return
                text = " ".join(u["text"].strip() for u in cur if u.get("text", "").strip()).strip()
                words = text.split()
                labels = [int(any(u["labels"][k] for u in cur)) for k in range(6)]
                turn = {
                    "turn_index": len(turns),
                    "start": s0,
                    "end": s1,
                    "text": text,
                    "n_words": len(words),
                    "sbc_labels": labels,
                    "has_laugh": bool(labels[0]),
                }
                turns.append(turn)

            for u in us:
                if cur:
                    gap = float(u["start"]) - float(cur[-1]["end"])
                    span_dur = float(u["end"]) - float(cur[0]["start"])
                    between_ov = _has_overlap(float(cur[-1]["end"]), float(u["start"]), spk_idx, all_intervals, pad=0.0)
                    if gap > 0.75 or span_dur > 6.2 or between_ov:
                        flush_cur()
                        cur = []
                cur.append(u)
            flush_cur()

            key = f"sbc:{meeting}:{spk_id}"
            timelines[key] = turns
            for t in turns:
                dur = t["end"] - t["start"]
                if not (1.5 <= dur <= 6.5) or t["n_words"] < 4 or t["has_laugh"]:
                    continue
                candidates[split][(meeting, spk_id)].append(t)

    return timelines, candidates


def _clip_rms_ok(wav_path: Path, s: float, e: float) -> bool:
    with sf.SoundFile(wav_path) as f:
        f.seek(round(s * f.samplerate))
        x = f.read(round((e - s) * f.samplerate), dtype="float32")
    if x.size < int(0.8 * RATE):
        return False
    rms = float(np.sqrt(np.mean(x * x)))
    return rms >= 0.0015 and float(np.abs(x).max()) >= 0.01


def sample_disjoint_pairs(
    corpus: str,
    split: str,
    pool: dict[tuple[str, str], list[dict]],
    target: int,
    rng: random.Random,
    max_reuse: int = 1,
) -> list[dict]:
    wav_cache: dict[str, Path] = {}
    filtered: dict[tuple[str, str], list[dict]] = {}
    for (meeting, speaker), turns in pool.items():
        wav_path = (
            AMI_ROOT / "audio" / f"{meeting}.Mix-Headset.wav"
            if corpus == "ami"
            else SBC_ROOT / "audio" / f"{meeting}.wav"
        )
        wav_cache[meeting] = wav_path
        ok = [t for t in turns if _clip_rms_ok(wav_path, t["start"], t["end"])]
        if len(ok) >= 2:
            filtered[(meeting, speaker)] = ok

    keys = sorted(filtered.keys())
    rng.shuffle(keys)
    uses: dict[tuple[str, str, int], int] = Counter()
    seen_pairs: set[tuple[str, str, int, int]] = set()
    pairs: list[dict] = []

    while len(pairs) < target:
        before = len(pairs)
        rng.shuffle(keys)
        for meeting, speaker in keys:
            avail = [t for t in filtered[(meeting, speaker)] if uses[(meeting, speaker, t["turn_index"])] < max_reuse]
            if len(avail) < 2:
                continue
            rng.shuffle(avail)
            picked = None
            for i, a in enumerate(avail):
                da = a["end"] - a["start"]
                for b in avail[i + 1 :]:
                    if abs(b["start"] - a["start"]) < 10.0:
                        continue
                    db = b["end"] - b["start"]
                    ratio = db / max(da, 0.1)
                    if not (0.75 <= ratio <= 1.33):
                        continue
                    lo, hi = sorted((a["turn_index"], b["turn_index"]))
                    if (meeting, speaker, lo, hi) in seen_pairs:
                        continue
                    picked = (a, b, lo, hi)
                    break
                if picked is not None:
                    break
            if picked is not None:
                a, b, lo, hi = picked
                if rng.randrange(2) == 1:
                    a, b = b, a
                uses[(meeting, speaker, a["turn_index"])] += 1
                uses[(meeting, speaker, b["turn_index"])] += 1
                seen_pairs.add((meeting, speaker, lo, hi))
                entry = {
                    "corpus": corpus,
                    "split": split,
                    "meeting": meeting,
                    "speaker": speaker,
                    "timeline_key": f"{corpus}:{meeting}:{speaker}",
                    "spans": [[a["start"], a["end"]], [b["start"], b["end"]]],
                    "turn_indices": [a["turn_index"], b["turn_index"]],
                    "texts": [a["text"], b["text"]],
                }
                if "sbc_labels" in a:
                    entry["sbc_labels"] = [a["sbc_labels"], b["sbc_labels"]]
                pairs.append(entry)
                if len(pairs) >= target:
                    break
        if len(pairs) == before:
            break

    rng.shuffle(pairs)
    return pairs


def write_normalized_wav(src_wav: Path, start: float, end: float, dst_wav: Path) -> None:
    with sf.SoundFile(src_wav) as f:
        f.seek(round(start * f.samplerate))
        x = f.read(round((end - start) * f.samplerate), dtype="float32")
    rms = max(1e-6, float(np.sqrt(np.mean(x * x))))
    peak = max(1e-6, float(np.abs(x).max()))
    x = x * min(0.92 / peak, 0.06 / rms)
    sf.write(dst_wav, x, f.samplerate, format="WAV", subtype="PCM_16")


def build_dataset(
    out_root: Path,
    ami_train: int,
    ami_val: int,
    ami_test: int,
    sbc_train: int,
    sbc_val: int,
    sbc_test: int,
    n_shards: int,
    n_qc_reversed: int,
    seed: int,
) -> None:
    rng = random.Random(seed)
    ensure_sbc_wavs(SBC_ROOT)

    ami_timelines, ami_cands = extract_ami_turns(AMI_ROOT, PILOT_PATH)
    sbc_timelines, sbc_cands = extract_sbc_turns(SBC_ROOT)
    all_timelines = {**ami_timelines, **sbc_timelines}

    splits_spec = [
        ("ami", "train", ami_cands["train"], ami_train, 1),
        ("ami", "validation", ami_cands["validation"], ami_val, 1),
        ("ami", "test", ami_cands["test"], ami_test, 1),
        ("sbc", "train", sbc_cands["train"], sbc_train, 1),
        ("sbc", "validation", sbc_cands["validation"], sbc_val, 1),
        ("sbc", "test", sbc_cands["test"], sbc_test, 1),
    ]

    master_pairs: list[dict] = []
    for corpus, split, pool, target, max_reuse in splits_spec:
        sampled = sample_disjoint_pairs(corpus, split, pool, target, rng, max_reuse=max_reuse)
        if len(sampled) < target:
            sampled = sample_disjoint_pairs(corpus, split, pool, target, rng, max_reuse=2)
        print(
            f"[pairs] {corpus:3s} {split:10s}: {len(sampled):4d} pairs "
            f"({len({p['speaker'] for p in sampled}):2d} speakers, {len({p['meeting'] for p in sampled}):2d} convs)",
            flush=True,
        )
        master_pairs.extend(sampled)

    for corpus in ("ami", "sbc"):
        spk_by_split = defaultdict(set)
        for p in master_pairs:
            if p["corpus"] == corpus:
                spk_by_split[p["split"]].add(p["speaker"])
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
            if spk_by_split[a] & spk_by_split[b]:
                raise RuntimeError(f"Speaker leak in {corpus} between {a} and {b}")

    for idx, p in enumerate(master_pairs):
        p["pair_id"] = f"p{idx:04d}"

    out_root.mkdir(parents=True, exist_ok=True)
    clips_dir = out_root / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    for p in master_pairs:
        src = (
            AMI_ROOT / "audio" / f"{p['meeting']}.Mix-Headset.wav"
            if p["corpus"] == "ami"
            else SBC_ROOT / "audio" / f"{p['meeting']}.wav"
        )
        for slot, (s, e) in zip(("A", "B"), p["spans"], strict=True):
            dst = clips_dir / f"{p['pair_id']}_{slot}.wav"
            if not dst.is_file():
                write_normalized_wav(src, s, e, dst)

    tasks: list[dict] = []
    for p in master_pairs:
        flip = rng.randrange(2)
        tasks.append(
            {
                "pair_id": p["pair_id"],
                "flip": flip,
                "is_qc_reverse": False,
                "wav_a": str((clips_dir / f"{p['pair_id']}_{'AB'[flip]}.wav").resolve()),
                "wav_b": str((clips_dir / f"{p['pair_id']}_{'BA'[flip]}.wav").resolve()),
            }
        )

    rng.shuffle(tasks)
    shard_buckets: list[list[dict]] = [[] for _ in range(n_shards)]
    pair_to_shard: dict[str, int] = {}
    for k, item in enumerate(tasks):
        s_idx = k % n_shards
        shard_buckets[s_idx].append(item)
        pair_to_shard[item["pair_id"]] = s_idx

    qc_pool = [t for t in tasks]
    rng.shuffle(qc_pool)
    qc_selected = qc_pool[: min(n_qc_reversed, len(qc_pool))]
    for item in qc_selected:
        orig_shard = pair_to_shard[item["pair_id"]]
        alt_shard = (orig_shard + 1 + rng.randrange(max(1, n_shards - 1))) % n_shards
        rev_flip = 1 - item["flip"]
        pid = item["pair_id"]
        shard_buckets[alt_shard].append(
            {
                "pair_id": pid,
                "flip": rev_flip,
                "is_qc_reverse": True,
                "wav_a": str((clips_dir / f"{pid}_{'AB'[rev_flip]}.wav").resolve()),
                "wav_b": str((clips_dir / f"{pid}_{'BA'[rev_flip]}.wav").resolve()),
            }
        )

    shards_dir = out_root / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    hidden_shard_map: dict[str, list[dict]] = {}
    for s_idx, bucket in enumerate(shard_buckets):
        rng.shuffle(bucket)
        blind_items = []
        secret_items = []
        for local_i, item in enumerate(bucket):
            blind_id = f"s{s_idx:02d}_{local_i:03d}"
            blind_items.append(
                {
                    "blind_id": blind_id,
                    "wav_a": item["wav_a"],
                    "wav_b": item["wav_b"],
                }
            )
            secret_items.append(
                {
                    "blind_id": blind_id,
                    "pair_id": item["pair_id"],
                    "flip": item["flip"],
                    "is_qc_reverse": item["is_qc_reverse"],
                }
            )
        (shards_dir / f"shard_{s_idx:02d}_blind.json").write_text(json.dumps(blind_items, indent=2))
        hidden_shard_map[f"shard_{s_idx:02d}"] = secret_items

    manifest_hash = hashlib.sha256(json.dumps(master_pairs, sort_keys=True).encode()).hexdigest()[:16]
    (out_root / "master_manifest.json").write_text(
        json.dumps(
            {
                "dataset_key": manifest_hash,
                "seed": seed,
                "n_pairs": len(master_pairs),
                "n_shards": n_shards,
                "n_qc_reversed": len(qc_selected),
                "pairs": master_pairs,
                "shard_secret": hidden_shard_map,
            },
            indent=2,
        )
    )
    (out_root / "speaker_timelines.json").write_text(json.dumps(all_timelines))
    print(
        f"[done] dataset_key={manifest_hash} pairs={len(master_pairs)} "
        f"qc_reversed={len(qc_selected)} shards={n_shards} "
        f"sizes={[len(b) for b in shard_buckets]}",
        flush=True,
    )


def emit_b64(wav_a: Path, wav_b: Path) -> None:
    print(base64.b64encode(wav_a.read_bytes()).decode())
    print(base64.b64encode(wav_b.read_bytes()).decode())


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--out", type=Path, default=OUT_ROOT)
    b.add_argument("--ami-train", type=int, default=900)
    b.add_argument("--ami-val", type=int, default=150)
    b.add_argument("--ami-test", type=int, default=150)
    b.add_argument("--sbc-train", type=int, default=900)
    b.add_argument("--sbc-val", type=int, default=150)
    b.add_argument("--sbc-test", type=int, default=200)
    b.add_argument("--shards", type=int, default=8)
    b.add_argument("--qc-reversed", type=int, default=120)
    b.add_argument("--seed", type=int, default=2026)

    e = sub.add_parser("emit")
    e.add_argument("wav_a", type=Path)
    e.add_argument("wav_b", type=Path)

    args = p.parse_args()
    if args.cmd == "build":
        build_dataset(
            out_root=args.out,
            ami_train=args.ami_train,
            ami_val=args.ami_val,
            ami_test=args.ami_test,
            sbc_train=args.sbc_train,
            sbc_val=args.sbc_val,
            sbc_test=args.sbc_test,
            n_shards=args.shards,
            n_qc_reversed=args.qc_reversed,
            seed=args.seed,
        )
    else:
        emit_b64(args.wav_a, args.wav_b)


if __name__ == "__main__":
    main()
