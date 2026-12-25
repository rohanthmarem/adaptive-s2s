from __future__ import annotations

import argparse
import collections
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from adaptive_s2s.causal_prosody import (
    AFFECT_LABELS,
    AFFECT_VA_ANCHORS,
    CAUSAL_FEATURES,
    CausalAcousticState,
    CausalProsodyAnalyzer,
    extract_causal_frames,
)
from adaptive_s2s.conversation_model import WINDOW
from adaptive_s2s.delivery_model import RATE, STEPS
from prepare_multiemotion_corpora import AFFECT_TO_IDX, MAX_FRAMES, _extract_clipped_causal, _one_hot_soft, canonical_emotion

PD_FILMS = [
    {
        "id": "his_girl_friday",
        "title": "His Girl Friday (1940)",
        "genre": "screwball_comedy_drama",
        "url": "https://archive.org/download/his_girl_friday/his_girl_friday.mp3",
        "license": "Public Domain (CC0 / Archive.org)",
        "holdout": False,
    },
    {
        "id": "doa_1949",
        "title": "D.O.A. (1949)",
        "genre": "film_noir_thriller",
        "url": "https://archive.org/download/doa_1949/doa_1949.mp3",
        "license": "Public Domain (CC0 / Archive.org)",
        "holdout": True,
    },
    {
        "id": "night_living_dead",
        "title": "Night of the Living Dead (1968)",
        "genre": "horror_drama_tension",
        "url": "https://archive.org/download/Walkingshadows-NightOfTheLivingDead181-2/Walkingshadows-NightOfTheLivingDead631.mp3",
        "license": "Public Domain (CC0 / Archive.org)",
        "holdout": False,
    },
]


def _download_and_decode_16k(film: dict, work_dir: Path) -> Path:
    raw_dir = work_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    wav_path = raw_dir / f"{film['id']}_16k.wav"
    if wav_path.is_file() and wav_path.stat().st_size > 1_000_000:
        return wav_path
    mp3_path = raw_dir / f"{film['id']}.mp3"
    if not mp3_path.is_file() or mp3_path.stat().st_size < 1_000_000:
        print(f"[archive] Downloading {film['title']} from {film['url']}...", flush=True)
        subprocess.run(["curl", "-L", "--fail", "--retry", "3", "-o", str(mp3_path), film["url"]], check=True)
    print(f"[archive] Decoding {mp3_path.name} -> 16 kHz mono WAV...", flush=True)
    with TemporaryDirectory(dir=raw_dir) as stage:
        output = Path(stage) / wav_path.name
        subprocess.run(
            [
                "nice", "-n", "10", "ffmpeg", "-nostdin", "-loglevel", "error",
                "-filter_threads", "2", "-threads", "2", "-i", str(mp3_path),
                "-ac", "1", "-ar", str(RATE), "-threads", "2", str(output),
            ],
            check=True,
        )
        output.replace(wav_path)
    return wav_path


def _decode_films(work_dir: Path) -> list[Path]:
    with ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(lambda film: _download_and_decode_16k(film, work_dir), PD_FILMS))


def segment_speech_turns(
    audio: np.ndarray,
    *,
    frame_s: float = 0.04,
    min_dur_s: float = 1.6,
    max_dur_s: float = 6.2,
    min_silence_s: float = 0.36,
    skip_head_s: float = 120.0,
    skip_tail_s: float = 120.0,
) -> list[tuple[float, float]]:
    """Energy + spectral-speech-band VAD segmentation for classic film audio."""
    n = len(audio)
    total_s = n / RATE
    start_s = min(skip_head_s, total_s * 0.1)
    end_s = max(start_s + 10.0, total_s - min(skip_tail_s, total_s * 0.1))
    hop = int(frame_s * RATE)
    i0 = int(start_s * RATE)
    i1 = int(end_s * RATE)
    chunk = audio[i0:i1]
    n_frames = len(chunk) // hop
    if n_frames <= 10:
        return []
    frames = chunk[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    # Adaptive threshold relative to film median noise floor
    floor = float(np.percentile(rms, 20))
    peak = float(np.percentile(rms, 92))
    thr = max(floor * 2.4, peak * 0.18, 0.012)
    active = rms >= thr

    # Merge tiny gaps shorter than min_silence_s
    min_gap = max(1, int(round(min_silence_s / frame_s)))
    segs: list[tuple[int, int]] = []
    cur_start: int | None = None
    gap = 0
    for idx, flag in enumerate(active):
        if flag:
            if cur_start is None:
                cur_start = idx
            gap = 0
        elif cur_start is not None:
            gap += 1
            if gap >= min_gap:
                segs.append((cur_start, idx - gap + 1))
                cur_start = None
                gap = 0
    if cur_start is not None:
        segs.append((cur_start, n_frames))

    out: list[tuple[float, float]] = []
    for a, b in segs:
        t0 = start_s + max(0.0, a * frame_s - 0.08)
        t1 = start_s + min(n_frames * frame_s, b * frame_s + 0.12)
        dur = t1 - t0
        if min_dur_s <= dur <= max_dur_s:
            out.append((round(t0, 2), round(t1, 2)))
    return out


def mine_and_pack_reels(
    work_dir: Path,
    *,
    student_ckpt: Path,
    clips_per_film: int = 110,
    clips_per_reel: int = 40,
) -> dict:
    from faster_whisper import WhisperModel

    clips_dir = work_dir / "clips"
    reels_dir = work_dir / "reels"
    clips_dir.mkdir(parents=True, exist_ok=True)
    reels_dir.mkdir(parents=True, exist_ok=True)

    analyzer = CausalProsodyAnalyzer.from_checkpoint(student_ckpt)
    whisper = WhisperModel("base.en", device="cpu", compute_type="int8")

    selected: list[dict] = []
    wav_paths = _decode_films(work_dir)

    for film, wav_path in zip(PD_FILMS, wav_paths, strict=True):
        audio, sr = sf.read(wav_path, dtype="float32")
        assert sr == RATE
        raw_segs = segment_speech_turns(audio)
        print(f"[archive] {film['id']}: {len(raw_segs)} VAD candidate segments", flush=True)

        # Evenly subsample candidates across the entire film runtime before ASR to keep it fast & diverse
        max_cand = min(len(raw_segs), clips_per_film * 4)
        idxs = np.linspace(0, len(raw_segs) - 1, max_cand, dtype=int) if raw_segs else []
        candidates: list[dict] = []
        for idx in idxs:
            t0, t1 = raw_segs[int(idx)]
            seg = np.ascontiguousarray(audio[int(t0 * RATE) : int(t1 * RATE)], dtype=np.float32)
            # Peak normalize lightly for Whisper/v4 stability without clipping
            pk = float(np.abs(seg).max())
            if pk < 0.02:
                continue
            seg_norm = seg * (0.7 / pk) if pk > 0.85 else seg
            analyzer.reset()
            tp = analyzer.analyze(seg_norm, "placeholder speech turn")
            last_span = tp.spans[-1] if tp.spans else None
            ov_prob = float(last_span.overlap_prob) if last_span is not None else 0.0
            # Skip heavy overlap/music segments (v4 overlap head)
            if ov_prob >= 0.58:
                continue
            segs_tr, _ = whisper.transcribe(seg_norm, language="en", beam_size=1, vad_filter=False)
            segs_list = list(segs_tr)
            if not segs_list:
                continue
            text = " ".join(s.text.strip() for s in segs_list).strip()
            avg_lp = float(np.mean([s.avg_logprob for s in segs_list]))
            no_sp = float(np.mean([s.no_speech_prob for s in segs_list]))
            words = [w for w in text.split() if any(ch.isalpha() for ch in w)]
            if len(words) < 3 or len(words) > 28 or avg_lp < -0.78 or no_sp > 0.35:
                continue
            clip_id = f"{film['id']}_{int(t0 * 10):06d}"
            clip_wav = clips_dir / f"{clip_id}.wav"
            sf.write(clip_wav, seg_norm, RATE)
            candidates.append(
                {
                    "clip_id": clip_id,
                    "film_id": film["id"],
                    "film_title": film["title"],
                    "holdout": bool(film["holdout"]),
                    "t0_s": t0,
                    "t1_s": t1,
                    "dur_s": round(len(seg_norm) / RATE, 2),
                    "text": text,
                    "wav_path": str(clip_wav),
                    "avg_logprob": round(avg_lp, 3),
                    "v4_prelim_tone": (last_span.tone if last_span and last_span.tone else "neutral"),
                    "v4_valence": round(float(last_span.valence), 3) if last_span else 0.0,
                    "v4_arousal": round(float(last_span.arousal), 3) if last_span else 0.0,
                    "v4_overlap_prob": round(ov_prob, 3),
                }
            )
            if len(candidates) >= int(clips_per_film * 1.6):
                break

        # Stratify selection across acoustic diversity (arousal + prelim tone) so reels cover wide emotions
        by_bucket: dict[str, list[dict]] = collections.defaultdict(list)
        for c in candidates:
            by_bucket[c["v4_prelim_tone"]].append(c)
        picked: list[dict] = []
        # Round-robin across buckets so rare tones (sad, fearful, angry, happy, surprised) get full coverage
        bucket_keys = sorted(by_bucket.keys())
        while len(picked) < min(clips_per_film, len(candidates)):
            progressed = False
            for k in bucket_keys:
                if by_bucket[k]:
                    picked.append(by_bucket[k].pop(0))
                    progressed = True
                    if len(picked) >= clips_per_film:
                        break
            if not progressed:
                break
        picked.sort(key=lambda r: r["t0_s"])
        selected.extend(picked)
        print(
            f"[archive] {film['id']}: picked {len(picked)} clean speech clips (prelim={dict(collections.Counter(r['v4_prelim_tone'] for r in picked))})",
            flush=True,
        )

    # Pack into numbered audio listening reels with short chime separators + exact ms manifests
    t_chime = np.arange(int(0.10 * RATE), dtype=np.float32) / RATE
    chime = (0.18 * np.sin(2.0 * np.pi * 660.0 * t_chime) * np.hanning(len(t_chime))).astype(np.float32)
    sil_pre = np.zeros(int(0.20 * RATE), dtype=np.float32)
    sil_post = np.zeros(int(0.35 * RATE), dtype=np.float32)

    reels_meta: list[dict] = []
    for ri in range(0, len(selected), clips_per_reel):
        chunk = selected[ri : ri + clips_per_reel]
        reel_idx = ri // clips_per_reel
        parts: list[np.ndarray] = []
        entries: list[dict] = []
        cursor_samples = 0
        for ci, item in enumerate(chunk, start=1):
            wav, sr = sf.read(item["wav_path"], dtype="float32")
            assert sr == RATE
            parts.append(chime)
            parts.append(sil_pre)
            cursor_samples += len(chime) + len(sil_pre)
            start_ms = int(round(1000.0 * cursor_samples / RATE))
            parts.append(wav)
            cursor_samples += len(wav)
            end_ms = int(round(1000.0 * cursor_samples / RATE))
            parts.append(sil_post)
            cursor_samples += len(sil_post)
            entries.append(
                {
                    "index": ci,
                    "clip_id": item["clip_id"],
                    "film_id": item["film_id"],
                    "holdout": item["holdout"],
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "dur_s": item["dur_s"],
                    "transcript": item["text"],
                    "wav_path": item["wav_path"],
                }
            )
        reel_wav = reels_dir / f"reel_{reel_idx:02d}.wav"
        reel_audio = np.concatenate(parts) if parts else np.zeros(RATE, dtype=np.float32)
        sf.write(reel_wav, reel_audio, RATE)
        reel_info = {
            "reel_id": f"reel_{reel_idx:02d}",
            "wav_path": str(reel_wav),
            "duration_ms": int(round(1000.0 * len(reel_audio) / RATE)),
            "n_clips": len(entries),
            "clips": entries,
        }
        (reels_dir / f"reel_{reel_idx:02d}.json").write_text(json.dumps(reel_info, indent=2) + "\n")
        reels_meta.append(reel_info)

    summary = {
        "total_selected": len(selected),
        "n_reels": len(reels_meta),
        "reels": [{"reel_id": r["reel_id"], "wav_path": r["wav_path"], "n_clips": r["n_clips"], "duration_ms": r["duration_ms"]} for r in reels_meta],
    }
    (work_dir / "reels_index.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[archive] Packed reels:", json.dumps(summary, indent=2), flush=True)
    return summary


def finalize_labeled_reels(work_dir: Path, labels_dir: Path, out_corpus_dir: Path) -> dict:
    """Ingest native voice-aware audio labels into causal 20ms feature cache."""
    index = json.loads((work_dir / "reels_index.json").read_text())
    clip_lookup: dict[str, dict] = {}
    for r in index["reels"]:
        rjson = json.loads((work_dir / "reels" / f"{r['reel_id']}.json").read_text())
        for c in rjson["clips"]:
            clip_lookup[c["clip_id"]] = c

    label_files = sorted(labels_dir.glob("reel_*.json"))
    all_labels: dict[str, dict] = {}
    for lf in label_files:
        payload = json.loads(lf.read_text())
        items = payload["labels"] if isinstance(payload, dict) and "labels" in payload else payload
        for it in items:
            cid = str(it.get("clip_id") or "")
            if cid in clip_lookup:
                all_labels[cid] = it

    valid_mask = [1] * len(AFFECT_LABELS)
    xs, ms, meta = [], [], []
    dropped = collections.Counter()
    for cid, lab in sorted(all_labels.items()):
        c = clip_lookup[cid]
        qual = str(lab.get("audio_quality") or "clean").strip().lower()
        if qual in {"music", "noisy", "unintelligible", "bad"}:
            dropped[qual] += 1
            continue
        raw_emo = str(lab.get("heard_emotion") or "neutral").strip().lower()
        is_sarcastic = bool(lab.get("is_sarcastic", False)) or raw_emo == "sarcastic"
        is_hesitant = bool(lab.get("is_hesitant", False)) or raw_emo in {"hesitant", "uncertain", "confused"}
        emo = canonical_emotion(raw_emo)
        if emo is None:
            sec = canonical_emotion(str(lab.get("secondary_emotion") or ""))
            emo = sec or "neutral"
        wav, sr = sf.read(c["wav_path"], dtype="float32")
        assert sr == RATE
        x, m, n_t, dur_s = _extract_clipped_causal(wav)
        idx = AFFECT_TO_IDX[emo]
        sec_emo = canonical_emotion(str(lab.get("secondary_emotion") or ""))
        soft = _one_hot_soft(idx, valid_mask, smooth=0.08)
        if sec_emo and sec_emo != emo:
            sec_idx = AFFECT_TO_IDX[sec_emo]
            soft[idx] -= 0.18
            soft[sec_idx] += 0.18
        v0, a0 = AFFECT_VA_ANCHORS[emo]
        val = float(np.clip(float(lab.get("valence", v0)), -1.0, 1.0))
        aro = float(np.clip(float(lab.get("arousal", a0)), -1.0, 1.0))
        # Hold out doa_1949 completely as unseen movie test set
        if c["holdout"]:
            fold = -1
        else:
            digest = hashlib.sha256(f"archive_v5:{cid}".encode()).hexdigest()
            fold = int(digest[:8], 16) % 5
        xs.append(x)
        ms.append(m)
        meta.append(
            {
                "id": f"archive_{cid}",
                "corpus": "archive_movies",
                "film_id": c["film_id"],
                "speaker": f"archive_{c['film_id']}",
                "fold": fold,
                "text": str(lab.get("transcript_clean") or c["transcript"]).strip(),
                "wav_path": c["wav_path"],
                "label": emo,
                "heard_emotion_raw": raw_emo,
                "secondary_emotion": sec_emo or "",
                "label_idx": idx,
                "modal_human_label": emo,
                "modal_human_prob": 0.9,
                "human_agree_acted": 0.9,
                "n_classes": 8,
                "valid_mask": valid_mask,
                "soft_target": [round(float(z), 5) for z in soft],
                "va_target": [round(val, 4), round(aro, 4)],
                "is_hesitant": is_hesitant,
                "is_sarcastic": is_sarcastic,
                "is_overlap": qual == "overlap",
                "is_studio_clean": False,
                "delivery_note": str(lab.get("delivery_note") or "").strip(),
                "natural_reply": str(lab.get("natural_reply") or "").strip(),
                "n_ticks": n_t,
                "dur_s": round(dur_s, 3),
            }
        )

    out_corpus_dir.mkdir(parents=True, exist_ok=True)
    X = np.stack(xs, axis=0) if xs else np.zeros((0, MAX_FRAMES, CAUSAL_FEATURES), dtype=np.float16)
    M = np.stack(ms, axis=0) if ms else np.zeros((0, WINDOW), dtype=bool)
    np.save(out_corpus_dir / "x20_f16.npy", X)
    np.save(out_corpus_dir / "mask.npy", M)
    (out_corpus_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    summary = {
        "corpus": "archive_movies",
        "count": len(meta),
        "dropped": dict(dropped),
        "by_label": dict(sorted(collections.Counter(r["label"] for r in meta).items())),
        "by_film": dict(sorted(collections.Counter(r["film_id"] for r in meta).items())),
        "sarcastic_count": sum(1 for r in meta if r["is_sarcastic"]),
        "hesitant_count": sum(1 for r in meta if r["is_hesitant"]),
        "overlap_count": sum(1 for r in meta if r["is_overlap"]),
    }
    (out_corpus_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[archive] Finalized labeled movie corpus:", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Mine Public-Domain Internet Archive classic films and pack listening reels")
    p.add_argument("--work-dir", type=Path, default=Path("out/archive_movies"))
    p.add_argument("--student", type=Path, default=Path("out/causal_prosody_v4/student.pt"))
    p.add_argument("--clips-per-film", type=int, default=110)
    p.add_argument("--clips-per-reel", type=int, default=40)
    p.add_argument("--finalize", action="store_true")
    p.add_argument("--labels-dir", type=Path, default=Path("out/archive_movies/labels"))
    p.add_argument("--out-corpus", type=Path, default=Path("data/multiemotion/archive_movies"))
    args = p.parse_args()
    if args.finalize:
        finalize_labeled_reels(args.work_dir, args.labels_dir, args.out_corpus)
    else:
        mine_and_pack_reels(
            args.work_dir,
            student_ckpt=args.student,
            clips_per_film=args.clips_per_film,
            clips_per_reel=args.clips_per_reel,
        )


if __name__ == "__main__":
    main()
