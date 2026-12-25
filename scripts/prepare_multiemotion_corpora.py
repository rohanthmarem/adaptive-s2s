from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import soxr
from huggingface_hub import HfApi, hf_hub_download

from adaptive_s2s.causal_prosody import (
    AFFECT_LABELS,
    AFFECT_VA_ANCHORS,
    CAUSAL_FEATURES,
    CausalAcousticState,
    extract_causal_frames,
)
from adaptive_s2s.conversation_model import WINDOW
from adaptive_s2s.delivery_model import RATE, STEPS

AFFECT_TO_IDX = {name: i for i, name in enumerate(AFFECT_LABELS)}
VA_TABLE = np.asarray([AFFECT_VA_ANCHORS[k] for k in AFFECT_LABELS], dtype=np.float32)
MAX_FRAMES = WINDOW * STEPS  # 256 frames = 5.12s = 64 ticks

EMOTION_ALIASES = {
    "ang": "angry",
    "anger": "angry",
    "angry": "angry",
    "dis": "disgusted",
    "disgust": "disgusted",
    "disgusted": "disgusted",
    "fea": "fearful",
    "fear": "fearful",
    "fearful": "fearful",
    "hap": "happy",
    "happy": "happy",
    "happiness": "happy",
    "joy": "happy",
    "exc": "happy",
    "excited": "happy",
    "laughing": "happy",
    "neu": "neutral",
    "neutral": "neutral",
    "default": "neutral",
    "enunciated": "neutral",
    "sad": "sad",
    "sadness": "sad",
    "calm": "calm",
    "whisper": "calm",
    "sur": "surprised",
    "surprise": "surprised",
    "surprised": "surprised",
    "ps": "surprised",
    "pleasant_surprise": "surprised",
    "pleasant_surprised": "surprised",
}


def canonical_emotion(raw: str) -> str | None:
    key = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    return EMOTION_ALIASES.get(key)


def _hash_fold(key: str, salt: str, n_folds: int = 5) -> int:
    digest = hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()
    return int(digest[:8], 16) % n_folds


def _decode_audio_bytes_16k(raw_bytes: bytes) -> np.ndarray:
    audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != RATE:
        audio = soxr.resample(audio, sr, RATE).astype(np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


def _extract_clipped_causal(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, float]:
    dur_s = float(len(audio)) / RATE
    max_samples = MAX_FRAMES * 320  # 5.12s at 16kHz (20ms = 320 samples)
    if len(audio) > max_samples:
        audio = audio[-max_samples:]
    frames, _, _ = extract_causal_frames(audio, CausalAcousticState())
    n_f = min(len(frames), MAX_FRAMES)
    n_t = max(1, min(WINDOW, n_f // STEPS))
    x = np.zeros((MAX_FRAMES, CAUSAL_FEATURES), dtype=np.float16)
    m = np.zeros((WINDOW,), dtype=bool)
    x[: n_t * STEPS] = frames[: n_t * STEPS].astype(np.float16)
    m[:n_t] = True
    return x, m, n_t, dur_s


def iemocap_soft_and_va(row: dict) -> tuple[list[float], list[float], str, float]:
    frust = float(row.get("frustrated") or 0.0)
    ang = float(row.get("angry") or 0.0) + 0.70 * frust
    dis = float(row.get("disgust") or 0.0) + 0.15 * frust
    sad = float(row.get("sad") or 0.0) + 0.15 * frust
    fea = float(row.get("fear") or 0.0)
    hap = float(row.get("happy") or 0.0) + float(row.get("excited") or 0.0)
    neu = float(row.get("neutral") or 0.0)
    sur = float(row.get("surprise") or 0.0)
    vec = np.asarray([ang, dis, fea, hap, neu, sad, 0.0, sur], dtype=np.float32)
    vec = np.clip(vec, 0.0, None)
    s = float(vec.sum())
    if s > 1e-6:
        vec = vec / s
    else:
        maj = canonical_emotion(str(row.get("major_emotion") or "neutral")) or "neutral"
        vec[AFFECT_TO_IDX[maj]] = 1.0
    modal_idx = int(np.argmax(vec))
    modal_label = AFFECT_LABELS[modal_idx]
    modal_prob = float(vec[modal_idx])

    raw_val = row.get("EmoVal")
    raw_act = row.get("EmoAct")
    if raw_val is not None and raw_act is not None and np.isfinite(float(raw_val)) and np.isfinite(float(raw_act)):
        v = float(np.clip((float(raw_val) - 3.0) / 2.0, -1.0, 1.0))
        a = float(np.clip((float(raw_act) - 3.0) / 2.0, -1.0, 1.0))
    else:
        va = vec @ VA_TABLE
        v, a = float(va[0]), float(va[1])
    return [round(float(x), 5) for x in vec], [round(v, 4), round(a, 4)], modal_label, round(modal_prob, 4)


def _one_hot_soft(label_idx: int, valid_mask: list[int], smooth: float = 0.08) -> list[float]:
    n_valid = max(1, sum(valid_mask))
    soft = [smooth / n_valid if valid_mask[i] else 0.0 for i in range(len(AFFECT_LABELS))]
    soft[label_idx] += 1.0 - smooth
    return [round(float(x), 5) for x in soft]


def _save_corpus_bundle(out_dir: Path, corpus: str, xs: list[np.ndarray], ms: list[np.ndarray], meta: list[dict]) -> dict:
    assert len(meta) > 0, f"Corpus {corpus} produced 0 clips — check audio column decoding"
    cdir = out_dir / corpus
    cdir.mkdir(parents=True, exist_ok=True)
    X = np.stack(xs, axis=0) if xs else np.zeros((0, MAX_FRAMES, CAUSAL_FEATURES), dtype=np.float16)
    M = np.stack(ms, axis=0) if ms else np.zeros((0, WINDOW), dtype=bool)
    np.save(cdir / "x20_f16.npy", X)
    np.save(cdir / "mask.npy", M)
    (cdir / "meta.json").write_text(json.dumps(meta))
    by_label = collections.Counter(r["label"] for r in meta)
    by_fold = collections.Counter(str(r["fold"]) for r in meta)
    summary = {
        "corpus": corpus,
        "count": len(meta),
        "n_speakers": len({r["speaker"] for r in meta}),
        "by_label": dict(sorted(by_label.items())),
        "by_fold": dict(sorted(by_fold.items())),
        "hesitant_count": sum(1 for r in meta if r.get("is_hesitant")),
    }
    (cdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[corpora] Saved {corpus}: {summary}", flush=True)
    return summary


def ingest_tess(out_dir: Path, force: bool = False) -> dict:
    sfile = out_dir / "tess" / "summary.json"
    if sfile.is_file() and not force:
        return json.loads(sfile.read_text())
    p = hf_hub_download("AbstractTTS/TESS", "data/train-00000-of-00001.parquet", repo_type="dataset")
    pf = pq.ParquetFile(p)
    valid_mask = [1, 1, 1, 1, 1, 1, 0, 1]
    xs, ms, meta = [], [], []
    for batch in pf.iter_batches(batch_size=256, columns=["file", "audio", "transcription", "emotion"]):
        rows = batch.to_pylist()
        for r in rows:
            emo = canonical_emotion(r["emotion"])
            if emo is None:
                continue
            raw_b = r["audio"]["bytes"] if isinstance(r.get("audio"), dict) else r.get("bytes")
            if not raw_b:
                continue
            try:
                audio = _decode_audio_bytes_16k(raw_b)
            except Exception:
                continue
            if len(audio) < int(0.4 * RATE) or float(np.abs(audio).max()) < 1e-4:
                continue
            x, m, n_t, dur_s = _extract_clipped_causal(audio)
            stem = Path(r["file"]).stem
            spk_prefix = stem.split("_")[0]
            spk = f"tess_{spk_prefix}"
            fold = 4 if spk_prefix.upper() == "YAF" else _hash_fold(stem, "tess_oaf", 4)
            idx = AFFECT_TO_IDX[emo]
            v0, a0 = AFFECT_VA_ANCHORS[emo]
            xs.append(x)
            ms.append(m)
            meta.append(
                {
                    "id": f"tess_{stem}",
                    "corpus": "tess",
                    "speaker": spk,
                    "fold": fold,
                    "text": str(r.get("transcription") or "").strip(),
                    "label": emo,
                    "label_idx": idx,
                    "modal_human_label": emo,
                    "modal_human_prob": 1.0,
                    "human_agree_acted": 1.0,
                    "n_classes": 7,
                    "valid_mask": valid_mask,
                    "soft_target": _one_hot_soft(idx, valid_mask),
                    "va_target": [round(float(v0), 4), round(float(a0), 4)],
                    "is_hesitant": False,
                    "is_sarcastic": False,
                    "is_studio_clean": True,
                    "n_ticks": n_t,
                    "dur_s": round(dur_s, 3),
                }
            )
    return _save_corpus_bundle(out_dir, "tess", xs, ms, meta)


def ingest_savee(out_dir: Path, force: bool = False) -> dict:
    sfile = out_dir / "savee" / "summary.json"
    if sfile.is_file() and not force:
        return json.loads(sfile.read_text())
    p = hf_hub_download("AbstractTTS/SAVEE", "data/train-00000-of-00001.parquet", repo_type="dataset")
    pf = pq.ParquetFile(p)
    valid_mask = [1, 1, 1, 1, 1, 1, 0, 1]
    fold_map = {"DC": 0, "JE": 1, "JK": 2, "KL": -1}
    xs, ms, meta = [], [], []
    for batch in pf.iter_batches(batch_size=256, columns=["file", "audio", "transcription", "emotion"]):
        for r in batch.to_pylist():
            emo = canonical_emotion(r["emotion"])
            if emo is None:
                continue
            raw_b = r["audio"]["bytes"] if isinstance(r.get("audio"), dict) else r.get("bytes")
            if not raw_b:
                continue
            try:
                audio = _decode_audio_bytes_16k(raw_b)
            except Exception:
                continue
            if len(audio) < int(0.4 * RATE) or float(np.abs(audio).max()) < 1e-4:
                continue
            x, m, n_t, dur_s = _extract_clipped_causal(audio)
            stem = Path(r["file"]).stem
            spk_code = stem.split("_")[0].upper()
            spk = f"savee_{spk_code}"
            idx = AFFECT_TO_IDX[emo]
            v0, a0 = AFFECT_VA_ANCHORS[emo]
            xs.append(x)
            ms.append(m)
            meta.append(
                {
                    "id": f"savee_{stem}",
                    "corpus": "savee",
                    "speaker": spk,
                    "fold": fold_map.get(spk_code, 3),
                    "text": str(r.get("transcription") or "").strip(),
                    "label": emo,
                    "label_idx": idx,
                    "modal_human_label": emo,
                    "modal_human_prob": 1.0,
                    "human_agree_acted": 1.0,
                    "n_classes": 7,
                    "valid_mask": valid_mask,
                    "soft_target": _one_hot_soft(idx, valid_mask),
                    "va_target": [round(float(v0), 4), round(float(a0), 4)],
                    "is_hesitant": False,
                    "is_sarcastic": False,
                    "is_studio_clean": True,
                    "n_ticks": n_t,
                    "dur_s": round(dur_s, 3),
                }
            )
    return _save_corpus_bundle(out_dir, "savee", xs, ms, meta)


def ingest_iemocap(out_dir: Path, force: bool = False) -> dict:
    sfile = out_dir / "iemocap" / "summary.json"
    if sfile.is_file() and not force:
        return json.loads(sfile.read_text())
    valid_mask = [1, 1, 1, 1, 1, 1, 0, 1]
    session_fold = {"Ses01": 0, "Ses02": 1, "Ses03": 2, "Ses04": 3, "Ses05": -1}
    cols = [
        "file",
        "audio",
        "frustrated",
        "angry",
        "sad",
        "disgust",
        "excited",
        "fear",
        "neutral",
        "surprise",
        "happy",
        "EmoAct",
        "EmoVal",
        "transcription",
        "major_emotion",
    ]
    xs, ms, meta = [], [], []
    t0 = time.time()
    for shard in range(3):
        fname = f"data/train-{shard:05d}-of-00003.parquet"
        p = hf_hub_download("AbstractTTS/IEMOCAP", fname, repo_type="dataset")
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=256, columns=cols):
            for r in batch.to_pylist():
                raw_b = r["audio"]["bytes"] if isinstance(r.get("audio"), dict) else r.get("bytes")
                if not raw_b:
                    continue
                try:
                    audio = _decode_audio_bytes_16k(raw_b)
                except Exception:
                    continue
                if len(audio) < int(0.5 * RATE) or float(np.abs(audio).max()) < 1e-4:
                    continue
                x, m, n_t, dur_s = _extract_clipped_causal(audio)
                stem = Path(r["file"]).stem
                parts = stem.split("_")
                sess = parts[0][:5]  # Ses01..Ses05
                utt_gender = parts[-1][0] if parts and parts[-1] else "X"
                spk = f"iemocap_{sess}_{utt_gender}"
                base_fold = session_fold.get(sess, 4)
                if base_fold >= 0:
                    fold = (base_fold + (1 if utt_gender == "M" else 0)) % 5
                else:
                    fold = -1
                soft, va, modal_label, modal_prob = iemocap_soft_and_va(r)
                raw_major = str(r.get("major_emotion") or "").strip().lower()
                label = canonical_emotion(raw_major) or modal_label
                if raw_major == "frustrated":
                    label = "angry"
                idx = AFFECT_TO_IDX[label]
                xs.append(x)
                ms.append(m)
                meta.append(
                    {
                        "id": f"iemocap_{stem}",
                        "corpus": "iemocap",
                        "speaker": spk,
                        "fold": fold,
                        "session": sess,
                        "text": str(r.get("transcription") or "").strip(),
                        "label": label,
                        "raw_major_emotion": raw_major,
                        "label_idx": idx,
                        "modal_human_label": modal_label,
                        "modal_human_prob": modal_prob,
                        "human_agree_acted": modal_prob,
                        "n_classes": 7,
                        "valid_mask": valid_mask,
                        "soft_target": soft,
                        "va_target": va,
                        "is_hesitant": False,
                        "is_sarcastic": False,
                        "is_studio_clean": True,
                        "n_ticks": n_t,
                        "dur_s": round(dur_s, 3),
                    }
                )
        print(f"[corpora] IEMOCAP shard {shard + 1}/3 -> {len(meta)} clips ({time.time() - t0:.1f}s)", flush=True)
    return _save_corpus_bundle(out_dir, "iemocap", xs, ms, meta)


def ingest_meld(out_dir: Path, force: bool = False) -> dict:
    sfile = out_dir / "meld" / "summary.json"
    if sfile.is_file() and not force:
        return json.loads(sfile.read_text())
    valid_mask = [1, 1, 1, 1, 1, 1, 0, 1]
    xs, ms, meta = [], [], []
    t0 = time.time()
    for split_name in ("train", "dev", "test"):
        csv_p = hf_hub_download("ajyy/MELD_audio", f"{split_name}.csv", repo_type="dataset")
        tar_p = hf_hub_download("ajyy/MELD_audio", f"archive/{split_name}.tar.gz", repo_type="dataset")
        rows_by_key: dict[str, dict] = {}
        with open(csv_p, encoding="utf-8", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                key = f"dia{row['Dialogue_ID']}_utt{row['Utterance_ID']}.flac"
                rows_by_key[key] = row
        kept = 0
        with tarfile.open(tar_p, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                bname = Path(member.name).name
                row = rows_by_key.get(bname)
                if row is None:
                    continue
                emo = canonical_emotion(row.get("Emotion", ""))
                if emo is None:
                    continue
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                try:
                    audio = _decode_audio_bytes_16k(fh.read())
                except Exception:
                    continue
                if len(audio) < int(0.6 * RATE) or len(audio) > int(14.0 * RATE) or float(np.abs(audio).max()) < 1e-4:
                    continue
                x, m, n_t, dur_s = _extract_clipped_causal(audio)
                dia_id = str(row["Dialogue_ID"])
                if split_name == "test":
                    fold = -1
                elif split_name == "dev":
                    fold = 0
                else:
                    fold = 1 + _hash_fold(f"meld_dia_{dia_id}", "meld_v5", 4)
                spk = f"meld_{str(row.get('Speaker') or 'unknown').strip().lower().replace(' ', '_')}"
                idx = AFFECT_TO_IDX[emo]
                v0, a0 = AFFECT_VA_ANCHORS[emo]
                xs.append(x)
                ms.append(m)
                meta.append(
                    {
                        "id": f"meld_{split_name}_{Path(bname).stem}",
                        "corpus": "meld",
                        "split": split_name,
                        "dialogue_id": dia_id,
                        "speaker": spk,
                        "fold": fold,
                        "text": str(row.get("Utterance") or "").strip(),
                        "label": emo,
                        "label_idx": idx,
                        "modal_human_label": emo,
                        "modal_human_prob": 0.85,
                        "human_agree_acted": 0.85,
                        "n_classes": 7,
                        "valid_mask": valid_mask,
                        "soft_target": _one_hot_soft(idx, valid_mask, smooth=0.12),
                        "va_target": [round(float(v0 * 0.85), 4), round(float(a0 * 0.85), 4)],
                        "is_hesitant": False,
                        "is_sarcastic": False,
                        "is_studio_clean": False,
                        "n_ticks": n_t,
                        "dur_s": round(dur_s, 3),
                    }
                )
                kept += 1
        print(f"[corpora] MELD {split_name}: kept {kept} clips ({time.time() - t0:.1f}s)", flush=True)
    return _save_corpus_bundle(out_dir, "meld", xs, ms, meta)


def ingest_expresso(out_dir: Path, force: bool = False, max_neutral_per_spk: int = 350) -> dict:
    sfile = out_dir / "expresso" / "summary.json"
    if sfile.is_file() and not force:
        return json.loads(sfile.read_text())
    api = HfApi()
    info = api.dataset_info("ylacombe/expresso")
    shards = sorted(s.rfilename for s in info.siblings if s.rfilename.startswith("read/") and s.rfilename.endswith(".parquet"))
    valid_mask_all = [1, 0, 0, 1, 1, 1, 1, 0]  # angry, happy, neutral, sad, calm
    spk_fold = {"ex01": 0, "ex02": 1, "ex03": 2, "ex04": -1}
    neutral_counts: collections.Counter[str] = collections.Counter()
    xs, ms, meta = [], [], []
    t0 = time.time()
    for si, shard in enumerate(shards):
        p = hf_hub_download("ylacombe/expresso", shard, repo_type="dataset")
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=256, columns=["audio", "text", "speaker_id", "style", "id"]):
            for r in batch.to_pylist():
                style = str(r.get("style") or "").strip().lower()
                spk_raw = str(r.get("speaker_id") or "").strip().lower()
                is_hes = style == "confused"
                emo = canonical_emotion(style)
                if not is_hes and emo not in {"angry", "happy", "neutral", "sad", "calm"}:
                    continue
                if emo == "neutral":
                    if neutral_counts[spk_raw] >= max_neutral_per_spk:
                        continue
                    neutral_counts[spk_raw] += 1
                raw_b = r["audio"]["bytes"] if isinstance(r.get("audio"), dict) else r.get("bytes")
                if not raw_b:
                    continue
                try:
                    audio = _decode_audio_bytes_16k(raw_b)
                except Exception:
                    continue
                if len(audio) < int(0.45 * RATE) or float(np.abs(audio).max()) < 1e-4:
                    continue
                x, m, n_t, dur_s = _extract_clipped_causal(audio)
                base_fold = spk_fold.get(spk_raw, 3)
                fold = -1 if base_fold == -1 else (base_fold + _hash_fold(str(r["id"]), "expresso", 2)) % 5
                if is_hes:
                    idx = AFFECT_TO_IDX["neutral"]
                    soft = [0.0] * len(AFFECT_LABELS)
                    vmask = [0] * len(AFFECT_LABELS)
                    va = [-0.15, 0.10]
                    lbl = "hesitant"
                else:
                    assert emo is not None
                    idx = AFFECT_TO_IDX[emo]
                    vmask = valid_mask_all
                    soft = _one_hot_soft(idx, vmask, smooth=0.06)
                    v0, a0 = AFFECT_VA_ANCHORS[emo]
                    va = [round(float(v0), 4), round(float(a0), 4)]
                    lbl = emo
                xs.append(x)
                ms.append(m)
                meta.append(
                    {
                        "id": f"expresso_{r['id']}",
                        "corpus": "expresso",
                        "speaker": f"expresso_{spk_raw}",
                        "fold": fold,
                        "style": style,
                        "text": str(r.get("text") or "").strip(),
                        "label": lbl,
                        "label_idx": idx,
                        "modal_human_label": lbl,
                        "modal_human_prob": 1.0,
                        "human_agree_acted": 1.0,
                        "n_classes": sum(vmask),
                        "valid_mask": vmask,
                        "soft_target": soft,
                        "va_target": va,
                        "is_hesitant": is_hes,
                        "is_sarcastic": False,
                        "is_studio_clean": True,
                        "n_ticks": n_t,
                        "dur_s": round(dur_s, 3),
                    }
                )
        print(f"[corpora] Expresso shard {si + 1}/{len(shards)} -> {len(meta)} clips ({time.time() - t0:.1f}s)", flush=True)
    return _save_corpus_bundle(out_dir, "expresso", xs, ms, meta)


def main() -> None:
    p = argparse.ArgumentParser(description="Ingest open multi-emotion speech corpora into causal 20ms feature caches")
    p.add_argument("--out", type=Path, default=Path("data/multiemotion"))
    p.add_argument("--corpora", nargs="+", default=["tess", "savee", "iemocap", "meld", "expresso"])
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runners = {
        "tess": ingest_tess,
        "savee": ingest_savee,
        "iemocap": ingest_iemocap,
        "meld": ingest_meld,
        "expresso": ingest_expresso,
    }
    results = {}
    for name in args.corpora:
        results[name] = runners[name](args.out, force=args.force)
    (args.out / "corpora_summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print("[corpora] ALL DONE:", json.dumps({k: v["count"] for k, v in results.items()}))


if __name__ == "__main__":
    main()
