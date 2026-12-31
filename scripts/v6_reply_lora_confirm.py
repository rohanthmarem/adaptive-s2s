import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections import defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _extra in (ROOT, ROOT / "src", ROOT / "scripts"):
    if _extra.is_dir() and str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import numpy as np

from scripts import v6_reply_lora_confirm_gpu as worker
from scripts import v6_reply_lora_g8_late as g8late
from scripts import v6_reply_lora_late16_cmd_v2 as p115
from scripts import v6_reply_metrics as metrics
from scripts.run_v6_colab import MAX_PART, notebook_entry, verify_download

PLAN_PATH = Path("experiments/encoder_v6/reply_lora_late16_confirm_plan.json")
RESULT_PATH = Path("experiments/encoder_v6/reply_lora_late16_confirm_result.json")
OUT_ROOT = Path("out/encoder_v6/reply_lora_late16_confirm")
PACK_DIR = OUT_ROOT / "packs"
JOBS_DIR = OUT_ROOT / "jobs"
MANIFEST_PATH = PACK_DIR / "manifest.json"
ATTEMPT_PATH = OUT_ROOT / "attempt.json"
RELEASE_PATH = OUT_ROOT / "release.json"
TRAINER = Path("scripts/v6_reply_lora_confirm_gpu.py")

RAVDESS_MANIFEST = Path("out/real/ravdess/manifest.json")
AFFECT_META = Path("out/causal_prosody_v4/cache/affect_meta.json")
ROHANTH_ROOT = Path("data/phase6_wiring")

SYSTEM_PROMPT = (
    "You are a warm, natural voice assistant. Listen closely to both the speaker's words and how "
    "they sound. Explicit words always override delivery cues. Never label emotions or sound "
    "patronizing. If the speaker asks for a personal or private detail you do not have, say so "
    "naturally without guessing. Reply in one or two short spoken sentences."
)

RAVDESS_SCENARIOS = {
    0: {
        "script_id": "ravdess_kids",
        "text": "Kids are talking by the door.",
        "context": "Hey, what's that noise coming from the hallway?",
        "replies": {
            "neutral": "Got it, sounds like the kids are just chatting by the door.",
            "happy": "Haha, sounds like they're having a blast out there!",
            "sad": "Ah, sorry if the noise is making it hard to get a quiet moment right now.",
            "angry": "Ugh, that's really distracting when you're trying to focus—want to shut the door?",
            "fearful": "Hey, take a breath—it's just the kids outside, want me to go check so you don't have to worry?",
        },
    },
    1: {
        "script_id": "ravdess_dogs",
        "text": "Dogs are sitting by the door.",
        "context": "Do you know where the dogs went?",
        "replies": {
            "neutral": "Good to know, they're right by the door.",
            "happy": "Aww, sounds like they're super excited to head outside!",
            "sad": "Poor guys look like they've been waiting a while—we can take them out whenever you're ready.",
            "angry": "Ugh, they're blocking the doorway again—let's get them moved out of the way.",
            "fearful": "No need to panic—let's check the latch first so they don't bolt when we open it.",
        },
    },
}

ROHANTH_SCRIPTS = (
    (
        "w01_early_swim",
        "The pool has a lane free before breakfast. Want to swim then?",
        "I can do the early swim.",
        "Okay, early swim it is.",
        "Does the early swim still work for you?",
    ),
    (
        "w02_friday_review",
        "Could Friday afternoon work for the design review?",
        "Friday works for me.",
        "Great, let's plan on Friday afternoon.",
        "Would Friday actually fit your schedule, or is another day easier?",
    ),
    (
        "w03_library_steps",
        "Where should everyone meet for the cleanup?",
        "The library steps work for me.",
        "Sounds good, we'll meet on the library steps.",
        "Would a different spot be easier for you to get to?",
    ),
    (
        "w04_four_chairs",
        "Can you bring extra chairs for game night?",
        "I can bring four chairs.",
        "Awesome, we'll count on four chairs from you.",
        "No pressure if four is a lot—would two be easier to carry?",
    ),
    (
        "w05_tuesday_sync",
        "Does Tuesday at two work for the sync?",
        "Yeah, Tuesday should be okay.",
        "Got it, I'll pencil in Tuesday at two.",
        "Want to keep Tuesday at two, or would another slot feel less rushed?",
    ),
    (
        "w06_send_draft",
        "Should I send the draft over to the team tonight?",
        "Sure, go ahead and send it.",
        "Will do, I'll send the draft over tonight.",
        "Would you rather give it one more look before it goes out?",
    ),
    (
        "w07_job_callback",
        "Hey, how did your day go?",
        "They called me back about the job.",
        "Oh nice, how did the call go?",
        "Oh—how are you feeling about how it went?",
    ),
    (
        "w08_pickup_time",
        "I can swing by around six to pick that up.",
        "Six o'clock is fine.",
        "Perfect, I'll plan on six o'clock.",
        "Does six actually work, or would a little later be better?",
    ),
)

LOCAL_CODE_FILES = {
    "v6_reply_lora_confirm_gpu.py": TRAINER,
    "v6_reply_lora_late16_cmd_v2_gpu.py": Path("scripts/v6_reply_lora_late16_cmd_v2_gpu.py"),
    "plan.json": PLAN_PATH,
    "v6_reply_reduction.py": Path("scripts/v6_reply_reduction.py"),
    "adaptive_s2s/audio_hnet.py": Path("src/adaptive_s2s/audio_hnet.py"),
    "inkling_duplex/qwen_audio_bridge.py": Path("src/inkling_duplex/qwen_audio_bridge.py"),
    "inkling_duplex/acoustic_generation.py": Path("src/inkling_duplex/acoustic_generation.py"),
    "inkling_duplex/utterance_bridge.py": Path("src/inkling_duplex/utterance_bridge.py"),
    "inkling_duplex/timed_bridge.py": Path("src/inkling_duplex/timed_bridge.py"),
    "inkling_duplex/reply_lora.py": Path("src/inkling_duplex/reply_lora.py"),
}

PAYLOAD_BUDGET = 120 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.write_text(raw, encoding="utf8")


def load_plan(plan_path=PLAN_PATH):
    return json.loads(plan_path.read_bytes())


def sha_key(value):
    return hashlib.sha256(value.encode("utf8")).hexdigest()


def build_ravdess_panel(manifest_path=RAVDESS_MANIFEST, meta_path=AFFECT_META):
    require(manifest_path.is_file(), f"Missing RAVDESS manifest: {manifest_path}")
    require(meta_path.is_file(), f"Missing affect metadata: {meta_path}")
    meta_rows = [r for r in json.loads(meta_path.read_bytes()) if r.get("corpus") == "ravdess"]
    held_speakers = sorted({r["speaker"] for r in meta_rows if r.get("fold") == -1})
    require(len(held_speakers) > 0, "No fold -1 held-out RAVDESS speakers found in affect_meta.json")
    held_set = set(held_speakers)

    entries = json.loads(manifest_path.read_bytes())
    wanted_emotions = {"neutral", "happy", "sad", "angry", "fearful"}
    by_group = defaultdict(list)
    for item in entries:
        voice = item["voice"]
        speaker = f"ravdess_{voice}" if not str(voice).startswith("ravdess_") else str(voice)
        if speaker not in held_set:
            continue
        emo = item["emotion"]
        if emo not in wanted_emotions:
            continue
        if emo != "neutral" and item.get("intensity") != "strong":
            continue
        sent = int(item["sentence"])
        rep = int(item["repetition"])
        if sent not in RAVDESS_SCENARIOS:
            continue
        audio_path = Path(item["file"])
        require(audio_path.is_file(), f"Missing RAVDESS audio: {audio_path}")
        by_group[(speaker, sent, rep)].append((emo, item))

    clips = []
    pair_indices = []
    expressive_pairs = []
    choices = {
        spec["script_id"]: sorted(spec["replies"].values(), key=lambda s: sha_key("option:" + s))
        for spec in RAVDESS_SCENARIOS.values()
    }

    for (speaker, sent, rep) in sorted(by_group):
        group_items = {emo: item for emo, item in by_group[(speaker, sent, rep)]}
        if "neutral" not in group_items:
            continue
        spec = RAVDESS_SCENARIOS[sent]
        order_emos = ["neutral"] + [e for e in ("happy", "sad", "angry", "fearful") if e in group_items]
        if len(order_emos) < 2:
            continue
        idx_map = {}
        for emo in order_emos:
            item = group_items[emo]
            idx_map[emo] = len(clips)
            clips.append(
                {
                    "audio_path": str(item["file"]),
                    "speaker": speaker,
                    "script_id": spec["script_id"],
                    "script_text": spec["text"],
                    "delivery": emo,
                    "system_prompt": SYSTEM_PROMPT,
                    "history": [{"role": "assistant", "text": spec["context"]}],
                    "target_reply": spec["replies"][emo],
                    "repetition": rep,
                    "intensity": item.get("intensity", "normal"),
                }
            )
        neu_i = idx_map["neutral"]
        expr_idxs = [idx_map[e] for e in order_emos if e != "neutral"]
        for ej in expr_idxs:
            pair_indices.append((neu_i, ej))
        for a, b in combinations(expr_idxs, 2):
            expressive_pairs.append((a, b))

    require(len(clips) > 0 and len(pair_indices) > 0, "Empty held-out RAVDESS panel")
    return {
        "name": "ravdess",
        "held_speakers": held_speakers,
        "clips": clips,
        "pairs": pair_indices,
        "expressive_pairs": expressive_pairs,
        "choices": choices,
    }


def build_rohanth_panel(root=ROHANTH_ROOT):
    clips = []
    pairs = []
    choices = {}
    for script_id, context, user_text, firm_reply, tentative_reply in ROHANTH_SCRIPTS:
        choices[script_id] = sorted([firm_reply, tentative_reply], key=lambda s: sha_key("option:" + s))
        for session_tag in ("spk_01", "spk_02"):
            firm_wav = root / session_tag / f"{script_id}_firm.wav"
            tent_wav = root / session_tag / f"{script_id}_tentative.wav"
            require(firm_wav.is_file() and tent_wav.is_file(), f"Missing Rohanth clip pair: {firm_wav}")
            i_firm = len(clips)
            clips.append(
                {
                    "audio_path": str(firm_wav),
                    "speaker": "rohanth",
                    "session_tag": session_tag,
                    "script_id": script_id,
                    "script_text": user_text,
                    "delivery": "firm",
                    "system_prompt": SYSTEM_PROMPT,
                    "history": [{"role": "assistant", "text": context}],
                    "target_reply": firm_reply,
                }
            )
            i_tent = len(clips)
            clips.append(
                {
                    "audio_path": str(tent_wav),
                    "speaker": "rohanth",
                    "session_tag": session_tag,
                    "script_id": script_id,
                    "script_text": user_text,
                    "delivery": "tentative",
                    "system_prompt": SYSTEM_PROMPT,
                    "history": [{"role": "assistant", "text": context}],
                    "target_reply": tentative_reply,
                }
            )
            pairs.append((i_firm, i_tent))
    return {
        "name": "rohanth",
        "held_speakers": ["rohanth"],
        "clips": clips,
        "pairs": pairs,
        "expressive_pairs": [],
        "choices": choices,
    }


def load_wave_16k(path):
    import soundfile as sf

    wave, rate = sf.read(path, dtype="float32")
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if rate != 16000:
        try:
            import soxr

            wave = soxr.resample(wave, rate, 16000).astype(np.float32)
        except ModuleNotFoundError:
            n_out = max(1, int(round(len(wave) * 16000 / rate)))
            xp = np.linspace(0.0, 1.0, len(wave), endpoint=False)
            x = np.linspace(0.0, 1.0, n_out, endpoint=False)
            wave = np.interp(x, xp, wave).astype(np.float32)
    usable = (len(wave) // 1280) * 1280
    require(usable > 0 and np.isfinite(wave).all(), f"Expected finite audio >=80ms: {path}")
    return np.ascontiguousarray(wave[:usable], dtype=np.float32)


def extract_panel_features(panel, listener_model, load_clip_fn=load_wave_16k):
    raw_slots = []
    max_slots = 0
    for row in panel["clips"]:
        wave = load_clip_fn(Path(row["audio_path"]))
        turn = listener_model.stream()
        turn.push(wave)
        ticks = turn.bridge_ticks()
        h = ticks.hidden.detach().cpu().numpy().astype(np.float32)
        e = ticks.energy.detach().cpu().numpy().astype(np.float32)
        q = ticks.quality.detach().cpu().numpy().astype(np.float32)
        n_slots = (len(h) + 3) // 4
        max_slots = max(max_slots, n_slots)
        raw_slots.append((h, e, q))
    all_slots = np.zeros((len(raw_slots), max_slots, 12), dtype=np.float32)
    all_valid = np.zeros((len(raw_slots), max_slots), dtype=np.bool_)
    for i, (h, e, q) in enumerate(raw_slots):
        s_row, v_row = g8late.pack_bridge_ticks(h, e, q, max_slots)
        all_slots[i] = s_row
        all_valid[i] = v_row
    return all_slots, all_valid


def encode_panel_language(panel, counts, render_fn, tokenizer, plan):
    pad_id = int(plan["model"]["pad"])
    stop_id = int(plan["model"]["stops"][0])
    max_prompt = int(plan["training"]["max_prompt"])
    max_reply = int(plan["training"]["max_reply"])

    text_prompts = []
    audio_prompts = []
    for row, count in zip(panel["clips"], counts, strict=True):
        text_prompts.append(
            render_fn(
                system_prompt=row["system_prompt"],
                history=row["history"],
                user_text=row["script_text"],
                num_audio_tokens=0,
            )
        )
        audio_prompts.append(
            render_fn(
                system_prompt=row["system_prompt"],
                history=row["history"],
                user_text=row["script_text"],
                num_audio_tokens=int(count),
            )
        )
    text_mat = g8late.right_pad(text_prompts, pad_id, max_prompt)
    audio_mat = g8late.right_pad(audio_prompts, pad_id, max_prompt)

    n_choices = max(len(v) for v in panel["choices"].values())
    cand_seqs = []
    for row in panel["clips"]:
        opts = panel["choices"][row["script_id"]]
        require(len(opts) == n_choices, "Inconsistent candidate count within external panel")
        for opt in opts:
            ids = tokenizer.encode(opt, add_special_tokens=False) + [stop_id]
            require(0 < len(ids) <= max_reply and pad_id not in ids, f"Invalid candidate reply length: {len(ids)}")
            cand_seqs.append(ids)
    cand_width = max(len(s) for s in cand_seqs)
    cand_mat = np.full((len(panel["clips"]), n_choices, cand_width), pad_id, dtype=np.int32)
    idx = 0
    for i in range(len(panel["clips"])):
        for j in range(n_choices):
            seq = cand_seqs[idx]
            cand_mat[i, j, : len(seq)] = seq
            idx += 1

    return {"text": text_mat, "audio": audio_mat, "candidates": cand_mat}


def prepare(pack_dir=PACK_DIR, plan_path=PLAN_PATH):
    import torch
    from transformers import AutoTokenizer

    from scripts import v6_mapped_listener as mapped
    from scripts import v6_prosem_qwen_data as qd
    from scripts import v6_reply_data as reply_data

    torch.set_num_threads(1)
    plan = load_plan(plan_path)
    src_pack_dir = Path(plan["source_p115_packs"])
    src_manifest_path = src_pack_dir / "manifest.json"
    require(src_manifest_path.is_file(), f"Missing P115 pack manifest: {src_manifest_path}")
    src_manifest = json.loads(src_manifest_path.read_bytes())

    manifest_files = {}
    for name in p115.REUSED_PACKS:
        expected_sha = src_manifest["files"][name]["sha"]
        manifest_files[name] = p115.copy_npz_verified(src_pack_dir / name, pack_dir / name, expected_sha=expected_sha)
        print("reused", name, manifest_files[name]["bytes"], flush=True)

    p115_job_dir = Path(plan["source_p115_job_dir"])
    p115_complete = json.loads((p115_job_dir / "complete.json").read_bytes())
    reused_ckpts = {}
    for seed in plan["seeds"]["reused"]:
        for arm in worker.FITTED_ARMS:
            src_pt = p115_job_dir / f"{arm}.pt"
            dst_name = f"seed_{int(seed)}_{arm}.pt"
            dst_pt = pack_dir / dst_name
            expected_sha = p115_complete["outputs"][f"{arm}.pt"]
            require(src_pt.is_file() and digest(src_pt) == expected_sha, f"P115 checkpoint mismatch: {src_pt}")
            dst_pt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_pt, dst_pt)
            require(digest(dst_pt) == expected_sha, f"Copied checkpoint mismatch: {dst_pt}")
            reused_ckpts[dst_name] = {"sha": expected_sha, "bytes": dst_pt.stat().st_size}
            print("reused_ckpt", dst_name, dst_pt.stat().st_size, flush=True)

    render_fn, _, stops = reply_data.tokenizer()
    require(list(stops) == list(plan["model"]["stops"]), "Tokenizer stop IDs mismatch plan")
    qd.vocabulary_pins()
    tokenizer = AutoTokenizer.from_pretrained(qd.TOKENIZER, local_files_only=True)
    late_model = mapped.listener("late")

    external_panels = {
        "ravdess": build_ravdess_panel(),
        "rohanth": build_rohanth_panel(),
    }
    swap_tag = plan["evaluation"]["external_swap_order_tag"]
    panel_meta = {}
    for panel_name, panel in external_panels.items():
        slots, valid = extract_panel_features(panel, late_model, load_wave_16k)
        counts = valid.sum(axis=1)
        lang = encode_panel_language(panel, counts, render_fn, tokenizer, plan)
        swapped = g8late.swap_pack(slots, valid, lang, panel["pairs"], tag=swap_tag)
        manifest_files[f"{panel_name}_language.npz"] = p115.save_npz_atomic(pack_dir / f"{panel_name}_language.npz", lang)
        manifest_files[f"{panel_name}_late16.npz"] = p115.save_npz_atomic(
            pack_dir / f"{panel_name}_late16.npz", {"slots": slots, "valid": valid}
        )
        manifest_files[f"{panel_name}_fixed_swap_late16.npz"] = p115.save_npz_atomic(
            pack_dir / f"{panel_name}_fixed_swap_late16.npz", swapped
        )
        write_json(pack_dir / f"{panel_name}_panel.json", panel)
        panel_meta[panel_name] = {
            "clips": len(panel["clips"]),
            "pairs": len(panel["pairs"]),
            "expressive_pairs": len(panel["expressive_pairs"]),
            "speakers": panel["held_speakers"],
            "panel_sha": digest(pack_dir / f"{panel_name}_panel.json"),
        }
        print("prepared_external", panel_name, panel_meta[panel_name], flush=True)

    manifest = {
        "study": worker.STUDY,
        "plan_sha": digest(plan_path),
        "p115_complete_sha": digest(p115_job_dir / "complete.json"),
        "external_panels": panel_meta,
        "reused_checkpoints": reused_ckpts,
        "files": manifest_files,
    }
    write_json(pack_dir / "manifest.json", manifest)
    print("manifest", digest(pack_dir / "manifest.json"), len(manifest_files), flush=True)
    return manifest


def build_payload(pack_dir=PACK_DIR, plan_path=PLAN_PATH, code_files=LOCAL_CODE_FILES):
    plan = load_plan(plan_path)
    manifest_path = pack_dir / "manifest.json"
    require(manifest_path.is_file(), f"Missing P116 manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_bytes())
    require(manifest.get("study") == worker.STUDY, "Wrong manifest study")
    require(manifest.get("plan_sha") == digest(plan_path), "Plan changed since prepare")
    files = dict(code_files) | {"plan.json": plan_path}
    pins = {}
    for remote, local in files.items():
        require(local.is_file() and not local.is_symlink(), f"Missing code file: {local}")
        pins[remote] = digest(local)
    for name, spec in manifest["files"].items():
        path = pack_dir / name
        require(
            path.is_file() and path.stat().st_size == spec["bytes"] and digest(path) == spec["sha"],
            f"Prepared pack changed or missing: {name}",
        )
        files[name] = path
        pins[name] = spec["sha"]
    for name, spec in manifest["reused_checkpoints"].items():
        path = pack_dir / name
        require(
            path.is_file() and path.stat().st_size == spec["bytes"] and digest(path) == spec["sha"],
            f"Prepared checkpoint changed or missing: {name}",
        )
        files[name] = path
        pins[name] = spec["sha"]
    total_bytes = sum(p.stat().st_size for p in files.values())
    require(0 < total_bytes <= PAYLOAD_BUDGET, f"Payload size {total_bytes} exceeds budget")
    meta = {
        "study": worker.STUDY,
        "trainer": pins["v6_reply_lora_confirm_gpu.py"],
        "manifest_sha": digest(manifest_path),
        "payload_bytes": total_bytes,
        "files": pins,
    }
    return files, meta


def stage(folder, target, job, files, signature, plan, account=None):
    runtime_cfg = plan["runtime"]
    selected_account = runtime_cfg["account"] if account is None else account
    prefix = runtime_cfg["session_prefix"]
    version = plan["model"]["transformers"]
    timeout = int(runtime_cfg["timeout"])
    require(
        bool(re.fullmatch("[a-f0-9]{32}", job))
        and bool(re.fullmatch("[a-z0-9_-]+", selected_account))
        and bool(re.fullmatch("[a-z0-9]+", prefix))
        and set(files) == set(signature["files"])
        and not any(folder.iterdir()),
        "Invalid staging request",
    )
    for remote, path in files.items():
        key = Path(remote)
        require(
            bool(key.parts)
            and not key.is_absolute()
            and key.as_posix() == remote
            and ".." not in key.parts
            and path.is_file()
            and path.stat().st_size <= MAX_PART,
            f"Invalid upload entry: {remote}",
        )
        dest = folder / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        require(digest(dest) == signature["files"][remote], f"Upload mutated during staging: {remote}")
    target.mkdir(parents=True, exist_ok=False)
    write_json(target / "source.json", signature)
    shutil.copyfile(target / "source.json", folder / "source.json")
    session = f"{prefix}-{job[:8]}"
    command = [
        "colab-pool",
        "run",
        "--account",
        selected_account,
        "--gpu",
        runtime_cfg["gpu"],
        "--session",
        session,
        "--pip",
        f"transformers=={version}",
    ]
    for item in sorted(folder.iterdir()):
        command.extend(["--upload", f"{item}:/content/{item.name}"])
    entry = notebook_entry(folder, folder / TRAINER.name)
    command.extend(
        [
            "--download",
            f"/content/results:{target}",
            "--download-on-fail",
            "--timeout",
            str(timeout),
            str(entry),
            "--",
            "--job",
            job,
            "--study",
            worker.STUDY,
            "--source",
            digest(target / "source.json"),
        ]
    )
    return command


def preview(pack_dir=PACK_DIR, plan_path=PLAN_PATH, account=None):
    plan = load_plan(plan_path)
    selected_account = plan["runtime"]["account"] if account is None else account
    files, meta = build_payload(pack_dir, plan_path)
    job = uuid.uuid4().hex
    signature = meta | {"job": job, "account": selected_account}
    with tempfile.TemporaryDirectory() as tmp:
        root_tmp = Path(tmp).resolve()
        stage_dir = root_tmp / "payload"
        stage_dir.mkdir()
        target_dir = root_tmp / "scratch"
        command = stage(stage_dir, target_dir, job, files, signature, plan, account=selected_account)
        verified_plan = worker.verify_files(stage_dir, signature)
        worker.base.load_all_data(stage_dir, verified_plan)
        for panel_name in verified_plan["external_panels"]:
            worker.load_external_panel(stage_dir, panel_name)
    print(
        "preview ok",
        worker.STUDY,
        f"account={selected_account}",
        f"files={len(files)}",
        f"bytes={meta['payload_bytes']}",
        f"uploads={command.count('--upload')}",
        flush=True,
    )
    return meta


def launch(pack_dir=PACK_DIR, jobs_dir=JOBS_DIR, plan_path=PLAN_PATH, attempt_path=ATTEMPT_PATH, release_path=RELEASE_PATH, account=None):
    plan = load_plan(plan_path)
    selected_account = plan["runtime"]["account"] if account is None else account
    require(not attempt_path.exists(), f"Attempt already recorded: {attempt_path}")
    require(p115.pool_ready_accounts(selected_account) > 0, f"No free Colab account for {selected_account}")
    files, meta = build_payload(pack_dir, plan_path)
    job = uuid.uuid4().hex
    session = f"{plan['runtime']['session_prefix']}-{job[:8]}"
    signature = meta | {"job": job, "account": selected_account}
    target = jobs_dir / job
    log_path = target / "launch.log"
    write_json(attempt_path, {"job": job, "study": worker.STUDY, "account": selected_account, "session": session, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})

    started = time.perf_counter()
    exit_code = None
    process = None
    previous = signal.signal(signal.SIGTERM, p115.handle_sigterm)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            stage_dir = Path(tmp).resolve() / "payload"
            stage_dir.mkdir()
            command = stage(stage_dir, target, job, files, signature, plan, account=selected_account)
            with log_path.open("w", encoding="utf8") as log_file:
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                exit_code = process.wait()
    except BaseException:
        p115.terminate_process(process)
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)
        released = p115.cleanup_session(session, account=selected_account)
        write_json(
            release_path,
            {
                "job": job,
                "session": session,
                "account": selected_account,
                "exit_code": exit_code,
                "released": released,
                "seconds": round(time.perf_counter() - started, 2),
                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        )
    require(exit_code == 0, f"Colab launch failed with exit code {exit_code}; see {log_path}")
    verify_download(target, job)
    print("downloaded", job, str(target), flush=True)
    return job


def grade_external_panel(panel, decode_fn, outputs, counts, levels, plan, order_tag):
    stops = tuple(plan["model"]["stops"])
    residual_ref = plan["arms"]["residual_reference"]
    n_draws = int(plan["evaluation"]["bootstrap_draws"])
    non_swap_arms = [a for a in p115.worker.EVALUATED_ARMS if not a.startswith("fixed_swap_")]
    events = {}
    summary = {}
    normalized = {}
    free_texts = {}
    for arm in non_swap_arms:
        out = outputs[arm]
        texts, stopped = p115.worker.decode_sequences(decode_fn, out["generated"], out["lengths"], stops)
        free_texts[arm] = texts
        normalized[arm] = [tuple(metrics.words(t)) for t in texts]
        ref_logp = outputs[residual_ref[arm]]["logp"]
        detail = metrics.grade(panel, texts, out["logp"], ref_logp, counts, levels)
        detail["unique"]["at_limit"] = int(len(texts) - sum(stopped))
        events[arm] = detail
        summary[arm] = metrics.aggregate(detail)

    ordered = g8late.swapped_order(panel["pairs"], tag=order_tag)
    lookup = {pair: idx for idx, pair in enumerate(ordered)}
    receiver = np.asarray([i for i, _ in ordered], dtype=np.int64)
    fixed_panel = {
        "clips": [panel["clips"][i] for i in receiver],
        "choices": panel["choices"],
        "pairs": [(lookup[i, j], lookup[j, i]) for i, j in panel["pairs"]],
        "expressive_pairs": [],
    }
    swap_name = "fixed_swap_late16"
    out = outputs[swap_name]
    texts, stopped = p115.worker.decode_sequences(decode_fn, out["generated"], out["lengths"], stops)
    free_texts[swap_name] = texts
    ref_logp = outputs[residual_ref[swap_name]]["logp"][receiver]
    swapped_events = metrics.grade(
        fixed_panel, texts, out["logp"], ref_logp, counts[receiver], levels[receiver]
    )
    for row, key in zip(swapped_events["primary"], panel["pairs"], strict=True):
        row["key"] = tuple(key)
    events[swap_name] = swapped_events
    changed = sum(
        tuple(metrics.words(t)) != normalized["late16"][i]
        for t, i in zip(texts, receiver, strict=True)
    )
    summary[swap_name] = {
        "primary": metrics.summary(swapped_events["primary"]),
        "directed_rows": len(ordered),
        "normalized_changes": int(changed),
        "at_limit": int(len(texts) - sum(stopped)),
    }
    effects = {}
    has_expr = bool(panel["expressive_pairs"])
    for left_arm, right_arm, allow_expr in (
        ("late16", "fixed_swap_late16", False),
        ("late16", "timing", has_expr),
        ("late16", "shuffled", has_expr),
        ("late16", "text", has_expr),
        ("late16", "text_late16", has_expr),
    ):
        item = {"primary": p115.compare_pair_lists(events[left_arm]["primary"], events[right_arm]["primary"], draws=n_draws)}
        if allow_expr:
            item["expressive"] = p115.compare_pair_lists(
                events[left_arm]["expressive"], events[right_arm]["expressive"], draws=n_draws
            )
        effects[f"{left_arm}_vs_{right_arm}"] = item
    return {"arms": summary, "effects": effects, "free_texts": free_texts}


def summarize_across_seeds(per_seed, panel_name):
    seeds = sorted(per_seed)
    out = {}
    for arm in ("late16", "timing", "shuffled", "fixed_swap_late16", "text"):
        prim_both = [per_seed[s][panel_name]["arms"][arm]["primary"]["both"] for s in seeds]
        prim_free = [per_seed[s][panel_name]["arms"][arm]["primary"]["free"] for s in seeds]
        prim_hits = [per_seed[s][panel_name]["arms"][arm]["primary"]["hits"] for s in seeds]
        prim_margin = [per_seed[s][panel_name]["arms"][arm]["primary"]["mean_margin"] for s in seeds]
        pairs_n = per_seed[seeds[0]][panel_name]["arms"][arm]["primary"]["pairs"]
        entry = {
            "pairs": pairs_n,
            "both_by_seed": prim_both,
            "both_mean": float(np.mean(prim_both)),
            "both_std": float(np.std(prim_both)),
            "both_min": int(min(prim_both)),
            "both_max": int(max(prim_both)),
            "free_by_seed": prim_free,
            "free_mean": float(np.mean(prim_free)),
            "hits_by_seed": prim_hits,
            "hits_mean": float(np.mean(prim_hits)),
            "margin_by_seed": [round(float(x), 4) for x in prim_margin],
            "margin_mean": float(np.mean(prim_margin)),
        }
        if "expressive" in per_seed[seeds[0]][panel_name]["arms"][arm] and per_seed[seeds[0]][panel_name]["arms"][arm]["expressive"]["pairs"] > 0:
            eb = [per_seed[s][panel_name]["arms"][arm]["expressive"]["both"] for s in seeds]
            ef = [per_seed[s][panel_name]["arms"][arm]["expressive"]["free"] for s in seeds]
            entry["expressive_pairs"] = per_seed[seeds[0]][panel_name]["arms"][arm]["expressive"]["pairs"]
            entry["expressive_both_by_seed"] = eb
            entry["expressive_both_mean"] = float(np.mean(eb))
            entry["expressive_free_by_seed"] = ef
            entry["expressive_free_mean"] = float(np.mean(ef))
        out[arm] = entry
    return out


def score(job=None, pack_dir=PACK_DIR, jobs_dir=JOBS_DIR, plan_path=PLAN_PATH, result_path=RESULT_PATH, attempt_path=ATTEMPT_PATH):
    from transformers import AutoTokenizer

    from scripts import v6_prosem_qwen_data as qd

    plan = load_plan(plan_path)
    job_id = p115.resolve_job(job, attempt_path)
    job_dir = jobs_dir / job_id
    verify_download(job_dir, job_id)
    complete = json.loads((job_dir / "complete.json").read_bytes())
    require(
        complete["study"] == worker.STUDY
        and complete["preflight_command"]["passed"] is True
        and complete["wiring"]["exact_disable"] is True
        and complete["body_after"] == complete["wiring"]["body"],
        "Worker receipt failed preflight or backbone integrity checks",
    )

    qd.vocabulary_pins()
    tokenizer = AutoTokenizer.from_pretrained(qd.TOKENIZER, local_files_only=True)

    def decode_fn(ids):
        return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def load_counts_levels(npz_path):
        with np.load(npz_path, allow_pickle=False) as raw:
            slots = raw["slots"]
            valid = raw["valid"]
        durations = slots[..., -3]
        counts = valid.sum(axis=1)
        levels = (slots[..., -2] * durations).sum(axis=1) / durations.sum(axis=1)
        return counts, levels

    def load_npz_dict(path):
        with np.load(path, allow_pickle=False) as raw:
            return {k: raw[k] for k in raw.files}

    cremad_panel = p115.load_public_panels()["test"]
    cremad_counts, cremad_levels = load_counts_levels(pack_dir / "test_late16.npz")
    cremad_text = load_npz_dict(job_dir / "cremad_text.npz")

    ext_panels = {}
    ext_stats = {}
    ext_texts = {}
    for pname in plan["external_panels"]:
        ext_panels[pname] = json.loads((pack_dir / f"{pname}_panel.json").read_bytes())
        ext_stats[pname] = load_counts_levels(pack_dir / f"{pname}_late16.npz")
        ext_texts[pname] = load_npz_dict(job_dir / f"{pname}_text.npz")

    per_seed = {}
    replies_dump = {}
    ext_swap_tag = plan["evaluation"]["external_swap_order_tag"]

    for seed in plan["seeds"]["all"]:
        s = str(int(seed))
        cremad_outputs = {"text": cremad_text}
        for arm in p115.worker.EVALUATED_ARMS:
            if arm == "text":
                continue
            cremad_outputs[arm] = load_npz_dict(job_dir / f"seed_{s}_cremad_{arm}.npz")
        cremad_graded = p115.score_predictions(
            cremad_panel, decode_fn, cremad_outputs, cremad_counts, cremad_levels, plan
        )
        stops = tuple(plan["model"]["stops"])
        cremad_free = {}
        for arm in ("late16", "timing", "shuffled", "text", "fixed_swap_late16"):
            texts, _ = p115.worker.decode_sequences(
                decode_fn, cremad_outputs[arm]["generated"], cremad_outputs[arm]["lengths"], stops
            )
            cremad_free[arm] = texts

        seed_entry = {"cremad": cremad_graded}
        seed_replies = {"cremad": cremad_free}

        for pname in plan["external_panels"]:
            p_outputs = {"text": ext_texts[pname]}
            for arm in p115.worker.EVALUATED_ARMS:
                if arm == "text":
                    continue
                p_outputs[arm] = load_npz_dict(job_dir / f"seed_{s}_{pname}_{arm}.npz")
            p_graded = grade_external_panel(
                ext_panels[pname], decode_fn, p_outputs, *ext_stats[pname], plan, ext_swap_tag
            )
            seed_replies[pname] = p_graded.pop("free_texts")
            seed_entry[pname] = p_graded

        per_seed[s] = seed_entry
        replies_dump[s] = seed_replies

    aggregate = {
        "cremad": summarize_across_seeds(per_seed, "cremad"),
        **{pname: summarize_across_seeds(per_seed, pname) for pname in plan["external_panels"]},
    }
    cremad_gates_all_seeds = {
        s: per_seed[s]["cremad"]["gates"]["late16"]["all_pass"] for s in sorted(per_seed)
    }
    cremad_gates_count = {
        s: sum(bool(v) for v in per_seed[s]["cremad"]["gates"]["late16"]["conditions"].values())
        for s in sorted(per_seed)
    }

    report = {
        "id": plan["id"],
        "study": plan["study"],
        "job": job_id,
        "plan_sha": digest(plan_path),
        "complete_sha": digest(job_dir / "complete.json"),
        "seeds": [int(x) for x in plan["seeds"]["all"]],
        "preflight_command": complete["preflight_command"],
        "cremad_gates_all_seeds": cremad_gates_all_seeds,
        "cremad_gates_passed_counts": cremad_gates_count,
        "aggregate": aggregate,
        "per_seed": per_seed,
        "promotion": False,
    }
    write_json(result_path, report)
    write_json(job_dir / "free_replies.json", replies_dump)
    for pname in ("cremad", *plan["external_panels"]):
        agg = aggregate[pname]["late16"]
        t_agg = aggregate[pname]["timing"]
        s_agg = aggregate[pname]["shuffled"]
        print(
            f"[{pname}] late16 both={agg['both_by_seed']} (mean {agg['both_mean']:.1f}/{agg['pairs']}) "
            f"free={agg['free_by_seed']} | timing both={t_agg['both_by_seed']} | shuffled both={s_agg['both_by_seed']}",
            flush=True,
        )
    print("cremad_gates_passed_counts:", cremad_gates_count, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    prev_cmd = sub.add_parser("preview")
    prev_cmd.add_argument("--account", default=None)
    launch_cmd = sub.add_parser("launch")
    launch_cmd.add_argument("--account", default=None)
    score_cmd = sub.add_parser("score")
    score_cmd.add_argument("--job", default=None)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "preview":
        preview(account=args.account)
    elif args.command == "launch":
        launch(account=args.account)
    elif args.command == "score":
        score(job=args.job)


if __name__ == "__main__":
    main()
