import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import uuid
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import v6_reply_lora_g8_late_gpu as worker
from scripts import v6_reply_metrics as metrics
from scripts.run_v6_colab import MAX_PART, notebook_entry, verify_download

PLAN_PATH = Path("experiments/encoder_v6/reply_lora_g8_late_plan.json")
RESULT_PATH = Path("experiments/encoder_v6/reply_lora_g8_late_result.json")
OUT_ROOT = Path("out/encoder_v6/reply_lora_g8_late")
PACK_DIR = OUT_ROOT / "packs"
JOBS_DIR = OUT_ROOT / "jobs"
MANIFEST_PATH = PACK_DIR / "manifest.json"
ATTEMPT_PATH = OUT_ROOT / "attempt.json"
RELEASE_PATH = OUT_ROOT / "release.json"
SOFTPREFIX_PACKS = Path("out/reasoning/softprefix/packs")
REPLY_INPUTS_DIR = Path("out/encoder_v6/replies/inputs")
TRAINER = Path("scripts/v6_reply_lora_g8_late_gpu.py")
LOCAL_CODE_FILES = {
    "v6_reply_lora_g8_late_gpu.py": TRAINER,
    "plan.json": PLAN_PATH,
    "v6_reply_reduction.py": Path("scripts/v6_reply_reduction.py"),
    "adaptive_s2s/audio_hnet.py": Path("src/adaptive_s2s/audio_hnet.py"),
    "inkling_duplex/qwen_audio_bridge.py": Path("src/inkling_duplex/qwen_audio_bridge.py"),
    "inkling_duplex/acoustic_generation.py": Path("src/inkling_duplex/acoustic_generation.py"),
    "inkling_duplex/utterance_bridge.py": Path("src/inkling_duplex/utterance_bridge.py"),
    "inkling_duplex/timed_bridge.py": Path("src/inkling_duplex/timed_bridge.py"),
    "inkling_duplex/reply_lora.py": Path("src/inkling_duplex/reply_lora.py"),
}
PACK_NAMES = tuple(worker.PACKS)
CLOCK_TOL = 1e-4
CENTER_TOL = 1e-5
PAYLOAD_BUDGET = 100 * 1024 * 1024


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


def save_npz_atomic(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".tmp-", suffix=".npz", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        np.savez(tmp_path, **arrays)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return {
        "sha": digest(path),
        "bytes": path.stat().st_size,
        "shape": {k: list(v.shape) for k, v in arrays.items()},
    }


def load_plan(plan_path=PLAN_PATH):
    return json.loads(plan_path.read_bytes())


def right_pad(sequences, pad_id, max_len):
    require(bool(sequences), "Expected nonempty token sequences")
    width = max(len(seq) for seq in sequences)
    require(0 < width <= max_len, f"Token length {width} exceeds limit {max_len}")
    out = np.full((len(sequences), width), pad_id, dtype=np.int32)
    for idx, seq in enumerate(sequences):
        require(len(seq) > 0 and pad_id not in seq, "Invalid token sequence")
        out[idx, : len(seq)] = seq
    return out


def combine_pairs(primary_pairs, expressive_pairs, n_clips, text, target):
    primary = np.asarray(primary_pairs, dtype=np.int64).reshape(-1, 2)
    expr = np.asarray(expressive_pairs, dtype=np.int64).reshape(-1, 2)
    combined = np.concatenate([primary, expr], axis=0) if len(expr) else primary.copy()
    require(len(primary) > 0 and len(combined) == len(primary) + len(expr), "Invalid pair counts")
    require(
        int(combined.min()) >= 0
        and int(combined.max()) < n_clips
        and bool(np.all(combined[:, 0] != combined[:, 1])),
        "Out-of-range or self pair index",
    )
    primary_clips = {int(x) for x in primary.reshape(-1)}
    all_clips = {int(x) for x in combined.reshape(-1)}
    require(
        len(primary_clips) == n_clips and all_clips == primary_clips,
        "Pairs must cover exact clip set with zero added clips",
    )
    unordered = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in combined.tolist()}
    require(len(unordered) == len(combined), "Duplicate or overlapping pair detected")
    for a, b in combined.tolist():
        require(
            np.array_equal(text[a], text[b]) and not np.array_equal(target[a], target[b]),
            "Every pair must share identical text and have distinct target replies",
        )
    return primary, expr, combined


def swapped_order(pairs, tag="P113"):
    directions = [(int(i), int(j)) for a, b in pairs for i, j in ((a, b), (b, a))]
    return sorted(
        directions,
        key=lambda ij: hashlib.sha256(f"{tag}:{ij[0]}:{ij[1]}".encode()).digest(),
    )


def resample_content(donor, size):
    n = len(donor)
    require(
        n > 0 and size > 0 and donor.ndim == 2 and np.isfinite(donor).all(),
        "Missing donor or receiver slots",
    )
    i = np.arange(size)[:, None]
    j = np.arange(n)[None, :]
    overlap = np.minimum((i + 1) * n, (j + 1) * size) - np.maximum(i * n, j * size)
    weights = np.maximum(0, overlap) / n
    require(np.allclose(weights.sum(1), 1.0), "Invalid interval overlap weights")
    return (weights @ donor).astype(np.float32)


def swap_pack(slots, valid, language, pairs, tag="P113"):
    require(
        slots.ndim == 3
        and slots.shape[-1] == 12
        and slots.dtype == np.float32
        and valid.dtype == np.bool_
        and valid.shape == slots.shape[:2],
        "Expected [N,T,12] float32 slots and bool valid mask",
    )
    ordered = swapped_order(pairs, tag=tag)
    rows = np.asarray([i for i, _ in ordered], dtype=np.int64)
    swapped = slots[rows].copy()
    for row, (i, j) in enumerate(ordered):
        require(
            i != j
            and np.array_equal(language["text"][i], language["text"][j])
            and np.array_equal(language["candidates"][i], language["candidates"][j]),
            "Fixed-swap donor and receiver must share text and candidate options",
        )
        count = int(valid[i].sum())
        swapped[row, :count, :-4] = resample_content(slots[j, valid[j], :-4], count)
        swapped[row, count:] = 0.0
    require(np.array_equal(swapped[..., -4:], slots[rows, :, -4:]), "Receiver clocks changed")
    require(np.all(swapped[~valid[rows]] == 0.0), "Nonzero padded swap slots")
    return {
        "slots": swapped,
        "valid": valid[rows],
        "audio": language["audio"][rows],
        "candidates": language["candidates"][rows],
    }


def pack_bridge_ticks(hidden, energy, quality, max_slots, stride=4):
    h = np.asarray(hidden, dtype=np.float32)
    e = np.asarray(energy, dtype=np.float32)
    q = np.asarray(quality, dtype=np.float32)
    n_ticks = len(h)
    require(
        n_ticks > 0
        and h.ndim == 2
        and h.shape[1] == 8
        and e.shape == (n_ticks,)
        and q.shape == (n_ticks,)
        and np.isfinite(h).all()
        and np.isfinite(e).all()
        and np.isfinite(q).all(),
        "Invalid listener bridge ticks",
    )
    n_slots = (n_ticks + stride - 1) // stride
    require(n_slots <= max_slots, "Clip exceeds maximum slot width")
    slots = np.zeros((max_slots, 12), dtype=np.float32)
    valid = np.zeros((max_slots,), dtype=np.bool_)
    for s in range(n_slots):
        lo = s * stride
        hi = min(n_ticks, lo + stride)
        k = hi - lo
        slots[s, :8] = h[lo:hi].mean(axis=0)
        slots[s, 8] = hi * 0.08
        slots[s, 9] = k * 0.08
        slots[s, 10] = float(e[lo:hi].mean())
        slots[s, 11] = float(q[lo:hi].mean())
        valid[s] = True
    return slots, valid


def align_clocks(slots, valid, ref_clocks, ref_valid):
    require(
        slots.shape == (*ref_valid.shape, 12)
        and valid.shape == ref_valid.shape
        and np.array_equal(valid, ref_valid),
        "Slot mask differs from reference clock mask",
    )
    require(np.isfinite(slots).all() and np.all(slots[~valid] == 0.0), "Invalid padding or nonfinite slots")
    content_mean = float(np.abs(slots[valid, :8].mean(axis=-1)).max())
    require(content_mean <= CENTER_TOL, f"Uncentered 8-d logits ({content_mean})")
    clock_err = float(np.abs(slots[valid, -4:] - ref_clocks[valid]).max())
    require(clock_err <= CLOCK_TOL, f"Clock drift {clock_err} exceeds {CLOCK_TOL}")
    aligned = slots.copy()
    aligned[..., -4:] = ref_clocks
    aligned[~valid] = 0.0
    return aligned, clock_err


def build_command_prompts(render_fn, rows, counts, plan):
    cmd_cfg = plan["command_control"]
    system_prompt = cmd_cfg["system_prompt"]
    words = cmd_cfg["words"]
    pad_id = plan["model"]["pad"]
    max_prompt = plan["training"]["max_prompt"]
    result = {}
    for field, with_audio in (("rule_text", False), ("rule_audio", True)):
        prompts = []
        for row, count in zip(rows, counts, strict=True):
            for word in words:
                history = [
                    {"role": entry["role"], "text": entry["text"].format(word=word)}
                    for entry in cmd_cfg["history"]
                ]
                ids = render_fn(
                    system_prompt=system_prompt,
                    history=history,
                    user_text=row["script_text"],
                    num_audio_tokens=int(count) if with_audio else 0,
                )
                prompts.append(ids)
        matrix = right_pad(prompts, pad_id, max_prompt).reshape(len(rows), len(words), -1)
        require(bool((matrix[:, 0] != matrix[:, 1]).any(1).all()), "Command polarity missing")
        result[field] = matrix
    return result


def extract_listener_slots(listener_model, clips, ref_clocks, ref_valid, load_clip_fn):
    max_slots = ref_valid.shape[1]
    all_slots = np.zeros((len(clips), max_slots, 12), dtype=np.float32)
    all_valid = np.zeros((len(clips), max_slots), dtype=np.bool_)
    for i, row in enumerate(clips):
        wave = load_clip_fn(Path(row["audio_path"]))
        turn = listener_model.stream()
        turn.push(wave)
        ticks = turn.bridge_ticks()
        slot_row, valid_row = pack_bridge_ticks(
            ticks.hidden.detach().cpu().numpy(),
            ticks.energy.detach().cpu().numpy(),
            ticks.quality.detach().cpu().numpy(),
            max_slots,
        )
        all_slots[i] = slot_row
        all_valid[i] = valid_row
    return align_clocks(all_slots, all_valid, ref_clocks, ref_valid)


def load_cached_g8(split, ref_clocks, ref_valid, softprefix_packs=SOFTPREFIX_PACKS):
    path = softprefix_packs / f"{split}_features.npz"
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as raw:
        if not {"g8", "g960", "valid"}.issubset(raw.files):
            return None
        g8 = raw["g8"].astype(np.float32)
        clocks = raw["g960"][..., -4:].astype(np.float32)
        valid = raw["valid"].astype(np.bool_)
    slots = np.concatenate([g8, clocks], axis=-1).astype(np.float32)
    return align_clocks(slots, valid, ref_clocks, ref_valid)


def load_public_panels():
    from scripts import v6_reply_corpus as corpus

    if corpus.SOURCE.is_file() and corpus.META.is_file():
        return corpus.panels()
    from scripts import reasoning_softprefix_data as softdata

    return softdata.inventory()


def prepare(
    pack_dir=PACK_DIR,
    plan_path=PLAN_PATH,
    reply_inputs_dir=REPLY_INPUTS_DIR,
    softprefix_packs=SOFTPREFIX_PACKS,
):
    import torch

    from scripts import v6_mapped_listener as mapped
    from scripts import v6_reply_corpus as corpus
    from scripts import v6_reply_data as reply_data

    torch.set_num_threads(1)
    plan = load_plan(plan_path)
    panels = load_public_panels()
    stamp = corpus.read("inputs")
    render_fn, _, stops = reply_data.tokenizer()
    require(list(stops) == list(plan["model"]["stops"]), "Tokenizer stop IDs mismatch plan")
    gated_model = None
    late_model = None
    manifest_files = {}
    diagnostics = {}
    cached_test = {}
    for split in ("train", "val", "test"):
        panel = panels[split]
        spec = plan["cohort"][split]
        require(
            len(panel["clips"]) == spec["clips"]
            and len(panel["pairs"]) == spec["primary_pairs"]
            and len(panel["expressive_pairs"]) == spec["expressive_pairs"],
            f"Cohort count mismatch for {split}",
        )
        lang_entry = stamp["inputs"][split]["data"]["language"]
        lang_path = reply_inputs_dir / lang_entry["file"]
        require(lang_path.is_file() and digest(lang_path) == lang_entry["sha"], f"Missing or changed {lang_path}")
        with np.load(lang_path, allow_pickle=False) as raw:
            lang_src = {k: raw[k] for k in raw.files}
        small_entry = stamp["inputs"][split]["data"]["small"]
        small_path = reply_inputs_dir / small_entry["file"]
        require(small_path.is_file() and digest(small_path) == small_entry["sha"], f"Missing or changed {small_path}")
        with np.load(small_path, allow_pickle=False) as raw:
            small_arr = raw["small"].astype(np.float32)
        ref_clocks = small_arr[..., -4:].copy()
        ref_valid = (ref_clocks[..., 1] > 0).astype(np.bool_)
        counts = ref_valid.sum(axis=1)
        lang_out = {
            "text": lang_src["text"].astype(np.int32),
            "audio": lang_src["audio"].astype(np.int32),
        }
        if split in ("train", "val"):
            target = lang_src["target"].astype(np.int32)
            primary, expr, all_pairs = combine_pairs(
                panel["pairs"], panel["expressive_pairs"], len(panel["clips"]), lang_out["text"], target
            )
            require(
                len(all_pairs) == spec["total_pairs"]
                and np.array_equal(primary, lang_src["pairs"]),
                f"Primary pair order mismatch for {split}",
            )
            lang_out.update(
                target=target,
                pairs=primary,
                expressive_pairs=expr,
                all_pairs=all_pairs,
            )
        else:
            lang_out["candidates"] = lang_src["candidates"].astype(np.int32)
            lang_out.update(build_command_prompts(render_fn, panel["clips"], counts, plan))
        manifest_files[f"{split}_language.npz"] = save_npz_atomic(pack_dir / f"{split}_language.npz", lang_out)

        g8_loaded = load_cached_g8(split, ref_clocks, ref_valid, softprefix_packs)
        if g8_loaded is None:
            if gated_model is None:
                gated_model = mapped.listener("gated")
            g8_slots, g8_err = extract_listener_slots(
                gated_model, panel["clips"], ref_clocks, ref_valid, reply_data.load_clip
            )
            g8_source = "mapped_gated"
        else:
            g8_slots, g8_err = g8_loaded
            g8_source = "softprefix_cache"
        manifest_files[f"{split}_g8.npz"] = save_npz_atomic(
            pack_dir / f"{split}_g8.npz", {"slots": g8_slots, "valid": ref_valid}
        )

        if late_model is None:
            late_model = mapped.listener("late")
        late_slots, late_err = extract_listener_slots(
            late_model, panel["clips"], ref_clocks, ref_valid, reply_data.load_clip
        )
        require(
            not np.allclose(g8_slots[ref_valid, :8], late_slots[ref_valid, :8], atol=1e-4),
            f"late16 and g8 features unexpectedly identical on {split}",
        )
        manifest_files[f"{split}_late16.npz"] = save_npz_atomic(
            pack_dir / f"{split}_late16.npz", {"slots": late_slots, "valid": ref_valid}
        )
        diagnostics[split] = {
            "g8_source": g8_source,
            "g8_clock_max_abs": g8_err,
            "late16_clock_max_abs": late_err,
            "slots": int(ref_valid.sum()),
        }
        if split == "test":
            cached_test = {"lang": lang_out, "g8": g8_slots, "late16": late_slots, "valid": ref_valid, "pairs": panel["pairs"]}
        print("prepared", split, diagnostics[split], flush=True)

    for arm in ("g8", "late16"):
        swapped = swap_pack(cached_test[arm], cached_test["valid"], cached_test["lang"], cached_test["pairs"])
        name = f"fixed_swap_{arm}.npz"
        manifest_files[name] = save_npz_atomic(pack_dir / name, swapped)
        print("prepared", name, list(swapped["slots"].shape), flush=True)

    manifest = {
        "study": worker.STUDY,
        "plan_sha": digest(plan_path),
        "cohort": plan["cohort"],
        "diagnostics": diagnostics,
        "files": manifest_files,
    }
    write_json(pack_dir / "manifest.json", manifest)
    print("manifest", digest(pack_dir / "manifest.json"), len(manifest_files), flush=True)
    return manifest


def build_payload(pack_dir=PACK_DIR, plan_path=PLAN_PATH, code_files=LOCAL_CODE_FILES):
    manifest_path = pack_dir / "manifest.json"
    require(manifest_path.is_file(), f"Missing pack manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_bytes())
    require(manifest.get("study") == worker.STUDY, "Wrong manifest study")
    require(manifest.get("plan_sha") == digest(plan_path), "Plan changed since prepare")
    require(set(manifest["files"]) == set(PACK_NAMES), "Incomplete prepared packs")
    files = dict(code_files) | {"plan.json": plan_path}
    pins = {}
    for remote, local in files.items():
        require(local.is_file() and not local.is_symlink(), f"Missing code file: {local}")
        pins[remote] = digest(local)
    for name in PACK_NAMES:
        spec = manifest["files"][name]
        path = pack_dir / name
        require(
            path.is_file()
            and not path.is_symlink()
            and path.stat().st_size == spec["bytes"]
            and digest(path) == spec["sha"]
            and path.stat().st_size <= MAX_PART,
            f"Prepared pack changed or missing: {name}",
        )
        files[name] = path
        pins[name] = spec["sha"]
    total_bytes = sum(p.stat().st_size for p in files.values())
    require(0 < total_bytes <= PAYLOAD_BUDGET, f"Payload size {total_bytes} exceeds budget")
    meta = {
        "study": worker.STUDY,
        "trainer": pins["v6_reply_lora_g8_late_gpu.py"],
        "manifest_sha": digest(manifest_path),
        "payload_bytes": total_bytes,
        "files": pins,
    }
    return files, meta


def stage(folder, target, job, files, signature, plan):
    runtime_cfg = plan["runtime"]
    prefix = runtime_cfg["session_prefix"]
    version = plan["model"]["transformers"]
    timeout = int(runtime_cfg["timeout"])
    require(
        bool(re.fullmatch("[a-f0-9]{32}", job))
        and bool(re.fullmatch("[a-z0-9]+", prefix))
        and bool(re.fullmatch(r"\d+\.\d+\.\d+", version))
        and 0 < timeout <= 39600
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
            and key.parts[0] not in {"source.json", "colab_entry.py", "results"}
            and path.is_file()
            and not path.is_symlink()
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
        runtime_cfg["account"],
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
    require(
        command[:8] == ["colab-pool", "run", "--account", "auto", "--gpu", "T4", "--session", session]
        and command.count("--account") == command.count("--gpu") == command.count("--session") == 1
        and "--download-on-fail" in command
        and not {"--keep", "--env"}.intersection(command),
        "Unexpected colab-pool command flags",
    )
    return command


def preview(pack_dir=PACK_DIR, plan_path=PLAN_PATH, code_files=LOCAL_CODE_FILES):
    plan = load_plan(plan_path)
    files, meta = build_payload(pack_dir, plan_path, code_files)
    job = uuid.uuid4().hex
    signature = meta | {"job": job}
    with tempfile.TemporaryDirectory() as tmp:
        stage_dir = Path(tmp) / "payload"
        stage_dir.mkdir()
        target_dir = Path(tmp) / "scratch"
        command = stage(stage_dir, target_dir, job, files, signature, plan)
        verified_plan = worker.verify_files(stage_dir, signature)
        datasets = worker.load_all_data(stage_dir, verified_plan)
    shapes = {
        split: {k: list(v.shape) for k, v in data.items()}
        for split, data in datasets.items()
    }
    report = meta | {
        "session_template": f"{plan['runtime']['session_prefix']}-<job8>",
        "upload_entries": command.count("--upload"),
        "shapes": shapes,
    }
    print(
        "preview ok",
        worker.STUDY,
        f"files={len(files)}",
        f"bytes={meta['payload_bytes']}",
        f"uploads={report['upload_entries']}",
        flush=True,
    )
    return report


def pool_ready_accounts():
    status = subprocess.run(
        ["colab-pool", "status", "--json"],
        check=True,
        timeout=20,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    accounts = json.loads(status.stdout).get("accounts", [])
    return sum(
        a.get("status") == "ready" and bool(a.get("free")) and a.get("active_assignments") == 0
        for a in accounts
    )


def active_sessions():
    result = subprocess.run(
        ["colab-pool", "sessions"],
        check=True,
        timeout=20,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    return result.stdout


def cleanup_session(session):
    for account in ("mac", "vm", None):
        try:
            if session not in active_sessions():
                return True
        except (OSError, subprocess.SubprocessError):
            pass
        if account is not None:
            try:
                subprocess.run(
                    ["colab-pool", "stop", "-a", account, "-s", session],
                    check=False,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=30,
                )
            except (OSError, subprocess.SubprocessError):
                pass
    try:
        return session not in active_sessions()
    except (OSError, subprocess.SubprocessError):
        return False


def terminate_process(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
    except ProcessLookupError:
        process.wait(timeout=5)


def handle_sigterm(signum, frame):
    raise KeyboardInterrupt


def launch(
    pack_dir=PACK_DIR,
    plan_path=PLAN_PATH,
    jobs_dir=JOBS_DIR,
    attempt_path=ATTEMPT_PATH,
    release_path=RELEASE_PATH,
    result_path=RESULT_PATH,
):
    for guarded in (attempt_path, release_path, result_path):
        require(not guarded.exists(), f"Single attempt already recorded or completed: {guarded}")
    plan = load_plan(plan_path)
    files, meta = build_payload(pack_dir, plan_path)
    require(pool_ready_accounts() > 0, "No ready/free Colab account with 0 active assignments")
    job = uuid.uuid4().hex
    session = f"{plan['runtime']['session_prefix']}-{job[:8]}"
    require(session not in active_sessions(), f"Session collision: {session}")
    signature = meta | {"job": job, "session": session, "started_utc": int(time.time())}
    target = jobs_dir / job
    process = None
    code = None
    released = False
    started = time.monotonic()
    prior_handler = signal.signal(signal.SIGTERM, handle_sigterm)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            stage_dir = Path(tmp) / "payload"
            stage_dir.mkdir()
            command = stage(stage_dir, target, job, files, signature, plan)
            write_json(attempt_path, signature)
            print("launch", job, session, f"bytes={meta['payload_bytes']}", flush=True)
            env = os.environ | {
                "PYTHONUNBUFFERED": "1",
                "COLAB_CLI_ASSIGN_RETRIES": "0",
                "COLAB_CLI_REQUEST_TIMEOUT": "120",
            }
            process = subprocess.Popen(
                command,
                env=env,
                start_new_session=True,
                stdin=subprocess.DEVNULL,
            )
            code = process.wait(timeout=int(plan["runtime"]["timeout"]) + 120)
    finally:
        try:
            terminate_process(process)
        finally:
            released = cleanup_session(session)
            signal.signal(signal.SIGTERM, prior_handler)
            stamp = {
                "job": job,
                "session": session,
                "exit_code": code,
                "released": released,
                "seconds": time.monotonic() - started,
            }
            write_json(release_path, stamp)
            print("cleanup verified", session, f"released={released}", f"exit={code}", flush=True)
    require(released and code == 0, f"Run failed or session unreleased (exit={code}, released={released})")
    verify_download(target, job)
    print("downloaded", job, str(target), flush=True)
    return signature


def exact_actor_test(left, right, metric="both"):
    actors = Counter()
    wins = losses = 0
    for a, b in zip(left, right, strict=True):
        require(all(a[k] == b[k] for k in ("actor", "key", "script")), "Paired comparison misaligned")
        delta = int(a[metric]) - int(b[metric])
        actors[a["actor"]] += delta
        wins += delta > 0
        losses += delta < 0
    require(bool(actors) and len(left) > 0, "Empty actor comparison")
    totals = Counter({0: 1})
    for value in actors.values():
        current = Counter()
        for score_val, count in totals.items():
            current[score_val + value] += count
            current[score_val - value] += count
        totals = current
    observed = wins - losses
    tail = sum(count for score_val, count in totals.items() if score_val >= observed)
    draws = 2 ** len(actors)
    require(sum(totals.values()) == draws, "Incomplete actor sign enumeration")
    return {
        "pairs": len(left),
        "actors": len(actors),
        "wins": wins,
        "losses": losses,
        "delta": observed / len(left),
        "tail": tail,
        "draws": draws,
        "p_greater": tail / draws,
    }


def compare_pair_lists(left, right, draws=10000):
    boot = metrics.compare(left, right, draws=draws)
    exact = {m: exact_actor_test(left, right, m) for m in ("both", "free")}
    return {"bootstrap": boot, "exact_sign": exact}


def evaluate_arm_gates(arm, summary, effects, commands, fixed_swap_summary, plan):
    gate_cfg = plan["evaluation"]["gates"]
    swap_key = f"fixed_swap_{arm}"
    vs_shuffled = effects[f"{arm}_vs_shuffled"]
    vs_timing = effects[f"{arm}_vs_timing"]
    vs_text = effects[f"{arm}_vs_text"]
    vs_swap = effects[f"{arm}_vs_{swap_key}"]
    text_cmd_rate = commands["text"]["both_rate"]
    arm_cmd_rate = commands[arm]["both_rate"]
    conditions = {
        "beats_text_both": vs_text["primary"]["bootstrap"]["both"]["delta"] > 0,
        "beats_text_free": vs_text["primary"]["bootstrap"]["free"]["delta"] > 0,
        "beats_shuffled_both": (
            vs_shuffled["primary"]["bootstrap"]["both"]["delta"] >= gate_cfg["shuffled_both_delta_min"]
            and vs_shuffled["primary"]["bootstrap"]["both"]["interval"][0] > 0
        ),
        "beats_shuffled_free": vs_shuffled["primary"]["bootstrap"]["free"]["delta"] > 0,
        "beats_timing_both": (
            vs_timing["primary"]["bootstrap"]["both"]["delta"] > 0
            and vs_timing["primary"]["bootstrap"]["both"]["interval"][0] > 0
        ),
        "beats_timing_free": vs_timing["primary"]["bootstrap"]["free"]["delta"] > 0,
        "beats_fixed_swap_both": vs_swap["primary"]["bootstrap"]["both"]["delta"] > 0,
        "beats_fixed_swap_free": vs_swap["primary"]["bootstrap"]["free"]["delta"] > 0,
        "fixed_swap_changes": fixed_swap_summary["normalized_changes"] > 0,
        "expressive_ranked_beats_controls": all(
            effects[f"{arm}_vs_{ctrl}"]["expressive"]["bootstrap"]["both"]["delta"] > 0
            for ctrl in ("text", "timing", "shuffled")
        ),
        "expressive_free_beats_controls": all(
            effects[f"{arm}_vs_{ctrl}"]["expressive"]["bootstrap"]["free"]["delta"] > 0
            for ctrl in ("text", "timing", "shuffled")
        ),
        "command_preflight_text": text_cmd_rate >= gate_cfg["command_preflight_text_min_rate"],
        "command_minimum": arm_cmd_rate >= gate_cfg["command_tuned_min_rate"],
        "command_vs_text": arm_cmd_rate + gate_cfg["command_max_drop_vs_text"] >= text_cmd_rate,
    }
    return {"all_pass": all(conditions.values()), "conditions": conditions}


def score_predictions(panel, decode_fn, outputs, counts, levels, plan, draws=None):
    residual_ref = plan["arms"]["residual_reference"]
    stops = tuple(plan["model"]["stops"])
    cmd_cfg = plan["command_control"]
    n_draws = plan["evaluation"]["bootstrap_draws"] if draws is None else draws
    non_swap_arms = [arm for arm in worker.EVALUATED_ARMS if not arm.startswith("fixed_swap_")]
    events = {}
    summary = {}
    normalized = {}
    commands = {}
    for arm in non_swap_arms:
        out = outputs[arm]
        texts, stopped = worker.decode_sequences(decode_fn, out["generated"], out["lengths"], stops)
        normalized[arm] = [tuple(metrics.words(t)) for t in texts]
        ref_logp = outputs[residual_ref[arm]]["logp"]
        detail = metrics.grade(panel, texts, out["logp"], ref_logp, counts, levels)
        detail["unique"]["at_limit"] = int(len(texts) - sum(stopped))
        events[arm] = detail
        summary[arm] = metrics.aggregate(detail)
        if "rule_tokens" in out:
            commands[arm] = worker.score_commands(
                decode_fn,
                out["rule_tokens"],
                out["rule_lengths"],
                cmd_cfg["words"],
                stops,
                cmd_cfg["strip_punctuation"],
            )
    ordered = swapped_order(panel["pairs"])
    lookup = {pair: idx for idx, pair in enumerate(ordered)}
    receiver = np.asarray([i for i, _ in ordered], dtype=np.int64)
    fixed_panel = {
        "clips": [panel["clips"][i] for i in receiver],
        "choices": panel["choices"],
        "pairs": [(lookup[i, j], lookup[j, i]) for i, j in panel["pairs"]],
        "expressive_pairs": [],
    }
    for base_arm in ("g8", "late16"):
        swap_name = f"fixed_swap_{base_arm}"
        out = outputs[swap_name]
        texts, stopped = worker.decode_sequences(decode_fn, out["generated"], out["lengths"], stops)
        ref_logp = outputs[residual_ref[swap_name]]["logp"][receiver]
        swapped_events = metrics.grade(
            fixed_panel, texts, out["logp"], ref_logp, counts[receiver], levels[receiver]
        )
        for row, key in zip(swapped_events["primary"], panel["pairs"], strict=True):
            row["key"] = key
        events[swap_name] = swapped_events
        changed = sum(
            tuple(metrics.words(t)) != normalized[base_arm][i]
            for t, i in zip(texts, receiver, strict=True)
        )
        summary[swap_name] = {
            "primary": metrics.summary(swapped_events["primary"]),
            "directed_rows": len(ordered),
            "normalized_changes": int(changed),
            "at_limit": int(len(texts) - sum(stopped)),
        }
    effects = {}
    pairs_to_compare = [
        ("late16", "g8", True),
        ("late16", "fixed_swap_late16", False),
        ("late16", "timing", True),
        ("late16", "shuffled", True),
        ("late16", "text", True),
        ("late16", "text_late16", True),
        ("g8", "fixed_swap_g8", False),
        ("g8", "timing", True),
        ("g8", "shuffled", True),
        ("g8", "text", True),
        ("g8", "text_g8", True),
    ]
    for left_arm, right_arm, has_expr in pairs_to_compare:
        item = {
            "primary": compare_pair_lists(events[left_arm]["primary"], events[right_arm]["primary"], draws=n_draws)
        }
        if has_expr:
            item["expressive"] = compare_pair_lists(
                events[left_arm]["expressive"], events[right_arm]["expressive"], draws=n_draws
            )
        effects[f"{left_arm}_vs_{right_arm}"] = item
    gates = {
        arm: evaluate_arm_gates(arm, summary, effects, commands, summary[f"fixed_swap_{arm}"], plan)
        for arm in ("g8", "late16")
    }
    return {
        "arms": summary,
        "effects": effects,
        "commands": commands,
        "gates": gates,
    }


def resolve_job(job=None, attempt_path=ATTEMPT_PATH):
    if job is not None:
        require(bool(re.fullmatch("[a-f0-9]{32}", job)), "Invalid job ID")
        return job
    require(attempt_path.is_file(), "Pass --job or run launch first")
    return json.loads(attempt_path.read_bytes())["job"]


def score(
    job=None,
    pack_dir=PACK_DIR,
    jobs_dir=JOBS_DIR,
    plan_path=PLAN_PATH,
    result_path=RESULT_PATH,
    attempt_path=ATTEMPT_PATH,
):
    from transformers import AutoTokenizer

    from scripts import v6_prosem_qwen_data as qd

    plan = load_plan(plan_path)
    job_id = resolve_job(job, attempt_path)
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
    panel = load_public_panels()["test"]
    require(
        len(panel["clips"]) == plan["evaluation"]["clips"]
        and len(panel["pairs"]) == plan["evaluation"]["primary_pairs"]
        and len(panel["expressive_pairs"]) == plan["evaluation"]["expressive_pairs"],
        "Held panel counts mismatch plan",
    )
    with np.load(pack_dir / "test_g8.npz", allow_pickle=False) as raw:
        slots = raw["slots"]
        valid = raw["valid"]
    durations = slots[..., -3]
    counts = valid.sum(axis=1)
    levels = (slots[..., -2] * durations).sum(axis=1) / durations.sum(axis=1)
    qd.vocabulary_pins()
    tokenizer = AutoTokenizer.from_pretrained(qd.TOKENIZER, local_files_only=True)

    def decode_fn(ids):
        return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    outputs = {}
    for arm in worker.EVALUATED_ARMS:
        name = f"{arm}.npz"
        path = job_dir / name
        require(name in complete["outputs"] and digest(path) == complete["outputs"][name], f"Missing or changed {name}")
        with np.load(path, allow_pickle=False) as raw:
            outputs[arm] = {k: raw[k] for k in raw.files}

    graded = score_predictions(panel, decode_fn, outputs, counts, levels, plan)
    report = {
        "id": plan["id"],
        "study": plan["study"],
        "job": job_id,
        "plan_sha": digest(plan_path),
        "complete_sha": digest(job_dir / "complete.json"),
        "preflight_command": complete["preflight_command"],
        "training_arms": complete["arms"],
        **graded,
        "promotion": False,
    }
    write_json(result_path, report)
    for arm in ("g8", "late16", "timing", "shuffled", "text"):
        p = report["arms"][arm]["primary"]
        e = report["arms"][arm]["expressive"]
        c = report["commands"][arm]
        print(
            arm,
            f"primary_both={p['both']}/{p['pairs']}",
            f"primary_free={p['free']}/{p['pairs']}",
            f"expr_both={e['both']}/{e['pairs']}",
            f"expr_free={e['free']}/{e['pairs']}",
            f"cmd={c['both']}/{c['clips']}",
            flush=True,
        )
    print("gates", json.dumps(report["gates"], sort_keys=True), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    sub.add_parser("preview")
    sub.add_parser("launch")
    score_cmd = sub.add_parser("score")
    score_cmd.add_argument("--job", default=None)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "preview":
        preview()
    elif args.command == "launch":
        launch()
    elif args.command == "score":
        score(job=args.job)


if __name__ == "__main__":
    main()
