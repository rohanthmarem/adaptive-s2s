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

from scripts import v6_reply_lora_late16_cmd_gpu as worker
from scripts import v6_reply_metrics as metrics
from scripts.run_v6_colab import MAX_PART, notebook_entry, verify_download

PLAN_PATH = Path("experiments/encoder_v6/reply_lora_late16_cmd_plan.json")
RESULT_PATH = Path("experiments/encoder_v6/reply_lora_late16_cmd_result.json")
OUT_ROOT = Path("out/encoder_v6/reply_lora_late16_cmd")
PACK_DIR = OUT_ROOT / "packs"
JOBS_DIR = OUT_ROOT / "jobs"
MANIFEST_PATH = PACK_DIR / "manifest.json"
ATTEMPT_PATH = OUT_ROOT / "attempt.json"
RELEASE_PATH = OUT_ROOT / "release.json"
SOURCE_PACK_DIR = Path("out/encoder_v6/reply_lora_g8_late/packs")
TRAINER = Path("scripts/v6_reply_lora_late16_cmd_gpu.py")
REUSED_PACKS = (
    "train_language.npz",
    "val_language.npz",
    "test_language.npz",
    "train_late16.npz",
    "val_late16.npz",
    "test_late16.npz",
    "fixed_swap_late16.npz",
)
LOCAL_CODE_FILES = {
    "v6_reply_lora_late16_cmd_gpu.py": TRAINER,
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
    completed = False
    try:
        np.savez(tmp_path, **arrays)
        os.replace(tmp_path, path)
        completed = True
    finally:
        if not completed and tmp_path.exists():
            tmp_path.unlink()
    return {
        "sha": digest(path),
        "bytes": path.stat().st_size,
        "shape": {k: list(v.shape) for k, v in arrays.items()},
    }


def copy_npz_verified(src, dst, expected_sha=None):
    require(src.is_file() and not src.is_symlink(), f"Missing source pack: {src}")
    src_sha = digest(src)
    if expected_sha is not None:
        require(src_sha == expected_sha, f"Source pack digest mismatch: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    dst_sha = digest(dst)
    require(dst_sha == src_sha, f"Copied pack digest mismatch: {dst}")
    with np.load(dst, allow_pickle=False) as raw:
        shapes = {k: list(raw[k].shape) for k in raw.files}
    return {
        "sha": dst_sha,
        "bytes": dst.stat().st_size,
        "shape": shapes,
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


def swapped_order(pairs, tag="P113"):
    directions = [(int(i), int(j)) for a, b in pairs for i, j in ((a, b), (b, a))]
    return sorted(
        directions,
        key=lambda ij: hashlib.sha256(f"{tag}:{ij[0]}:{ij[1]}".encode()).digest(),
    )


def build_train_command_pack(render_fn, encode_fn, train_clips, train_counts, plan):
    cmd_replay = plan["command_replay"]
    cmd_ctrl = plan["command_control"]
    worker.assert_disjoint_command_words(cmd_replay["words"], cmd_ctrl["words"])
    words = cmd_replay["words"]
    pad_id = plan["model"]["pad"]
    stops = list(plan["model"]["stops"])
    stop_id = stops[0]
    audio_ids = tuple(plan["model"]["audio_start_pad_end"])
    forbidden = {pad_id, *stops, *audio_ids}
    n_clips = len(train_clips)
    require(
        n_clips == len(train_counts) == plan["cohort"]["train"]["clips"] and n_clips > 0,
        "Train clip count mismatch while building train_command.npz",
    )
    word_tokens = []
    for word in words:
        toks = list(encode_fn(word))
        require(bool(toks) and not forbidden.intersection(toks), f"Invalid token encoding for trigger word {word!r}")
        word_tokens.append(toks)
    require(len({tuple(t) for t in word_tokens}) == len(word_tokens), "Duplicate trigger word token encodings")

    prompts = []
    targets = []
    word_indices = []
    for idx, (row, count) in enumerate(zip(train_clips, train_counts, strict=True)):
        w_idx = idx % len(words)
        word = words[w_idx]
        history = [
            {"role": entry["role"], "text": entry["text"].format(word=word)}
            for entry in cmd_replay["history"]
        ]
        prompt_ids = render_fn(
            system_prompt=cmd_replay["system_prompt"],
            history=history,
            user_text=row["script_text"],
            num_audio_tokens=int(count),
        )
        require(prompt_ids.count(audio_ids[1]) == int(count), "Command prompt audio pad count mismatch")
        prompts.append(prompt_ids)
        targets.append([*word_tokens[w_idx], stop_id])
        word_indices.append(w_idx)

    return {
        "clip_index": np.arange(n_clips, dtype=np.int64),
        "word_index": np.asarray(word_indices, dtype=np.int64),
        "prompt": right_pad(prompts, pad_id, plan["training"]["max_prompt"]),
        "target": right_pad(targets, pad_id, plan["training"]["max_reply"]),
    }


def load_public_panels():
    from scripts import v6_reply_corpus as corpus

    if corpus.SOURCE.is_file() and corpus.META.is_file():
        return corpus.panels()
    from scripts import reasoning_softprefix_data as softdata

    return softdata.inventory()


def verify_reused_fixed_swap(pack_dir, test_pairs, order_tag):
    ordered = swapped_order(test_pairs, tag=order_tag)
    rows = np.asarray([i for i, _ in ordered], dtype=np.int64)
    with np.load(pack_dir / "test_late16.npz", allow_pickle=False) as raw:
        test_slots = raw["slots"]
        test_valid = raw["valid"]
    with np.load(pack_dir / "test_language.npz", allow_pickle=False) as raw:
        test_audio = raw["audio"]
        test_candidates = raw["candidates"]
    with np.load(pack_dir / "fixed_swap_late16.npz", allow_pickle=False) as raw:
        swap_slots = raw["slots"]
        swap_valid = raw["valid"]
        swap_audio = raw["audio"]
        swap_candidates = raw["candidates"]
    require(
        np.array_equal(swap_valid, test_valid[rows])
        and np.array_equal(swap_slots[..., -4:], test_slots[rows, :, -4:])
        and np.array_equal(swap_audio, test_audio[rows])
        and np.array_equal(swap_candidates, test_candidates[rows]),
        f"Reused fixed_swap_late16.npz does not match order tag {order_tag}",
    )


def prepare(
    source_pack_dir=SOURCE_PACK_DIR,
    pack_dir=PACK_DIR,
    plan_path=PLAN_PATH,
    panels=None,
    tokenizer_bundle=None,
):
    plan = load_plan(plan_path)
    worker.assert_disjoint_command_words(plan["command_replay"]["words"], plan["command_control"]["words"])
    source_manifest_path = source_pack_dir / "manifest.json"
    require(source_manifest_path.is_file(), f"Missing P113 source manifest: {source_manifest_path}")
    source_manifest = json.loads(source_manifest_path.read_bytes())
    source_files = source_manifest.get("files", {})
    require(set(REUSED_PACKS).issubset(source_files), "Incomplete P113 source packs")

    if panels is None:
        panels = load_public_panels()
    if tokenizer_bundle is None:
        from scripts import v6_reply_data as reply_data

        render_fn, encode_fn, stops = reply_data.tokenizer()
    else:
        render_fn, encode_fn, stops = tokenizer_bundle
    require(list(stops) == list(plan["model"]["stops"]), "Tokenizer stop IDs mismatch plan")

    manifest_files = {}
    for name in REUSED_PACKS:
        expected_sha = source_files[name]["sha"]
        manifest_files[name] = copy_npz_verified(source_pack_dir / name, pack_dir / name, expected_sha=expected_sha)
        print("reused", name, manifest_files[name]["bytes"], flush=True)

    with np.load(pack_dir / "train_late16.npz", allow_pickle=False) as raw:
        train_counts = raw["valid"].sum(axis=1)
    train_panel = panels["train"]
    test_panel = panels["test"]
    require(
        len(train_panel["clips"]) == plan["cohort"]["train"]["clips"]
        and len(test_panel["pairs"]) == plan["cohort"]["test"]["primary_pairs"],
        "Panel cohort mismatch",
    )
    verify_reused_fixed_swap(pack_dir, test_panel["pairs"], plan["evaluation"]["fixed_swap_order_tag"])

    cmd_arrays = build_train_command_pack(render_fn, encode_fn, train_panel["clips"], train_counts, plan)
    manifest_files["train_command.npz"] = save_npz_atomic(pack_dir / "train_command.npz", cmd_arrays)
    print("prepared", "train_command.npz", list(cmd_arrays["prompt"].shape), flush=True)

    worker.load_all_data(pack_dir, plan)

    manifest = {
        "study": worker.STUDY,
        "plan_sha": digest(plan_path),
        "source_pack_dir": str(source_pack_dir),
        "source_manifest_sha": digest(source_manifest_path),
        "cohort": plan["cohort"],
        "command_replay_words": plan["command_replay"]["words"],
        "command_control_words": plan["command_control"]["words"],
        "files": manifest_files,
    }
    write_json(pack_dir / "manifest.json", manifest)
    print("manifest", digest(pack_dir / "manifest.json"), len(manifest_files), flush=True)
    return manifest


def build_payload(pack_dir=PACK_DIR, plan_path=PLAN_PATH, code_files=LOCAL_CODE_FILES):
    plan = load_plan(plan_path)
    worker.assert_disjoint_command_words(plan["command_replay"]["words"], plan["command_control"]["words"])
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
        "trainer": pins["v6_reply_lora_late16_cmd_gpu.py"],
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
    require(
        command[:8] == ["colab-pool", "run", "--account", selected_account, "--gpu", runtime_cfg["gpu"], "--session", session]
        and command.count("--account") == command.count("--gpu") == command.count("--session") == 1
        and "--download-on-fail" in command
        and not {"--keep", "--env"}.intersection(command),
        "Unexpected colab-pool command flags",
    )
    return command


def preview(pack_dir=PACK_DIR, plan_path=PLAN_PATH, code_files=LOCAL_CODE_FILES, account=None):
    plan = load_plan(plan_path)
    selected_account = plan["runtime"]["account"] if account is None else account
    files, meta = build_payload(pack_dir, plan_path, code_files)
    job = uuid.uuid4().hex
    signature = meta | {"job": job, "account": selected_account}
    with tempfile.TemporaryDirectory() as tmp:
        root_tmp = Path(tmp).resolve()
        stage_dir = root_tmp / "payload"
        stage_dir.mkdir()
        target_dir = root_tmp / "scratch"
        command = stage(stage_dir, target_dir, job, files, signature, plan, account=selected_account)
        verified_plan = worker.verify_files(stage_dir, signature)
        datasets = worker.load_all_data(stage_dir, verified_plan)
    shapes = {
        split: {k: list(v.shape) for k, v in data.items()}
        for split, data in datasets.items()
    }
    report = meta | {
        "account": selected_account,
        "session_template": f"{plan['runtime']['session_prefix']}-<job8>",
        "upload_entries": command.count("--upload"),
        "shapes": shapes,
    }
    print(
        "preview ok",
        worker.STUDY,
        f"account={selected_account}",
        f"files={len(files)}",
        f"bytes={meta['payload_bytes']}",
        f"uploads={report['upload_entries']}",
        flush=True,
    )
    return report


def pool_ready_accounts(account="auto"):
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
        (account == "auto" or a.get("name") == account)
        and a.get("status") == "ready"
        and bool(a.get("free"))
        and a.get("active_assignments") == 0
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


def cleanup_session(session, account=None):
    candidates = []
    if account and account != "auto":
        candidates.append(account)
    for fallback in ("mac", "vm", None):
        if fallback not in candidates:
            candidates.append(fallback)
    for acc in candidates:
        try:
            if session not in active_sessions():
                return True
        except (OSError, subprocess.SubprocessError):
            pass
        if acc is not None:
            try:
                subprocess.run(
                    ["colab-pool", "stop", "-a", acc, "-s", session],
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
    account=None,
):
    for guarded in (attempt_path, release_path, result_path):
        require(not guarded.exists(), f"Single attempt already recorded or completed: {guarded}")
    plan = load_plan(plan_path)
    selected_account = plan["runtime"]["account"] if account is None else account
    require(bool(re.fullmatch("[a-z0-9_-]+", selected_account)), f"Invalid account: {selected_account}")
    files, meta = build_payload(pack_dir, plan_path)
    require(
        pool_ready_accounts(account=selected_account) > 0,
        f"No ready/free Colab account '{selected_account}' with 0 active assignments",
    )
    job = uuid.uuid4().hex
    session = f"{plan['runtime']['session_prefix']}-{job[:8]}"
    require(session not in active_sessions(), f"Session collision: {session}")
    signature = meta | {
        "job": job,
        "session": session,
        "account": selected_account,
        "started_utc": int(time.time()),
    }
    target = jobs_dir / job
    process = None
    code = None
    released = False
    started = time.monotonic()
    prior_handler = signal.signal(signal.SIGTERM, handle_sigterm)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            stage_dir = Path(tmp).resolve() / "payload"
            stage_dir.mkdir()
            command = stage(stage_dir, target, job, files, signature, plan, account=selected_account)
            write_json(attempt_path, signature)
            print("launch", job, session, f"account={selected_account}", f"bytes={meta['payload_bytes']}", flush=True)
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
            released = cleanup_session(session, account=selected_account)
            signal.signal(signal.SIGTERM, prior_handler)
            stamp = {
                "job": job,
                "session": session,
                "account": selected_account,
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
    order_tag = plan["evaluation"].get("fixed_swap_order_tag", "P113")
    ordered = swapped_order(panel["pairs"], tag=order_tag)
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
    texts, stopped = worker.decode_sequences(decode_fn, out["generated"], out["lengths"], stops)
    ref_logp = outputs[residual_ref[swap_name]]["logp"][receiver]
    swapped_events = metrics.grade(
        fixed_panel, texts, out["logp"], ref_logp, counts[receiver], levels[receiver]
    )
    for row, key in zip(swapped_events["primary"], panel["pairs"], strict=True):
        row["key"] = key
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
    pairs_to_compare = [
        ("late16", "fixed_swap_late16", False),
        ("late16", "timing", True),
        ("late16", "shuffled", True),
        ("late16", "text", True),
        ("late16", "text_late16", True),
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
        "late16": evaluate_arm_gates("late16", summary, effects, commands, summary["fixed_swap_late16"], plan)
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
    with np.load(pack_dir / "test_late16.npz", allow_pickle=False) as raw:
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
    for arm in ("late16", "timing", "shuffled", "text"):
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
    prep_cmd = sub.add_parser("prepare")
    prep_cmd.add_argument("--source-pack-dir", type=Path, default=SOURCE_PACK_DIR)
    prev_cmd = sub.add_parser("preview")
    prev_cmd.add_argument("--account", default=None)
    launch_cmd = sub.add_parser("launch")
    launch_cmd.add_argument("--account", default=None)
    score_cmd = sub.add_parser("score")
    score_cmd.add_argument("--job", default=None)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(source_pack_dir=args.source_pack_dir)
    elif args.command == "preview":
        preview(account=args.account)
    elif args.command == "launch":
        launch(account=args.account)
    elif args.command == "score":
        score(job=args.job)


if __name__ == "__main__":
    main()
