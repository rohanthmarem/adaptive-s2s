import hashlib
import json
import math
import re


PLAN_SHA = "1c34102d9993d7b9755f8f4c1331fb7116c2e3d94a89270288401e77fcd8e48d"
WORKER = "reasoning_replay_gpu.py"
COMMON = "reasoning_replay_common.py"
STUDY = "replay"
FITS = ("g960", "continued384", "g8", "timing", "shuffled")
ARMS = (*FITS, "text", "fixed_swap", "no_content")
CPU = 5 * 1024**3
GPU = 12 * 1024**3
CLIPS = {"test_features.npz", "test_proxy.npz", "test_language.npz", "fixed_swap.npz"}
CODE = {
    "reasoning_softprefix_gpu.py", "inkling_duplex/reasoning_softprefix.py",
    "inkling_duplex/acoustic_generation.py", "v6_reply_reduction.py", "plan.json",
}
CHECKPOINTS = {f"{arm}.pt" for arm in FITS}
FIRST = {f"{arm}_prediction.npz" for arm in ARMS}
SECOND = {f"{arm}_replay.npz" for arm in ARMS}
COPIES = CHECKPOINTS | FIRST | {"preflight.json", "fits.json"}
RECEIPTS = {"replay_plan.json", "replay_sources.json", "softprefix_preview.json", "softprefix_stop.json"}
UPLOAD = CLIPS | CODE | RECEIPTS | {WORKER, COMMON} | {"p97/" + name for name in COPIES | {"source.json"}}
RESULTS = COPIES | SECOND
WORKER_OUTPUTS = RESULTS | {"worker.json"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def regular(path):
    require(path.resolve() == path.absolute() and path.is_file() and not path.is_symlink(), "Unexpected artifact")
    return path


def checked(path, expected):
    require(digest(regular(path)) == expected, "Changed replay artifact")
    return path


def fields(items):
    mapping = dict(items)
    require(len(mapping) == len(items), "Duplicate receipt key")
    return mapping


def read(path, expected=None):
    require(0 < regular(path).stat().st_size <= 2**20, "Malformed receipt size")
    raw = path.read_bytes()
    require(expected is None or hashlib.sha256(raw).hexdigest() == expected, "Changed receipt")
    data = json.loads(raw, object_pairs_hook=fields)
    require(isinstance(data, dict), "Malformed receipt")
    json.dumps(data, allow_nan=False)
    return data


def write(path, data):
    with path.open("x") as handle:
        json.dump(data, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def valid_job(value):
    return type(value) is str and re.fullmatch("[a-f0-9]{32}", value) is not None


def usage(record):
    cpu, allocated, reserved = (record[k] for k in ("peak_cpu_bytes", "peak_allocated_bytes", "peak_reserved_bytes"))
    require(all(type(v) is int for v in (cpu, allocated, reserved))
            and 0 < cpu <= CPU and 0 < allocated <= reserved <= GPU, "Invalid memory proof")


def origin(plan, cfg, preview, stop, first):
    original = plan["original"]
    pins = original["pins"]
    require(plan["study"] == "P111" and cfg["id"] == "P97" and stop["study"] == "P97"
            and stop["failure"] == "CPU_peak_exceeded_5120_MiB_on_frozen_body_reload"
            and stop["phase"] == "before_reverse_replay" and stop["runtime"] == "T4"
            and stop["release_verified"] is True and stop["protocol_completed"] is False
            and stop["grades_read"] is stop["repeat_fits"] is stop["repeat_predictions"] is False
            and stop["job"] == first["job"] == original["job"]
            and set(stop["inventory"]) == COPIES | {"source.json"}
            and stop["attempt_sha256"] == stop["inventory"]["source.json"], "Wrong stopped run")
    start, end = first["allocated"], first["stop"]
    require(first == preview | {"job": original["job"], "allocated": start, "stop": end, "preview": pins["preview"]}
            and type(start) is type(end) is int and 0 < end - start <= 6960
            and start == original["release"]["issued"] and preview["study"] == "softprefix"
            and preview["inputs"] == pins["inputs"] and preview["sources"] == pins["sources"]
            and preview["trainer"] == preview["files"]["reasoning_softprefix_gpu.py"]
            and preview["files"]["plan.json"] == pins["plan"]
            and preview["workload"] == plan["replay"]["workload"], "Changed P97 job")
    require(tuple(cfg["fit"]["arms"]) == FITS and tuple(cfg["evaluation"]["predictions"]) == ARMS
            and tuple(plan["replay"]["order"]) == ARMS[::-1]
            and cfg["model"]["body"] == plan["replay"]["body"]
            and cfg["evaluation"]["parity"]["score_max_abs"] == plan["replay"]["parity"]["score_max_abs"] == 1e-5
            and cfg["evaluation"]["margin"] == plan["replay"]["parity"]["decision_margin"] == 1e-6
            and cfg["evaluation"]["promotion"] is plan["publication"]["promotion"] is False, "Changed P97 protocol")


def validate_fits(plan, cfg, stop, setup, fits):
    shared = ("job", "source", "plan", "body", "device", "torch", "transformers", "setup_seconds",
              "deterministic", "threads", "workspace")
    require(all(setup[k] == fits[k] for k in shared) and fits["job"] == stop["job"]
            and fits["source"] == stop["attempt_sha256"] and fits["plan"] == plan["original"]["pins"]["plan"]
            and fits["body"] == cfg["model"]["body"] and fits["transformers"] == cfg["model"]["transformers"]
            and "T4" in fits["device"].split() and fits["deterministic"] is True
            and fits["threads"] == 1 and fits["workspace"] == ":4096:8"
            and set(fits["arms"]) == set(FITS), "Different P97 preflight or fits")
    probe = setup["probe"]
    usage(probe)
    require(probe["padding_and_words_equal"] is True and probe["greedy_replay_equal"] is True
            and 0 <= probe["final_loss"] < probe["initial_loss"] and probe["active_logp_max_abs"] > 1e-6
            and 0 < probe["forecast_remaining"] < probe["available_remaining"]
            and 0 < probe["decode_steps"] <= 40 and min(probe["seconds"], probe["rank_seconds"],
                probe["decode_seconds"], probe["update_seconds"], setup["setup_seconds"]) > 0, "Invalid P97 preflight")
    for arm, fit in fits["arms"].items():
        usage(fit)
        require(fit["checkpoint"] == stop["inventory"][arm + ".pt"]
                and fit["steps"] == cfg["fit"]["steps"] == 34
                and fit["swaps"] == (202 if arm == "shuffled" else 0)
                and math.isfinite(fit["mean_step_loss"]) and fit["seconds"] > 0
                and all(fit[k] == fits["arms"]["g960"][k] for k in ("order", "initial")), "Changed P97 fit")
    measured = setup["setup_seconds"] + probe["seconds"] + sum(f["seconds"] for f in fits["arms"].values())
    require(0 < measured < plan["runtime"]["original_charge_seconds"], "Invalid original timing")


def forecast(workload, setup, include_start):
    probe = setup["probe"]
    estimate = (workload["max_steps"] * probe["decode_seconds"] / probe["decode_steps"]
                + workload["rank_batches"] * probe["rank_seconds"])
    return 1.2 * (estimate + (setup["setup_seconds"] if include_start else 0))


def expected_files(plan, sources, preview, stop, lock_sha):
    pins = plan["original"]["pins"]
    require(sources["study"] == "P111" and sources["plan"] == PLAN_SHA
            and set(sources["files"]) == set(plan["sources"]), "Wrong P111 sources")
    expected = {k: preview["files"][k] for k in CLIPS | CODE}
    expected.update({"p97/" + k: v for k, v in stop["inventory"].items()})
    expected.update({
        WORKER: sources["files"]["scripts/" + WORKER], COMMON: sources["files"]["scripts/" + COMMON],
        "replay_sources.json": lock_sha, "replay_plan.json": PLAN_SHA, "softprefix_preview.json": pins["preview"],
        "softprefix_stop.json": pins["stop"],
    })
    require(set(expected) == UPLOAD, "Unexpected private payload")
    return expected


def validate_request(plan, request, first, setup, expected):
    runtime = plan["runtime"]
    start, end = request["allocated"], request["stop"]
    require(set(request) == {
        "study", "plan", "sources", "files", "origin", "trainer", "payload_bytes", "workload",
        "forecast_seconds", "allocated", "stop", "job", "preview",
    } and re.fullmatch("[0-9a-f]{64}", request["preview"])
            and type(start) is type(end) is int and 0 < end - start <= runtime["max_session_seconds"]
            and start >= plan["original"]["release"]["ended"]
            and end - start + runtime["cleanup_seconds"] + runtime["original_charge_seconds"] <= runtime["total_seconds"]
            and request["study"] == STUDY and request["plan"] == PLAN_SHA
            and set(expected) == UPLOAD and request["sources"] == expected["replay_sources.json"]
            and request["trainer"] == expected[WORKER] and request["files"] == expected
            and request["workload"] == first["workload"] and request["origin"] == first["job"]
            and valid_job(request["job"]) and request["job"] != first["job"]
            and request["forecast_seconds"] == forecast(first["workload"], setup, True)
            and request["forecast_seconds"] < end - start, "Invalid replay request")


def bundle(root, request):
    require({p.name for p in (root / "p97").iterdir()} == COPIES | {"source.json"}
            and not any(root.glob("train*.npz")), "Unexpected P97 replay material")
    plan = read(root / "replay_plan.json", PLAN_SHA)
    pins = plan["original"]["pins"]
    stop = read(root / "softprefix_stop.json", pins["stop"])
    preview = read(root / "softprefix_preview.json", pins["preview"])["result"]
    sources = read(root / "replay_sources.json", request["sources"])
    first = read(root / "p97/source.json", stop["attempt_sha256"])
    cfg = read(root / "plan.json", pins["plan"])
    origin(plan, cfg, preview, stop, first)
    expected = expected_files(plan, sources, preview, stop, request["sources"])
    for name, sha in expected.items():
        checked(root / name, sha)
    require(sum((root / name).stat().st_size for name in expected) == request["payload_bytes"]
            and request["payload_bytes"] + 65536 <= plan["runtime"]["upload_bytes"], "Wrong transfer size")
    setup = read(root / "p97/preflight.json", expected["p97/preflight.json"])
    fits = read(root / "p97/fits.json", expected["p97/fits.json"])
    validate_fits(plan, cfg, stop, setup, fits)
    validate_request(plan, request, first, setup, expected)
    return cfg, setup, fits


def exact_outputs(first, second):
    import numpy as np

    require(set(first) == set(second) and "scores" in first and all(
        first[k].shape == second[k].shape and first[k].dtype == second[k].dtype for k in first
    ), "Different output schema")
    require(all(first[k].tobytes() == second[k].tobytes() for k in first if k != "scores"),
            "Changed greedy or instruction outputs")
    left, right = first["scores"], second["scores"]
    require(left.dtype == np.float32 and np.isfinite(left).all() and np.isfinite(right).all(), "Invalid scores")
    changes = int(np.count_nonzero(left.view(np.uint32) != right.view(np.uint32)))
    return {"tokens_and_lengths_bitwise": True, "score_bitwise": changes == 0, "score_bits_changed_values": changes}


def copy_evidence(root, out, request):
    import shutil

    require(out.is_dir() and not any(out.iterdir()) and out.resolve() == out.absolute(), "Occupied return directory")
    for name in sorted(COPIES):
        sha = request["files"]["p97/" + name]
        original = checked(root / "p97" / name, sha)
        with original.open("rb") as source, (out / name).open("xb") as dest:
            shutil.copyfileobj(source, dest)
        checked(out / name, sha)


def outputs(folder, names):
    require({item.name for item in folder.iterdir()} == set(names), "Incomplete or unexpected results")
    return {name: digest(regular(folder / name)) for name in sorted(names)}


def validate_worker(worker, request, source, setup):
    require(set(worker) == {
        "job", "study", "source", "origin", "plan", "body", "body_after", "order", "workload",
        "operation", "fresh_process", "forward_calls", "fit_calls", "reverse_calls", "torch", "transformers",
        "device", "threads", "workspace", "deterministic", "reload_seconds", "setup_seconds", "wall_seconds",
        "peak_cpu_bytes", "peak_reserved_bytes", "peak_allocated_bytes", "replay", "outputs",
    } and worker["job"] == request["job"] and worker["study"] == "P111" and worker["source"] == source
            and worker["origin"] == setup["job"] == request["origin"] and worker["plan"] == PLAN_SHA
            and worker["body"] == worker["body_after"] == setup["body"]
            and worker["order"] == list(reversed(ARMS)) and worker["workload"] == request["workload"]
            and worker["operation"] == "reverse_only" and worker["fresh_process"] is True
            and worker["forward_calls"] == worker["fit_calls"] == 0 and worker["reverse_calls"] == 1
            and all(worker[k] == setup[k] for k in ("torch", "transformers", "device", "threads",
                                                     "workspace", "deterministic"))
            and 0 < worker["reload_seconds"] <= worker["setup_seconds"] < worker["wall_seconds"]
            <= request["stop"] - request["allocated"]
            and set(worker["replay"]) == set(ARMS) and set(worker["outputs"]) == RESULTS
            and all(worker["outputs"][k] == request["files"]["p97/" + k] for k in COPIES),
            "Invalid replay worker proof")
    usage(worker)
    for arm, detail in worker["replay"].items():
        usage(detail)
        changed = detail["score_bits_changed_values"]
        require(set(detail) == {
            "seconds", "peak_cpu_bytes", "peak_allocated_bytes", "peak_reserved_bytes", "score_max_abs",
            "tokens_and_lengths_bitwise", "score_bitwise", "score_bits_changed_values",
        } and 0 < detail["seconds"] <= worker["wall_seconds"]
                and 0 <= detail["score_max_abs"] <= 1e-5 and detail["tokens_and_lengths_bitwise"] is True
                and type(changed) is int and 0 <= changed <= (142 if arm == "fixed_swap" else 110) * 5
                and detail["score_bitwise"] is (changed == 0)
                and (changed or detail["score_max_abs"] == 0), "Invalid per-condition proof")


def validate_completion(complete, worker, request, source, setup):
    validate_worker(worker, request, source, setup)
    require(set(complete) == {
        "study", "job", "source", "outputs", "wall_seconds", "child_exit", "child_peak_cpu_bytes",
        "controller_peak_cpu_bytes", "original_protocol_completed", "original_peak_verified",
    } and complete["job"] == request["job"] and complete["study"] == "P111" and complete["source"] == source
            and set(complete["outputs"]) == WORKER_OUTPUTS
            and all(complete["outputs"][name] == sha for name, sha in worker["outputs"].items())
            and complete["original_protocol_completed"] is complete["original_peak_verified"] is False
            and complete["child_exit"] == 0
            and 0 < complete["child_peak_cpu_bytes"] <= CPU and 0 < complete["controller_peak_cpu_bytes"] <= CPU
            and worker["wall_seconds"] <= complete["wall_seconds"] <= request["stop"] - request["allocated"],
            "Invalid P111-only completion")
