import argparse
import hashlib
import io
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np


STUDY = "choice"
WORKER = "predict.py"
BASE = "e65b8cf77b76236bbe3b9e3c3e7c8826e849798ea4c46fff9d82e3a5d3cfdf6d"
CONFIG = "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204"
MODEL = {
    "model": "Qwen/Qwen3.5-0.8B",
    "revision": "2fc06364715b967f1860aea9cf38778875588b17",
    "transformers": "5.27.1",
    "class": "Qwen3_5ForCausalLM",
    "frozen_eval": True,
    "tied_bias_free_head": True,
    "dtype": "float16",
    "vocab": 248320,
    "hidden": 1024,
    "intermediate": 3584,
    "layers": 24,
    "stops": [248046, 248044],
}
CODE = {
    "v6_grounded_extract.py": "2afe8e183cbca0b3cb8069a780948639c2b3174087d3891b7bc2c1ed72737b6b",
    "v6_grounded_fit.py": "fbe03ec450a2ef7034a39084a55dd280297aa3ed707fb78ded2352cec3abea46",
    "v6_rule_reader_fit.py": "e9121e1762892cb06e39ef8f6d96f5a636563f328cbca01ee05e70e4b13eca4d",
    "v6_prosem_qwen_gpu.py": "0b91c6503ce755aa1cb30cb793ea199e72b4f5852031a5347a17ff228575e9db",
    "v6_reply_reduction.py": "a0b17f91b347ab1c7ccf22666bc88093d3b908fa56b27be2abe9312b77cd630d",
    "inkling_duplex/grounded.py": "e3865de1c5aac9fe01a3d4e2fda73f7ad70869c3f5d98586e3526db61d338551",
    "inkling_duplex/rule_reader.py": "dd0ddb4f1838fa624c08cf0ad33d2ec929ee58f460d7849e2664237b56357733",
    "inkling_duplex/utterance_bridge.py": "78188d9bd68cd8e1c99c4509c19bfba4eeb87a5c22ef0efbbe75813cd210b348",
    "inkling_duplex/qwen_audio_bridge.py": "b6efbfa6aca279c4a502866e881a33271a78abc5988da315acbf8d6d41f4b3bf",
    "adaptive_s2s/audio_hnet.py": "0c2f323cdc87a1c7a43430a4b63eac838ebf280d9146099bd32e50f601a2927a",
    "adaptive_s2s/utterance_tokens.py": "e8fe658769f285e67471c886a561be2a691ad24b0a8171e31399ca8271767725",
}
STATES = {
    "readers.pt": "0ab78ea61f42c17c24fa3a541aacdc2255613a3b1f633489f5f34248e5015aa2",
    "reader.pt": "69dd82355aa257a5aae44aa6f6161381334c4e6bc5ad161d900dbb876602668e",
}
ARMS = {"attention": 3, "mean": 3, "shuffled": 3, "reader": 3, "base": 1}
SEEDS = [296311, 296312, 296313]
TOKENS = [10533, 27083]
TIMEOUT = 1200


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def regular(p):
    if not p.is_file() or p.resolve() != p.absolute():
        raise ValueError(f"Missing or redirected file {p}")
    return p


def job_id(job):
    if type(job) is not str or not re.fullmatch("[0-9a-f]{32}", job):
        raise ValueError("Invalid inference job")
    return job


def require_sha(value):
    if type(value) is not str or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("Expected a SHA256 digest")
    return value


def header(job, trainer, inputs, table):
    return {
        "study": STUDY,
        "job": job_id(job),
        "files": {**CODE, **STATES, WORKER: require_sha(trainer), "prompts.npz": require_sha(table)},
        "trainer": trainer,
        "inputs": require_sha(inputs),
        "tokenizer": {"config.json": CONFIG},
        "model": BASE,
    }


def verify(root, job, study, source):
    raw = regular(root / "source.json").read_bytes()
    if study != STUDY or digest(raw) != require_sha(source):
        raise ValueError("Invalid source receipt")
    data = json.loads(raw)
    expected = header(job, sha(regular(root / WORKER)), data["inputs"], sha(regular(root / "prompts.npz")))
    if raw != json_bytes(expected):
        raise ValueError("Unexpected inference header")
    for name, pin in expected["files"].items():
        if sha(regular(root / name)) != pin:
            raise ValueError(f"Source mismatch {name}")
    return expected


def budget(table):
    if set(table) != {"ids", "prior", "current", "cue"} or any(
        type(v) is not np.ndarray for v in table.values()
    ):
        raise ValueError("Expected only numeric inputs and masks")
    ids, cue = table["ids"], table["cue"]
    if (
        ids.shape != (126, 192) or ids.dtype != np.int64
        or ids.min() < -1 or ids.max() >= MODEL["vocab"]
        or cue.shape != (126,) or cue.dtype != np.int64
        or any(int((cue == k).sum()) != 42 for k in range(3))
        or len(np.unique(ids, axis=0)) != 126
    ):
        raise ValueError("Expected 126 distinct token rows and balanced inputs")
    length = (ids >= 0).sum(axis=1)
    if not np.array_equal(ids >= 0, np.arange(192) < length[:, None]):
        raise ValueError("Invalid padding")
    end = np.zeros(126, dtype=np.int64)
    for key in ("prior", "current"):
        mask = table[key]
        if mask.shape != ids.shape or mask.dtype != np.bool_ or not mask.any(axis=1).all():
            raise ValueError("Missing user mask")
        start = mask.argmax(axis=1)
        stop = 192 - mask[:, ::-1].argmax(axis=1)
        if (start < end).any() or (stop > length).any() or (stop - start != mask.sum(1)).any():
            raise ValueError("Invalid user mask")
        end = stop
    sizes, counts = np.unique(length, return_counts=True)
    return {
        "rows": 126,
        "tokens": int(length.sum()),
        "longest": int(length.max()),
        "cues": [42, 42, 42],
        "backbone_tokens": 2 * int(length.sum() + sizes[0] * min(counts[0], 16)),
        "backbone_calls": 2 * (int(((counts + 15) // 16).sum()) + 1),
    }


def validate(scores):
    if set(scores) != set(ARMS) or any(
        type(a) is not np.ndarray or a.dtype != np.float32 or a.shape != (ARMS[k], 126)
        or not np.isfinite(a).all()
        for k, a in scores.items()
    ):
        raise ValueError("Expected all five finite float32 score matrices")


def replayed(first, second):
    validate(first)
    validate(second)
    if any(first[k].tobytes() != second[k].tobytes() for k in ARMS):
        raise ValueError("Changed scores on exact replay")


def bundle(raw, fields):
    import zipfile

    if len(raw) > 260000 or not raw.startswith(b"PK\x03\x04") or raw[-22:-18] != b"PK\x05\x06":
        raise ValueError("Unexpected numeric archive framing")
    with zipfile.ZipFile(io.BytesIO(raw)) as entries:
        if (
            sorted(entries.namelist()) != sorted(k + ".npy" for k in fields)
            or any(i.compress_type != zipfile.ZIP_STORED or i.file_size > 256000 for i in entries.infolist())
            or entries.comment
        ):
            raise ValueError("Unexpected numeric packet")
        values = {}
        for k in fields:
            data = io.BytesIO(entries.read(k + ".npy"))
            values[k] = np.load(data, allow_pickle=False)
            if data.read():
                raise ValueError("Trailing array data")
    return values


def receipt(meta, output, device, torch_version, peak_bytes, seconds, timing, features):
    if (
        device not in ("Tesla T4", "NVIDIA T4", "T4")
        or type(torch_version) is not str or not torch_version.strip()
        or type(peak_bytes) is not int or not 0 < peak_bytes <= 16 * 2**30
        or type(timing) is not dict or set(timing) != {"init", "first", "replay"}
        or any(type(v) not in (float, int) or not 0 < v <= TIMEOUT for v in [seconds, *timing.values()])
        or math.fsum(timing.values()) > seconds
    ):
        raise ValueError("Invalid runtime evidence")
    return {
        "study": STUDY,
        "job": meta["job"],
        "source": digest(json_bytes(meta)),
        "row_order": meta["files"]["prompts.npz"],
        "inputs": meta["inputs"],
        "model_sha": BASE,
        "device": device,
        "torch": torch_version,
        "transformers": MODEL["transformers"],
        "peak_bytes": peak_bytes,
        "seconds": seconds,
        "timing": timing,
        "feature_sha": require_sha(features),
        "tap": 20,
        "seeds": SEEDS,
        "training_steps": 0,
        "passes": 2,
        "unchanged": True,
        "replay": True,
        "outputs": {"outputs.npz": require_sha(output)},
    }


def _stamp(modules):
    if any(m.training for net in modules for m in net.modules()):
        raise ValueError("Expected frozen evaluation mode")
    parameters = [p for net in modules for p in net.parameters()]
    if not parameters or any(p.requires_grad or p.grad is not None for p in parameters):
        raise ValueError("Expected unchanged inference parameters")
    return tuple((id(p), p._version) for p in parameters)


def worker(job, study, source, root, out):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    start = time.perf_counter()
    meta = verify(root, job, study, source)
    out.mkdir(exist_ok=True)
    if out.resolve() != out.absolute() or any(out.iterdir()):
        raise FileExistsError("Expected empty output directory")
    table = bundle((root / "prompts.npz").read_bytes(), ("ids", "prior", "current", "cue"))
    budget(table)
    import torch
    import transformers
    import v6_grounded_extract as extract
    import v6_grounded_fit as fit
    import v6_prosem_qwen_gpu as qa
    import v6_reply_reduction as audit
    import v6_rule_reader_fit as cheap

    device = torch.cuda.get_device_name()
    if (
        device not in ("Tesla T4", "NVIDIA T4", "T4")
        or transformers.__version__ != MODEL["transformers"]
        or fit.SEEDS != cheap.SEEDS or list(fit.SEEDS) != SEEDS
        or fit.ARMS != ("attention", "mean", "shuffled") or cheap.ARMS != ("reader", "shuffled")
        or (fit.BATCH, cheap.BATCH, extract.TAP, extract.GROUP) != (64, 64, 20, 16)
    ):
        raise ValueError("Unregistered inference configuration")
    lm = qa.load_model(MODEL, meta)
    identity = _stamp([lm])
    if audit.model_hash(lm) != BASE:
        raise ValueError("Incorrect frozen language model")
    embedding = lm.get_input_embeddings().weight.detach()
    timings = {}

    def mark(name):
        torch.cuda.synchronize()
        timings[name] = time.perf_counter() - start - math.fsum(timings.values())
        print(name, round(timings[name], 3), flush=True)

    def restore(module, name):
        state = torch.load(root / name, map_location="cpu", weights_only=True)
        return module.restore(state, "cuda")

    def predict():
        readers = restore(fit, "readers.pt")
        small = restore(cheap, "reader.pt")
        nets = [m for group in (readers, small) for arm in group.values() for m in arm]
        stamp = _stamp(nets)
        features, margin = extract.collect(lm, table, TOKENS)
        fingerprint = audit.hash_tensors(sorted(features.items()))
        predicted = fit.predict(readers, features)
        control = cheap.predict(small, embedding, table)
        scores = {k: v.numpy() for k, v in predicted.items()}
        scores.update(reader=control["reader"].numpy(), base=margin)
        validate(scores)
        if _stamp(nets) != stamp or _stamp([lm]) != identity or not control["shuffled"].isfinite().all():
            raise ValueError("Unstable inference state")
        return scores, fingerprint, control["shuffled"].numpy().tobytes()

    mark("init")
    scores, tap, extra = predict()
    mark("first")
    replay, second_tap, second_extra = predict()
    replayed(scores, replay)
    if (
        tap != second_tap or extra != second_extra or audit.model_hash(lm) != BASE
        or verify(root, job, study, source) != meta
    ):
        raise ValueError("Changed features, predictions, weights or inputs on replay")
    mark("replay")
    archive = out / "outputs.npz"
    with archive.open("xb") as f:
        np.savez(f, **scores)
    replayed(scores, bundle(archive.read_bytes(), ARMS))
    record = receipt(
        meta, sha(archive), device, str(torch.__version__), torch.cuda.max_memory_allocated(),
        time.perf_counter() - start, timings, tap,
    )
    with (out / "complete.json").open("xb") as f:
        f.write(json_bytes(record))
    print("complete", job, round(record["seconds"], 3), flush=True)


def remote_cli():
    cli = argparse.ArgumentParser()
    for key in ("job", "study", "source"):
        cli.add_argument("--" + key, required=True)
    args = cli.parse_args()
    worker(args.job, args.study, args.source, Path("/content"), Path("/content/results"))


HERE = Path("scripts/run_v6_licensed_choice.py")
ROOT = Path("out/encoder_v6/choice")
PLAN = Path("experiments/encoder_v6/choice_execution_plan.json")
INPUTS = PLAN.with_name("choice_inputs.json")
PRED = PLAN.with_name("choice_predictions.json")
PROTOCOL = "d9ff73e5e487fa0a33ce25a0b7cf6195f40a77156661b0710d0b3a1ad82ad8ce"


def folder(job):
    return ROOT / "runs" / job_id(job)


def worker_source():
    raw = HERE.read_bytes()
    source, delimiter, _ = raw.partition(b'\n\nHERE = Path("scripts/run_v6_licensed_choice.py")\n')
    if not delimiter:
        raise ValueError("Missing isolated inference entry")
    return source + b'\n\nif __name__ == "__main__":\n    remote_cli()\n'


def dependencies():
    from scripts import run_v6_rule_transfer as prior

    return {
        **{name: prior.FILES[name] for name in CODE},
        "readers.pt": prior.FILES["readers.pt"],
        "reader.pt": prior.folder("0939de4e2c6045cea3954f8bc55b7315") / "reader.pt",
        "prompts.npz": ROOT / "prompts.npz",
    }


def provenance():
    from scripts import run_v6_rule_transfer as prior
    from scripts import v6_rule_transfer_inputs as inputs
    from scripts.v6_prosem import committed

    if committed(regular(PLAN)) != PROTOCOL:
        raise ValueError("Unregistered inference plan")
    plan = json.loads(PLAN.read_bytes())
    p44, p43 = plan["p44"], plan["p43"]
    training = json.loads(regular(prior.PRED).read_bytes())
    ancestor = regular(prior.folder(p44["job"]) / "source.json")
    if (
        committed(prior.PRED) != p44["predictions_sha256"]
        or committed(inputs.INPUTS) != p44["inputs_sha256"]
        or training["transfer_inputs"] != p44["inputs_sha256"]
        or training["job"] != p44["job"] or training["record"]["job"] != p44["job"]
        or training["record"]["source"] != p44["source_sha256"] or sha(ancestor) != p44["source_sha256"]
        or training["record"]["outputs"]["reader.pt"] != p44["reader_sha256"]
        or p44["reader_sha256"] != STATES["reader.pt"]
        or p43["readers_sha256"] != STATES["readers.pt"]
        or training["record"]["model_sha"] != BASE or training["record"]["replay"] is not True
        or training["record"]["unchanged"] is not True
        or committed(prior.HERE) != p44["runner_sha256"]
        or committed(Path("scripts/v6_licensed_choice.py")) != plan["generator_sha256"]
        or committed(PLAN.with_name("licensed_choice_plan.json")) != plan["panel_sha256"]
    ):
        raise ValueError("Frozen predecessor or panel mismatch")
    original = json.loads(ancestor.read_bytes())
    files = dependencies()
    if (
        original["experiment"]["backbone"] != MODEL or plan["backbone"] != MODEL
        or original["experiment"]["prior"]["job"] != p43["job"]
        or original["model"] != BASE or original["tokenizer"] != {"config.json": CONFIG}
        or original["trainer"] != p44["runner_sha256"]
        or original["action_tokens"] != TOKENS or original["inputs"] != p44["inputs_sha256"]
        or original["files"]["readers.pt"] != STATES["readers.pt"]
        or any(original["files"][k] != v or committed(regular(files[k])) != v for k, v in CODE.items())
        or any(sha(regular(files[k])) != v for k, v in STATES.items())
    ):
        raise ValueError("Different reader checkpoints or inference modules")
    proof = inputs.signature()
    previous = json.loads(inputs.INPUTS.read_bytes())
    if any(previous[k] != v for k, v in proof.items()) or proof["tokenizer"]["config.json"] != CONFIG:
        raise ValueError("Different packing code or tokenizer")
    local = (
        HERE, PLAN, prior.HERE, prior.PRED, inputs.INPUTS,
        PLAN.with_name("licensed_choice_plan.json"),
        Path("scripts/v6_licensed_choice.py"), Path("scripts/v6_reversal_metrics.py"),
        PLAN.with_name("reversal_rubric.json"), Path("scripts/v6_frozen_job.py"),
        Path("scripts/v6_study_job.py"), Path("scripts/run_v6_colab.py"),
        Path("scripts/v6_prosem.py"), Path("scripts/v6_cache.py"), Path("scripts/v6_rav_ratings_data.py"),
    )
    proof["sources"].update({str(p): committed(regular(p)) for p in local})
    if (
        proof["sources"]["scripts/v6_reversal_metrics.py"] != training["grammar"]
        or proof["sources"]["experiments/encoder_v6/reversal_rubric.json"] != training["rubric"]
    ):
        raise ValueError("Changed action grammar or rubric")
    return {
        **proof, "study": STUDY, "worker": digest(worker_source()),
        "checkpoints": STATES, "dependencies": CODE, "action_tokens": TOKENS,
    }


def encode(tokenizer, template):
    from scripts import v6_grounded_inputs as packer
    from scripts import v6_licensed_choice as panel
    from scripts import v6_reversal_inputs as chat
    from scripts import v6_rule_transfer_inputs as transfer

    prompts = panel.blind()
    transfer.lookup(prompts)
    lengths = panel.check_budget(tokenizer)

    def tokens(text):
        return tokenizer.encode(text, add_special_tokens=False)

    if [tokens(s).ids for s in ("Go", "Would")] != [[k] for k in TOKENS]:
        raise ValueError("Action token mismatch")
    for prompt in prompts:
        if chat.render(prompt) != template.render(
            messages=[{"role": k, "content": v} for k, v in prompt],
            add_generation_prompt=True,
            enable_thinking=False,
        ):
            raise ValueError("Noncanonical inference prompt")
    table = packer.pack(prompts, tokens, 192)
    report = budget(table)
    if any(report[k] != lengths[k] for k in ("rows", "longest", "tokens")):
        raise ValueError("Prompt size changed during packing")
    return table, report | {"prompts_sha256": lengths["prompts_sha256"]}


def packed(table):
    output = io.BytesIO()
    np.savez(output, **{k: table[k] for k in ("ids", "prior", "current", "cue")})
    return output.getvalue()


def persist(path, raw):
    if path.is_symlink() or path.absolute() != path.resolve():
        raise ValueError("Redirected input path")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    if regular(path).read_bytes() != raw:
        raise ValueError(f"Cannot replace frozen input {path}")


def pinned_table():
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from scripts import v6_reversal_inputs as chat

    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
        (chat.assets()[1] / "chat_template.jinja").read_text()
    )
    return encode(chat.tokenizer(), template)


def prepare():
    proof = provenance()
    table, report = pinned_table()
    raw = packed(table)
    manifest = proof | {"table": report | {"sha": digest(raw), "bytes": len(raw)}}
    persist(ROOT / "prompts.npz", raw)
    persist(INPUTS, json_bytes(manifest))
    return manifest


def signature(job):
    from scripts import v6_licensed_choice as panel
    from scripts import v6_reversal_inputs as chat
    from scripts.v6_prosem import committed

    job_id(job)
    lock = committed(regular(INPUTS))
    proof = provenance()
    raw = regular(ROOT / "prompts.npz").read_bytes()
    table = bundle(raw, ("ids", "prior", "current", "cue"))
    summary = budget(table)
    prompt_hash = digest(b"".join(chat.render(p).encode() + b"\0" for p in panel.blind()))
    summary.update(sha=digest(raw), bytes=len(raw), prompts_sha256=prompt_hash)
    if digest(json_bytes(proof | {"table": summary})) != lock or raw != packed(table):
        raise ValueError("Changed input manifest or numeric table")
    return header(job, proof["worker"], lock, digest(raw))


def stage(work, target, meta, files):
    from scripts import v6_frozen_job as remote

    job = meta["job"]
    cmd = remote.stage(
        work, target, STUDY, job, files[WORKER], files, meta, MODEL["transformers"], TIMEOUT,
    )
    source = sha(regular(target / "source.json"))
    staged = verify(work, job, STUDY, source)
    expected = set(staged["files"]) | {"source.json", "colab_entry.py"}
    if staged != meta or any(p.is_symlink() for p in work.rglob("*")) or {
        p.relative_to(work).as_posix() for p in work.rglob("*") if p.is_file()
    } != expected:
        raise ValueError("Unexpected files in staged payload")
    uploads = []
    for name in sorted({Path(k).parts[0] for k in meta["files"]} | {"source.json"}):
        uploads.extend(["--upload", f"{work / name}:/content/{name}"])
    if cmd != [
        "colab-pool", "run", "--account", "auto", "--gpu", "T4",
        "--session", STUDY + "-" + job[:8], "--pip", "transformers==" + MODEL["transformers"],
        *uploads, "--download", f"/content/results:{target}", "--download-on-fail",
        "--timeout", str(TIMEOUT), str(work / "colab_entry.py"), "--",
        "--job", job, "--study", STUDY, "--source", source,
    ]:
        raise ValueError("Unexpected notebook launch surface")
    return cmd


def verified(job):
    dest = folder(job)
    expected = {"complete.json", "outputs.npz", "source.json"}
    if (
        not dest.is_dir() or dest.resolve() != dest.absolute()
        or {p.name for p in dest.iterdir()} != expected
    ):
        raise ValueError("Unexpected prediction directory")
    meta = signature(job)
    source = regular(dest / "source.json").read_bytes()
    if source != json_bytes(meta):
        raise ValueError("Source differs from the frozen controller")
    complete = regular(dest / "complete.json").read_bytes()
    raw = regular(dest / "outputs.npz").read_bytes()
    try:
        actual = json.loads(complete)
        record = receipt(
            meta, digest(raw), actual["device"], actual["torch"], actual["peak_bytes"],
            actual["seconds"], actual["timing"], actual["feature_sha"],
        )
    except (KeyError, TypeError) as exc:
        raise ValueError("Missing inference evidence") from exc
    if complete != json_bytes(record):
        raise ValueError("Mismatched output, worker or inference receipt")
    scores = bundle(raw, ARMS)
    validate(scores)
    return {
        "job": job, "record": record, "complete_sha": digest(complete),
        "execution_plan": PROTOCOL, "inputs": meta["inputs"],
    }, scores


def launch(preview):
    import tempfile
    import uuid

    from scripts.v6_study_job import execute

    if not preview and (PRED.exists() or PRED.is_symlink()):
        raise FileExistsError("Predictions already frozen")
    job = uuid.uuid4().hex
    meta = signature(job)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        target = root / "preview" if preview else folder(job)
        if target.resolve() != target.absolute():
            raise ValueError("Redirected output path")
        work = root / "payload"
        work.mkdir()
        predictor = root / WORKER
        predictor.write_bytes(worker_source())
        cmd = stage(work, target, meta, dependencies() | {WORKER: predictor})
        print(STUDY, job, cmd.count("--upload"), cmd[-1], flush=True)
        if not preview:
            execute(cmd)
            proof, _ = verified(job)
            print("verified", job, proof["complete_sha"], flush=True)


def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("prepare", "preview", "launch"):
        modes.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.prepare:
        proof = prepare()
        print(INPUTS, sha(INPUTS), proof["table"], flush=True)
    else:
        launch(args.preview)


if __name__ == "__main__":
    main()
