import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.request
from pathlib import Path
from time import perf_counter_ns


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify(root, job, source, study):
    marker = root / "source.json"
    if (
        root != Path("/content") or Path(__file__).resolve() != root / "v6_sentence_preview_t4.py"
        or not re.fullmatch("[a-f0-9]{32}", job) or study != "sentence_preview"
        or marker.resolve() != marker or sha(marker) != source
    ):
        raise ValueError("Unexpected D39 notebook entry")
    header = json.loads(marker.read_bytes())
    if (
        header["job"] != job or header["study"] != study or header["device"] != "t4"
        or header["trainer"] != header["files"]["v6_sentence_preview_t4.py"]
        or header["protocol"] != header["files"]["plan.json"]
    ):
        raise ValueError("Changed D39 notebook manifest")
    for name, pin in header["files"].items():
        path = root / name
        if not path.is_relative_to(root) or path.resolve() != path or not path.is_file() or sha(path) != pin:
            raise ValueError(f"Changed D39 upload {name}")
    plan = json.loads((root / "plan.json").read_bytes())
    pins = {k: plan["sources"][v] for k, v in plan["uploads"].items()}
    if header["files"] != pins | plan["inputs"] | {"plan.json": header["protocol"]}:
        raise ValueError("Changed D39 staging set")
    return plan


def download(folder, base, names, deadline):
    for name, expected in names.items():
        if Path(name).name != name or perf_counter_ns() >= deadline:
            raise ValueError("Invalid D39 asset or deadline")
        target = folder / name
        req = urllib.request.Request(base + name, headers={"User-Agent": "adaptive-s2s-D39/1"})
        with urllib.request.urlopen(req, timeout=30) as stream, target.open("xb") as output:
            if not stream.geturl().startswith("https://"):
                raise ValueError("Unexpected transport")
            digest = hashlib.sha256()
            while block := stream.read(1024 * 1024):
                if output.tell() + len(block) > 2_200_000_000 or perf_counter_ns() >= deadline:
                    raise TimeoutError("D39 asset budget exceeded")
                output.write(block)
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Changed D39 asset {name}")


def load_qwen(folder):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM

    vocab = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    stops = [vocab.convert_tokens_to_ids(tag) for tag in ("<|im_end|>", "<|endoftext|>")]
    if stops != [248046, 248044] or vocab.pad_token_id != 248044:
        raise ValueError("Changed Qwen special IDs")
    lm, info = Qwen3_5ForCausalLM.from_pretrained(
        folder, local_files_only=True, attn_implementation="sdpa",
        dtype=torch.float16, output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError("Incomplete D39 Qwen checkpoint")
    return lm.eval().requires_grad_(False).cuda(), vocab


def run(root, out, plan, source, start):
    import torch
    import transformers
    from scripts import v6_reply_reduction as audit
    from scripts import v6_sentence_preview_native as native
    from scripts.v6_sentence_preview_record import Journal, require, voice_runtime

    journal = Journal(out, start, plan["t4"]["budget_s"])
    voice_runtime()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = torch.cuda.get_device_name()
    runtime = plan["t4"]["transformers_sources"]
    require(
        torch.cuda.device_count() == 1 and re.fullmatch(r"(?:NVIDIA )?(?:Tesla )?T4", device)
        and transformers.__version__ == "5.27.1"
        and all(sha(Path(transformers.__file__).parent / k) == v for k, v in runtime.items()),
        "Unregistered D39 T4 runtime",
    )
    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] in {"scripts", "adaptive_s2s", "inkling_duplex"}:
            path = Path(module.__file__).resolve()
            require(path.is_relative_to(root) and str(path.relative_to(root)) in plan["uploads"],
                    "Unexpected D39 module")
    require(
        plan["tokenizer"] == native.TOKENIZER and plan["backbone"] == native.BACKBONE
        and plan["t4"]["kokoro"] == {"kokoro-v1.0.onnx": native.ONNX, "voices-v1.0.bin": native.VOICE},
        "Changed D39 asset selection",
    )
    with tempfile.TemporaryDirectory(prefix="d39-") as temp:
        folder = Path(temp)
        qwen = folder / plan["revision"]
        qwen.mkdir()
        fetch = perf_counter_ns()
        download(qwen, f"https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/{plan['revision']}/",
                 plan["weights"] | plan["tokenizer"], journal.deadline)
        download(folder, "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/",
                 plan["t4"]["kokoro"], journal.deadline)
        load = perf_counter_ns()
        lm, vocab = load_qwen(qwen)
        before = audit.model_hash(lm)
        require(before == native.BACKBONE, "Unexpected T4 backbone")
        load_ns = perf_counter_ns() - load
        result = native.run_t4(
            lm, vocab, backbone_sha=before, tokenizer_pins=plan["tokenizer"],
            checkpoint=(root / "context.pt").read_bytes(), dev=(root / "dev_tone.npz").read_bytes(),
            model_path=folder / "kokoro-v1.0.onnx", voices_path=folder / "voices-v1.0.bin",
            guard=journal.guard, emit=journal.emit,
        )
        after = audit.model_hash(lm)
        require(after == before, "T4 backbone mutated during D39")
        resources = {
            "hardware": device, "runtime": transformers.__version__, "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "before": before, "after": after, "fetch_ns": load - fetch,
            "load_ns": load_ns, "peak_bytes": torch.cuda.max_memory_allocated(),
            "reserved_bytes": torch.cuda.max_memory_reserved(), "threads": torch.get_num_threads(),
            "interop": torch.get_num_interop_threads(),
        }
    journal.finish(source, resources, result)


def main():
    start = perf_counter_ns()
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    root = Path.cwd()
    plan = verify(root, args.job, args.source, args.study)
    out = root / "results"
    out.mkdir(exist_ok=True)
    if out.resolve() != out or any(out.iterdir()):
        raise FileExistsError("Unexpected prior D39 result")
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1", ONNX_PROVIDER="CPUExecutionProvider",
    )
    sys.path.insert(0, str(root))
    try:
        run(root, out, plan, args.source, start)
    except BaseException as exc:
        with (out / "failure.json").open("x") as f:
            json.dump({"error": type(exc).__name__, "source": args.source, "elapsed_ns": perf_counter_ns() - start}, f)
        raise


if __name__ == "__main__":
    main()
