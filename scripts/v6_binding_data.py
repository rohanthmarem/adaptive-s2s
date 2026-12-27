import json
import subprocess
from pathlib import Path

import numpy as np

from scripts import reasoning_prosem_contrasts as prompt
from scripts import v6_binding_gpu as gpu
from scripts import v6_intonation as codes
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_prosem_qwen_data as qd

ROOT = ps.ROOT / "binding"
PLAN = ps.RESULTS / "binding_plan.json"
SPEC = json.loads(PLAN.read_bytes())
CFG = SPEC["qwen"]
GENERATOR = Path("scripts/reasoning_prosem_contrasts.py")
variants = gpu.variants


def receipt(stage):
    if stage not in SPEC["seals"]:
        raise ValueError("Unknown binding receipt")
    return ps.RESULTS / f"binding_{stage}.json"


def save(stage, record):
    ps.write_json(receipt(stage), {"plan": ps.committed(PLAN), "stage": stage, "result": record})


def load(stage):
    path = receipt(stage)
    item = ps.checked(path, ps.committed(path))
    if item["stage"] != stage or item["plan"] != ps.committed(PLAN):
        raise ValueError("Unverified protocol")
    return item["result"]


def pins():
    original = subprocess.check_output(["git", "show", f"{SPEC['generator']}:{GENERATOR}"])
    if (
        original != GENERATOR.read_bytes()
        or SPEC["dataset"]["splits"] != ps.DATA["splits"]
        or SPEC["dataset"]["labels"] != list(ps.LABELS)
        or SPEC["dataset"]["speakers"] != list(ps.SPEAKERS)
        or ps.LABELS[prompt.WH] != "wh"
        or ps.LABELS[prompt.YN] != "yn"
        or CFG["seed"] != qd.CFG["seed"]
        or CFG["revision"] != qd.CFG["revision"]
    ):
        raise ValueError("Prompt generator, dataset or checkpoint mismatch")
    paths = [
        GENERATOR,
        Path("scripts/v6_prosem.py"),
        Path("scripts/v6_prosem_audio.py"),
        Path("scripts/v6_binding_data.py"),
        Path("scripts/v6_binding_gpu.py"),
        Path("scripts/v6_prosem_qwen_gpu.py"),
    ]
    return {
        "plan": ps.committed(PLAN),
        "base": ps.committed(ps.PLAN),
        "code": qd.sources() | {str(path): ps.committed(path) for path in paths},
        "packets": ps.committed(codes.receipt("inputs")),
        "audio": ps.committed(ps.receipt("audio")),
        "tokenizer": qd.vocabulary_pins(),
    }


def annotations(speaker, part, keys, receipt):
    if part not in ("train", "dev"):
        raise ValueError("Only development and training annotations are available")
    labels = ps.meta("targets", speaker, part, receipt["files"])
    if [x["key"] for x in labels] != list(keys):
        raise ValueError("Mismatched training or development keys")
    pairs = prompt.pairs([x["label"] for x in labels], [x["group"] for x in labels])
    if len(pairs) != ps.DATA["splits"][part]["wh_yn"]:
        raise ValueError("Incorrect number of paired questions")
    return np.array(pairs, np.int64)


def table(texts, part, render):
    batch = {}
    for variant in variants(part):
        for role in gpu.roles(part):
            n = CFG["slots"] if role == "audio" else 0
            grid = []
            for text in texts:
                for order in range(2):
                    system, utterance = prompt.prompt(text, variant, order)
                    if role in ("wh", "yn"):
                        utterance += "\n" + SPEC["controls"]["hints"][int(role == "yn")]
                    grid.append(render(system, utterance, n))
            ids = np.full((len(grid), max(map(len, grid))), CFG["pad"], np.int32)
            for i, row in enumerate(grid):
                if not row or CFG["pad"] in row:
                    raise ValueError("Noncanonical unpadded prompt")
                ids[i, : len(row)] = row
            x = ids.reshape(len(texts), 2, -1)
            gpu.check_ids(x, n, CFG, len(texts))
            batch[role + "." + variant] = x
    return batch


def name(speaker, part):
    if speaker not in ps.SPEAKERS or part not in ps.SPLITS:
        raise ValueError("Unknown split")
    return f"{speaker}_{part}.npz"


def vocab_name(source, kind):
    if source not in ps.SPEAKERS or kind not in gpu.CODE_FIELDS:
        raise ValueError("Unknown binding table")
    return f"{source}_{kind}.npz"


def vocabulary(inputs):
    files = {}
    for source in ps.SPEAKERS:
        for field, (width, mode) in gpu.CODE_FIELDS.items():
            codec = codes.load_codec(inputs, width, source)
            vocab = codec.learned.table if mode == "pq" else codec.table
            path = ROOT / vocab_name(source, field)
            files[path.name] = audio.publish(path, vocab.state())
    return files


def package(inputs, speaker, part, receipt, render):
    items = ps.meta("scripts", speaker, part, receipt["files"])
    if any(set(x) != {"key", "text"} for x in items):
        raise ValueError("Additional text metadata")
    texts = [x["text"] for x in items]
    keys = np.asarray([x["key"] for x in items])
    split = table(texts, part, render)
    for width in codes.SPEC["widths"]:
        record, codec = codes.load(inputs, width, speaker, part)
        pq, mix = codes.unpack(record, keys, codec)
        split[width] = mix
        if width == "small":
            split["pq"] = pq
    if part != "test":
        split["pairs"] = annotations(speaker, part, keys, receipt)
        if any(texts[i] != texts[j] for i, j in split["pairs"]):
            raise ValueError("Mismatched questions")
    n = ps.DATA["splits"][part]["rows"]
    gpu.validate(split, part, n, CFG)
    path = ROOT / name(speaker, part)
    return {
        "sha": audio.publish(path, split),
        "name": path.name,
        "key_order": ps.sha("".join(keys)),
        "rows": n,
    }


def prepare():
    from transformers import AutoTokenizer

    info = pins()
    inputs = codes.sealed("inputs")
    receipt = ps.read("audio")
    tokenizer = AutoTokenizer.from_pretrained(qd.TOKENIZER, local_files_only=True)
    render = qd.renderer()
    lengths = prompt.check_tokenizer(tokenizer, render)
    info["prompt_lengths"] = lengths
    info["vocabularies"] = vocabulary(inputs)
    info["inputs"] = {}
    for speaker, part in ps.parts():
        row = package(inputs, speaker, part, receipt, render)
        info["inputs"][row["name"]] = row
        print(speaker, part, row["rows"], row["sha"][:10], flush=True)
    save("inputs", info)


if __name__ == "__main__":
    prepare()
