import hashlib
import json
import re
from dataclasses import dataclass
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from typing import Callable

import numpy as np

from scripts import v6_sympatheia_source as source
from scripts.v6_tone_recovery_probe import CFG, PLAN, Query


INPUTS = CFG["inputs"]
CAP = INPUTS["cap"]
STOPS = INPUTS["stops"]
ROOT = Path("out/encoder_v6/tone")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def arrays(path, expected, fields, *, select=None):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing numeric archive or unexpected link")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Numeric archive does not match its seal")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            if sorted(archive.files) != sorted(fields):
                raise ValueError("Unexpected archive fields")
            return {key: archive[key] for key in (fields if select is None else select)}


def decode_grid(ids, decode, *, reference=False):
    if (
        ids.dtype != np.int64 or ids.shape != (len(ids), 4, CAP) or not len(ids)
        or ids.min() < -1 or ids.max() >= INPUTS["vocabulary"]
    ):
        raise ValueError("Invalid response tensor")
    stopped = (ids == STOPS[0]) | (ids == STOPS[1])
    pad = ids == -1
    if ((pad | stopped)[..., :-1] & ~pad[..., 1:]).any():
        raise ValueError("Response continued after padding or stop")
    ended = stopped.any(axis=-1)
    special = ((ids >= INPUTS["reserved_start"]) & ~stopped).any(axis=-1)
    if reference and (not ended.all() or special.any() or (ids == STOPS[1]).any()):
        raise ValueError("Invalid reference stops")
    lengths = (~(pad | stopped)).sum(axis=-1)
    replies = []
    invalid = duplicates = 0
    for i, quartet in enumerate(ids):
        row = []
        for j, reply in enumerate(quartet):
            text = ""
            if ended[i, j] and not special[i, j] and lengths[i, j]:
                try:
                    text = decode(reply[:lengths[i, j]].tolist())
                except (ValueError, TypeError, LookupError, OverflowError, RuntimeError):
                    text = ""
            if not isinstance(text, str) or not source.normalize(text):
                if reference:
                    raise ValueError("Unusable reference text")
                text = ""
                invalid += 1
            row.append(text if reference else text.strip())
        duplicates += sum(a == b and bool(a) for a, b in combinations(row, 2))
        replies.append(tuple(row))
    return tuple(replies), {
        "answers": ended.size,
        "stopped": int(ended.sum()),
        "capped": int((lengths == CAP).sum()),
        "incomplete": int((~ended & (lengths < CAP)).sum()),
        "special": int(special.sum()),
        "invalid": invalid,
        "pairs": len(ids) * 6,
        "same_nonblank_pairs": duplicates,
    }


def canonical(raw, prompts, targets, decode, order):
    n = len(targets)
    if (
        prompts.dtype != np.int64 or prompts.ndim != 2 or len(prompts) != n
        or prompts.min() < -1 or prompts.max() >= INPUTS["vocabulary"]
        or (prompts[:, 0] < 0).any()
        or ((prompts[:, :-1] < 0) & (prompts[:, 1:] >= 0)).any()
    ):
        raise ValueError("Invalid prompt panel")
    if order is not None:
        if (
            order.dtype != np.int64 or order.shape != (n, 4)
            or not np.all(np.sort(order, axis=1) == np.arange(4))
        ):
            raise ValueError("Expected the saved reference permutation")
        targets = targets[np.arange(n)[:, None], np.argsort(order, axis=1)]
    replies, _ = decode_grid(targets, decode, reference=True)
    index = {}
    for i, group in enumerate(raw):
        if tuple(a.code for a in group.answers) != source.LABELS:
            raise ValueError("Unexpected source labels")
        key = tuple(a.text for a in group.answers)
        index.setdefault(key, []).append(i)
    aligned = []
    prior = -1
    for prompt, row in zip(prompts, replies, strict=True):
        rendered = decode(prompt[prompt >= 0].tolist())
        matches = [i for i in index.get(row, ()) if raw[i].query in rendered]
        if len(matches) != 1 or matches[0] <= prior:
            raise ValueError("Prompt or answer order disagrees with the raw reference split")
        prior = matches[0]
        aligned.append(raw[prior])
    return tuple(aligned)


@dataclass(frozen=True, repr=False)
class Inputs:
    train: tuple[Query, ...]
    dev: tuple[Query, ...]
    pins: dict
    files: dict
    decode: Callable[[list[int]], str]


def _decoder(info, stop_tokens):
    from tokenizers import Tokenizer

    from scripts import v6_prosem_qwen_data as qd

    pins = qd.vocabulary_pins()
    if pins != info["tokenizer"] or "tokenizer.json" not in pins:
        raise ValueError("Tokenizer lock changed")
    tokenizer = Tokenizer.from_file(str(qd.TOKENIZER / "tokenizer.json"))
    if [tokenizer.token_to_id(t) for t in stop_tokens] != STOPS:
        raise ValueError("Unexpected tokenizer stops")
    return lambda ids: tokenizer.decode(ids, skip_special_tokens=False)


def load_inputs():
    from scripts import v6_tone_data as data

    pins = CFG["sources"]
    sha = data.census.sha
    evidence = {
        "inputs": sha(data.INPUTS),
        "plan": sha(PLAN),
        "numpy": np.__version__,
        "tokenizers": version("tokenizers"),
        "implementation": {
            name: sha(Path("scripts") / (name + ".py"))
            for name in (
                "v6_tone_recovery", "v6_tone_recovery_io", "v6_tone_recovery_probe",
                "v6_tone_recovery_metrics", "v6_quartet_contrasts", "v6_sympatheia_source",
                "v6_prosem_qwen_data",
            )
        },
    }
    info = json.loads(data.INPUTS.read_bytes())
    if (
        (source.REPO, source.REVISION, source.TRAIN, source.FILE_HASH)
        != (pins["dataset"], pins["revision"], pins["path"], pins["sha256"])
        or list(source.LABELS) != INPUTS["labels"] or info["pins"] != data.dependencies()
        or info["cap"] != CAP or info["stops"] != STOPS
        or info["clusters"]["dev"] != INPUTS["dev_components"]
        or info["clusters"]["shared"] != 0
    ):
        raise ValueError("Changed reference source, plan or assignment")
    raw = source.prepare(source.training_rows())
    inventory = data.census.source_info()
    if raw.metrics != inventory["census"]:
        raise ValueError("Source census mismatch")
    decode = _decoder(info, data.census.CFG["stops"])
    fields = {
        "train": {"prompts", "targets", "shuffled"},
        "dev": {"prompts", "targets"},
        "local": {"components", "order"},
    }
    loaded = {}
    for key, keys in fields.items():
        path = data.path(key)
        record = info["files"][key]
        if record["file"] != path.name:
            raise ValueError("Wrong reference archive")
        loaded[key] = arrays(path, record["sha"], keys)
    local = loaded["local"]
    if not np.array_equal(
        local["order"], data.permutations(INPUTS["dev_queries"], data.SETUP["hide_seed"])
    ):
        raise ValueError("The saved reference order changed")
    selected = []
    for split in ("train", "dev"):
        batch = loaded[split]
        if len(batch["targets"]) != INPUTS[split + "_queries"]:
            raise ValueError("Incorrect reference support")
        order = local["order"] if split == "dev" else None
        selected.extend(canonical(
            getattr(raw, split), batch["prompts"], batch["targets"], decode, order
        ))
    n = INPUTS["train_queries"]
    groups = data.clusters(
        *source.index_records(source.training_rows()), [row.query for row in selected]
    )
    if (
        local["components"].dtype != np.int64
        or not np.array_equal(local["components"], groups[n:])
        or np.unique(groups[:n]).size != info["clusters"]["train"]
        or np.unique(groups[n:]).size != INPUTS["dev_components"]
        or set(groups[:n]) & set(groups[n:])
    ):
        raise ValueError("Component assignment changed or overlapped")
    rows = tuple(
        Query(row.query, int(group), tuple(a.text for a in row.answers))
        for row, group in zip(selected, groups, strict=True)
    )
    return Inputs(rows[:n], rows[n:], evidence, info["files"], decode)


def _job(folder, study, record, inputs, design):
    marker = folder / "source.json"
    if (
        folder.is_symlink() or marker.is_symlink()
        or record["job"] != folder.name or record["study"] != study
        or record["source"] != digest(marker) or record["plan"] != design
        or record["unchanged"] is not True
        or json.loads((folder / "complete.json").read_bytes()) != record
    ):
        raise ValueError("Generation job does not match its committed seal")
    header = json.loads(marker.read_bytes())
    if header["study"] != study or header["design"] != design or any(
        header["files"][inputs.files[part]["file"]] != inputs.files[part]["sha"]
        for part in ("train", "dev")
    ):
        raise ValueError("Generation job used different inputs")


def _generation(folder, record, name):
    filename = name + ".npz"
    pack = arrays(
        folder / filename, record["outputs"][filename],
        {"token_logp", "generated"}, select=("generated",),
    )
    ids = pack["generated"]
    if ids.shape != (INPUTS["dev_queries"], 4, CAP) or ids.dtype != np.int64:
        raise ValueError("Incomplete generation grid")
    if name in ("shared", "zero") and not (ids == ids[:, :1]).all():
        raise ValueError("An unconditioned generation depended on the cue")
    return ids


def load_generations(inputs):
    from scripts import run_v6_tone_attention as attention
    from scripts import v6_tone_data as data

    old = PLAN.with_name("tone_readout_predictions.json")
    sha = data.census.sha
    evidence = {"attention": sha(attention.PRED), "readout": sha(old)}
    stamp = json.loads(attention.PRED.read_bytes())
    baseline = json.loads(old.read_bytes())
    locked = json.loads(attention.PLAN.read_bytes())
    if (
        stamp["baseline"] != evidence["readout"] or stamp["plan"] != sha(attention.PLAN)
        or locked["dev"]["stops"] != STOPS or locked["dev"]["cap"] != CAP
        or locked["dev"]["rows"] != INPUTS["dev_queries"]
        or locked["labels"] != INPUTS["labels"]
        or baseline["files"][str(data.INPUTS)] != inputs.pins["inputs"]
        or baseline["files"][str(data.PLAN)] != sha(data.PLAN)
        or baseline["study"] != "tone_readout" or baseline["cap"] != CAP
        or baseline["reply_grid"] != [len(inputs.dev), 4, 4]
        or re.fullmatch("[a-f0-9]{32}", baseline["job"]) is None
    ):
        raise ValueError("Unmatched prediction seals")
    attention_dir = attention.folder(stamp["job"])
    baseline_dir = ROOT / "jobs" / baseline["job"]
    worker, previous = stamp["worker"], baseline["training_receipt"]
    _job(attention_dir, attention.STUDY, worker, inputs, stamp["plan"])
    _job(baseline_dir, baseline["study"], previous, inputs, baseline["files"][str(data.PLAN)])
    if (
        worker["validation"]["replay"] is not True or previous["greedy_replay"] is not True
        or worker["model_sha"] != previous["model_sha"]
    ):
        raise ValueError("Missing replay or different backbones")
    panels, diagnostics = {}, {}
    for name in attention.OUTPUTS:
        grid = _generation(attention_dir, worker, name)
        panels[name], diagnostics[name] = decode_grid(grid, inputs.decode)
    prior = _generation(baseline_dir, previous, "context")
    panels["readout"], diagnostics["readout"] = decode_grid(prior, inputs.decode)
    return panels, diagnostics, evidence
