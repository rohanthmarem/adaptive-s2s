import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from inkling_duplex.affect_tokens import AFFECTS, SLOTS
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_reply_corpus as corpus

ROOT = corpus.ROOT / "native_codes"
DESIGN = ps.RESULTS / "native_code_plan.json"
INPUTS = ps.RESULTS / "native_code_inputs.json"
PLAN = json.loads(DESIGN.read_bytes())


def read(path):
    return ps.checked(path, ps.committed(path))


def protocol():
    if (
        read(DESIGN) != PLAN
        or PLAN["cohort"] != corpus.PLAN["cohort"]
        or PLAN["labels"] != list(AFFECTS)
        or PLAN["condition"]["tokens"] != SLOTS
        or PLAN["condition"]["markers"] != corpus.PLAN["frozen"]["audio_start_pad_end"]
        or PLAN["backbone"] != corpus.PLAN["frozen"]
        or PLAN["decoding"] != corpus.PLAN["decoding"]
        or PLAN["training"]["parameters"]
        != len(AFFECTS) * SLOTS * PLAN["backbone"]["embedding_dimension"]
    ):
        raise ValueError("Unrecognized native affect experiment")
    for name, sha in PLAN["pins"].items():
        if ps.committed(Path(name)) != sha:
            raise ValueError(f"Changed prerequisite {name}")
    return PLAN


def require_equal(a, b):
    if not np.array_equal(a, b):
        raise ValueError("Inconsistent scenario or answer tokens")


def unique_pairs(clips, lang):
    required = {"text", "audio", "fixed_audio", "pairs", "target"}
    if (
        set(lang) != required
        or not clips
        or any(len(lang[k]) != len(clips) for k in required - {"pairs"})
    ):
        raise ValueError("Expected the complete language training set")
    groups = {}
    for i, clip in enumerate(clips):
        code = AFFECTS.index(clip["delivery"])
        table = groups.setdefault(clip["script_id"], {})
        previous = table.setdefault(code, i)
        require_equal(lang["target"][i], lang["target"][previous])
    rows, codes, pairs = [], [], []
    for key in sorted(groups):
        group = groups[key]
        if 0 not in group or len(group) < 2:
            raise ValueError("A scenario needs both neutral and expressive readings")
        pairs.extend(combinations(range(len(rows), len(rows) + len(group)), 2))
        for code, row in sorted(group.items()):
            rows.append(row)
            codes.append(code)
    canonical = [groups[clip["script_id"]][0] for clip in clips]
    for name in ("fixed_audio", "text"):
        require_equal(lang[name], lang[name][canonical])
        if len(np.unique(lang[name], axis=0)) != len(groups):
            raise ValueError("Aliased scenarios")
    target = lang["target"][rows]
    if len(np.unique(target, axis=0)) != len(rows):
        raise ValueError("Ambiguous cue or reference")
    return {
        "audio": lang["fixed_audio"][rows],
        "codes": np.array(codes, np.int64),
        "target": target,
        "pairs": np.array(pairs, np.int64),
    }


def unique_prompts(lang):
    if (
        set(lang) != {"text", "audio", "fixed_audio", "candidates"}
        or lang["text"].ndim != 2
        or not len(lang["text"])
        or any(len(v) != len(lang["text"]) for v in lang.values())
    ):
        raise ValueError("Unexpected held fields or lengths")
    text, first, rows = np.unique(lang["text"], axis=0, return_index=True, return_inverse=True)
    rows = rows.reshape(-1)
    fixed = lang["fixed_audio"][first]
    candidates = lang["candidates"][first]
    require_equal(lang["candidates"], candidates[rows])
    require_equal(lang["fixed_audio"], fixed[rows])
    if (
        len(np.unique(fixed, axis=0)) != len(text)
        or candidates.ndim != 3
        or candidates.shape[1] != len(AFFECTS)
        or len(np.unique(candidates.reshape(-1, candidates.shape[-1]), axis=0))
        != len(text) * len(AFFECTS)
    ):
        raise ValueError("Ambiguous prompt or repeated candidate")
    return {"audio": fixed, "text": text, "candidates": candidates}, rows


def source_language(stamp, part):
    item = stamp["inputs"][part]["data"]["language"]
    return audio.load(corpus.ROOT / "inputs" / item["file"], item["sha"])


def path(part):
    if part not in PLAN["cohort"]:
        raise ValueError("Unknown split")
    return ROOT / "inputs" / f"{part}_code.npz"


def inventory(part, payload, build):
    file = path(part)
    if build:
        audio.publish(file, payload)
    sha = ps.digest(file)
    old = audio.load(file, sha)
    if set(old) != set(payload):
        raise ValueError("Changed data fields")
    for k, v in payload.items():
        if v.dtype != old[k].dtype or v.dtype not in (np.int32, np.int64):
            raise ValueError("Incompatible token types")
        require_equal(old[k], v)
    return {"sha": sha, "file": file.name, "shapes": {k: list(v.shape) for k, v in payload.items()}}


def prepare(build=False):
    cfg = protocol()
    if build and INPUTS.exists():
        raise ValueError("Already prepared")
    stamp = corpus.read("inputs")
    train = cfg["training"]
    panels = corpus.panels()
    if ps.digest(corpus.META) != stamp["folds"]:
        raise ValueError("Actor partitions changed")
    files = {}
    for part, panel in panels.items():
        if corpus.fingerprint(panel) != stamp["inputs"][part]["order"]:
            raise ValueError("Changed utterance indexing")
        lang = source_language(stamp, part)
        if part == "test":
            payload, _ = unique_prompts(lang)
            if len(payload["text"]) != cfg["test_bank"]["rows"]:
                raise ValueError("Missing held prompts")
        else:
            payload = unique_pairs(panel["clips"], lang)
            if [len(payload["codes"]), len(payload["pairs"])] != train["examples"][part]:
                raise ValueError("Unexpected paired inventory")
        files[part] = inventory(part, payload, build)
    meta = {
        "design": ps.committed(DESIGN),
        "code": ps.committed(Path(__file__).relative_to(Path.cwd())),
        "language": ps.committed(corpus.receipt("inputs")),
        "stops": stamp["stops"],
        "files": files,
    }
    if build:
        ps.write_json(INPUTS, meta)
    elif read(INPUTS) != meta:
        raise ValueError("Changed anonymous input receipt")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    result = prepare(parser.parse_args().build)
    print({part: entry["shapes"] for part, entry in result["files"].items()})
