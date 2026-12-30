from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts import v6_grounded_inputs as grounded
from scripts import v6_reversal_inputs as chat
from scripts import v6_tone_memory_data as data
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import META, committed, write_once


PLAN = Path("experiments/encoder_v6/tone_memory_plan.json")
ROOT = Path("out/encoder_v6")
POOL = ROOT / "wf/pool"
WORK = ROOT / "tone_memory_inputs"
INPUTS = PLAN.with_name("tone_memory_inputs.json")
NAMES = ("small", "wide_delta", "wf4", "wf8", "wf16")
WIDTHS = (640, 640, 2048, 2048, 2048)
SHAPE = (5, 192)
STEP = 64
WIDTH = 192
TOKENS = (10533, 27083)


def signature():
    plan = committed(PLAN)
    population = plan["population"]
    if (
        plan["study"] != "P49" or plan["seed"] != data.SEED
        or plan["prompts"]["counts"] != data.COUNTS
        or plan["prompts"]["width"] != WIDTH or tuple(plan["prompts"]["tokens"]) != TOKENS
        or tuple(plan["features"]["order"]) != NAMES or plan["features"]["block"] != STEP
        or tuple(plan["features"]["widths"]) != WIDTHS or plan["features"]["power"] != 0
        or plan["backbone"] != committed(chat.PLAN)["backbone"]
        or plan["extraction"]["config_sha256"] != committed(chat.LOCK)["inputs"]["tokenizer"]["config.json"]
        or plan["extraction"]["remote_data_allowlist"] != [f"{s}.npz" for s in data.COUNTS]
        or population["development"]["script_pairs"] != [list(pair) for pair in data.TRAIN]
        or population["cremad"]["script_pairs"] != [list(data.HELD)]
        or tuple(population["prior"]["scripts"]) != data.PRIOR
        or tuple(population["voices"]) != data.VOICES or population["ratings_filter"]
        or any(sha(Path(k)) != h for k, h in plan["pins"].items())
    ):
        raise ValueError("Changed P49 feature or prompt contract")
    paths = (PLAN, Path("scripts/v6_tone_memory_data.py"), Path("scripts/v6_tone_memory_inputs.py"))
    return {"study": "P49", "files": {str(k): sha(k) for k in paths}}


def _verified(path, expected):
    if path.is_symlink() or not path.is_file() or digest(path) != expected:
        raise ValueError("Missing, redirected or changed pinned input")
    return path


def _identity(names):
    return hashlib.sha256(json.dumps(names, separators=(",", ":")).encode()).hexdigest()


def _ordered(split, prediction):
    chunk = committed(PLAN.with_name("chunk_inputs.json"))
    groups = data.partition(json.loads(_verified(META, chunk["split"]).read_bytes()))
    rows = groups[split]
    names = [r["id"] for r in rows]
    if split == "development":
        path = ROOT / "frontend/conv.json"
        manifest = json.loads(_verified(path, chunk["manifest"]).read_bytes())
        if manifest["ids"] != names or manifest["processed"] != len(names):
            raise ValueError("Development pool order mismatch")
    else:
        order = prediction["trajectory"]["cremad"]
        if order["ids"] != _identity(names) or len(names) != order["n"]:
            raise ValueError("P45 recording order mismatch")
    return rows


@contextmanager
def _anchor(path, fingerprint, rows, width):
    with ZipFile(_verified(path, fingerprint)) as archive:
        if archive.namelist() != ["values.npy"]:
            raise ValueError("Unexpected fields in acoustic anchor")
        with archive.open("values.npy") as stream:
            if np.lib.format.read_magic(stream) != (1, 0):
                raise ValueError("Unexpected anchor version")
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            if (
                shape != (rows, width) or fortran or dtype != np.float32
                or archive.getinfo("values.npy").file_size != stream.tell() + rows * width * 4
            ):
                raise ValueError("Changed speaker anchor layout")

            def read(offset, count):
                if not 0 <= offset < offset + count <= rows or count > STEP:
                    raise ValueError("Anchor block outside the registered range")
                stream.seek(start + offset * width * 4)
                return np.frombuffer(stream.read(count * width * 4), np.float32).reshape(count, width)

            start = stream.tell()
            yield read


def _moment_block(path, source, rows, offset):
    if not rows or len(rows) > STEP or offset < 0 or offset % STEP:
        raise ValueError("Invalid WF block range")
    marker = source["inputs"] | {
        "rows": _identity([r["id"] for r in rows]),
        "ticks": [r["n_ticks"] for r in rows],
        "group": 0,
        "offset": offset,
    }
    expected = source["parts"][path.name]
    sidecar = path.with_suffix(".json")
    if (
        sidecar.is_symlink() or not sidecar.is_file()
        or json.dumps(json.loads(sidecar.read_bytes()), sort_keys=True)
        != json.dumps({"sha": expected, "inputs": marker}, sort_keys=True)
    ):
        raise ValueError("Changed WF identity, order or full-tick clock")
    with np.load(_verified(path, expected), allow_pickle=False) as z:
        if sorted(z.files) != ["wf12", "wf16", "wf4", "wf8"]:
            raise ValueError("Incorrect WF tap layout")
        return tuple(z[name] for name in NAMES[2:])


def _basis(path, fingerprint, width):
    with np.load(_verified(path, fingerprint), allow_pickle=False) as z:
        fields = dict(z)
    shapes = {"mean": (width,), "std": (width,), "center": (width,), "axes": (width, 192), "variance": (192,)}
    if (
        set(fields) != set(shapes)
        or any(v.dtype != np.float64 or v.shape != shapes[k] or not np.isfinite(v).all() for k, v in fields.items())
        or (fields["std"] < 1e-5).any() or (fields["variance"] <= 1e-10).any()
    ):
        raise ValueError("Invalid frozen speaker projection")
    return fields


def _project(basis, rows):
    x = np.clip((rows - basis["mean"]) / basis["std"], -6, 6) - basis["center"]
    return ((x @ basis["axes"]) / np.sqrt(basis["variance"].mean())).astype(np.float32)


def _recover(rows, inventory, source, bases):
    split = inventory.split
    wf = source["parts"]["wf"]
    original = source["original"]["inputs"]
    if (
        wf["inputs"]["split"] != split or wf["inputs"]["branch"] != "wf"
        or wf["inputs"]["reference"] != original or original["domain"] != split
        or wf["rows"] != source["rows"] or source["rows"] < len(rows)
        or (split == "cremad" and source["rows"] != len(rows))
    ):
        raise ValueError("Incompatible speech banks")
    records = inventory.probes + inventory.prefixes
    by_block = defaultdict(list)
    for j, record in enumerate(records):
        block, local = divmod(record.index, STEP)
        row = rows[record.index]
        if row["id"] != "_".join((*record.key, "XX")) or row["n_ticks"] != record.ticks:
            raise ValueError("Changed row or clock after speaker selection")
        by_block[block * STEP].append((j, local))
    features = np.full((len(records), *SHAPE), np.nan, np.float32)
    small_path = ROOT / "listener_reference" / split / "guided_medium232.npz"
    wide_path = ROOT / "innovation/listener" / split / "wide_delta.npz"
    with (
        _anchor(small_path, original["anchored"], source["rows"], 640) as small,
        _anchor(wide_path, original["second"]["wide_delta"], source["rows"], 1280) as wide,
    ):
        for offset, selected in sorted(by_block.items()):
            block_rows = rows[offset:offset + STEP]
            n = len(block_rows)
            anchor = small(offset, n)
            joined = wide(offset, n).reshape(n, 2, 2, 320)
            if not np.array_equal(joined[:, :, 0].reshape(n, 640), anchor):
                raise ValueError("Wide listener has a different anchor")
            path = POOL / split / "wf" / f"{offset:05d}.npz"
            taps = _moment_block(path, wf, block_rows, offset)
            parts = (anchor, joined[:, :, 1].reshape(n, 640), *taps)
            dest, local = np.asarray(selected).T
            for k, (array, width, basis) in enumerate(zip(parts, WIDTHS, bases, strict=True)):
                if array.dtype != np.float32 or array.shape != (n, width) or not np.isfinite(array).all():
                    raise ValueError("Invalid listener block")
                features[dest, k] = _project(basis, array[local])
    if not np.isfinite(features).all():
        raise ValueError("Missing or nonfinite final projection")
    return features


def _empty_logits(state, x):
    def linear(prefix, value):
        return value @ state[prefix + ".weight"].T + state[prefix + ".bias"]

    def block(prefix, value):
        h = linear(prefix + ".0", value)
        h = (h - h.mean(1, keepdims=True)) / np.sqrt(h.var(1, keepdims=True) + 1e-5)
        h = h * state[prefix + ".1.weight"] + state[prefix + ".1.bias"]
        erf = np.fromiter(map(math.erf, (h / np.sqrt(2.0)).flat), dtype=np.float32, count=h.size)
        return h * 0.5 * (1 + erf.reshape(h.shape))

    hidden, logits = [], []
    for k, piece in enumerate(x.transpose(1, 0, 2)):
        h = block(f"paths.{k}", np.concatenate((piece, piece), axis=1))
        hidden.append(h)
        logits.append(linear(f"heads.{k}", h))
    combined = block("fusion.0", np.concatenate(hidden, axis=1))
    return linear("fusion.1", combined) + np.mean(logits, axis=0, dtype=np.float32)


def _codes(scores):
    if (
        scores.ndim != 3 or scores.shape[0] != 3 or scores.shape[2] != 8
        or scores.dtype != np.float32 or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid frozen listener logits")
    averaged = scores.mean(axis=0, dtype=np.float32)
    margin = averaged[:, 5] - averaged[:, 4]
    return np.where(np.abs(margin) <= 1e-6, -1, margin > 0).astype(np.int8)


def _hard(views, inventory, fit, prediction):
    logits = []
    for record in fit["models"]["gated"]["cases"][0]:
        path = POOL / "heads" / f"gated.0.{record['seed']}.npz"
        with np.load(_verified(path, record["file"]), allow_pickle=False) as f:
            state = dict(f)
        scale = record["inverse_temperature"]
        if float(state["inverse_temperature"]) != scale or not 0.25 <= scale <= 3:
            raise ValueError("Changed listener calibration")
        logits.append(_empty_logits(state, views) * np.float32(scale))
    scores = np.stack(logits)
    codes = _codes(scores)
    if inventory.split == "cremad":
        record = prediction["arrays"]["gated"]["cremad"]
        path = POOL / "prediction/gated.cremad.npz"
        with np.load(_verified(path, record["sha"]), allow_pickle=False) as f:
            z = f["logits"]
        if list(z.shape) != record["shape"] or not np.array_equal(z[:, 2], np.broadcast_to(z[:, 2, :1], z[:, 2].shape)):
            raise ValueError("Expected four identical empty histories")
        direct = z[:, 2, 0][:, [r.index for r in inventory.probes]]
        if not np.allclose(scores, direct, atol=5e-5, rtol=0) or not np.array_equal(codes, _codes(direct)):
            raise ValueError("Local projections or hard routes differ from held frozen logits")
    return codes


@dataclass(frozen=True, slots=True)
class Bank:
    inventory: data.Inventory
    views: np.ndarray
    prefix: np.ndarray
    code: np.ndarray

    def __post_init__(self):
        inv = self.inventory
        keys = set()
        indices = set()
        for records, values, allowed in (
            (inv.probes, self.views, data.HELD if inv.split == "cremad" else data.TRAIN_SCRIPTS),
            (inv.prefixes, self.prefix, data.PRIOR),
        ):
            if values.shape != (len(records), *SHAPE) or values.dtype != np.float32 or not np.isfinite(values).all():
                raise ValueError("Expected one genuine final five-view vector per recording")
            for r in records:
                if (
                    r.key in keys or type(r.index) is not int or r.index in indices or r.index < 0
                    or r.actor not in inv.actors
                    or r.script not in allowed or r.voice not in data.VOICES
                    or type(r.ticks) is not int or not 1 <= r.ticks <= 64
                ):
                    raise ValueError("Invalid, reused or leaking recording")
                keys.add(r.key)
                indices.add(r.index)
        if (
            inv.split not in ("development", "cremad") or len(inv.actors) != len(set(inv.actors))
            or not inv.probes or self.code.shape != (len(inv.probes),) or self.code.dtype != np.int8
            or not np.isin(self.code, (-1, 0, 1)).all()
            or any((a, s, voice) not in keys for a, s, _ in keys for voice in data.VOICES)
        ):
            raise ValueError("Incomplete matched bank")

    @property
    def ends(self):
        return np.asarray([r.end_sample for r in self.inventory.probes], np.int64)

    def cutoff(self, samples):
        ends = self.ends
        if (
            type(samples) is not np.ndarray or samples.dtype != np.int64 or samples.shape != ends.shape
            or (samples < 0).any() or (samples >= ends + 1280).any()
        ):
            raise ValueError("Clock outside the registered final tick")
        valid = samples >= ends
        return np.where(valid[:, None, None], self.views, np.float32(0)), valid

    def coverage(self):
        inv = self.inventory
        scripts = data.HELD if inv.split == "cremad" else data.TRAIN_SCRIPTS
        missing = sum(s not in data.PRIOR for _, s, _ in inv.absent)
        expected = 2 * len(inv.actors) * len(scripts)
        return {
            "actors": len(inv.actors),
            "actors_with_probes": len({r.actor for r in inv.probes}),
            "expected_probes": expected,
            "probes": len(inv.probes),
            "pairs_by_script": {
                s: sum(r.script == s for r in inv.probes) // 2
                for s in scripts
            },
            "missing_probe_clips": missing,
            "unpaired_probe_clips": expected - len(inv.probes) - missing,
            "prefix_pairs": len(inv.prefixes) // 2,
            "missing_prefix_clips": sum(s in data.PRIOR for _, s, _ in inv.absent),
            "complete_prefix_actors": len(self._prior_means()),
            "complete_ticks": int(self.ends.sum() // 1280),
            "hard_abstentions": int((self.code < 0).sum()),
        }

    def _prior_means(self):
        by_actor = defaultdict(list)
        for row, value in zip(self.inventory.prefixes, self.prefix, strict=True):
            by_actor[row.actor].append(value)
        return {k: np.mean(v, axis=0) for k, v in by_actor.items() if len(v) == len(data.PRIOR) * 2}

    def arm(self, name, *, training=None):
        probes = self.inventory.probes
        x, valid = self.cutoff(self.ends)
        if name == "absolute":
            return x, valid
        if name == "off":
            return np.zeros_like(x), np.zeros_like(valid)
        if name == "hard":
            value = np.zeros_like(x)
            available = self.code >= 0
            value[available, 0, 0] = (2 * self.code[available] - 1) * math.sqrt(math.prod(SHAPE))
            return value, available
        if name in ("constant", "neutral"):
            if training is None or training.inventory.split != "development" or (
                self.inventory.split == "cremad" and not set(training.inventory.actors).isdisjoint(self.inventory.actors)
            ):
                raise ValueError("Global baselines require a disjoint training bank")
            mask = [name == "constant" or r.voice == "NEU" for r in training.inventory.probes]
            x[:] = training.views[mask].mean(axis=0)
            return x, valid
        if name in ("exchange", "other_actor", "other_words"):
            index = {r.key: i for i, r in enumerate(probes)}
            pairs = (data.HELD,) if self.inventory.split == "cremad" else data.TRAIN
            counterpart = {pair[i]: pair[1 - i] for pair in pairs for i in range(2)}
            actors = {s: sorted({r.actor for r in probes if r.script == s}) for s in counterpart}
            for i, r in enumerate(probes):
                a, s, v = r.key
                if name == "exchange":
                    v = data.VOICES[1 - data.VOICES.index(v)]
                elif name == "other_words":
                    s = counterpart[s]
                elif len(actors[s]) > 1:
                    a = actors[s][(actors[s].index(a) + 1) % len(actors[s])]
                donor = index.get((a, s, v))
                if donor is None or donor == i:
                    valid[i] = False
                    x[i] = 0
                else:
                    x[i] = self.views[donor]
            return x, valid
        if name not in ("relative", "foreign_relative", "prior_only"):
            raise ValueError("Unknown acoustic intervention")
        means = self._prior_means()
        actors = sorted(means)
        for i, r in enumerate(probes):
            actor = r.actor
            if actor not in means or (name == "foreign_relative" and len(actors) < 2):
                valid[i] = False
                x[i] = 0
                continue
            if name == "foreign_relative":
                actor = actors[(actors.index(actor) + 1) % len(actors)]
            x[i] = means[actor] if name == "prior_only" else x[i] - means[actor]
        return x, valid


def load_bank(split: str) -> Bank:
    if split not in ("development", "cremad"):
        raise ValueError("Unknown feature bank")
    signature()
    prediction = committed(PLAN.with_name("wf_readout_predictions.json"))
    fit = committed(PLAN.with_name("wf_readout_fit.json"))
    plan = committed(PLAN.with_name("wf_readout_plan.json"))
    if (
        fit["models"]["gated"]["selected"] != 0 or plan["selection"]["exponents"][0] != 0
        or plan["selection"]["names"][2] != "empty" or tuple(plan["views"]["gated"]) != NAMES
    ):
        raise ValueError("Changed frozen gated readout")
    rows = _ordered(split, prediction)
    inv = data.inventory(rows, split)
    if len(inv.actors) != (59 if split == "development" else 18):
        raise ValueError("Actor population changed")
    source = committed(PLAN.with_name("wf_readout_inputs.json")) if split == "development" else prediction["sources"][split]
    bases = [
        _basis(POOL / "pca" / f"{name}.npz", fit["metadata"]["projection"][name], width)
        for name, width in zip(NAMES, WIDTHS, strict=True)
    ]
    x = _recover(rows, inv, source, bases)
    n = len(inv.probes)
    return Bank(inv, x[:n], x[n:], _hard(x[:n], inv, fit, prediction))


def local_join(bank: Bank, split: str):
    if (split == "train") != (bank.inventory.split == "development"):
        raise ValueError("Prompt and acoustic splits differ")
    examples = data.panel(split)
    lookup = {(x.block, x.history, x.side): i for i, x in enumerate(examples)}
    blocks = 1 + max(x.block for x in examples)
    histories = data.NO_RULE + int(split != "train")
    inv = bank.inventory
    actors = {a: i for i, a in enumerate(inv.actors)}
    slots = np.full((len(actors), blocks, histories, 2, 2), -1, np.int64)
    text, audio, alternate = [], [], []
    for i, x in enumerate(examples):
        for j, r in enumerate(inv.probes):
            if x.script == r.script:
                slots[actors[r.actor], x.block, x.history, x.side, data.VOICES.index(r.voice)] = len(text)
                text.append(i)
                audio.append(j)
                alternate.append(lookup[x.block, x.history, 1 - x.side])
    if not text or not np.array_equal(np.sort(slots[slots >= 0]), np.arange(len(text))):
        raise ValueError("Missing or repeated recording join")
    joined = {
        "text": np.asarray(text, np.int64), "audio": np.asarray(audio, np.int64),
        "words_swapped": np.asarray(alternate, np.int64), "slots": slots,
    }
    if split == "train":
        pairs = sorted({r.key[:2] for r in inv.probes}, key=lambda p: data.digest("exchange", p))
        flipped = set(pairs[:len(pairs) // 2])
        truth, shuffled = [], []
        for i, j in zip(text, audio, strict=True):
            r = inv.probes[j]
            target = examples[i].permission(r.voice)
            truth.append(target)
            shuffled.append(target ^ (examples[i].mode == "licensed" and r.key[:2] in flipped))
        if any(sum(y) * 2 != len(text) for y in (truth, shuffled)):
            raise ValueError("Unbalanced action labels")
        joined.update(target=np.asarray(truth, bool), shuffled=np.asarray(shuffled, bool))
    return joined


def validate(table, count):
    if set(table) != {"ids", "prior", "current"} or any(
        type(v) is not np.ndarray or v.shape != (count, WIDTH)
        or v.dtype != (np.int64 if k == "ids" else np.bool_)
        for k, v in table.items()
    ):
        raise ValueError("Only anonymous text and two boolean span masks are permitted")
    ids = table["ids"]
    sizes = (ids >= 0).sum(1)
    if (
        not count or ids.min() < -1 or ids.max() >= 248320 or sizes.min() == 0
        or len(np.unique(ids, axis=0)) != count
        or not np.array_equal(ids >= 0, np.arange(WIDTH) < sizes[:, None])
    ):
        raise ValueError("Invalid vocabulary, repeated prompt or nonterminal padding")
    end = np.full(count, -1)
    for role in ("prior", "current"):
        mask = table[role]
        lo = mask.argmax(1)
        hi = WIDTH - mask[:, ::-1].argmax(1)
        if (lo <= end).any() or (hi >= sizes).any() or not np.array_equal(mask.sum(1), hi - lo):
            raise ValueError("Invalid message boundaries or attention padding")
        end = hi
    return sizes


def pack(split, tokenizer, template):
    def encode(text):
        item = tokenizer.encode(text, add_special_tokens=False)
        if (
            not item.ids or any(type(t) is not int or not 0 <= t < 248320 for t in item.ids)
            or tokenizer.decode(item.ids, skip_special_tokens=False) != text
        ):
            raise ValueError("Invalid or lossy text encoding")
        return item

    for token, word, phrase in zip(TOKENS, ("Go", "Would"), ("Go ahead", "Would you"), strict=True):
        if encode(word).ids != [token] or encode(phrase).ids[0] != token:
            raise ValueError("Changed initial action vocabulary")
    prompts = data.blind(split)
    for prompt in prompts:
        if (
            prompt[0] != ("system", data.SYSTEM) or prompt[2] != ("assistant", "Okay.")
            or prompt[3][1] not in data.WORDS.values() or "[Private" in prompt[1][1]
            or chat.render(prompt) != template.render(
                messages=[{"role": role, "content": content} for role, content in prompt],
                add_generation_prompt=True, enable_thinking=False,
            )
        ):
            raise ValueError("Unregistered content or Qwen role template")
    table = grounded.pack(prompts, encode, WIDTH)
    if (table.pop("cue") != 2).any():
        raise ValueError("Unexpected private delivery tag")
    sizes = validate(table, data.COUNTS[split])
    return table, {
        "rows": len(sizes), "tokens": int(sizes.sum()), "longest": int(sizes.max()),
        "layout": {k: [list(v.shape), str(v.dtype)] for k, v in table.items()},
    }


def _encoder():
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    source = (chat.assets()[1] / "chat_template.jinja").read_text(encoding="utf-8")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    return chat.tokenizer(), env.from_string(source)


def prepare(split: str):
    signature()
    return pack(split, *_encoder())


def tables(build=False):
    if WORK.is_symlink() or INPUTS.is_symlink():
        raise ValueError("Redirected input location")
    proof = signature() | {"tables": {}}
    tokenizer, template = _encoder()
    for split in data.COUNTS:
        table, stats = pack(split, tokenizer, template)
        path = WORK / f"{split}.npz"
        proof["tables"][split] = stats | {"sha": chat.asset(path, table, build)}
    return proof


def frozen():
    proof = committed(INPUTS)
    if (
        WORK.is_symlink() or INPUTS.is_symlink()
        or {k: v for k, v in proof.items() if k != "tables"} != signature()
        or set(proof["tables"]) != set(data.COUNTS)
    ):
        raise ValueError("Unbound prompt receipt")
    for split, count in data.COUNTS.items():
        stats = proof["tables"][split]
        path = _verified(WORK / f"{split}.npz", stats["sha"])
        with np.load(path, allow_pickle=False) as f:
            if len(f.files) != 3:
                raise ValueError("Unexpected remote payload")
            sizes = validate(dict(f), count)
        if (stats["rows"], stats["tokens"], stats["longest"]) != (count, sizes.sum(), sizes.max()):
            raise ValueError("Changed text inventory")
    return proof


def main(argv=None):
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    if INPUTS.is_symlink() or (args.verify and not INPUTS.is_file()):
        raise ValueError("Missing or redirected prompt receipt")
    proof = tables(args.prepare and not INPUTS.exists())
    if args.prepare:
        write_once(INPUTS, proof)
    if INPUTS.read_bytes() != (json.dumps(proof, indent=2, allow_nan=False) + "\n").encode():
        raise ValueError("Changed text replay")
    print(digest(INPUTS), {name: row["longest"] for name, row in proof["tables"].items()})


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    main()
