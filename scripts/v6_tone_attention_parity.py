import argparse
import hashlib
import io
import json
import math
import subprocess
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from types import MappingProxyType

import numpy as np

from scripts import run_v6_tone_attention as job
from scripts import v6_tone_attention_report as report


ROWS = (0, 36, 72)
STOPS = (248046, 248044)
CAP = 192
VOCAB = 248320
MODEL = "e65b8cf77b76236bbe3b9e3c3e7c8826e849798ea4c46fff9d82e3a5d3cfdf6d"
ARMS = {
    "context": ("context", "context"),
    "shuffled": ("shuffled", "context"),
    "shared": ("shared", "shared"),
    "final_only": ("context", "final_only"),
    "zero": (None, "disabled"),
}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _read(path):
    if (
        not path.is_file()
        or path.resolve() != path.absolute()
        or not 0 < path.stat().st_size <= 4_000_000
    ):
        raise ValueError(f"Expected a regular local artifact at {path}")
    return path.read_bytes()


def _verified(path, digest):
    raw = _read(path)
    if _sha(raw) != digest:
        raise ValueError(f"Artifact digest mismatch for {path.name}")
    return raw


def _committed(path):
    raw = _read(path)
    if raw != subprocess.check_output(
        ["git", "show", "HEAD:" + path.as_posix()], stdin=subprocess.DEVNULL
    ):
        raise ValueError(f"Expected the committed {path.name}")
    return raw


@dataclass(frozen=True)
class _Authority:
    folder: Path
    predictions: str
    receipt: dict
    header: dict

    @property
    def outputs(self):
        return self.receipt["worker"]["outputs"]

    def identity(self, arm):
        return {
            "job": self.receipt["job"],
            "predictions": self.predictions,
            "arm": arm,
            "checkpoint": self.outputs[arm + ".pt"],
        }


def _authority():
    locked = _committed(job.PRED)
    receipt = json.loads(locked)
    folder = job.folder(receipt["job"])
    plan = _committed(job.PLAN)
    settings = job.extract(json.loads(plan))
    worker = receipt["worker"]
    header = json.loads(_verified(folder / "source.json", worker["source"]))
    if (
        json.loads(_read(folder / "complete.json")) != worker
        or worker["job"] != receipt["job"]
        or worker["study"] != job.STUDY
        or worker["model_sha"] != MODEL
        or worker["unchanged"] is not True
        or worker["validation"]["replay"] is not True
        or worker["transformers"] != job.VERSION
        or "T4" not in worker["device"]
        or receipt["plan"] != _sha(plan)
        or worker["plan"] != receipt["plan"]
        or header["design"] != receipt["plan"]
        or header["study"] != job.STUDY
        or header["experiment"] != settings
        or set(worker["outputs"]) != report.ARTIFACTS
        or set(worker["training"]) != set(job.MODELS)
        or {p.name for p in folder.iterdir()} != report.ARTIFACTS | {"complete.json", "source.json"}
        or any(p.is_symlink() or not p.is_file() for p in folder.iterdir())
    ):
        raise ValueError("Missing or inconsistent committed P40 provenance")
    return _Authority(folder, _sha(locked), receipt, header)


def _immutable(arrays):
    from inkling_duplex.tone_attention_apple import Layout, _snapshot

    values = _snapshot(arrays, Layout())
    return MappingProxyType(
        {k: np.frombuffer(x.tobytes(), dtype=np.float32).reshape(x.shape) for k, x in values.items()}
    )


def _checkpoint(auth, arm):
    name = arm + ".pt"
    raw = _verified(auth.folder / name, auth.outputs[name])
    import torch

    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    training = auth.receipt["worker"]["training"][arm]
    report.verify_state(state, arm, training, auth.header["experiment"]["training"]["seed"])
    return _immutable({k: v.detach().numpy() for k, v in state.items()})


def _binding(auth, arm):
    raw = json.dumps(auth.identity(arm), sort_keys=True, separators=(",", ":")).encode()
    return np.frombuffer(raw, np.uint8)


def _archive(raw):
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)):
            raise ValueError("Repeated NPZ fields")
        return {key: archive[key] for key in archive.files}


def load_state(arm="context", *, expected=None, archive=None, archive_sha=None):
    if arm not in job.MODELS or (archive is None) != (archive_sha is None):
        raise ValueError("Expected a trained P40 arm and an independent digest for any archive")
    auth = _authority()
    if expected is not None and auth.outputs[arm + ".pt"] != expected:
        raise ValueError("Wrong attention checkpoint")
    if archive is None:
        return _checkpoint(auth, arm)
    arrays = _archive(_verified(Path(archive), archive_sha))
    binding = arrays.pop("binding", None)
    if (
        binding is None
        or binding.dtype != np.uint8
        or not np.array_equal(binding, _binding(auth, arm))
    ):
        raise ValueError("Unmatched checkpoint export")
    return _immutable(arrays)


def export_state(arm, out):
    if arm not in job.MODELS:
        raise ValueError("Expected a trained P40 arm")
    auth = _authority()
    _destination(out, ".npz")
    params = _checkpoint(auth, arm)
    stream = io.BytesIO()
    np.savez(stream, binding=_binding(auth, arm), **params)
    raw = stream.getvalue()
    with Path(out).open("xb") as target:
        target.write(raw)
    digest = _sha(raw)
    restored = load_state(arm, archive=out, archive_sha=digest)
    if any(restored[key].tobytes() != value.tobytes() for key, value in params.items()):
        raise ValueError("NPZ conversion changed attention weights")
    return auth.identity(arm) | {"archive_sha": digest}


def _destination(out, suffix):
    path = Path(out)
    if (
        path.suffix != suffix
        or path.exists()
        or path.is_symlink()
        or path.resolve().is_relative_to((job.WORK / "runs").resolve())
    ):
        raise ValueError("Choose a new output path outside the sealed worker folders")


def _sequence(row, kind, stops, vocab):
    n = int((row >= 0).sum())
    if (
        row.dtype != np.int64
        or row.ndim != 1
        or n == 0
        or np.any(row[:n] < 0)
        or np.any(row[:n] >= vocab)
        or np.any(row[n:] != -1)
    ):
        raise ValueError("Expected a nonempty right-padded token sequence")
    tokens = row[:n].tolist()
    if kind == "prompt":
        from scripts.v6_tone_generate import _tokens

        return _tokens(tokens, vocab, prompt=True)
    if (
        any(token in stops for token in tokens[:-1])
        or (kind == "target" and (n < 2 or tokens[-1] != stops[0]))
        or (kind == "free" and n < len(row) and tokens[-1] not in stops)
    ):
        raise ValueError("Invalid stop position or padding")
    return tokens


def _canonical(order, targets, logp):
    n, codes, cap = targets.shape
    if (
        codes != 4
        or order.shape != (n, 4)
        or order.dtype != np.int64
        or not (np.sort(order, axis=1) == np.arange(4)).all()
        or any(x.shape != (n, 4, 4, cap) for x in logp.values())
    ):
        raise ValueError("Expected one hidden answer permutation per development prompt")
    answers = np.empty_like(targets)
    aligned = {arm: np.empty_like(values) for arm, values in logp.items()}
    for r, permutation in enumerate(order):
        answers[r, permutation] = targets[r]
        for arm, values in logp.items():
            aligned[arm][r][:, permutation] = values[r]
    return answers, aligned


@dataclass(frozen=True)
class _Panel:
    prompts: np.ndarray
    targets: np.ndarray
    teacher: dict
    generated: dict


def _panel(auth, baseline):
    saved = auth.receipt
    prior = _committed(baseline.job.PRED)
    inputs = _committed(baseline.data.INPUTS)
    if (
        _sha(prior) != saved["baseline"]
        or _sha(inputs) != json.loads(prior)["files"][str(baseline.data.INPUTS)]
        or saved["source"] != {str(p): _sha(_committed(p)) for p in report.SOURCES}
        or any(auth.header["files"][name] != _sha(_committed(p)) for name, p in job.EXTRA.items())
    ):
        raise ValueError("Changed T4 lineage or answer ordering authority")
    manifest = json.loads(inputs)
    dev = baseline.data.path("dev")
    local = baseline.data.path("local")
    digest = auth.header["files"][dev.name]
    if (
        digest != manifest["files"]["dev"]["sha"]
        or manifest["files"]["dev"]["file"] != dev.name
        or manifest["files"]["local"]["file"] != local.name
        or manifest["cap"] != CAP
        or tuple(manifest["stops"]) != STOPS
    ):
        raise ValueError("Development inputs differ from the authenticated run")
    batch = _archive(_verified(dev, digest))
    hidden = _archive(_verified(local, manifest["files"]["local"]["sha"]))
    prompts, targets = batch["prompts"], batch["targets"]
    if (
        set(batch) != {"prompts", "targets"}
        or set(hidden) != {"order", "components"}
        or prompts.ndim != 2
        or len(prompts) != 73
        or prompts.dtype != np.int64
        or targets.shape != (73, 4, CAP)
        or targets.dtype != np.int64
        or hidden["order"].shape != (73, 4)
        or hidden["components"].shape != (73,)
    ):
        raise ValueError("Unexpected P40 development panel")
    selected = list(ROWS)
    logp, generated = {}, {}
    tokens = 0
    for arm in ARMS:
        name = arm + ".npz"
        pack = _archive(_verified(auth.folder / name, auth.outputs[name]))
        kind = "zero" if arm == "zero" else "context"
        tokens += baseline.panel(pack, targets, kind, list(STOPS), VOCAB)
        logp[arm] = pack["token_logp"][selected]
        generated[arm] = pack["generated"][selected]
    report.proof(
        saved["worker"], saved["job"], auth.header, saved["worker"]["source"], MODEL, tokens
    )
    answers, scores = _canonical(hidden["order"][selected], targets[selected], logp)
    return _Panel(prompts[selected], answers, scores, generated)


def _logits(mx, turn, ids, vocab):
    logits = turn.advance(mx.array([ids], dtype=mx.int32))
    if logits.shape != (1, vocab) or logits.dtype != mx.float16:
        raise ValueError("Expected one FP16 row of native decoder logits")
    return logits[0]


def _teacher(mx, generator, code, prompt, answer):
    scores = np.empty(len(answer), dtype=np.float32)
    with generator.lease(code) as turn:
        ids = prompt
        for position, token in enumerate(answer):
            raw = _logits(mx, turn, ids, generator.vocab).astype(mx.float32)
            valid = mx.all(mx.isfinite(raw))
            shifted = raw - mx.max(raw)
            selected = shifted[token] - mx.logsumexp(shifted)
            mx.eval(valid, selected)
            if not valid.item() or not math.isfinite(selected.item()):
                raise FloatingPointError("Nonfinite teacher logits")
            scores[position] = selected.item()
            ids = [token]
    return scores


def _free(mx, generator, code, prompt, reference, stops, cap):
    emitted = []
    first = None
    with generator.lease(code) as turn:
        ids = prompt
        for position in range(cap):
            logits = _logits(mx, turn, ids, generator.vocab)
            choice = mx.argmax(logits, axis=-1)
            valid = mx.all(mx.isfinite(logits))
            mx.eval(choice, valid)
            if not valid.item():
                raise FloatingPointError("Nonfinite free logits")
            token = int(choice.item())
            if first is None and token != reference[position]:
                other = reference[position]
                margin = float(logits[token].item()) - float(logits[other].item())
                first = {
                    "position": position,
                    "apple_token_is_stop": token in stops,
                    "t4_token_is_stop": other in stops,
                    "apple_logit_chosen_minus_t4_choice": margin,
                }
            emitted.append(token)
            if token in stops:
                break
            ids = [token]
    return emitted, first


def _end(tokens, stops):
    return stops.index(tokens[-1]) if tokens[-1] in stops else None


def _free_summary(replays, stops):
    positions = sum(max(len(apple), len(t4)) for apple, t4, _ in replays)
    same = sum(sum(x == y for x, y in zip(a, b)) for a, b, _ in replays)
    return {
        "sequences": len(replays),
        "exact_sequences": sum(apple == t4 for apple, t4, _ in replays),
        "union_positions": positions,
        "equal_positions": same,
        "same_stop_or_cap": sum(_end(a, stops) == _end(b, stops) for a, b, _ in replays),
        "same_end_and_position": sum(
            _end(a, stops) == _end(b, stops) and len(a) == len(b) for a, b, _ in replays
        ),
        "apple_tokens": sum(len(a) for a, _, _ in replays),
        "t4_tokens": sum(len(b) for _, b, _ in replays),
        "first_divergences": [first for _, _, first in replays if first is not None],
    }


def _teacher_summary(rows, targets, apple, t4):
    valid = np.broadcast_to(targets[:, None] >= 0, t4.shape)
    if (
        apple.shape != t4.shape
        or not np.isfinite(apple).all()
        or not np.isfinite(t4).all()
        or np.any(apple[~valid] != 0)
        or np.any(t4[~valid] != 0)
    ):
        raise ValueError("Unaligned teacher probabilities")
    signed = apple[valid].astype(np.float64) - t4[valid]
    changed = np.flatnonzero(signed)
    indices = np.argwhere(valid)

    def location(index):
        r, code, answer, position = map(int, indices[index])
        return {
            "row": rows[r],
            "code": code,
            "answer": answer,
            "position": position,
            "is_stop": position + 1 == int((targets[r, answer] >= 0).sum()),
            "apple_minus_t4": float(signed[index]),
        }

    return {
        "tokens": len(signed),
        "exact_tokens": len(signed) - len(changed),
        "positive": int((signed > 0).sum()),
        "negative": int((signed < 0).sum()),
        "mean_apple_minus_t4": float(signed.mean()),
        "mean_abs": float(np.abs(signed).mean()),
        "max_abs": float(np.abs(signed).max()),
        "first_difference": location(changed[0]) if len(changed) else None,
        "largest_difference": location(np.abs(signed).argmax()) if len(changed) else None,
    }


def _directions(rows, targets, apple, t4, *, first_fork):
    pairs = []
    if not first_fork:
        lengths = (targets >= 0).sum(axis=-1)[:, None, :]
        apple = apple.sum(axis=-1, dtype=np.float64) / lengths
        t4 = t4.sum(axis=-1, dtype=np.float64) / lengths
    for r, row in enumerate(rows):
        for i, j in combinations(range(4), 2):
            if first_fork:
                unequal = np.flatnonzero(targets[r, i] != targets[r, j])
                if not len(unequal):
                    raise ValueError("Matched answers have no token fork")
                at = int(unequal[0])
                if min(targets[r, i, at], targets[r, j, at]) < 0:
                    raise ValueError("Unexpected padding at the first fork")
                local, remote = apple[r, :, :, at], t4[r, :, :, at]
            else:
                at = None
                local, remote = apple[r], t4[r]
            for own, other in ((i, j), (j, i)):
                a = float(local[own, own]) - float(local[own, other])
                b = float(remote[own, own]) - float(remote[own, other])
                pairs.append(
                    {
                        "row": row,
                        "code": own,
                        "other": other,
                        "position": at,
                        "apple": a,
                        "t4": b,
                        "same_sign": bool(np.sign(a) == np.sign(b)),
                    }
                )
    return {
        "directions": len(pairs),
        "same_raw_sign": sum(item["same_sign"] for item in pairs),
        "apple_positive": sum(item["apple"] > 0 for item in pairs),
        "t4_positive": sum(item["t4"] > 0 for item in pairs),
        "apple_ties": sum(item["apple"] == 0 for item in pairs),
        "t4_ties": sum(item["t4"] == 0 for item in pairs),
        "disagreements": [item for item in pairs if not item["same_sign"]],
    }


def _replay(mx, generator, rows, prompts, targets, t4, generated, stops):
    n = len(rows)
    cap = targets.shape[-1]
    if (
        len(prompts) != n
        or targets.shape != (n, 4, cap)
        or generated.shape != targets.shape
        or t4.shape != (n, 4, 4, cap)
        or t4.dtype != np.float32
    ):
        raise ValueError("Expected the complete four-by-four teacher and free panels")
    apple = np.zeros_like(t4)
    replays = []
    for r, row in enumerate(rows):
        prompt = _sequence(prompts[r], "prompt", stops, generator.vocab)
        answers = [_sequence(item, "target", stops, generator.vocab) for item in targets[r]]
        for code in range(4):
            for j, answer in enumerate(answers):
                apple[r, code, j, : len(answer)] = _teacher(mx, generator, code, prompt, answer)
            expected = _sequence(generated[r, code], "free", stops, generator.vocab)
            actual, first = _free(mx, generator, code, prompt, expected, stops, cap)
            if first is not None:
                first.update(
                    row=row,
                    code=code,
                    apple_length=len(actual),
                    t4_length=len(expected),
                    apple_stop=_end(actual, stops),
                    t4_stop=_end(expected, stops),
                )
            replays.append((actual, expected, first))
    return {
        "teacher": _teacher_summary(rows, targets, apple, t4),
        "first_fork": _directions(rows, targets, apple, t4, first_fork=True),
        "mean_logp_including_stop": _directions(rows, targets, apple, t4, first_fork=False),
        "free": _free_summary(replays, stops),
    }


def compare():
    from inkling_duplex.tone_attention_apple import AttentionGenerator, require_precision

    auth = _authority()
    paths = (
        Path("scripts/v6_tone_attention_parity.py"),
        Path("src/inkling_duplex/tone_attention_apple.py"),
        Path("src/inkling_duplex/apple_generation.py"),
    )
    pins = {str(p): _sha(_committed(p)) for p in paths}
    from scripts import v6_tone_report as baseline

    panel = _panel(auth, baseline)
    states = {name: _checkpoint(auth, name) for name in job.MODELS}
    from scripts import v6_reply_stream as stream

    plan = json.loads(_verified(job.PLAN, auth.receipt["plan"]))
    if (
        plan["backbone"] != stream.data.FROZEN
        or stream.data.qd.vocabulary_pins()["config.json"] != auth.header["tokenizer"]["config.json"]
    ):
        raise ValueError("Apple decoder does not match the sealed T4 backbone")
    results = {}
    with stream.lease("mlx"):
        require_precision()
        import mlx.core as mx

        decoder = stream.reply.load_decoder("mlx")
        for arm, (source, mode) in ARMS.items():
            state = states[source] if source is not None else None
            generator = AttentionGenerator(decoder, state, mode=mode)
            try:
                results[arm] = _replay(
                    mx,
                    generator,
                    ROWS,
                    panel.prompts,
                    panel.targets,
                    panel.teacher[arm],
                    panel.generated[arm],
                    STOPS,
                )
            finally:
                generator.invalidate()
                del generator
        del decoder
    return {
        "job": auth.receipt["job"],
        "predictions": auth.predictions,
        "source": pins,
        "rows": list(ROWS),
        "stops": list(STOPS),
        "cap": CAP,
        "mlx_tf32": False,
        "teacher_apple": "incremental",
        "teacher_t4": "full_sequence",
        "arms": results,
        "teacher_exact": all(
            a["teacher"]["exact_tokens"] == a["teacher"]["tokens"] for a in results.values()
        ),
        "free_exact": all(
            a["free"]["exact_sequences"] == a["free"]["sequences"] for a in results.values()
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--export", choices=job.MODELS)
    task.add_argument("--compare", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.export:
        print(json.dumps(export_state(args.export, args.out), sort_keys=True))
        return
    _destination(args.out, ".json")
    result = compare()
    with args.out.open("x") as target:
        target.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print("teacher_exact", result["teacher_exact"], "free_exact", result["free_exact"])


if __name__ == "__main__":
    main()
