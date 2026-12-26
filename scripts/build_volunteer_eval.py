from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from adaptive_s2s.causal_prosody import DEFAULT_CAUSAL_MODEL, RANKING_AXES, V4_CAUSAL_MODEL, load_causal_student

HTML_TEMPLATE = Path(__file__).with_name("volunteer.html").read_text()


def build_kit(dataset_root: Path, out_dir: Path, n_ami: int = 30, n_sbc: int = 30, seed: int = 101) -> dict:
    master = json.loads((dataset_root / "master_manifest.json").read_text())
    rng = random.Random(seed)
    clips_dir = dataset_root / "clips"

    ami_test = [p for p in master["pairs"] if p["corpus"] == "ami" and p["split"] == "test"]
    sbc_test = [p for p in master["pairs"] if p["corpus"] == "sbc" and p["split"] == "test"]

    def _round_robin(pool: list[dict], k: int) -> list[dict]:
        by_spk: dict[str, list[dict]] = defaultdict(list)
        for p in pool:
            by_spk[p["speaker"]].append(p)
        for v in by_spk.values():
            rng.shuffle(v)
        spks = sorted(by_spk.keys())
        rng.shuffle(spks)
        chosen = []
        while len(chosen) < k and any(by_spk.values()):
            for s in spks:
                if by_spk[s]:
                    chosen.append(by_spk[s].pop())
                    if len(chosen) >= k:
                        break
        return chosen

    selected = _round_robin(ami_test, n_ami) + _round_robin(sbc_test, n_sbc)
    rng.shuffle(selected)

    sounds = []
    for p in selected:
        b_a = base64.b64encode((clips_dir / f"{p['pair_id']}_A.wav").read_bytes()).decode()
        b_b = base64.b64encode((clips_dir / f"{p['pair_id']}_B.wav").read_bytes()).decode()
        sounds.append([b_a, b_b])

    out_dir.mkdir(parents=True, exist_ok=True)
    tasks: dict[str, dict] = {}
    batch_size = 20
    n_batches = (len(selected) + batch_size - 1) // batch_size
    for axis in RANKING_AXES:
        for b in range(n_batches):
            ids = list(range(b * batch_size, min(len(selected), (b + 1) * batch_size)))
            rows = [(i, rng.randrange(2)) for i in ids]
            rng.shuffle(rows)
            repeats = [(i, 1 - flip) for i, flip in rng.sample(rows[: min(10, len(rows))], min(2, len(rows)))]
            for r in repeats:
                rows.insert(rng.randint(max(1, len(rows) - 6), len(rows)), r)
            task_name = f"volunteer_{axis}_part{b + 1}"
            tasks[task_name] = {"axis": axis, "rows": rows}

    key = hashlib.sha256(json.dumps([selected, tasks], sort_keys=True).encode()).hexdigest()[:16]
    manifest = {
        "key": key,
        "split": "test",
        "n_pairs": len(selected),
        "n_ami_test": sum(1 for p in selected if p["corpus"] == "ami"),
        "n_sbc_test": sum(1 for p in selected if p["corpus"] == "sbc"),
        "n_unique_speakers": len({(p["corpus"], p["speaker"]) for p in selected}),
        "pairs": selected,
        "tasks": tasks,
    }
    (out_dir / "key.json").write_text(json.dumps(manifest, indent=2))
    for task_name, spec in tasks.items():
        rows = spec["rows"]
        data = {
            "key": key,
            "task": task_name,
            "sessions": list(tasks),
            "axis": spec["axis"],
            "clips": [[sounds[i][f], sounds[i][1 - f]] for i, f in rows],
        }
        (out_dir / f"{task_name}.html").write_text(HTML_TEMPLATE.replace("TASK_DATA", json.dumps(data)))

    print(
        f"[volunteer kit] key={key} pairs={len(selected)} "
        f"(ami={manifest['n_ami_test']}, sbc={manifest['n_sbc_test']}, speakers={manifest['n_unique_speakers']}) "
        f"html_sessions={len(tasks)} -> {out_dir}",
        flush=True,
    )
    return manifest


def pilot_audio(root: Path, span: list) -> str:
    meeting, _, start, end = span
    path = root / "sbc/audio" / f"{meeting}.wav" if meeting.startswith("SBC") else root / "audio" / f"{meeting}.Mix-Headset.wav"
    with sf.SoundFile(path) as source:
        rate = source.samplerate
        source.seek(round(start * rate))
        frames = round(end * rate) - source.tell()
        x = source.read(frames, dtype="float32")
    if len(x) != frames or x.ndim != 1 or frames < rate // 2 or not np.isfinite(x).all() or np.max(np.abs(x)) < 0.001:
        raise ValueError(f"Invalid pilot cut {span}")
    x *= min(0.92 / np.max(np.abs(x)), 0.06 / np.sqrt(np.mean(x * x)))
    fade = np.linspace(0, 1, rate // 200)
    x[:len(fade)] *= fade
    x[-len(fade):] *= fade[::-1]
    dest = io.BytesIO()
    sf.write(dest, x, rate, format="WAV", subtype="PCM_16")
    return base64.b64encode(dest.getvalue()).decode()


def build_pilot(root: Path, out: Path, original: Path, seed: int = 101) -> dict:
    plan = json.loads(Path(__file__).with_name("listening_pilot.json").read_text())
    previous = json.loads((original / "key.json").read_text())
    occupied = defaultdict(list)
    for pair in previous["pairs"]:
        occupied[pair["meeting"]].extend(pair["spans"])
    held_out = {}
    for corpus in (root, root / "sbc"):
        for row in json.loads((corpus / "manifest.json").read_text()):
            if row["split"] == "test":
                held_out[row["meeting"]] = corpus
    intervals = defaultdict(list)
    meetings = {span[0] for task in plan.values() for pair in [task["practice"], *task["pairs"]] for span in pair}
    for meeting in meetings:
        if meeting not in held_out:
            raise ValueError(f"Meeting outside the held-out split: {meeting}")
        path = held_out[meeting] / f"{meeting}.jsonl"
        for line in path.read_text().splitlines():
            event = json.loads(line)
            if meeting.startswith("SBC"):
                speaker = f"{meeting}_s{event['speaker']}"
                start, end = event["start"], event["end"]
            else:
                start, end, _, speaker, _ = event
            intervals[meeting, speaker].append((start, end))
    rng = random.Random(seed)
    tasks, pairs, sounds, practice = {}, [], [], {}
    for axis in RANKING_AXES:
        task = f"pilot_{axis}_part1"
        n = len(plan[axis]["pairs"])
        flips = [0, 1] * (n // 2)
        if n % 2:
            flips.append(rng.randrange(2))
        rng.shuffle(flips)
        rows = []
        for index, cuts in enumerate([plan[axis]["practice"], *plan[axis]["pairs"]]):
            if len(cuts) != 2 or cuts[0][1] != cuts[1][1]:
                raise ValueError("Each pilot pair must contain two cuts of one speaker")
            for meeting, speaker, start, end in cuts:
                if not 0 <= start < end or not any(start < b and a < end for a, b in intervals[meeting, speaker]):
                    raise ValueError(f"Invalid held-out segment {meeting} {speaker}")
                if any(start < b and a < end for a, b in occupied[meeting]):
                    raise ValueError(f"Reused audio in {meeting} at {start}")
                occupied[meeting].append((start, end))
            audio = [pilot_audio(root, cut) for cut in cuts]
            if index == 0:
                practice[task] = audio
                continue
            rows.append((len(pairs), flips.pop()))
            pairs.append({"pair_id": f"{axis}_{index}", "cuts": cuts})
            sounds.append(audio)
        rng.shuffle(rows)
        tasks[task] = {"axis": axis, "rows": rows}
    key = hashlib.sha256(json.dumps([plan, tasks], sort_keys=True).encode()).hexdigest()[:16]
    manifest = {"key": key, "study": "audibility_pilot", "split": "test", "pairs": pairs, "tasks": tasks}
    out.mkdir(parents=True, exist_ok=True)
    if (out / "key.json").exists() and json.loads((out / "key.json").read_text())["key"] != key:
        raise ValueError("Choose a separate folder for a different listening key")
    (out / "key.json").write_text(json.dumps(manifest, indent=2))
    for name, spec in tasks.items():
        data = {
            "key": key, "task": name, "axis": spec["axis"], "sessions": list(tasks),
            "clips": [[sounds[i][f], sounds[i][1 - f]] for i, f in spec["rows"]],
            "practice": practice[name],
        }
        (out / f"{name}.html").write_text(HTML_TEMPLATE.replace("TASK_DATA", json.dumps(data)))
    print(f"Listening pilot {key}, {len(pairs)} pairs in {out}")
    return manifest


def score_rank_export(directory, reference, axis, votes):
    meta = json.loads((directory / "test.json").read_text())
    if meta["phase"] != "test" or meta["v5"] != hashlib.sha256(reference.read_bytes()).hexdigest():
        raise ValueError("The ranking comparison requires test scores from the same v5 checkpoint")
    result = {}
    with np.load(directory / "test.npz") as scores:
        ids = scores["ids"].tolist()
        index = {pid: i for i, pid in enumerate(ids)}
        if len(index) != len(ids) or not votes.keys() <= index.keys():
            raise ValueError("Missing or repeated human pairs in the ranking export")
        take = [index[pid] for pid in votes]
        margins = np.array([v[1] for v in votes.values()])
        if not np.allclose(scores[f"{axis}_v5"][take], margins, atol=0.0002, rtol=1e-5):
            raise ValueError("Mismatched baseline margins on the human pairs")
        targets = np.array([1 if v[0] == "A" else -1 for v in votes.values()])
        for name in meta["models"]:
            for model in (name, f"{name}_mixed"):
                diff = scores[f"{axis}_{model}"]
                if diff.shape != (len(ids),) or not np.isfinite(diff).all() or model not in meta[axis]["models"]:
                    raise ValueError(f"Invalid rank export for {model}")
                result[model] = round(float(np.mean((np.sign(diff[take]) * targets + 1) / 2)), 4)
    return result


def score_volunteer_responses(
    kit_dir: Path,
    responses_dir: Path,
    v5_ckpt: Path,
    v4_ckpt: Path,
    cache_path: Path,
    astra_rankings_path: Path | None,
    rank_run: Path | None = None,
) -> dict:
    manifest = json.loads((kit_dir / "key.json").read_text())
    files = sorted(responses_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No volunteer JSON responses found in {responses_dir}")

    pilot = manifest.get("study") == "audibility_pilot"
    votes = defaultdict(Counter)
    quality = {}
    for fp in files:
        sub = json.loads(fp.read_text())
        task = sub["task"]
        if sub["key"] != manifest["key"] or task not in manifest["tasks"]:
            raise ValueError(f"Mismatched submission: {fp}")
        spec = manifest["tasks"][task]
        rows = spec["rows"]
        answers = sub["answers"]
        if (
            not isinstance(answers, list)
            or sub.get("axis", spec["axis"]) != spec["axis"]
            or any(v not in ("A", "B", "tie", "unclear") for v in answers)
        ):
            raise ValueError(f"Invalid votes in {fp}")
        if len(answers) != len(rows):
            raise ValueError(f"Wrong answer count in {fp}")
        if pilot:
            absent = sub.get("neither", [])
            if not isinstance(absent, list) or any(
                type(i) is not int or not 0 <= i < len(rows) or answers[i] != "tie" for i in absent
            ):
                raise ValueError(f"Invalid neither votes in {fp}")
            for i in absent:
                answers[i] = "neither"
        first = {}
        repeats = []
        for (i, flip), v in zip(rows, answers, strict=True):
            ans = ("B" if v == "A" else "A") if flip and v in ("A", "B") else v
            if i in first:
                repeats.append(ans == first[i])
            else:
                first[i] = ans
        ab_max = max(Counter(answers)["A"], Counter(answers)["B"])
        flagged = (len(repeats) > 0 and sum(repeats) < len(repeats)) or (not pilot and ab_max > 0.8 * len(rows))
        quality[fp.name] = {"task": task, "repeat_matches": sum(repeats), "repeat_total": len(repeats), "flagged": flagged}
        if not flagged:
            for i, v in first.items():
                votes[(spec["axis"], manifest["pairs"][i]["pair_id"])][v] += 1

    human_labels = {}
    for (axis, pid), counts in votes.items():
        winner, top_n = counts.most_common(1)[0]
        total = sum(counts.values())
        if winner in ("A", "B") and top_n / max(1, total) >= 0.66:
            human_labels[(axis, pid)] = winner

    summary = {"quality": quality, "human_decisive_counts": {}, "eval": {}}
    if pilot:
        summary["study"] = manifest["study"]
        summary["audibility"] = {}
        for axis in RANKING_AXES:
            counts = sum((v for (a, _), v in votes.items() if a == axis), Counter())
            summary["audibility"][axis] = {
                "clear_preference": counts["A"] + counts["B"],
                "neither": counts["neither"],
                "both_similar": counts["tie"],
                "unclear": counts["unclear"],
            }
            summary["human_decisive_counts"][axis] = sum(1 for a, _ in human_labels if a == axis)
        (kit_dir / "human_eval_report.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        return summary

    cache = torch.load(cache_path, weights_only=False, map_location="cpu")
    if cache["v4_fingerprint"] != hashlib.sha256(v4_ckpt.read_bytes()).hexdigest():
        raise ValueError("The cached features do not match the requested v4 checkpoint")
    rec_by_id = {r["pair_id"]: r for r in cache["records"]}
    v5_model, _, _ = load_causal_student(v5_ckpt)
    v5_model.eval()

    astra_by_id = {}
    if astra_rankings_path is not None and astra_rankings_path.is_file():
        astra_by_id = {r["pair_id"]: r for r in json.loads(astra_rankings_path.read_text())["pairs"]}

    for k, axis in enumerate(RANKING_AXES):
        pids = [p["pair_id"] for p in manifest["pairs"] if (axis, p["pair_id"]) in human_labels and p["pair_id"] in rec_by_id]
        summary["human_decisive_counts"][axis] = len(pids)
        if not pids:
            continue
        matched = {}
        v5_ok = v4_ok = astra_ok = astra_n = 0.0
        for pid in pids:
            r = rec_by_id[pid]
            hl = human_labels[(axis, pid)]
            with torch.inference_mode():
                pa = v5_model.predict_ranking_turn(
                    r["a"]["h"].astype(np.float32)[r["a"]["mask"]],
                    r["a"]["summary"],
                    r["a"]["h_base"],
                    r["a"]["u_base"],
                    r["a"]["has_hist"],
                )
                pb = v5_model.predict_ranking_turn(
                    r["b"]["h"].astype(np.float32)[r["b"]["mask"]],
                    r["b"]["summary"],
                    r["b"]["h_base"],
                    r["b"]["u_base"],
                    r["b"]["has_hist"],
                )
            key_l = f"{axis}_logit"
            d5 = pa[key_l] - pb[key_l]
            matched[pid] = (hl, d5)
            d4 = (r["a"]["v4_hes_hist"] - r["b"]["v4_hes_hist"]) if k == 0 else (r["a"]["v4_act_hist"] - r["b"]["v4_act_hist"])
            v5_ok += 1.0 if ((d5 > 0 and hl == "A") or (d5 < 0 and hl == "B")) else (0.5 if d5 == 0 else 0.0)
            v4_ok += 1.0 if ((d4 > 0 and hl == "A") or (d4 < 0 and hl == "B")) else (0.5 if d4 == 0 else 0.0)
            if pid in astra_by_id and astra_by_id[pid][axis] in ("A", "B"):
                astra_n += 1.0
                if astra_by_id[pid][axis] == hl:
                    astra_ok += 1.0
        summary["eval"][axis] = {
            "n_human": len(pids),
            "v5_acc": round(v5_ok / len(pids), 4),
            "v4_acc": round(v4_ok / len(pids), 4),
            "astra_teacher_acc_on_decisive": round(astra_ok / astra_n, 4) if astra_n else None,
            "astra_decisive_n": int(astra_n),
        }
        if rank_run is not None:
            summary["eval"][axis]["paired_accuracy"] = score_rank_export(rank_run, v5_ckpt, axis, matched)
    (kit_dir / "human_eval_report.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--dataset", type=Path, default=Path("out/ranking_dataset"))
    b.add_argument("--out", type=Path, default=Path("out/volunteer_eval"))
    b.add_argument("--n-ami", type=int, default=30)
    b.add_argument("--n-sbc", type=int, default=30)
    b.add_argument("--seed", type=int, default=101)

    pilot = sub.add_parser("pilot")
    pilot.add_argument("--root", type=Path, default=Path("data/conversation"))
    pilot.add_argument("--original", type=Path, default=Path("out/volunteer_eval"))
    pilot.add_argument("--out", type=Path, default=Path("out/listening_pilot"))

    s = sub.add_parser("score")
    s.add_argument("--kit", type=Path, default=Path("out/volunteer_eval"))
    s.add_argument("--responses", type=Path, required=True)
    s.add_argument("--v5", type=Path, default=DEFAULT_CAUSAL_MODEL)
    s.add_argument("--v4", type=Path, default=V4_CAUSAL_MODEL)
    s.add_argument("--cache", type=Path, default=Path("out/ranking_dataset/v4_features_cache_v3.pt"))
    s.add_argument("--rank-run", type=Path)
    s.add_argument("--astra", type=Path, default=Path("experiments/ranking/astra_ami_sbc_rankings.json"))
    args = p.parse_args()
    if args.cmd == "pilot":
        build_pilot(args.root, args.out, args.original)
    elif args.cmd == "build":
        build_kit(args.dataset, args.out, args.n_ami, args.n_sbc, args.seed)
    else:
        score_volunteer_responses(args.kit, args.responses, args.v5, args.v4, args.cache, args.astra, args.rank_run)


if __name__ == "__main__":
    main()
