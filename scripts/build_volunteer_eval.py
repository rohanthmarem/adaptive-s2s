from __future__ import annotations

import argparse
import base64
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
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


def score_volunteer_responses(
    kit_dir: Path,
    responses_dir: Path,
    v5_ckpt: Path,
    v4_ckpt: Path,
    cache_path: Path,
    astra_rankings_path: Path | None,
) -> dict:
    manifest = json.loads((kit_dir / "key.json").read_text())
    files = sorted(responses_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No volunteer JSON responses found in {responses_dir}")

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
        first = {}
        repeats = []
        for (i, flip), v in zip(rows, answers, strict=True):
            ans = ("B" if v == "A" else "A") if flip and v in ("A", "B") else v
            if i in first:
                repeats.append(ans == first[i])
            else:
                first[i] = ans
        ab_max = max(Counter(answers)["A"], Counter(answers)["B"])
        flagged = (len(repeats) > 0 and sum(repeats) < len(repeats)) or ab_max > 0.8 * len(rows)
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

    cache = torch.load(cache_path, weights_only=False, map_location="cpu")
    if cache["v4_fingerprint"] != hashlib.sha256(v4_ckpt.read_bytes()).hexdigest():
        raise ValueError("The cached features do not match the requested v4 checkpoint")
    rec_by_id = {r["pair_id"]: r for r in cache["records"]}
    v5_model, _, _ = load_causal_student(v5_ckpt)
    v5_model.eval()

    astra_by_id = {}
    if astra_rankings_path is not None and astra_rankings_path.is_file():
        astra_by_id = {r["pair_id"]: r for r in json.loads(astra_rankings_path.read_text())["pairs"]}

    summary = {"quality": quality, "human_decisive_counts": {}, "eval": {}}
    for k, axis in enumerate(RANKING_AXES):
        pids = [p["pair_id"] for p in manifest["pairs"] if (axis, p["pair_id"]) in human_labels and p["pair_id"] in rec_by_id]
        summary["human_decisive_counts"][axis] = len(pids)
        if not pids:
            continue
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

    s = sub.add_parser("score")
    s.add_argument("--kit", type=Path, default=Path("out/volunteer_eval"))
    s.add_argument("--responses", type=Path, required=True)
    s.add_argument("--v5", type=Path, default=DEFAULT_CAUSAL_MODEL)
    s.add_argument("--v4", type=Path, default=V4_CAUSAL_MODEL)
    s.add_argument("--cache", type=Path, default=Path("out/ranking_dataset/v4_features_cache_v3.pt"))
    s.add_argument("--astra", type=Path, default=Path("experiments/ranking/astra_ami_sbc_rankings.json"))
    args = p.parse_args()
    if args.cmd == "build":
        build_kit(args.dataset, args.out, args.n_ami, args.n_sbc, args.seed)
    else:
        score_volunteer_responses(args.kit, args.responses, args.v5, args.v4, args.cache, args.astra)


if __name__ == "__main__":
    main()
