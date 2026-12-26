from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

AXES = ("hesitation", "urgency")
VALID_CHOICES = ("A", "B", "tie", "unclear")


def unflip(value: str, flip: int) -> str:
    if value not in VALID_CHOICES:
        raise ValueError(f"Invalid choice: {value!r}")
    if flip and value in ("A", "B"):
        return "B" if value == "A" else "A"
    return value


def aggregate_shards(dataset_root: Path, pilot_path: Path | None, out_path: Path) -> dict:
    master = json.loads((dataset_root / "master_manifest.json").read_text())
    pairs_by_id = {p["pair_id"]: dict(p) for p in master["pairs"]}
    shards_dir = dataset_root / "shards"

    primary_labels: dict[str, dict[str, str]] = {}
    qc_reverse_labels: dict[str, dict[str, str]] = {}
    shard_audit: dict[str, dict] = {}

    for shard_name, secret_rows in sorted(master["shard_secret"].items()):
        pred_file = shards_dir / f"{shard_name}_pred.json"
        blind_file = shards_dir / f"{shard_name}_blind.json"
        if not pred_file.is_file():
            raise FileNotFoundError(f"Missing prediction shard: {pred_file}")
        pred_obj = json.loads(pred_file.read_text())
        pred_by_blind = {row["blind_id"]: row for row in pred_obj["items"]}
        blind_by_id = (
            {row["blind_id"]: row for row in json.loads(blind_file.read_text())}
            if blind_file.is_file()
            else {}
        )
        if len(pred_by_blind) != len(secret_rows):
            raise ValueError(
                f"{shard_name}: expected {len(secret_rows)} predictions, got {len(pred_by_blind)}"
            )
        raw_counts = {ax: Counter() for ax in AXES}
        for sec in secret_rows:
            bid = sec["blind_id"]
            if bid not in pred_by_blind:
                raise ValueError(f"{shard_name}: missing blind_id {bid}")
            row = pred_by_blind[bid]
            pid = sec["pair_id"]
            if bid in blind_by_id:
                wa_name = Path(blind_by_id[bid]["wav_a"]).name
                wb_name = Path(blind_by_id[bid]["wav_b"]).name
                if wa_name == f"{pid}_A.wav" and wb_name == f"{pid}_B.wav":
                    flip = 0
                elif wa_name == f"{pid}_B.wav" and wb_name == f"{pid}_A.wav":
                    flip = 1
                else:
                    raise ValueError(f"WAV mismatch for {bid} ({pid}): {wa_name}, {wb_name}")
            else:
                flip = int(sec["flip"])
            unflipped = {}
            for ax in AXES:
                v = row[ax]
                raw_counts[ax][v] += 1
                unflipped[ax] = unflip(v, flip)
            if sec["is_qc_reverse"]:
                qc_reverse_labels[pid] = unflipped
            else:
                primary_labels[pid] = unflipped

        side_bias = {}
        for ax in AXES:
            ab = raw_counts[ax]["A"] + raw_counts[ax]["B"]
            side_bias[ax] = round(max(raw_counts[ax]["A"], raw_counts[ax]["B"]) / max(1, ab), 4)
        shard_audit[shard_name] = {
            "n": len(secret_rows),
            "raw_counts": {ax: dict(raw_counts[ax]) for ax in AXES},
            "max_ab_share": side_bias,
            "flagged_side_bias": any(v > 0.72 and (raw_counts[ax]["A"] + raw_counts[ax]["B"]) >= 20 for ax, v in side_bias.items()),
        }

    if len(primary_labels) != len(pairs_by_id):
        raise ValueError(f"Expected {len(pairs_by_id)} primary labels, got {len(primary_labels)}")

    qc_metrics: dict[str, dict] = {}
    for ax in AXES:
        orig_all, rev_all = [], []
        orig_ab, rev_ab = [], []
        for pid, rev_row in sorted(qc_reverse_labels.items()):
            o = primary_labels[pid][ax]
            r = rev_row[ax]
            orig_all.append(o)
            rev_all.append(r)
            if o in ("A", "B") and r in ("A", "B"):
                orig_ab.append(o)
                rev_ab.append(r)
        exact = sum(a == b for a, b in zip(orig_all, rev_all, strict=True))
        dir_ok = sum(a == b for a, b in zip(orig_ab, rev_ab, strict=True))
        kappa_all = float(cohen_kappa_score(orig_all, rev_all)) if len(set(orig_all + rev_all)) > 1 else 1.0
        kappa_ab = float(cohen_kappa_score(orig_ab, rev_ab)) if len(set(orig_ab + rev_ab)) > 1 else 1.0
        qc_metrics[ax] = {
            "n_qc_pairs": len(orig_all),
            "exact_match": exact,
            "exact_rate": round(exact / max(1, len(orig_all)), 4),
            "both_decisive_n": len(orig_ab),
            "direction_agree": dir_ok,
            "direction_rate": round(dir_ok / max(1, len(orig_ab)), 4),
            "cohen_kappa_4way": round(kappa_all, 4),
            "cohen_kappa_ab": round(kappa_ab, 4),
        }

    records: list[dict] = []
    for p in master["pairs"]:
        pid = p["pair_id"]
        rec = dict(p)
        rec["source_batch"] = "astra_scaled_v1"
        rec["hesitation"] = primary_labels[pid]["hesitation"]
        rec["urgency"] = primary_labels[pid]["urgency"]
        if pid in qc_reverse_labels:
            rec["cross_session_reverse"] = qc_reverse_labels[pid]
        records.append(rec)

    pilot_added = 0
    if pilot_path is not None and pilot_path.is_file():
        pilot = json.loads(pilot_path.read_text())
        for row in pilot["pairs"]:
            records.append(
                {
                    "pair_id": f"pilot_{row['pair']:03d}",
                    "corpus": "ami",
                    "split": "train",
                    "meeting": row["meeting"],
                    "speaker": row["speaker"],
                    "timeline_key": f"ami:{row['meeting']}:{row['speaker']}",
                    "spans": row["spans"],
                    "turn_indices": None,
                    "texts": None,
                    "source_batch": "astra_ami_pilot",
                    "hesitation": row["hesitation"],
                    "urgency": row["urgency"],
                }
            )
            pilot_added += 1

    summary_by_split: dict[str, dict] = {}
    grouped = defaultdict(list)
    for r in records:
        grouped[f"{r['corpus']}_{r['split']}"].append(r)
    for key, rows in sorted(grouped.items()):
        summary_by_split[key] = {
            "n_pairs": len(rows),
            "n_speakers": len({r["speaker"] for r in rows}),
            "hesitation": dict(Counter(r["hesitation"] for r in rows)),
            "urgency": dict(Counter(r["urgency"] for r in rows)),
        }

    report = {
        "dataset_key": master["dataset_key"],
        "model": "gpt-6.3-astra",
        "label_type": "audio_pseudo_label",
        "human_votes": 0,
        "n_scaled_pairs": len(master["pairs"]),
        "n_pilot_pairs_merged": pilot_added,
        "n_total_pairs": len(records),
        "cross_session_reverse_qc": qc_metrics,
        "shard_audit": shard_audit,
        "summary_by_split": summary_by_split,
        "pairs": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "pairs"}, indent=2))
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=Path("out/ranking_dataset"))
    p.add_argument("--pilot", type=Path, default=Path("experiments/ranking/astra_ami_pilot.json"))
    p.add_argument("--out", type=Path, default=Path("experiments/ranking/astra_ami_sbc_rankings.json"))
    args = p.parse_args()
    aggregate_shards(args.dataset, args.pilot, args.out)


if __name__ == "__main__":
    main()
