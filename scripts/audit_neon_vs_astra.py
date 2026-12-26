from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

AXES = ("hesitation", "urgency")


def unflip(value: str, flip: int) -> str:
    if flip and value in ("A", "B"):
        return "B" if value == "A" else "A"
    return value


def audit(neon_dir: Path, astra_path: Path, out_path: Path) -> dict:
    secret = json.loads((neon_dir / "hidden_audit_key.json").read_text())
    astra = json.loads(astra_path.read_text())
    astra_by_id = {p["pair_id"]: p for p in astra["pairs"]}

    neon_by_id = {}
    for reel_name, rows in sorted(secret.items()):
        pred_file = neon_dir / f"{reel_name}_pred.json"
        if not pred_file.is_file():
            raise FileNotFoundError(f"Missing Neon audit file: {pred_file}")
        pred = json.loads(pred_file.read_text())
        by_idx = {int(r["local_index"]): r for r in pred["items"]}
        for row in rows:
            idx = int(row["local_index"])
            p = by_idx[idx]
            flip = int(row.get("effective_flip", 1 - int(row["flip"])))
            neon_by_id[row["pair_id"]] = {
                "hesitation": unflip(p["hesitation"], flip),
                "urgency": unflip(p["urgency"], flip),
            }

    results = {"n_pairs": len(neon_by_id), "overall": {}, "by_corpus": {}}
    for scope, filt in [("overall", None), ("ami_test", "ami"), ("sbc_test", "sbc")]:
        pids = [
            pid
            for pid in sorted(neon_by_id.keys())
            if pid in astra_by_id and (filt is None or astra_by_id[pid]["corpus"] == filt)
        ]
        block = {}
        for ax in AXES:
            na = [astra_by_id[pid][ax] for pid in pids]
            nn = [neon_by_id[pid][ax] for pid in pids]
            exact = sum(a == b for a, b in zip(na, nn, strict=True))
            ab_pairs = [(a, b) for a, b in zip(na, nn, strict=True) if a in ("A", "B") and b in ("A", "B")]
            ab_ok = sum(a == b for a, b in ab_pairs)
            kappa_4 = float(cohen_kappa_score(na, nn)) if len(set(na + nn)) > 1 else 1.0
            kappa_ab = (
                float(cohen_kappa_score([x[0] for x in ab_pairs], [x[1] for x in ab_pairs]))
                if len(ab_pairs) >= 2 and len({x[0] for x in ab_pairs} | {x[1] for x in ab_pairs}) > 1
                else None
            )
            block[ax] = {
                "n": len(pids),
                "exact_match": exact,
                "exact_rate": round(exact / max(1, len(pids)), 4),
                "both_decisive_n": len(ab_pairs),
                "direction_agree": ab_ok,
                "direction_rate": round(ab_ok / max(1, len(ab_pairs)), 4) if ab_pairs else None,
                "cohen_kappa_4way": round(kappa_4, 4),
                "cohen_kappa_ab": None if kappa_ab is None else round(kappa_ab, 4),
                "astra_dist": dict(Counter(na)),
                "neon_dist": dict(Counter(nn)),
            }
        if scope == "overall":
            results["overall"] = block
        else:
            results["by_corpus"][scope] = block

    results["pairs"] = [
        {
            "pair_id": pid,
            "corpus": astra_by_id[pid]["corpus"],
            "speaker": astra_by_id[pid]["speaker"],
            "astra": {ax: astra_by_id[pid][ax] for ax in AXES},
            "neon": neon_by_id[pid],
        }
        for pid in sorted(neon_by_id.keys())
        if pid in astra_by_id
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(json.dumps({k: v for k, v in results.items() if k != "pairs"}, indent=2))
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--neon-dir", type=Path, default=Path("out/neon_audit"))
    p.add_argument("--astra", type=Path, default=Path("experiments/ranking/astra_ami_sbc_rankings.json"))
    p.add_argument("--out", type=Path, default=Path("experiments/ranking/cross_teacher_audit_test60.json"))
    args = p.parse_args()
    audit(args.neon_dir, args.astra, args.out)


if __name__ == "__main__":
    main()
