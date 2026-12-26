from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from synthesis_focus_study import ARMS, OUT, RESULTS, clip_id, draws, frozen


def export_rows(plan, records, signals):
    hashes = {s["id"]: s["pcm_sha256"] for s in signals}
    if len(hashes) != len(signals) or len(signals) != len(plan) * len(ARMS):
        raise ValueError("Incomplete or duplicated clip manifest")
    for i, (row, record) in enumerate(zip(plan, records, strict=True), 1):
        if row["pair"] != record["pair"] or set(record["variants"]) != set(ARMS):
            raise ValueError("Changed draw order or arms")
        for arm in ARMS:
            clip = record["variants"][arm]
            asr = clip["asr"]
            key = clip_id(row, arm)
            if key not in hashes:
                raise ValueError("Missing clip in manifest")
            yield dict(
                draw=i, pair=row["pair"], suite=row["suite"], voice=row["voice"], speed=row["speed"],
                arm=arm, clip_id=key, pcm_sha256=hashes[key], exact_neutral=record["exact"], mapped=record["mapped"],
                status=clip["status"], words=asr["words"], errors=asr["errors"],
                matched_a=asr["matched"]["a"], matched_b=asr["matched"]["b"],
                score_a=asr["scores"]["a"], score_b=asr["scores"]["b"],
                original_wall_ms=record["original"]["wall_ms"], original_cpu_ms=record["original"]["cpu_ms"],
                original_onset_ms=record["original_onset_ms"], onset_ms=clip["onset_ms"],
                capture_wall_ms=record["timed"]["wall_ms"], capture_cpu_ms=record["timed"]["cpu_ms"],
                dsp_wall_ms=clip["dsp"]["wall_ms"], dsp_cpu_ms=clip["dsp"]["cpu_ms"],
                **{k: clip.get(k) for k in (
                    "changed", "outside", "sibling_changed", "duration_ms", "rms_db", "f0_median_st",
                    "f0_p90_st", "peak", "peak_8x", "boundary_jump",
                )},
            )


def export(folder, destination, prefix=None):
    if json.loads((folder / "config.json").read_text())["protocol"] != frozen():
        raise ValueError("Unregistered run")
    records = json.loads((folder / "measurements.json").read_text())
    signals = json.loads((folder / "signals.json").read_text())
    if prefix is not None:
        checkpoint = json.loads(prefix.read_text())
        if not checkpoint or checkpoint != records[:len(checkpoint)]:
            raise ValueError("Checkpoint changed on resumption")
    rows = list(export_rows(draws(), records, signals))
    hashes = {r["clip_id"]: r["pcm_sha256"] for r in rows}
    for record in records:
        timed = json.loads((folder / "timed" / (record["pair"] + ".json")).read_text())
        for arm in ARMS:
            item = timed["clips"][arm]
            key = clip_id(record, arm)
            if key != item["id"] or hashes[key] != item["pcm_sha256"]:
                raise ValueError("Clip manifest changed after rendering")
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", required=True)
    cli.add_argument("--prefix", type=Path)
    args = cli.parse_args()
    if Path(args.name).name != args.name or args.name in {"", ".."}:
        cli.error("Expected a local run name")
    print(export(OUT / args.name, RESULTS / f"focus_{args.name}.csv", args.prefix))
