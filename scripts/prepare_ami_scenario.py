from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from adaptive_s2s.causal_prosody import (
    FRAME_S,
    TICK_S,
    CausalAcousticState,
    extract_causal_frames,
)
from adaptive_s2s.delivery_model import HOP, RATE, SAMPLES, STEPS

BASE = Path("data/conversation")
ANNOTATIONS = BASE / "ami_public_manual_1.6.2.zip"
OUT_BASE = BASE / "ami_scenario"
MIRROR = "ggfox00000/dia-AMICorpus-all"
REVISION = "a249db53de253a3a0a864c93a51d613159dfec7c"

ID_RE = re.compile(r"id\(([^)]+)\)")
AP_MAP = {"apt_1": "POS", "apt_2": "NEG", "apt_3": "UNC", "apt_4": "PART", "apt_5": "ELA"}
HESIT_DSFL_IDS = {"ami_dsfl_5", "ami_dsfl_12", "ami_dsfl_14", "ami_dsfl_16", "ami_dsfl_17", "ami_dsfl_2"}


def _norm_text(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9'\s]", "", text.lower()).split())


def build_scenario_manifest_plan(archive_path: Path = ANNOTATIONS) -> list[dict]:
    """Enumerate all 138 AMI scenario meetings with strictly team-disjoint splits.

    Any team sharing a speaker with the 26 cached nonscenario (EN/IN) meetings is forced
    into `train` so validation and test teams have zero speaker overlap across all of AMI.
    """
    with ZipFile(archive_path) as zf:
        names = set(zf.namelist())
        ap_meetings = {n.split("/")[-1].split(".")[0] for n in names if n.endswith(".adjacency-pairs.xml")}
        dsfl_meetings = {n.split("/")[-1].split(".")[0] for n in names if n.startswith("disfluency/") and n.endswith(".xml")}
        root = ET.fromstring(zf.read("corpusResources/meetings.xml"))

    nonscen_speakers: set[str] = set()
    scen_entries: list[dict] = []
    for m in root:
        obs = m.attrib["observation"]
        mtype = m.get("type")
        spks = {s.attrib["nxt_agent"]: s.attrib.get("global_name", "") for s in m}
        if mtype == "nonscenario" and obs.startswith(("EN", "IN")):
            nonscen_speakers.update(v for v in spks.values() if v)
        elif mtype == "scenario" and obs in ap_meetings:
            scen_entries.append(
                {
                    "meeting": obs,
                    "speakers": spks,
                    "has_disfluency": obs in dsfl_meetings,
                }
            )

    # Connected components over global speaker IDs -> 35 strictly disjoint 4-speaker teams
    adj: dict[str, set[str]] = collections.defaultdict(set)
    for row in scen_entries:
        gids = [g for g in row["speakers"].values() if g]
        for a in gids:
            for b in gids:
                adj[a].add(b)
    seen: set[str] = set()
    spk_to_team: dict[str, str] = {}
    teams: list[tuple[str, set[str]]] = []
    for s in sorted(adj):
        if s in seen:
            continue
        comp, q = set(), [s]
        while q:
            u = q.pop()
            if u in seen:
                continue
            seen.add(u)
            comp.add(u)
            q.extend(adj[u] - seen)
        tid = f"team_{len(teams):02d}"
        for g in comp:
            spk_to_team[g] = tid
        teams.append((tid, comp))

    team_meetings: dict[str, list[dict]] = collections.defaultdict(list)
    for row in scen_entries:
        gids = [g for g in row["speakers"].values() if g]
        tid = spk_to_team[gids[0]]
        row["team"] = tid
        team_meetings[tid].append(row)

    # Pin teams overlapping nonscenario speakers strictly to train; assign 5 val / 5 test unseen teams
    # Include TS3008's team in test so TS3008d's verified POS vs UNC example is strictly out-of-sample.
    ts3008_team = next((r["team"] for r in scen_entries if r["meeting"] == "TS3008d"), None)
    clean_teams: list[str] = []
    forced_train: set[str] = set()
    for tid, comp in teams:
        if comp & nonscen_speakers:
            forced_train.add(tid)
        else:
            clean_teams.append(tid)

    # Sort clean teams by (has_disfluency count, meeting count, team_id) so val/test both have disfluency meetings!
    clean_teams.sort(
        key=lambda t: (
            sum(1 for r in team_meetings[t] if r["has_disfluency"]),
            len(team_meetings[t]),
            t,
        ),
        reverse=True,
    )

    test_teams: set[str] = set()
    val_teams: set[str] = set()
    if ts3008_team and ts3008_team in clean_teams:
        test_teams.add(ts3008_team)
    # Interleave remaining clean teams across test (5 total) and val (5 total), selecting evenly from disfluency & non-disfluency
    rem = [t for t in clean_teams if t not in test_teams]
    # Pick indices spread across sorted list so train keeps ~60% of disfluency teams while val & test each get 2 disfluency teams + 3 standard teams
    step_picks = [3, 7, 13, 19, 23, 5, 9, 15, 21, 25]
    for idx in step_picks:
        if idx >= len(rem):
            continue
        cand = rem[idx]
        if len(test_teams) < 5:
            test_teams.add(cand)
        elif len(val_teams) < 5 and cand not in test_teams:
            val_teams.add(cand)

    # Verify zero speaker overlap across train / validation / test
    split_spks: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    for row in scen_entries:
        tid = row["team"]
        if tid in test_teams:
            split = "test"
        elif tid in val_teams:
            split = "validation"
        else:
            split = "train"
        row["split"] = split
        split_spks[split].update(g for g in row["speakers"].values() if g)

    assert not (split_spks["train"] & split_spks["validation"]), "Train/val speaker leak!"
    assert not (split_spks["train"] & split_spks["test"]), "Train/test speaker leak!"
    assert not (split_spks["validation"] & split_spks["test"]), "Val/test speaker leak!"
    assert not (nonscen_speakers & split_spks["validation"]), "Nonscenario/val speaker leak!"
    assert not (nonscen_speakers & split_spks["test"]), "Nonscenario/test speaker leak!"

    scen_entries.sort(key=lambda r: r["meeting"])
    return scen_entries


def parse_meeting_annotations(archive: ZipFile, entry: dict, *, all_acts: bool = False) -> tuple[list[dict], list[tuple[float, float, str, str]], dict[str, list[tuple[float, float]]]]:
    """Extract all adjacency-pair DAs, disfluency tags, frame events (laugh/filler), and per-speaker speech spans."""
    m = entry["meeting"]
    namelist = set(archive.namelist())
    spk_spans: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
    events: list[tuple[float, float, str, str]] = []
    da_info: dict[str, dict] = {}
    da_dsfl: dict[str, set[str]] = collections.defaultdict(set)

    for spk, gspk in entry["speakers"].items():
        wname = f"words/{m}.{spk}.words.xml"
        dname = f"dialogueActs/{m}.{spk}.dialog-act.xml"
        if wname not in namelist:
            continue
        w_root = ET.fromstring(archive.read(wname))
        words: dict[str, tuple[str, float, float, bool]] = {}
        w_order: list[str] = []
        for el in w_root:
            wid = el.attrib.get("{http://nite.sourceforge.net/}id")
            st_s = el.attrib.get("starttime")
            en_s = el.attrib.get("endtime")
            st = float(st_s) if st_s is not None else -1.0
            en = float(en_s) if en_s is not None else -1.0
            if wid:
                is_punc = el.attrib.get("punc") == "true"
                words[wid] = (el.text or "", st, en, is_punc)
                w_order.append(wid)
            if el.tag == "vocalsound" and el.get("type") == "laugh" and st >= 0 and en >= st:
                events.append((st, en, "laugh", gspk))
            elif el.tag == "w" and el.get("punc") != "true" and st >= 0 and en > st:
                spk_spans[spk].append((st, en))
                if (el.text or "").lower() in {"uh", "um"}:
                    events.append((st, en, "filler", gspk))

        w_idx = {w: i for i, w in enumerate(w_order)}
        if dname in namelist:
            d_root = ET.fromstring(archive.read(dname))
            for el in d_root:
                did = el.attrib.get("{http://nite.sourceforge.net/}id")
                da_type = ""
                ch_href = ""
                for ch in el:
                    if ch.tag.endswith("pointer") and ch.attrib.get("role") == "da-aspect":
                        mo = ID_RE.search(ch.attrib.get("href", ""))
                        if mo:
                            da_type = mo.group(1)
                    elif ch.tag.endswith("child"):
                        ch_href = ch.attrib.get("href", "")
                ids = ID_RE.findall(ch_href)
                if did and ids and ids[0] in w_idx and ids[-1] in w_idx:
                    a, b = w_idx[ids[0]], w_idx[ids[-1]]
                    span_words = []
                    txt_parts = []
                    for k in range(a, b + 1):
                        wt, wst, wen, is_punc = words[w_order[k]]
                        if wt:
                            txt_parts.append(wt)
                        if not is_punc and wt and wst >= 0 and wen > wst:
                            span_words.append([wt, round(wst, 3), round(wen, 3)])
                    if span_words:
                        st = span_words[0][1]
                        en = span_words[-1][2]
                        txt = " ".join(txt_parts).strip()
                        da_info[did] = {
                            "da_id": did,
                            "meeting": m,
                            "team": entry["team"],
                            "split": entry["split"],
                            "speaker": spk,
                            "global_speaker": gspk,
                            "da_type": da_type,
                            "start": round(float(st), 3),
                            "end": round(float(en), 3),
                            "text": txt,
                            "norm_text": _norm_text(txt),
                            "words": span_words,
                        }

        # Optional disfluency XML (present on 40 scenario meetings)
        df_name = f"disfluency/{m}.{spk}.disfluency.xml"
        if df_name in namelist:
            df_root = ET.fromstring(archive.read(df_name))
            for el in df_root.iter():
                if not el.tag.endswith("dsfl"):
                    continue
                dtype = None
                da_ref = None
                for ch in el:
                    if ch.tag.endswith("pointer"):
                        role = ch.attrib.get("role")
                        mo = ID_RE.search(ch.attrib.get("href", ""))
                        val = mo.group(1) if mo else ""
                        if role == "dsfl-type":
                            dtype = val
                        elif role == "da-ref":
                            da_ref = val
                if dtype and da_ref:
                    da_dsfl[da_ref].add(dtype)

    # Adjacency pairs
    ap_name = f"dialogueActs/{m}.adjacency-pairs.xml"
    tgt_types: dict[str, set[str]] = collections.defaultdict(set)
    tgt_sources: dict[str, tuple[str, str]] = {}
    if ap_name in namelist:
        ap_root = ET.fromstring(archive.read(ap_name))
        for ap in ap_root:
            t_code = src_id = tgt_id = None
            for ch in ap:
                role = ch.attrib.get("role")
                mo = ID_RE.search(ch.attrib.get("href", ""))
                val = mo.group(1) if mo else ""
                if role == "type":
                    t_code = AP_MAP.get(val)
                elif role == "source":
                    src_id = val
                elif role == "target":
                    tgt_id = val
            if t_code and tgt_id and tgt_id in da_info:
                tgt_types[tgt_id].add(t_code)
                if src_id and src_id in da_info and tgt_id not in tgt_sources:
                    tgt_sources[tgt_id] = (da_info[src_id]["speaker"], da_info[src_id]["text"])

    # Compute exact other-speaker overlap ratio for every AP or disfluency-annotated DA
    def _overlap_ratio(spk: str, st: float, en: float) -> float:
        dur = max(1e-4, en - st)
        intervals = []
        for ospk, spans in spk_spans.items():
            if ospk == spk:
                continue
            for ost, oen in spans:
                if ost < en and oen > st:
                    intervals.append((max(st, ost), min(en, oen)))
        if not intervals:
            return 0.0
        intervals.sort()
        covered = 0.0
        ca, cb = intervals[0]
        for a, b in intervals[1:]:
            if a <= cb:
                cb = max(cb, b)
            else:
                covered += cb - ca
                ca, cb = a, b
        covered += cb - ca
        return round(min(1.0, covered / dur), 4)

    has_dsfl = entry["has_disfluency"]
    turns: list[dict] = []
    # Include all AP target DAs + all clean/tagged DAs in disfluency meetings (for rich hesitation supervision)
    for did, info in da_info.items():
        ap_t = sorted(tgt_types.get(did, set()))
        if not all_acts and not ap_t and not has_dsfl:
            continue
        ov = _overlap_ratio(info["speaker"], info["start"], info["end"])
        dsfl_tags = sorted(da_dsfl.get(did, set()))
        row = {
            **info,
            "ap_types": ap_t,
            "uncertain": "UNC" in ap_t,
            "partial_agree": "PART" in ap_t,
            "positive": "POS" in ap_t,
            "negative": "NEG" in ap_t,
            "dsfl_hesit": bool(set(dsfl_tags) & HESIT_DSFL_IDS) if has_dsfl else None,
            "dsfl_tags": dsfl_tags if has_dsfl else [],
            "overlap_ratio": ov,
            "clean": ov == 0.0,
            "source_speaker": tgt_sources[did][0] if did in tgt_sources else None,
            "source_text": tgt_sources[did][1] if did in tgt_sources else None,
        }
        turns.append(row)

    turns.sort(key=lambda r: (r["start"], r["end"]))
    return turns, events, spk_spans


def _build_tick_masks(
    n_ticks: int,
    events: list[tuple[float, float, str, str]],
    spk_spans: dict[str, list[tuple[float, float]]],
) -> tuple[np.ndarray, np.ndarray]:
    """Build 80ms-tick event targets (laugh, filler) and speaker-overlap state (0=sil, 1=single, 2=overlap)."""
    target = np.zeros((n_ticks, 2), dtype=np.int8)
    uncertain_laugh = np.zeros(n_ticks, dtype=bool)
    for st, en, kind, _ in events:
        left = max(0, min(n_ticks - 1, round(st / TICK_S)))
        right = max(left, min(n_ticks, round(en / TICK_S)))
        if st == en:
            if kind == "laugh":
                uncertain_laugh[max(0, left - 5) : min(n_ticks, left + 6)] = True
            continue
        target[left : max(left + 1, right), int(kind == "filler")] = 1
    target[uncertain_laugh & (target[:, 0] == 0), 0] = -1

    active_count = np.zeros(n_ticks, dtype=np.int8)
    for spans in spk_spans.values():
        spk_active = np.zeros(n_ticks, dtype=bool)
        for st, en in spans:
            a = max(0, min(n_ticks, int(st / TICK_S)))
            b = max(a + 1, min(n_ticks, int(np.ceil(en / TICK_S))))
            if a < n_ticks:
                spk_active[a:b] = True
        active_count += spk_active.astype(np.int8)
    overlap_state = np.clip(active_count, 0, 2).astype(np.uint8)
    return target, overlap_state


def process_one_meeting(task: tuple[dict, Path, Path, set[str]]) -> dict:
    entry, archive_path, out_dir, keep_wavs = task
    name = entry["meeting"]
    causal_path = out_dir / "causal" / f"{name}.npy"
    events_path = out_dir / "events" / f"{name}.npy"
    overlap_path = out_dir / "overlap" / f"{name}.npy"
    turns_path = out_dir / "turns" / f"{name}.jsonl"
    meta_path = out_dir / "meta" / f"{name}.json"

    if causal_path.is_file() and events_path.is_file() and overlap_path.is_file() and turns_path.is_file() and meta_path.is_file():
        return json.loads(meta_path.read_text())

    t0 = time.perf_counter()
    with ZipFile(archive_path) as archive:
        turns, events, spk_spans = parse_meeting_annotations(archive, entry)

    url = f"https://huggingface.co/datasets/{MIRROR}/resolve/{REVISION}/amicorpus/{name}/audio/{name}.Mix-Headset.wav"
    keep_path = out_dir / "audio_samples" / f"{name}.Mix-Headset.wav"
    keep_this = name in keep_wavs

    with tempfile.TemporaryDirectory(prefix=f"ami_{name}_") as td:
        wav_path = keep_path if keep_this else Path(td) / f"{name}.Mix-Headset.wav"
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        if not wav_path.is_file():
            part = wav_path.with_suffix(".part")
            subprocess.run(
                ["curl", "-fsSL", "--retry", "4", "--retry-delay", "2", "--max-time", "300", url, "-o", str(part)],
                check=True,
            )
            part.replace(wav_path)

        # Streaming causal 20ms feature extraction (bit-exact with full-file extraction)
        state = CausalAcousticState()
        chunks: list[np.ndarray] = []
        with sf.SoundFile(wav_path) as stream:
            if stream.samplerate != RATE or stream.channels < 1:
                raise ValueError(f"Unexpected audio format for {name}: sr={stream.samplerate} ch={stream.channels}")
            n_samples = len(stream)
            block_samples = RATE * 30
            remainder = np.zeros(0, dtype=np.float32)
            for block in stream.blocks(block_samples, dtype="float32"):
                if block.ndim > 1:
                    block = block.mean(axis=1, dtype=np.float32)
                buf = np.concatenate([remainder, block]) if len(remainder) else block
                usable = (len(buf) // HOP) * HOP
                if usable:
                    feats, _, state = extract_causal_frames(buf[:usable], state)
                    chunks.append(feats.astype(np.float16))
                remainder = buf[usable:]
            if len(remainder):
                padded = np.pad(remainder, (0, HOP - len(remainder)))
                feats, _, state = extract_causal_frames(padded, state)
                chunks.append(feats.astype(np.float16))

    arr = np.concatenate(chunks, axis=0)
    n_ticks = len(arr) // STEPS
    arr = arr[: n_ticks * STEPS]
    ev_arr, ov_arr = _build_tick_masks(n_ticks, events, spk_spans)

    for p in (causal_path, events_path, overlap_path, turns_path, meta_path):
        p.parent.mkdir(parents=True, exist_ok=True)
    np.save(causal_path, arr)
    np.save(events_path, ev_arr)
    np.save(overlap_path, ov_arr)
    turns_path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in turns) + ("\n" if turns else ""))

    rec = {
        **entry,
        "samples": int(n_samples),
        "duration_s": round(n_samples / RATE, 2),
        "ticks": int(n_ticks),
        "n_turns": len(turns),
        "n_clean_unc": sum(1 for t in turns if t["clean"] and t["uncertain"]),
        "n_clean_part": sum(1 for t in turns if t["clean"] and t["partial_agree"]),
        "n_clean_pos": sum(1 for t in turns if t["clean"] and t["positive"]),
        "n_overlap_ticks": int((ov_arr == 2).sum()),
        "n_single_ticks": int((ov_arr == 1).sum()),
        "kept_wav": str(keep_path) if keep_this else None,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    meta_path.write_text(json.dumps(rec, indent=2) + "\n")
    print(
        f"[{rec['split']:10s}] {name} ({rec['team']}) dur={rec['duration_s']:6.1f}s "
        f"clean_unc={rec['n_clean_unc']:2d} clean_part={rec['n_clean_part']:2d} "
        f"ov_ticks={rec['n_overlap_ticks']:5d} in {rec['elapsed_s']:.1f}s",
        flush=True,
    )
    return rec


def main() -> None:
    p = argparse.ArgumentParser(description="Ingest AMI scenario meetings with strictly causal 20ms features & overlap masks")
    p.add_argument("--archive", type=Path, default=ANNOTATIONS)
    p.add_argument("--out", type=Path, default=OUT_BASE)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--disfluency-only", action="store_true", help="Only process the 40 disfluency-annotated scenario meetings")
    p.add_argument("--limit", type=int, default=0, help="Optional cap on number of meetings for smoke testing")
    p.add_argument("--keep-wavs", default="TS3008d,TS3006d,ES2008d", help="Comma-separated test WAVs to retain locally")
    args = p.parse_args()

    plan = build_scenario_manifest_plan(args.archive)
    if args.disfluency_only:
        plan = [r for r in plan if r["has_disfluency"]]
    if args.limit > 0:
        plan = plan[: args.limit]
    keep_wavs = {x.strip() for x in args.keep_wavs.split(",") if x.strip()}

    split_counts = collections.Counter(r["split"] for r in plan)
    print(f"Prepared AMI scenario plan: {len(plan)} meetings -> {dict(split_counts)}", flush=True)

    tasks = [(entry, args.archive, args.out, keep_wavs) for entry in plan]
    t_start = time.perf_counter()
    results: list[dict] = []
    # Use ProcessPoolExecutor so CPU feature extraction + curl downloads run truly in parallel
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for rec in pool.map(process_one_meeting, tasks):
            results.append(rec)

    results.sort(key=lambda r: r["meeting"])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(json.dumps(results, indent=2) + "\n")

    by_split = collections.defaultdict(lambda: collections.Counter())
    for r in results:
        c = by_split[r["split"]]
        c["meetings"] += 1
        c["hours"] += r["duration_s"] / 3600.0
        c["clean_unc"] += r["n_clean_unc"]
        c["clean_part"] += r["n_clean_part"]
        c["clean_pos"] += r["n_clean_pos"]
        c["overlap_ticks"] += r["n_overlap_ticks"]
        c["single_ticks"] += r["n_single_ticks"]
    summary = {k: {m: round(v, 2) if isinstance(v, float) else int(v) for m, v in c.items()} for k, c in by_split.items()}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Done {len(results)} AMI scenario meetings in {time.perf_counter() - t_start:.1f}s:", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
