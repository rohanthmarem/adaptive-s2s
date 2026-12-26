from __future__ import annotations

import argparse
import base64
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from adaptive_s2s.causal_prosody import (
    DEFAULT_CAUSAL_MODEL,
    RANKING_AXES,
    CausalAcousticState,
    CausalProsodyAnalyzer,
    extract_causal_frames,
    extract_ranking_summary,
    get_speaker_ranking_baseline,
    load_causal_student,
    update_speaker_ranking_baseline,
)
from adaptive_s2s.delivery_model import STEPS

HTML_TEMPLATE = """<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Adaptive S2S Volunteer Listening Eval</title>
<style>
body{margin:5vh auto;padding:0 5%;max-width:680px;background:#f7f6ef;color:#1c3435;font:17px/1.5 system-ui}
header,footer{font-size:13px}header{display:flex;justify-content:space-between;letter-spacing:.06em}
progress{width:100%;accent-color:#14766b;margin:12px 0}
h1{font:normal clamp(28px,4.5vw,40px)/1.15 Georgia}
label{display:flex;align-items:center;gap:18px;padding:14px;background:#fff;margin-bottom:10px;border-radius:14px;font-weight:bold}
audio{width:100%}section{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:22px 0}
button{font:inherit;border:0;background:#11655f;color:#fff;border-radius:10px;padding:14px;cursor:pointer}
button:disabled{opacity:.42;cursor:default}footer{margin-top:36px;color:#4a5e5f}a{color:inherit}
</style>
<header>VOLUNTEER EVAL · UNSEEN SPEAKERS <span id="count"></span></header>
<progress id="bar"></progress>
<main>
<h1 id="question"></h1>
<p id="hint"></p>
<p>Wear headphones and play both clips fully. Pick <b>Equal</b> if they sound alike, or <b>Unclear</b> for overlap or poor audio.</p>
<label>A<audio controls preload="auto"></audio></label>
<label>B<audio controls preload="auto"></audio></label>
<section><button value="A">A more</button><button value="B">B more</button><button value="tie">Equal</button><button value="unclear">Unclear</button></section>
</main>
<footer>Audio excerpts from <a href="https://groups.inf.ed.ac.uk/ami/download/">AMI Meeting Corpus</a> (CC BY 4.0) and <a href="https://www.linguistics.ucsb.edu/research/santa-barbara-corpus">Santa Barbara Corpus of Spoken American English</a> (OpenSLR 155). Offline only; share the downloaded JSON when finished.</footer>
<script>
const {key,task,axis,clips}=TASK_DATA;
const answers=[],players=Array.from(document.querySelectorAll('audio')),buttons=Array.from(document.querySelectorAll('button'));
const hesitant=axis==='hesitation';
document.querySelector('#question').textContent=hesitant?'Which delivery sounds more hesitant?':'Which delivery sounds more urgent?';
document.querySelector('#hint').textContent=hesitant?'Listen for tentativeness, pauses, restarts, or stalling. A single “um” is only one clue.':'Listen for pressing energy or pressure to act/respond. Fast speech alone is not urgency.';
function show(){
 const i=answers.length;
 document.querySelector('#count').textContent=Math.min(i+1,clips.length)+' / '+clips.length;
 document.querySelector('#bar').value=i/clips.length;
 if(i===clips.length){
  const link=document.createElement('a');
  link.href=URL.createObjectURL(new Blob([JSON.stringify({key,task,axis,answers})],{type:'application/json'}));
  link.download=task+'.json';
  link.textContent='Download responses ('+task+'.json)';
  document.querySelector('main').replaceChildren('Thank you! Save this file and send it back: ',link);
  return;
 }
 buttons.forEach(b=>b.disabled=true);
 const heard=new Set();
 players.forEach((p,j)=>{
  p.src='data:audio/wav;base64,'+clips[i][j];
  p.onplay=()=>players[1-j].pause();
  p.onended=()=>{
   if(p.played.length===1 && p.played.start(0)<0.15 && p.played.end(0)>=p.duration-0.15)heard.add(j);
   if(heard.size===2)buttons.forEach(b=>b.disabled=false);
  };
 });
}
buttons.forEach(b=>b.onclick=()=>{if(!b.disabled){answers.push(b.value);show()}});
show();
</script>"""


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
    s.add_argument("--v5", type=Path, default=Path("out/causal_prosody_v5_rank/student.pt"))
    s.add_argument("--v4", type=Path, default=DEFAULT_CAUSAL_MODEL)
    s.add_argument("--cache", type=Path, default=Path("out/ranking_dataset/v4_features_cache.pt"))
    s.add_argument("--astra", type=Path, default=Path("experiments/ranking/astra_ami_sbc_rankings.json"))
    args = p.parse_args()
    if args.cmd == "build":
        build_kit(args.dataset, args.out, args.n_ami, args.n_sbc, args.seed)
    else:
        score_volunteer_responses(args.kit, args.responses, args.v5, args.v4, args.cache, args.astra)


if __name__ == "__main__":
    main()
