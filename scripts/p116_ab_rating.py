import argparse
import base64
import hashlib
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _extra in (ROOT, ROOT / "src", ROOT / "scripts"):
    if _extra.is_dir() and str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import numpy as np

from scripts import v6_reply_lora_confirm as p116
from scripts import v6_reply_lora_g8_late as g8late
from scripts import v6_reply_lora_late16_cmd_v2 as p115

OUT = Path("out/ab-rating")
FEELINGS = ["neutral", "happy", "sad", "angry", "scared", "firm", "tentative", "other"]
SUCCESS_BAR = {
    "late16_preferred_share": 0.60,
    "lower_bound_above": 0.50,
    "rule": (
        "late16 counts as better if blind human raters prefer it on at least 60% of clips "
        "where they pick one, with a speaker-clustered 95% CI above 50%. Ties and 'neither' "
        "are reported separately."
    ),
}

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>P116 Blind A/B Rating — Which Reply Fits How They Sounded?</title>
<style>
:root{
  --paper:#f4f1ea;--surface:#fbf9f4;--sunk:#e9e5da;--ink:#14161d;--ink-2:#4b4d55;--ink-3:#6f7078;
  --rule:#dcd7ca;--accent:#2a1fe0;--accent-ink:#ffffff;--ok:#15803d;--bad:#b83230;
  --serif:Georgia,"Times New Roman",serif;
  --sans:-apple-system,BlinkMacSystemFont,"SF Pro Text",system-ui,"Segoe UI",Roboto,sans-serif;
}
@media (prefers-color-scheme: dark){:root{
  --paper:#0e0e11;--surface:#16161a;--sunk:#202026;--ink:#ebeae4;--ink-2:#b4b3ad;--ink-3:#8d8c87;
  --rule:#2c2c33;--accent:#8f88ff;--accent-ink:#0e0e11;--ok:#4ade80;--bad:#ef6a66;color-scheme:dark}}
*,*::before,*::after{box-sizing:border-box}
body{background:var(--paper);color:var(--ink);font:16px/1.6 var(--sans);margin:0}
.page{max-width:46rem;margin:0 auto;padding:32px 16px 64px;display:flex;flex-direction:column;gap:1.25rem}
h1{font:600 clamp(1.5rem,4vw,2rem)/1.2 var(--serif);margin:0}
p{margin:0}
.intro{display:flex;flex-direction:column;gap:.55rem;color:var(--ink-2)}
.intro strong{color:var(--ink)}
.card{background:var(--surface);border:1px solid var(--rule);border-radius:12px;padding:1.25rem;display:flex;flex-direction:column;gap:1rem}
.top{display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap;font-size:13.5px;color:var(--ink-3)}
.bar{height:5px;background:var(--sunk);border-radius:3px;overflow:hidden}.bar i{display:block;height:100%;background:var(--accent);width:0;transition:width .2s}
.play{display:flex;align-items:center;gap:1rem;flex-wrap:wrap}
button{font:inherit;color:inherit;cursor:pointer}
.play button{display:inline-flex;align-items:center;gap:.55rem;background:var(--accent);color:var(--accent-ink);border:0;padding:.65rem 1.15rem;border-radius:999px;font-weight:600}
.play button svg{width:16px;height:16px;fill:currentColor}
.ctx{font-size:13.5px;color:var(--ink-3);background:var(--paper);border-left:3px solid var(--rule);padding:.5rem .8rem;border-radius:6px}
.said{font:400 1.08rem/1.45 var(--serif);color:var(--ink)}
.label{font:600 12px/1.3 var(--sans);letter-spacing:.05em;text-transform:uppercase;color:var(--ink-3)}
.feel{display:flex;flex-wrap:wrap;gap:.4rem}
.feel button,.opts button{background:var(--paper);border:1px solid var(--rule);border-radius:6px;padding:.45rem .75rem;font-size:14px}
.feel button[aria-pressed="true"],.opts button[aria-pressed="true"]{border-color:var(--accent);box-shadow:inset 0 0 0 1px var(--accent);color:var(--accent);font-weight:600}
.replies{display:grid;grid-template-columns:1fr 1fr;gap:.75rem}
.reply{background:var(--paper);border:1px solid var(--rule);border-radius:8px;padding:.9rem 1rem;text-align:left;display:flex;flex-direction:column;gap:.35rem;font:400 .98rem/1.5 var(--serif);min-width:0}
.reply b{font:600 11.5px/1 var(--sans);color:var(--ink-3);letter-spacing:.05em}
.reply[aria-pressed="true"]{border-color:var(--accent);box-shadow:inset 0 0 0 1.5px var(--accent)}
.reply:disabled,.feel button:disabled,.opts button:disabled{opacity:.45;cursor:not-allowed}
.opts{display:flex;gap:.5rem;flex-wrap:wrap}
.row{display:flex;justify-content:space-between;gap:.8rem;flex-wrap:wrap;align-items:center}
.ghost{background:none;border:1px solid var(--rule);padding:.5rem .9rem;border-radius:6px;font-size:14px;color:var(--ink-2)}
.next{background:var(--ink);color:var(--paper);border:0;padding:.55rem 1.15rem;border-radius:6px;font-weight:600}
.next:disabled{opacity:.4;cursor:not-allowed}
.dl{background:var(--ok);color:#fff;border:0;padding:.6rem 1.1rem;border-radius:6px;font-weight:600}
input[type="text"]{background:var(--paper);color:var(--ink);border:1px solid var(--rule);border-radius:6px;padding:.5rem .75rem;font-size:14px}
.status{font-size:13.5px;color:var(--ink-3);min-height:1.3em}
@media (max-width:560px){.replies{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="page">
  <header class="intro">
    <h1>Which Reply Fits? (P116 Blind A/B)</h1>
    <p>Listen to each short clip, then pick the reply that best fits <strong>how the person sounded</strong> (not only the words). Order and model labels are hidden and randomized.</p>
    <p>Progress saves automatically in this browser. Download your JSON file at any time and pass it to <code>scripts/p116_ab_rating.py score</code>.</p>
  </header>

  <div class="card" id="start-card">
    <div class="row">
      <label>Rater name / initials: <input type="text" id="rater-name" placeholder="e.g. rohanth" /></label>
      <button type="button" class="next" id="begin-btn">Start / Resume</button>
    </div>
  </div>

  <div class="card" id="rater" hidden>
    <div class="top"><span id="count"></span><span id="done"></span></div>
    <div class="bar"><i id="progress"></i></div>
    <div class="ctx" id="ctx"></div>
    <div class="play">
      <button type="button" id="play"><svg viewBox="0 0 16 16"><path d="M3 1.5v13l11-6.5z"/></svg><span id="play-label">Play Clip</span></button>
      <span class="said" id="said"></span>
    </div>
    <div class="label">1 · How did they sound?</div>
    <div class="feel" id="feel"></div>
    <div class="label">2 · Which reply fits how they sounded?</div>
    <div class="replies">
      <button type="button" class="reply" id="ra" data-choice="a"><b>REPLY A</b><span id="ta"></span></button>
      <button type="button" class="reply" id="rb" data-choice="b"><b>REPLY B</b><span id="tb"></span></button>
    </div>
    <div class="opts" id="opts">
      <button type="button" data-choice="same">Both fit equally</button>
      <button type="button" data-choice="neither">Neither fits</button>
    </div>
    <div class="row">
      <button type="button" class="ghost" id="back">Back</button>
      <div style="display:flex;gap:.5rem;flex-wrap:wrap">
        <button type="button" class="ghost" id="dl-mid">Download JSON</button>
        <button type="button" class="next" id="next" disabled>Next</button>
      </div>
    </div>
    <p class="status" id="status"></p>
  </div>

  <div class="card" id="finished" hidden>
    <p><strong>All clips rated!</strong> Download your answers JSON below and save it into <code>out/ab-rating/ratings/</code>.</p>
    <div class="row">
      <button type="button" class="ghost" id="review-back">Back to clips</button>
      <button type="button" class="dl" id="dl-done">Download Ratings JSON</button>
    </div>
  </div>
</div>

<script>
(function(){
  var ITEMS=__ITEMS__, FEELINGS=__FEELINGS__, SHEET_ID=__SHEET_ID__, STORAGE_KEY="p116_blind_ab_v2:"+SHEET_ID;
  var $=function(id){return document.getElementById(id)};
  var state={rater:"",answers:{},order:[],pos:0,played:false,feeling:null,choice:null};
  var audio=new Audio();

  function shuffled(seed){
    var arr=ITEMS.map(function(_,i){return i});
    var h=2166136261;
    for(var c=0;c<seed.length;c++){h^=seed.charCodeAt(c);h=Math.imul(h,16777619)}
    function rnd(){h^=h<<13;h^=h>>>17;h^=h<<5;return ((h>>>0)%1e9)/1e9}
    for(var j=arr.length-1;j>0;j--){var k=Math.floor(rnd()*(j+1));var t=arr[j];arr[j]=arr[k];arr[k]=t}
    return arr;
  }

  var feel=$("feel");
  FEELINGS.forEach(function(f){
    var b=document.createElement("button");
    b.type="button";b.textContent=f;b.dataset.f=f;b.setAttribute("aria-pressed","false");
    b.addEventListener("click",function(){state.feeling=f;sync()});
    feel.appendChild(b);
  });
  [$("ra"),$("rb")].concat(Array.prototype.slice.call($("opts").querySelectorAll("button"))).forEach(function(b){
    b.setAttribute("aria-pressed","false");
    b.addEventListener("click",function(){state.choice=b.dataset.choice;sync()});
  });

  function saveLocal(){
    localStorage.setItem(STORAGE_KEY+":"+state.rater, JSON.stringify({rater:state.rater,answers:state.answers,updated:Date.now()}));
  }
  function downloadJson(){
    var blob=new Blob([JSON.stringify({study:"P116",sheet_id:SHEET_ID,rater:state.rater,answers:state.answers,exported_at:new Date().toISOString()},null,2)],{type:"application/json"});
    var a=document.createElement("a");
    a.href=URL.createObjectURL(blob);
    a.download="p116_ratings_"+SHEET_ID+"_"+(state.rater||"anon").replace(/[^a-z0-9_-]/gi,"_")+".json";
    a.click();
  }
  function current(){return ITEMS[state.order[state.pos]]}
  function sync(){
    var on=state.played;
    Array.prototype.forEach.call(feel.querySelectorAll("button"),function(b){
      b.disabled=!on;b.setAttribute("aria-pressed",String(b.dataset.f===state.feeling));
    });
    [$("ra"),$("rb")].concat(Array.prototype.slice.call($("opts").querySelectorAll("button"))).forEach(function(b){
      b.disabled=!(on&&state.feeling);b.setAttribute("aria-pressed",String(b.dataset.choice===state.choice));
    });
    $("next").disabled=!(on&&state.feeling&&state.choice);
  }
  function render(){
    if(state.pos>=state.order.length){$("rater").hidden=true;$("finished").hidden=false;return}
    $("finished").hidden=true;$("rater").hidden=false;
    var item=current(),prev=state.answers[item.id]||{};
    $("count").textContent="Clip "+(state.pos+1)+" of "+ITEMS.length;
    var n=Object.keys(state.answers).length;
    $("done").textContent=n+" / "+ITEMS.length+" done";
    $("progress").style.width=(n/ITEMS.length*100)+"%";
    $("ctx").textContent="Prior assistant line: "+item.context;
    $("said").textContent="“"+item.text+"”";
    $("ta").textContent=item.a;
    $("tb").textContent=item.b;
    audio.src=item.audio;
    state.played=!!prev.choice;state.feeling=prev.feeling||null;state.choice=prev.choice||null;
    $("back").disabled=state.pos===0;
    $("play-label").textContent=state.played?"Replay":"Play Clip";
    sync();
  }

  $("begin-btn").addEventListener("click",function(){
    state.rater=($("rater-name").value||"rater1").trim();
    var saved=localStorage.getItem(STORAGE_KEY+":"+state.rater);
    state.answers=saved?(JSON.parse(saved).answers||{}):{};
    state.order=shuffled(state.rater);
    var first=state.order.findIndex(function(i){return !state.answers[ITEMS[i].id]});
    state.pos=first<0?state.order.length:first;
    $("start-card").hidden=true;
    render();
  });
  $("play").addEventListener("click",function(){
    audio.currentTime=0;
    audio.play().catch(function(){$("status").textContent="Playback failed—click Play again."});
  });
  audio.addEventListener("ended",function(){state.played=true;$("play-label").textContent="Replay";sync()});
  $("next").addEventListener("click",function(){
    var item=current();
    state.answers[item.id]={feeling:state.feeling,choice:state.choice,at:Date.now()};
    saveLocal();
    $("status").textContent="Saved locally.";
    state.pos+=1;
    render();
  });
  $("back").addEventListener("click",function(){if(state.pos>0){state.pos-=1;render()}});
  $("review-back").addEventListener("click",function(){state.pos=Math.max(0,state.order.length-1);render()});
  $("dl-mid").addEventListener("click",downloadJson);
  $("dl-done").addEventListener("click",downloadJson);
})();
</script>
</body>
</html>
"""


def encode_audio_data_uri(audio_path):
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        mp3_path = Path(tmp.name)
    try:
        res = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(audio_path), "-ac", "1", "-b:a", "48k", str(mp3_path)],
            check=False,
            capture_output=True,
        )
        if res.returncode == 0 and mp3_path.stat().st_size > 0:
            raw = mp3_path.read_bytes()
            return "data:audio/mpeg;base64," + base64.b64encode(raw).decode("ascii")
    finally:
        if mp3_path.exists():
            mp3_path.unlink()
    raw = Path(audio_path).read_bytes()
    return "data:audio/wav;base64," + base64.b64encode(raw).decode("ascii")


def select_items_for_panel(panel_name, panel, late_texts, ctrl_texts, ctrl_arm, max_items, rng):
    indices = [
        i
        for i in range(len(panel["clips"]))
        if late_texts[i].strip() and ctrl_texts[i].strip() and late_texts[i].strip() != ctrl_texts[i].strip()
    ]
    by_actor = {}
    for i in indices:
        by_actor.setdefault(panel["clips"][i]["speaker"], []).append(i)
    picked = []
    actors = sorted(by_actor)
    rng.shuffle(actors)
    for actor in actors:
        rng.shuffle(by_actor[actor])
    while len(picked) < max_items and any(by_actor.values()):
        for actor in actors:
            if by_actor[actor] and len(picked) < max_items:
                picked.append(by_actor[actor].pop())
    return [(panel_name, i, ctrl_arm) for i in picked]


def build(job=None, seed="25105", control="timing", per_panel=20, out_dir=OUT):
    plan = p116.load_plan()
    job_id = p115.resolve_job(job, p116.ATTEMPT_PATH)
    job_dir = p116.JOBS_DIR / job_id
    replies = json.loads((job_dir / "free_replies.json").read_bytes())[str(seed)]

    panels = {"cremad": p115.load_public_panels()["test"]}
    for pname in plan["external_panels"]:
        panels[pname] = json.loads((p116.PACK_DIR / f"{pname}_panel.json").read_bytes())

    rng = random.Random(20261231)
    selected = []
    for pname in ("cremad", *plan["external_panels"]):
        panel = panels[pname]
        late_t = replies[pname]["late16"]
        if control == "fixed_swap_late16":
            tag = plan["evaluation"]["fixed_swap_order_tag"] if pname == "cremad" else plan["evaluation"]["external_swap_order_tag"]
            ordered = g8late.swapped_order(panel["pairs"], tag=tag)
            ctrl_map = {}
            for row_idx, (recv_i, _) in enumerate(ordered):
                ctrl_map.setdefault(recv_i, replies[pname][control][row_idx])
            ctrl_t = [ctrl_map.get(i, "") for i in range(len(panel["clips"]))]
        else:
            ctrl_t = replies[pname][control]
        selected.extend(select_items_for_panel(pname, panel, late_t, ctrl_t, control, per_panel, rng))

    out_dir.mkdir(parents=True, exist_ok=True)
    items = []
    key = {}
    for idx, (pname, clip_i, ctrl_arm) in enumerate(selected):
        panel = panels[pname]
        clip = panel["clips"][clip_i]
        late_reply = replies[pname]["late16"][clip_i]
        if ctrl_arm == "fixed_swap_late16":
            tag = plan["evaluation"]["fixed_swap_order_tag"] if pname == "cremad" else plan["evaluation"]["external_swap_order_tag"]
            ordered = g8late.swapped_order(panel["pairs"], tag=tag)
            row_idx = next(r for r, (ri, _) in enumerate(ordered) if ri == clip_i)
            ctrl_reply = replies[pname][ctrl_arm][row_idx]
        else:
            ctrl_reply = replies[pname][ctrl_arm][clip_i]
        item_id = f"{idx:03d}"
        late_first = rng.random() < 0.5
        a_text, b_text = (late_reply, ctrl_reply) if late_first else (ctrl_reply, late_reply)
        context = clip["history"][-1]["text"] if clip.get("history") else ""
        items.append(
            {
                "id": item_id,
                "context": context,
                "text": clip["script_text"],
                "a": a_text,
                "b": b_text,
                "audio": encode_audio_data_uri(Path(clip["audio_path"])),
            }
        )
        key[item_id] = {
            "a": "late16" if late_first else ctrl_arm,
            "b": ctrl_arm if late_first else "late16",
            "control": ctrl_arm,
            "panel": pname,
            "clip_index": clip_i,
            "speaker": clip["speaker"],
            "delivery": clip["delivery"],
            "script_id": clip["script_id"],
            "audio_path": clip["audio_path"],
            "seed": str(seed),
        }

    key_path = out_dir / f"p116_key_{control}.json"
    html_path = out_dir / f"p116_blind_ab_{control}.html"
    sheet_id = hashlib.sha256(json.dumps([job_id, str(seed), control, items]).encode()).hexdigest()[:12]
    key_path.write_text(json.dumps({"job": job_id, "seed": str(seed), "sheet_id": sheet_id, "success_bar": SUCCESS_BAR, "items": key}, indent=2) + "\n")
    page = (
        HTML_TEMPLATE.replace("__SHEET_ID__", json.dumps(sheet_id))
        .replace("__FEELINGS__", json.dumps(FEELINGS))
        .replace("__ITEMS__", json.dumps(items).replace("</", "<\\/"))
    )
    html_path.write_text(page, encoding="utf8")
    print(str(html_path), len(items), "items", flush=True)
    return html_path, key_path


def score_ratings(key_path, ratings_dir, out_path=None):
    key = json.loads(Path(key_path).read_bytes())
    files = sorted(Path(ratings_dir).glob("*.json"))
    loaded = [json.loads(p.read_bytes()) for p in files]
    raters = [r for r in loaded if r.get("sheet_id") == key.get("sheet_id")]
    by_panel = {}
    all_rows = []
    for rater in raters:
        answers = rater.get("answers", {})
        for item_id, ans in answers.items():
            meta = key["items"].get(item_id)
            if not meta:
                continue
            row = {
                "panel": meta["panel"],
                "speaker": meta["speaker"],
                "delivery": meta["delivery"],
                "choice": ans.get("choice"),
                "picked_late16": meta[ans["choice"]] == "late16" if ans.get("choice") in ("a", "b") else None,
                "feeling": ans.get("feeling"),
            }
            all_rows.append(row)
            by_panel.setdefault(meta["panel"], []).append(row)

    def summarize(rows):
        decided = [r for r in rows if r["picked_late16"] is not None]
        ties = sum(r["choice"] == "same" for r in rows)
        neither = sum(r["choice"] == "neither" for r in rows)
        if not decided:
            return {"decided": 0, "ties": ties, "neither": neither}
        picks = np.array([float(r["picked_late16"]) for r in decided])
        speakers = np.array([r["speaker"] for r in decided])
        uniq = np.unique(speakers)
        ci = None
        if len(uniq) >= 2:
            rng = np.random.default_rng(0)
            sums = np.array([picks[speakers == s].sum() for s in uniq])
            sizes = np.array([(speakers == s).sum() for s in uniq])
            draws = rng.integers(0, len(uniq), (4000, len(uniq)))
            boots = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
            ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
        share = float(picks.mean())
        return {
            "decided": len(decided),
            "late16_wins": int(picks.sum()),
            "control_wins": int(len(decided) - picks.sum()),
            "ties": ties,
            "neither": neither,
            "speakers": int(len(uniq)),
            "late16_preferred": share,
            "speaker_clustered_ci_95": ci,
            "meets_success_bar": bool(ci is not None and share >= SUCCESS_BAR["late16_preferred_share"] and ci[0] > SUCCESS_BAR["lower_bound_above"]),
        }

    report = {
        "raters": len(raters),
        "other_sheet_files_skipped": len(loaded) - len(raters),
        "overall": summarize(all_rows),
        "by_panel": {k: summarize(v) for k, v in sorted(by_panel.items())},
        "success_bar": SUCCESS_BAR["rule"],
    }
    if out_path is not None:
        Path(out_path).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--job", default=None)
    b.add_argument("--seed", default="25105")
    b.add_argument("--control", choices=("timing", "fixed_swap_late16", "shuffled", "text"), default="timing")
    b.add_argument("--per-panel", type=int, default=20)
    b.add_argument("--out", type=Path, default=OUT)
    s = sub.add_parser("score")
    s.add_argument("--key", type=Path, required=True)
    s.add_argument("--ratings", type=Path, required=True)
    s.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.command == "build":
        build(job=args.job, seed=args.seed, control=args.control, per_panel=args.per_panel, out_dir=args.out)
    elif args.command == "score":
        score_ratings(args.key, args.ratings, args.out)


if __name__ == "__main__":
    main()
