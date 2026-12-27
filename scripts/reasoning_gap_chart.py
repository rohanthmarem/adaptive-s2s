import json

from reasoning_gap_data import CACHE, EXPERIMENT, digest, require

OUTPUT = CACHE / "tradeoff.html"
LABELS = {
    "fixed": "Fixed silence",
    "vad": "VAD only",
    "raw": "Raw acoustics",
    "v5": "v5",
    "small": "Small",
    "large": "Large",
    "gamma_int8": "Int8 encoder",
    "past": "Older history",
    "shift": "5 s shift",
    "raw_cue": "Raw + cue",
    "small_cue": "Small + cue",
    "gamma_int8_cue": "Int8 + cue",
}
VIEWS = {
    "harm_per_hour": "Flagged releases",
    "speech_per_hour": "Inside aligned words",
    "hold_per_hour": "Same-speaker holds",
    "hold_same_act_per_hour": "Same-act holds",
    "backchannel_per_hour": "Before a backchannel",
    "incoming_per_hour": "New speaker overlap",
    "handover_near_per_hour": "Close to next speaker",
    "renewal_per_hour": "VAD returns within 320 ms",
    "unsupported_per_hour": "Unsupported releases",
    "duplicate_per_hour": "Repeated releases",
    "edge_per_hour": "Recording edges",
    "sent_per_hour": "All releases",
}


def payload(first, second, diagnostics):
    require(
        first["coverage"] == second["coverage"]
        and first["triggers"] == second["triggers"],
        "Unmatched chart populations",
    )
    require(
        first["candidate"] == second["candidate"] == "small_cue",
        "Unexpected endpoint candidate",
    )
    units = diagnostics["primary"]["units"]
    require(
        units == diagnostics["secondary"]["units"] and set(VIEWS) <= set(units),
        "Inconsistent diagnostics",
    )
    sets = {}
    for key, report in (("primary", first), ("secondary", second)):
        layer = diagnostics[key]
        require(set(layer["team_mean"]) == set(LABELS), "Missing controls")
        matched = {}
        for cost, entry in report["operating_points"][report["candidate"]].items():
            controls = (
                entry["matched"]
                if key == "primary"
                else diagnostics["secondary_comparisons"][cost]["matched_vs_original"]
            )
            matched[cost] = {
                k: [x["gain"], x["paired95_feasible"], x["infeasible"]]
                for k, x in controls.items()
                if k != report["candidate"]
            }
        for arm, sweep in layer["team_mean"].items():
            size = len(report["fixed_ms"] if arm == "fixed" else report["weights"])
            require(
                size == len(sweep) and all(len(point) == len(units) for point in sweep),
                "Incomplete sweep",
            )
        sets[key] = {
            "choices": report["selected"],
            "matched": matched,
            "data": {
                arm: [[round(v, 4) for v in point] for point in sweep]
                for arm, sweep in layer["team_mean"].items()
            },
        }
    return {
        "labels": LABELS,
        "views": VIEWS,
        "units": units,
        "sets": sets,
        "meetings": first["meetings"],
        "teams": len(first["teams"]),
        "triggers": first["triggers"],
        "hours": round(first["recording_us"] / 3_600_000_000, 2),
        "coverage": first["coverage"]["handover"],
        "idle": first["coverage"]["idle"]["gaps"],
        "waits": first["fixed_ms"],
        "weights": first["weights"],
    }


def generate(data):
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return PAGE.replace("__DATA__", raw)


def build():
    paths = {
        name: EXPERIMENT / ("gap_" + name + ".json")
        for name in ("results", "secondary_results", "audit", "secondary_audit")
    }
    reports = {k: json.loads(path.read_bytes()) for k, path in paths.items()}
    for pre in ("", "secondary_"):
        require(
            reports[pre + "audit"]["results"] == digest(paths[pre + "results"]),
            "Unverified curve",
        )
    more = reports["secondary_results"]
    require(more["original_results"] == digest(paths["results"]), "Unmatched curve")
    data = payload(reports["results"]["test"], more["test"], more["diagnostics"])
    encoded = generate(data).encode()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    draft = OUTPUT.with_suffix(".html.part")
    draft.write_bytes(encoded)
    draft.replace(OUTPUT)
    print(OUTPUT, digest(OUTPUT), len(encoded))


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AMI endpoint decisions</title>
<style>
:root{color-scheme:light dark;--ink:var(--foreground,light-dark(#172231,#e6e8ef));--soft:color-mix(in srgb,var(--ink) 24%,var(--muted-foreground,light-dark(#536372,#a3adbc)));--line:var(--border,light-dark(#dbe1e7,#364251));--accented:var(--primary,light-dark(#136a68,#75d8d5));--dim:color-mix(in srgb,var(--ink) 6%,transparent)}
*{box-sizing:border-box}body{margin:0;font:13px/1.45 var(--font-sans,system-ui,sans-serif);color:var(--ink);font-variant-numeric:tabular-nums}main{width:100%;max-width:940px;margin:0 auto}strong{font-weight:600}
#sample,.note,#hover,#axes,.key{color:var(--soft);font-size:12px}#sample{letter-spacing:.01em}#coverage{margin:3px 0 13px;font-size:14px}
.controls,.key,.row{display:flex;align-items:center;flex-wrap:wrap;gap:6px 12px}.controls{justify-content:space-between}label{display:inline-flex;align-items:center;gap:6px;font-size:12px;color:var(--soft)}
select,button{font:inherit;color:var(--ink);background:transparent;min-height:30px;border:1px solid var(--line);border-radius:6px;padding:4px 8px;cursor:pointer;max-width:100%}option{color:var(--ink);background:var(--card,Canvas)}
button[aria-pressed=true]{background:var(--dim);border-color:var(--soft);font-weight:600}button:focus-visible,select:focus-visible,svg:focus-visible{outline:2px solid var(--accented);outline-offset:2px}
.key{margin:10px 0 2px}.key span{display:inline-flex;align-items:center;gap:5px;white-space:nowrap}.swatch{display:inline-block;width:17px;height:0;border-top:2px solid}.strip{display:inline-flex;gap:4px}
svg{display:block;width:100%;height:267px;touch-action:pan-y}svg text{font:11px var(--font-sans,system-ui,sans-serif);fill:var(--soft)}svg .grid{stroke:var(--line);stroke-width:1}
#axes{display:flex;justify-content:space-between;gap:12px;margin-top:4px}#axes span:last-child{text-align:right}#hover{min-height:24px;border-bottom:1px solid var(--line);padding:2px 0 7px}
.row{justify-content:space-between;margin:12px 0 6px}.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:12px;white-space:nowrap}th,td{padding:5px 7px;text-align:right;border-bottom:1px solid var(--line)}th{color:var(--soft);font-weight:500}th:first-child,td:first-child{text-align:left;padding-left:0}td:last-child,th:last-child{padding-right:0}tr.featured{font-weight:600}td i{display:inline-block;width:7px;height:7px;margin-right:6px;border-radius:50%}
.note{margin:8px 0 0}summary{cursor:pointer;font-size:12px;padding:8px 0 2px}#matched{margin-top:4px}
@media(max-width:500px){.controls,.row{gap:5px}label{justify-content:space-between;width:100%}select{min-width:64%;max-width:78%}.key{gap:4px 10px}#hover{min-height:40px}.scroll table{font-size:11.5px}th,td{padding:5px}svg{height:248px}}
</style></head><body><main>
<div id="sample"></div><div id="coverage"></div>
<div class="controls">
<label>Delay<select id="x"><option value="delay_ms">Clear handovers</option><option value="idle_ms">Long silences</option></select></label>
<label>Count<select id="y"></select></label>
<label>Control<select id="control"></select></label>
</div>
<div id="legend" class="key"></div>
<div id="axes"><span id="ylabel"></span><span>Left is faster · Down is fewer</span></div>
<svg id="plot" tabindex="0" role="img" aria-label="Release rate against capped delay. Use left and right arrow keys to inspect all points."></svg>
<div id="hover" aria-live="polite"></div>
<div class="row"><strong>Choices frozen on development teams</strong>
<span class="strip"><button id="harm" aria-pressed="true">Fewer flags</button><button id="speed" aria-pressed="false">Less delay</button></span></div>
<div class="scroll"><table><thead><tr><th>Policy</th><th>Flags/h</th><th>Handoff<br>ms</th><th>Idle<br>ms</th><th>Holds/h</th><th>New voice<br>overlap/h</th></tr></thead><tbody id="table"></tbody></table></div>
<div class="note" id="choice"></div>
<details open><summary id="matchedLabel"></summary>
<div class="scroll"><table id="matched"><thead><tr><th>Control sweep</th><th>Primary · 95% interval</th><th>Balanced · 95% interval</th></tr></thead><tbody id="gains"></tbody></table></div>
<div class="note">Paired bootstrap over five teams. Both policies use the same control sweeps. Gains compare against the best mixture of two settings at the same or lower opposing cost. Intervals use feasible matches.</div></details>
<details><summary>Definitions and limits</summary>
<div class="note">Flags count each release once for word occupancy, recording edge, unsupported timing, repetition or a same-speaker hold within 1.2 s. The new speaker measure counts supported releases in the first 160 ms of aligned speech after a clear handover. Long silence starts at 1.6 s.</div>
<div class="note">All policies share the same automatic triggers and cancel on renewed activity. Small + cue uses a learned filled-pause score. Balanced also rewards timely long-silence detection. AMI word times are forced aligned. These are meeting proxies for reply timing.</div></details>
</main>
<script id="values" type="application/json">__DATA__</script>
<script>
const d=JSON.parse(document.getElementById('values').textContent), by=id=>document.getElementById(id), fmt=(n,k=1)=>n.toLocaleString('en-US',{minimumFractionDigits:k,maximumFractionDigits:k}), index=k=>d.units.indexOf(k);
const options=(element,pairs)=>pairs.forEach(([key,name])=>element.add(new Option(name,key)));
options(by('y'),Object.entries(d.views));
options(by('control'),Object.entries(d.labels).filter(([k])=>!['fixed','vad','small_cue'].includes(k)));
by('control').value='v5';
by('sample').textContent='Held AMI · '+d.meetings+' meetings · '+d.teams+' teams · '+fmt(d.hours,2)+' h · '+fmt(d.triggers,0)+' automatic triggers';
const cov=d.coverage;
by('coverage').innerHTML='<strong>'+fmt(cov.reachable,0)+' of '+fmt(cov.gaps,0)+' clear handovers</strong> reachable. '+fmt(cov.no_trigger,0)+' had no in-gap trigger.';
const plot=by('plot'), colors=['var(--muted-foreground,#8390a3)','var(--chart-4,#c78329)','var(--chart-5,#9460ca)','var(--chart-1,#168579)','var(--chart-2,#3679d0)'];
let criterion='harm_per_hour',marks=[],active=0;
function layers(){
  const c=by('control').value;
  const descriptors=[['primary','fixed','Silence'],['primary','vad','VAD only'],['primary',c,d.labels[c]],['primary','small_cue','Small + cue'],['secondary','small_cue','Balanced']];
  return descriptors.map(([set,arm,name],i)=>{
    const state=d.sets[set], choice=arm==='fixed'?['fixed',3]:state.choices[arm][criterion];
    return {set,arm,name,color:colors[i],dash:['6 4','2 4','9 4 2 4','','6 2'][i],curve:state.data[arm],selected:choice,point:state.data[choice[0]][choice[1]]};
  });
}
function updateTable(items){
  const harm=criterion==='harm_per_hour', control=by('control').value;
  by('harm').setAttribute('aria-pressed',String(harm));by('speed').setAttribute('aria-pressed',String(!harm));
  by('table').innerHTML=items.map((s,i)=>{
    const p=s.point, fixed=s.selected[0]==='fixed';
    return '<tr class="'+(i>2?'featured':'')+'"><td><i style="background:'+s.color+'"></i>'+s.name+(fixed?' · 608':'')+'</td>'+[0,1,2,index('hold_per_hour'),index('incoming_per_hour')].map(j=>'<td>'+fmt(p[j],j===1||j===2?0:1)+'</td>').join('')+'</tr>';
  }).join('');
  by('choice').textContent='Small + cue is the primary policy. Balanced fell back to 608 ms on development. Team means include '+fmt(cov.not_reachable,0)+' unreachable handovers. Misses and late releases cost 1,600 ms. Idle delay uses all '+fmt(d.idle,0)+' long gaps.';
  const suffix=harm?'Fewer flags per hour at matched handover delay':'Milliseconds saved at matched flag rate';
  by('matchedLabel').textContent=suffix;
  function interval(data){
    const [gain,ci,lost]=data;
    if(gain===null||!ci)return 'No match';
    const f=v=>(v>0?'+':'')+fmt(v,Math.abs(v)<0.1&&v!==0?2:1);
    return f(gain)+' ['+f(ci[0])+', '+f(ci[1])+']'+(lost?' · '+lost+' unmatched':'');
  }
  by('gains').innerHTML=['fixed','vad',control].map(key=>'<tr><td>'+d.labels[key]+'</td>'+['primary','secondary'].map(set=>'<td>'+interval(d.sets[set].matched[criterion][key])+'</td>').join('')+'</tr>').join('');
}
function draw(){
  const w=plot.clientWidth,h=plot.clientHeight;if(w<150||h<80)return;
  const items=layers(),X=index(by('x').value),Y=index(by('y').value);
  by('legend').innerHTML=items.map(item=>'<span><i class="swatch" style="border-color:'+item.color+';border-top-style:'+(item.dash?'dashed':'solid')+'"></i>'+item.name+'</span>').join('');
  by('ylabel').textContent=d.views[by('y').value]+' / hour';
  updateTable(items);
  const points=items.flatMap(s=>s.curve),l=43,r=w-16,t=12,b=h-46;
  const xmin=Math.max(0,Math.floor(Math.min(...points.map(p=>p[X]))/200)*200-20),xmax=1620;
  const top=Math.max(0.5,...points.map(p=>p[Y])),base=Math.pow(10,Math.floor(Math.log10(top/4))),step=[1,2,2.5,5,10].map(n=>n*base).find(n=>4*n>=top),ymax=step*4;
  const x=v=>l+(r-l)*(v-xmin)/(xmax-xmin),y=v=>b-(b-t)*v/ymax;
  let content='';
  for(let i=0;i<=4;i++){
    const v=i*step,py=y(v);
    content+='<path class="grid" d="M'+l+' '+py+'H'+r+'"/><text text-anchor="end" x="'+(l-6)+'" y="'+(py+4)+'">'+fmt(v,step<1?2:step%1?1:0)+'</text>';
  }
  const tickStep=(w<440&&xmin<600)?400:(w<550?300:200);
  for(let v=1600;v>=xmin;v-=tickStep){
    const px=x(v);
    content+='<path class="grid" d="M'+px+' '+t+'V'+b+'"/><text text-anchor="middle" x="'+px+'" y="'+(b+18)+'">'+v+'</text>';
  }
  content+='<text x="'+((l+r)/2)+'" y="'+(h-5)+'" text-anchor="middle">'+(X===1?'Capped handover delay':'Capped idle delay')+' (ms)</text>';
  marks=[];
  for(const item of items){
    const coords=item.curve.map(p=>[x(p[X]),y(p[Y])]);
    content+='<polyline fill="none" stroke="'+item.color+'" stroke-linejoin="round" stroke-width="1.9" stroke-dasharray="'+item.dash+'" points="'+coords.map(a=>a.join(',')).join(' ')+'"/>';
    coords.forEach(([a,b],i)=>{
      marks.push({a,b,item,i,p:item.curve[i]});
      content+='<circle cx="'+a+'" cy="'+b+'" r="1.8" fill="'+item.color+'"/>';
    });
  }
  for(const item of items){
    if(item.arm!==item.selected[0])continue;
    const a=x(item.point[X]),b=y(item.point[Y]);
    content+='<circle cx="'+a+'" cy="'+b+'" r="4.7" fill="'+item.color+'" stroke="var(--background,Canvas)" stroke-width="1.4"/>';
    if(item.arm==='fixed')content+='<text x="'+(a+8)+'" y="'+(b-9)+'">608 ms</text>';
  }
  plot.innerHTML=content+'<circle id="highlight" r="7" stroke="var(--ink)" stroke-width="1.1" fill="none"/>';
  show(marks.findIndex(m=>m.item.arm==='fixed'&&m.i===3));
}
function show(i){
  if(!marks.length)return;
  active=(i+marks.length)%marks.length;
  const {a,b,item,p,i:idx}=marks[active];
  by('highlight').setAttribute('cx',a);by('highlight').setAttribute('cy',b);
  const price=item.arm==='fixed'?d.waits[idx]+' ms wait':'weight '+Number(d.weights[idx].toPrecision(3));
  by('hover').textContent=item.name+' · '+price+' · '+fmt(p[index(by('x').value)],0)+' ms · '+fmt(p[index(by('y').value)],2)+' per hour';
}
plot.addEventListener('pointermove',e=>{
  const box=plot.getBoundingClientRect();let dist=Infinity,nearest=0;
  marks.forEach(({a,b},i)=>{const delta=(e.clientX-box.left-a)**2+(e.clientY-box.top-b)**2;if(delta<dist){nearest=i;dist=delta;}});
  show(nearest);
});
plot.addEventListener('keydown',e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();show(active+(e.key==='ArrowLeft'?-1:1));}});
for(const id of ['x','y','control'])by(id).addEventListener('change',draw);
by('harm').onclick=()=>{criterion='harm_per_hour';draw()};
by('speed').onclick=()=>{criterion='delay_ms';draw()};
new ResizeObserver(draw).observe(plot);
draw();
</script></body></html>"""


if __name__ == "__main__":
    build()
