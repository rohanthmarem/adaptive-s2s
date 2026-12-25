import base64
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from moshi_tone_viz import embedded_fonts

OUT = ROOT / "out/overnight-post"
TEMPLATE = ROOT / "scripts/moshi_tone_post.html"
MOSHI, QWEN, HUMAN, GREY = "var(--sad)", "var(--excited)", "var(--plain)", "var(--flat)"
DEMO = [28, 29, 30, 31, 12, 8, 4]


def load(path):
    return json.loads((ROOT / path).read_text())


def pct(v):
    return f"{100 * v:.0f}%"


def above_guessing(rows, chance):
    top = 1 - chance
    out = ['<div class="bars">']
    for label, value, color in rows:
        lift = max(0.0, value - chance)
        out.append(f'<div class="row"><span>{html.escape(label)}</span><span class="track">'
                   f'<span class="fill" style="width:{100 * lift / top:.1f}%;background:{color}"></span></span>'
                   f'<b>+{100 * lift:.0f}</b></div>')
    out.append("</div>")
    return "".join(out)


def audio_tag(path):
    data = base64.b64encode((ROOT / path).read_bytes()).decode()
    return f'<audio controls preload="none" src="data:audio/mpeg;base64,{data}"></audio>'


def demo_cards():
    from omni_lora import split_reply

    replies = load("out/adaptive/demo/replies.json")
    cards = []
    for i in DEMO:
        row, base = replies["tone-lora"][i], replies["base"][i]
        delivery, tone_text = split_reply(row["reply"])
        cards.append(
            f'<div class="card"><div class="cardhead"><span>{html.escape(row["scene"].replace("actor ", "actor "))}</span><b>{html.escape(row["emotion"])} voice</b></div>'
            f'<p class="said">“{html.escape(row["text"])}”</p>{audio_tag(f"out/overnight/audio/in{i}.mp3")}'
            f'<div class="who">base qwen</div><p>{html.escape(split_reply(base["reply"])[1])}</p>{audio_tag(f"out/overnight/audio/base{i}.mp3")}'
            f'<div class="who">tone lora · <i>{html.escape(delivery.lower())}</i></div><p>{html.escape(tone_text)}</p>{audio_tag(f"out/overnight/audio/tone{i}.mp3")}</div>')
    return '<div class="cards">' + "".join(cards) + "</div>"


def figures():
    m12 = load("out/real/crema-d-m12/summary.json")
    logistic = load("out/real/crema-d-m12/probe_logistic.json")
    nested = load("out/real/crema-d-m12/acoustic_nested.json")
    f = {}
    f["inside"] = above_guessing([
        ("read from inside Qwen", logistic["qwen3-omni"]["rows"][-1]["after"], QWEN),
        ("read from inside Moshi", logistic["moshi"]["rows"][-1]["after"], MOSHI),
        ("people listening", m12["human_majority"][0], HUMAN),
        ("pitch + loudness toolkit", nested["acoustics_only"], GREY),
        ("Qwen, when you ask it", m12["qwen3-omni"]["asked"][0], QWEN),
    ], 1 / 6)
    f["demo"] = demo_cards()
    return f


EXTRA_CSS = """
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:12px}
.card{background:var(--paper);box-shadow:inset 0 0 0 1px var(--rule-strong);padding:12px;display:flex;flex-direction:column;gap:6px;font:13px/1.5 var(--sans);color:var(--ink);min-width:0}
.card p{margin:0}.card .said{font:300 15px/1.45 var(--serif)}
.cardhead{display:flex;justify-content:space-between;gap:8px;color:var(--ink-3);font:11px/1.3 var(--mono)}
.cardhead b{color:var(--accent);font-weight:500}
.card .who{margin-top:6px;color:var(--ink-3);font:11px/1.3 var(--mono);text-transform:lowercase}
.card audio{width:100%;height:32px}
.bars .row{grid-template-columns:220px minmax(0,1fr) 44px}
.ex{margin:28px 0;padding:16px 18px;background:var(--surface);box-shadow:var(--shadow-border);font:15px/1.55 var(--sans);display:grid;grid-template-columns:110px minmax(0,1fr);gap:8px 14px}
.ex dt{color:var(--ink-3);font:11px/1.9 var(--mono);text-transform:lowercase}
.ex dd{margin:0;min-width:0}
.ex dd.voice{color:var(--accent)}
.ex dd.reply{font:300 17px/1.5 var(--serif)}
.ex dd.bad{color:var(--frustrated)}
@media (max-width:480px){.ex{grid-template-columns:1fr;gap:2px}.ex dd{margin-bottom:8px}}
@media (max-width:640px){.bars .row{grid-template-columns:130px minmax(0,1fr) 38px}}
"""

SCRIPT = """<script>
document.getElementById('mode').onclick=()=>{const m=document.documentElement.dataset.mode==='dark'?'light':'dark';document.documentElement.dataset.mode=m;try{localStorage.setItem('mode',m)}catch(e){}};
const prose=document.getElementById('prose'),words=prose.innerText.trim().split(/\\s+/).length,mins=Math.max(1,Math.round(words/230));
document.getElementById('words').textContent=words.toLocaleString('en-US');document.getElementById('read').textContent=mins+' min';document.getElementById('readline').textContent=mins+' min read';
const heads=[...prose.querySelectorAll('h2')];
const tocItems=heads.map(h=>`<li><a href="#${h.id}" data-h="${h.id}">${h.textContent}</a></li>`).join('');
document.getElementById('toc').innerHTML=tocItems;document.getElementById('toc-mobile').innerHTML=tocItems;
const bar=document.querySelector('.progress i');
function onScroll(){const max=document.documentElement.scrollHeight-innerHeight;bar.style.transform=`scaleX(${max>0?scrollY/max:0})`;let active=heads[0];for(const h of heads)if(h.getBoundingClientRect().top<innerHeight*.3)active=h;document.querySelectorAll('#toc a').forEach(a=>a.classList.toggle('is-active',a.dataset.h===active.id))}
addEventListener('scroll',onScroll,{passive:true});onScroll();
</script>"""


def build():
    template = TEMPLATE.read_text()
    head = template[: template.index('<main id="main" class="content">')]
    head = head.replace("<title>Does Moshi Hear Tone</title>", "<title>Hears It, Doesn't Use It</title>")
    head = re.sub(r'<meta name="description" content="[^"]*">',
                  '<meta name="description" content="Two speech models, real actors, and one night of tests on whether they understand the tone of your voice.">', head)
    head = head.replace("11.15.26</b>", "11.17.26</b>").replace("moshi, interpretability</b>", "moshi, qwen, interpretability</b>")
    head = head.replace("</style>", EXTRA_CSS + "</style>").replace("__FONTS__", embedded_fonts(ROOT / "out/tone-probe/fonts"))
    body = (ROOT / "scripts/overnight_post_body.html").read_text()
    for key, value in figures().items():
        body = body.replace("{{" + key + "}}", value)
    if "{{" in body:
        raise ValueError("unfilled figure slot: " + body[body.index("{{"):body.index("{{") + 30])
    OUT.mkdir(parents=True, exist_ok=True)
    page = head + body + SCRIPT
    page = re.sub(r"^<!doctype html>\s*<html[^>]*><head>", "", page)
    page = page.replace("</style></head>\n<body>", "</style>").replace("</style></head><body>", "</style>")
    page = page.replace("if(!m)m=matchMedia", "if(!m)m=document.documentElement.dataset.theme||null;if(!m)m=matchMedia")
    (OUT / "hears-it-doesnt-use-it.html").write_text(page)
    print(OUT / "hears-it-doesnt-use-it.html")


if __name__ == "__main__":
    build()
