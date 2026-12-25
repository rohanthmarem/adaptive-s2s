import argparse
import html
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "out/overnight"
COLORS = {"moshi": "var(--moshi)", "qwen3-omni": "var(--qwen)", "human": "var(--human)", "floor": "var(--floor)"}


def load(path):
    path = ROOT / path
    return json.loads(path.read_text()) if path.exists() else None


def pct(value):
    return "–" if value is None else f"{100 * value:.0f}%"


def line_chart(series, chance=None, references=(), title="", width=680, height=300, ymax=0.9):
    left, right, top, bottom = 52, 120, 14, 42
    def x(t):
        return left + t * (width - left - right)
    def y(v):
        return top + (1 - v / ymax) * (height - top - bottom)
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">']
    for v in [i / 10 for i in range(0, int(ymax * 10) + 1)]:
        parts.append(f'<line x1="{left}" x2="{width - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>')
        parts.append(f'<text x="{left - 8}" y="{y(v) + 4:.1f}" text-anchor="end" class="tick">{int(v * 100)}%</text>')
    for t, label in ((0, "input"), (0.5, "middle"), (1, "last layer")):
        parts.append(f'<text x="{x(t):.1f}" y="{height - bottom + 18}" text-anchor="{"start" if t == 0 else "end" if t == 1 else "middle"}" class="tick">{label}</text>')
    if chance is not None:
        parts.append(f'<line x1="{left}" x2="{width - right}" y1="{y(chance):.1f}" y2="{y(chance):.1f}" class="chance"/>')
        parts.append(f'<text x="{width - right + 6}" y="{y(chance) + 4:.1f}" class="tick">chance</text>')
    for value, label, color in references:
        parts.append(f'<line x1="{left}" x2="{width - right}" y1="{y(value):.1f}" y2="{y(value):.1f}" stroke="{color}" stroke-dasharray="6 4" stroke-width="1.5"/>')
        parts.append(f'<text x="{width - right + 6}" y="{y(value) + 4:.1f}" class="tick" style="fill:{color}">{html.escape(label)}</text>')
    for points, color, dashed, label in series:
        if not points:
            continue
        d = " ".join(f'{"M" if i == 0 else "L"}{x(t):.1f} {y(v):.1f}' for i, (t, v) in enumerate(points))
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.5" {"stroke-dasharray=\"5 4\"" if dashed else ""}/>')
        t, v = points[-1]
        parts.append(f'<circle cx="{x(t):.1f}" cy="{y(v):.1f}" r="3.5" fill="{color}"/>')
        parts.append(f'<text x="{x(t) + 8:.1f}" y="{y(v) + 4:.1f}" class="tick" style="fill:{color};font-weight:600">{html.escape(label)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def curve(rows, key, layers):
    points = [(((r["layer"] + 1) / layers), r[key]) for r in rows if r.get(key) is not None]
    return sorted(points)


def bars(rows, chance=None, ymax=1.0):
    out = ['<div class="bars">']
    for label, value, color, note in rows:
        if value is None:
            continue
        out.append(f'<div class="bar-row"><span class="bar-label">{html.escape(label)}</span>'
                   f'<span class="bar-track"><i style="width:{100 * value / ymax:.1f}%;background:{color}"></i>'
                   + (f'<b class="bar-chance" style="left:{100 * chance / ymax:.1f}%"></b>' if chance else "")
                   + f'</span><span class="bar-value">{pct(value)}</span><span class="bar-note">{html.escape(note)}</span></div>')
    out.append("</div>")
    return "".join(out)


def section(title, eyebrow, body):
    return f'<section><span class="eyebrow">{html.escape(eyebrow)}</span><h2>{html.escape(title)}</h2>{body}</section>'


def table(headers, rows):
    head = "".join(f"<th scope=\"col\">{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td{' class=\"n\"' if i else ''}>{html.escape(str(c))}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def layer_span(probe):
    moshi = [r["accuracy"] for r in probe if r["layer"] >= 0]
    low, high = pct(min(moshi)), pct(max(moshi))
    return high if low == high else f"{low[:-1]}–{high}"


def trelis_sections():
    blocks = []
    bursts = load("out/trelis/bursts/summary.json")
    if bursts:
        comparisons = [("Laugh vs plain speech", bursts["events"], bursts["laugh"], "speak_prob_control"),
                       ("Speech after a laugh vs plain speech", bursts["events"], bursts["post"], "speak_prob_control"),
                       ("Speech before (leakage check)", bursts["events"], bursts["pre"], "speak_prob_control")]
        pause = bursts.get("pause_control")
        if pause:
            comparisons += [("Laugh vs silent pause", pause["events"], pause["laugh"], "speak_prob_pause"),
                            ("Speech after a laugh vs after a silent pause", pause["events"], pause["post"], "speak_prob_pause"),
                            ("Speech before (leakage check)", pause["events"], pause["pre"], "speak_prob_pause")]
        rows = [[name, events, pct(next(r["accuracy"] for r in part["probe"] if r["layer"] < 0)), layer_span(part["probe"]),
                 f"{part['speak_prob_real']:.3f} vs {part[control]:.3f}"] for name, events, part, control in comparisons]
        blocks.append(section("Real conversation: Moshi holds on to a laugh, but does not act on it", "Laughter, Moshi",
                              f"<p>{bursts['events']} laughs from {bursts['recordings']} YODAS3 recordings in Trelis/s2s-pre-training-yodas3-mimi, fed to Moshi as the other speaker with Moshi's own streams held silent. Each laugh pairs with a laugh-free window from the same recording, or with a silent pause of the same length. Probes train on some recordings and test on held-out ones (chance {pct(bursts['chance'])}). The input-embedding column sees only the current codec frame; Moshi's layers carry context.</p>"
                              + table(["Comparison", "Events", "Input embedding", "Moshi layers 3-31", "Speak probability, real vs control"], rows)
                              + "<p>Speech after a laugh looks different inside Moshi from speech after an equally long silence. The state remembers the laugh, not just a gap. Moshi's chance of starting to speak barely moves. We did not try a probe on several seconds of raw codec frames, so this shows the laugh persists in the state, not that Moshi acts on it.</p>"))
    rows = []
    for label, path in (("All turn pairs", "out/trelis/entrainment/summary.json"), ("Gap of 0.3 s or more", "out/trelis/entrainment/summary_gap0.3.json")):
        data = load(path)
        if data:
            tag, rate = data["emotion_tag"], data["speaking_rate"]
            rows.append([label, tag["pairs"], pct(tag["agreement"]), pct(tag["null_mean"]), f"{tag['p']:.3f}", pct(tag["agreement_lag_4"]),
                         f"{rate['r_adjacent']:+.3f}", f"{rate['p']:.3f}"])
    if rows:
        blocks.append(section("Do speakers follow each other's tone? Barely", "Turn-following",
                              "<p>Adjacent turns by different speakers in two-speaker recordings. Emotion tags come from machine labels. Speaking rate is words per second, z-scored within each speaker. The null shuffles the second speaker's turns within each recording. 'Four turns back' pairs the reply with an earlier turn by the same first speaker. Overlapping turns can share audio, so the 0.3 second gap run is the clean one.</p>"
                              + table(["Pairs", "Turn pairs", "Same emotion tag", "Shuffled", "p", "Four turns back", "Rate correlation", "p"], rows)))
    return blocks


def extra_sections():
    blocks = []
    synth = load("out/emotions/probe_logistic.json")
    crossed = load("out/emotions/crossed_probe.json")
    if synth and crossed:
        layers = {"moshi": 32, "qwen3-omni": 48}
        series = []
        for model, name in (("moshi", "Moshi"), ("qwen3-omni", "Qwen3-Omni")):
            series.append((curve(synth[model]["rows"], "after", layers[model]), COLORS[model], False, f"{name}, familiar"))
            series.append((curve(crossed[model]["rows"], "after", layers[model]), COLORS[model], True, f"{name}, unseen sentences"))
        blocks.append(section("Same contrast on synthetic voices", "Readable",
                              "<p>Qwen3-TTS clips, 12 requested emotions, held-out voice. Moshi keeps the signal at its reply point. Qwen's general signal fades.</p>"
                              f"<figure>{line_chart(series, chance=1 / 12, title='Synthetic reply-point probe', ymax=0.6)}</figure>"))
    rows = []
    for label, path in (("Real speech, 24 actors", "out/real/crema-d/acoustic_nested.json"), ("Real speech, 12 actors", "out/real/crema-d-m12/acoustic_nested.json"),
                        ("Synthetic voices", "out/emotions/acoustic_nested.json")):
        data = load(path)
        if not data:
            continue
        for model, entries in data["models"].items():
            best = max((e for e in entries if e["site"] == "during"), key=lambda e: e["raw"])
            rows.append([label, model, f"layer {best['layer']}", pct(best["raw"]), pct(best["erased"]), pct(best["erased_shuffled_control"]),
                         pct(data["acoustics_only"]), pct(data["chance"])])
    if rows:
        blocks.append(section("Not just pitch and loudness", "Beyond acoustics",
                              "<p>We removed everything predictable from the 88 eGeMAPS features from the activations, within each cross-validation fold. A shuffled-feature erasure of the same size is the control.</p>"
                              + table(["Data", "Model", "Layer", "Raw", "After erasure", "Shuffled control", "Acoustics alone", "Chance"], rows)))
    rows = []
    for name in ("base", "tone-lora", "scrambled-lora", "notag-lora", "tone-minus-scrambled"):
        data = load(f"out/adaptive/{name}/reply_preference_summary.json")
        if data and "all" in data:
            for split, v in data.items():
                rows.append([name, split, v["n"], pct(v["chance"]), pct(v["audio_prefers_matched_reply"]), pct(v["words_only_prefers_matched_reply"]), pct(v["audio_minus_words"])])
    if rows:
        blocks.append(section("Does hearing the tone make the right reply more likely?", "Use",
                              "<p>Likelihood of the reply written for each emotion of the same sentence, scored after the audio and after the transcript alone.</p>"
                              + table(["Model", "Test split", "Clips", "Chance", "Audio", "Transcript only", "Audio minus transcript"], rows)))
    fc_rows = []
    for label, path in (("Real speech (12 actors)", "out/real/crema-d-m12/qwen3-omni/forced_choice_summary.json"), ("Synthetic", "out/emotions/qwen3-omni/forced_choice_summary.json"),
                        ("RAVDESS", "out/real/ravdess/qwen3-omni/forced_choice_summary.json")):
        data = load(path)
        if not data:
            continue
        for key, v in data.items():
            if key.startswith("condition"):
                fc_rows.append([label, key.replace("condition ", ""), pct(v["raw_argmax"]), pct(v["says_neutral"]), pct(v["calibrated_6_numbers"])])
    if fc_rows:
        blocks.append(section("Is 'neutral' a reporting bias?", "Report",
                              "<p>Probability mass on each emotion word as the first answer token. 'Recalibrated' fits a small logistic model on those emotion probabilities using other speakers. This removes the pull toward 'neutral'.</p>"
                              + table(["Data", "Prompt", "Top answer correct", "Top answer is neutral", "Recalibrated"], fc_rows)))
    conflict = load("out/conflict/qwen3-omni/summary.json")
    if conflict:
        rows = [[k, v.get("n"), pct(v.get("asked_says_voice")), pct(v.get("asked_says_words")), pct(v.get("reply_follows_voice")), pct(v.get("reply_follows_words"))]
                for k, v in conflict.items() if isinstance(v, dict) and "asked_says_voice" in v]
        blocks.append(section("When words and voice disagree", "Conflict",
                              "<p>Emotionally loaded sentences (good news, bad news) read in a matching or clashing voice (Qwen3-TTS, 4 voices). Which does Qwen follow? A probe on the same clips still reads the voice's emotion 57-67% of the time (chance 25%).</p>"
                              + table(["Condition", "Clips", "Asked: says voice", "Asked: says words", "Reply follows voice", "Reply follows words"], rows)))
    cue = load("out/real/cue-ablation/summary.json")
    if cue:
        rows = []
        for layer, values in cue["layers"].items():
            rows.append([f"layer {layer}"] + [pct(values.get(f"after {v}")) for v in ("original", "flat_pitch", "level_loudness", "flat_and_level")])
        rows.append(["first answer token"] + [pct(cue["forced_choice_raw"].get(v)) for v in ("original", "flat_pitch", "level_loudness", "flat_and_level")])
        blocks.append(section("Remove pitch and loudness from the audio itself", "Cue ablation",
                              "<p>Held-out CREMA-D speakers, re-synthesised with pitch flattened to the speaker's neutral median and/or loudness levelled. Probes train on untouched clips of other speakers.</p>"
                              + table(["Reply-point probe", "Original", "Flat pitch", "Level loudness", "Both"], rows)))
    edit = load("out/weight-edit/results.json")
    if edit:
        groups = {}
        for r in edit:
            groups.setdefault((r["kind"], r["gain"]), []).append(r)
        rows = [[kind, f"x{gain:g}", len(g), pct(sum(r["asked"] == r["emotion"] for r in g) / len(g)), pct(sum(r["asked"] == "neutral" for r in g) / len(g)),
                 f"{sum(r['wer'] for r in g) / len(g):.2f}"] for (kind, gain), g in sorted(groups.items())]
        blocks.append(section("Turning the emotion subspace up and down in the weights", "Weight edit",
                              "<p>A rank-5 edit to Qwen's audio-encoder output projection scales only the emotion subspace (learned on training speakers). Gain 0 removes it. Gain 8 amplifies it. A random 5-dim subspace is the control.</p>"
                              + table(["Subspace", "Gain", "Clips", "Asked correct", "Says neutral", "Transcription WER"], rows)))
    meld = load("out/real/meld/qwen3-omni/summary.json")
    if meld:
        rows = [[f"layer {layer}", pct(v["audio_prompt_reply_point"]), pct(v["transcript_only_reply_point"]), pct(v["transcript_plus_audio_positions"])]
                for layer, v in meld["layers"].items()]
        rows.append(["asked 'which emotion?'", pct(meld["asked_with_audio"]), pct(meld["asked_with_transcript_only"]), "–"])
        blocks.append(section("Natural speech: the words carry most of it", "MELD",
                              f"<p>{meld['clips']} utterances from the MELD test split (TV dialogue, 7 emotions, chance {pct(meld['chance'])}), probes held out by speaker. MELD labels were annotated with the video and transcript, so they lean on words. The audio adds little on top of the transcript here.</p>"
                              + table(["Qwen state", "Audio", "Transcript only", "Transcript + audio positions"], rows)))
    moshi_steer = load("out/emotions/moshi/steer/summary.json")
    if moshi_steer:
        rows = [[c["kind"], c["emotion"] or "–", c["layer"], f"x{c['strength']:g}", pct(c.get("probe_is_target")), pct(c.get("probe_is_target_at_baseline")), pct(c.get("reply_changed")), pct(c.get("reply_broken"))]
                for c in moshi_steer["conditions"] if c["kind"] in ("steer", "random")]
        blocks.append(section("Steering Moshi: the state moves, but Moshi stays silent", "Causal, Moshi",
                              f"<p>Same emotion-minus-neutral steering on Moshi ({moshi_steer['baseline_clips']} neutral synthetic clips from 2 held-out voices). Moshi produced no words on 5 of 6 baseline clips, so its replies cannot show an effect. 'Empty or looping' counts silence. The probe column shows the injected direction does reach Moshi's reply-point state.</p>"
                              + table(["Kind", "Direction", "Layer", "Strength", "Probe reads target", "At baseline", "Reply changed", "Empty or looping"], rows)))
    blocks.extend(trelis_sections())
    rows = []
    for name in ("base", "tone-lora", "scrambled-lora", "notag-lora", "tone-minus-scrambled"):
        data = load(f"out/adaptive/{name}/judge_summary.json")
        if data:
            for split, v in data.items():
                rows.append([name, split, v["n"], pct(v["judge_recovers_emotion"]), pct(v["chance"]), f"{v['fit_matched']:.2f}",
                             "–" if v["fit_matched_minus_swapped"] is None else f"{v['fit_matched_minus_swapped']:+.2f}", pct(v["sensible"])])
    if rows:
        blocks.append(section("Teaching Qwen to use what it hears", "Adaptive model",
                              "<p>LoRA (rank 8, attention in all 48 layers, 1,500 steps) on audio paired with tone-appropriate replies. Held-out speakers. 'Unseen sentences' never appeared in training. RAVDESS never appeared in training. The shuffled control trains on the same replies with emotions shuffled within each sentence.</p>"
                              + table(["Model", "Test split", "Clips", "Judge recovers emotion", "Chance", "Fit (1-5)", "Matched minus swapped", "Sensible"], rows)))
    return blocks


def demo_section():
    import subprocess

    data = load("out/adaptive/demo/replies.json")
    if not data or "tone-lora" not in data or "speech" not in data["tone-lora"][0]:
        return None
    from omni_lora import split_reply

    audio = OUT / "audio"
    audio.mkdir(parents=True, exist_ok=True)

    def mp3(source, name):
        target = audio / f"{name}.mp3"
        if not target.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", source, "-ac", "1", "-b:a", "48k", str(target)], check=True)
        return f"audio/{name}.mp3"

    cards = []
    for index, row in enumerate(data["tone-lora"]):
        base = data["base"][index]
        shuffled = data.get("scrambled-lora", [None] * len(data["tone-lora"]))[index]
        _, base_text = split_reply(base["reply"])
        delivery, tone_text = split_reply(row["reply"])
        shuffled_text = split_reply(shuffled["reply"])[1] if shuffled else ""
        cards.append(
            f'<div class="clip"><span class="meta">{html.escape(row["set"])} · {html.escape(row["scene"])} · voice sounds <b>{html.escape(row["emotion"])}</b></span>'
            f'<span>“{html.escape(row["text"])}”</span><audio controls preload="none" src="{mp3(row["file"], f"in{index}")}"></audio>'
            f'<span class="meta">Base Qwen3-Omni</span><span>{html.escape(base_text)}</span>'
            + (f'<audio controls preload="none" src="{mp3(base["speech"], f"base{index}")}"></audio>' if base.get("speech") else "")
            + f'<span class="meta">Tone LoRA · delivery: {html.escape(delivery or "none")}</span><span>{html.escape(tone_text)}</span>'
            f'<audio controls preload="none" src="{mp3(row["speech"], f"tone{index}")}"></audio>'
            + (f'<span class="meta">Shuffled-control LoRA</span><span>{html.escape(shuffled_text)}</span>' if shuffled else "")
            + "</div>")
    return section("Hear it: the same words, different voices, different replies", "Demo",
                   "<p>Inputs the model never trained on. The tone LoRA writes a reply and a delivery cue. Qwen3-TTS (voice Serena) speaks it with that cue. Base replies are spoken with a neutral instruction. Pipeline is staged, not live.</p>"
                   f'<div class="audio-grid">{"".join(cards)}</div>')


HEADER = """<header>
<span class="eyebrow">Adaptive speech-to-speech · overnight research · 17 Nov 2026</span>
<h1>Hears It, Doesn't Use It</h1>
<p class="lede">Do open speech models understand tone and emotion in a voice? Tested on Moshi (full duplex, 7B) and Qwen3-Omni (30B-A3B) with real actors (CREMA-D, 24 speakers), synthetic voices and causal interventions. Both models encode the speaker's emotion far better than crowd raters can label it, yet it barely changes what they say. Qwen can be made to report the emotion by steering one direction. A small LoRA teaches it to answer the voice as well as the words.</p>
<div class="findings">
<div class="finding"><b>They hear it</b>On held-out real speakers, a linear probe recovers the actor's emotion from Qwen's state at the moment it starts replying 65-76% of the time and from Moshi's 64%. Crowd raters given the same audio: 48-51%. About half survives removing the 88 standard acoustic features.</div>
<div class="finding"><b>They barely use it</b>Asked which emotion it hears, Qwen says "neutral" 94% of the time. A classifier reading its replies recovers nothing (7%, chance 8%). Hearing the voice instead of reading the transcript raises the likelihood of the tone-matched reply only from 13% to 17%.</div>
<div class="finding"><b>The words win</b>When a sentence's words and voice clash, Qwen's reply follows the words every time (128 of 128) even though its state still encodes the voice. Flattening pitch removes about a third of the voice signal. Loudness barely matters. On natural TV speech (MELD) the audio adds little over the transcript.</div>
<div class="finding"><b>It is causal and separable</b>Adding the angry direction at layer 3 makes Qwen report "angry" 70% of the time (random directions: never), but its replies do not become tone-appropriate. The tone signal that generalises to new sentences reaches Moshi's decision point. In Qwen it fades from 63% to 40%.</div>
</div>
</header>"""


def build(args):
    blocks = [HEADER]
    m12 = load("out/real/crema-d-m12/summary.json")
    real = load("out/real/crema-d/summary.json")
    logistic_m12 = load("out/real/crema-d-m12/probe_logistic.json")
    crossed_m12 = load("out/real/crema-d-m12/crossed_probe.json")
    e2v = load("out/real/crema-d/emotion2vec/summary.json")
    nested = load("out/real/crema-d/acoustic_nested.json")
    if logistic_m12 and crossed_m12:
        layers = {"moshi": 32, "qwen3-omni": 48}
        series = []
        for model, name in (("moshi", "Moshi"), ("qwen3-omni", "Qwen3-Omni")):
            series.append((curve(logistic_m12[model]["rows"], "after", layers[model]), COLORS[model], False, f"{name}, familiar sentences"))
            series.append((curve(crossed_m12[model]["rows"], "after", layers[model]), COLORS[model], True, f"{name}, unseen sentences"))
        chart = line_chart(series, chance=1 / 6, references=[(m12["human_majority"][0], "crowd raters", COLORS["human"])],
                           title="Emotion decodable at the reply point, real speech")
        blocks.append(section("Both models hear real emotion; only Moshi keeps it general at the decision point", "Readable",
                              f'<p>Held-out-speaker logistic probe on the state where each model starts its reply, CREMA-D (12 actors, 857 clips, same 12 sentences in 6 emotions). Dashed lines also hold out the sentences. The probe must generalise to new words.</p><figure>{chart}</figure>'))
    if real:
        q = real["qwen3-omni"]
        fc = load("out/real/crema-d-m12/qwen3-omni/forced_choice_summary.json")
        rows = [("Emotion2vec specialist (probe)", e2v and e2v["embedding_probe_logistic"], COLORS["floor"], "likely trained on CREMA-D"),
                ("Qwen layers (logistic, best)", logistic_m12 and max(r["during"] for r in logistic_m12["qwen3-omni"]["rows"]), COLORS["qwen3-omni"], "what is inside"),
                ("Qwen reply point, last layer", logistic_m12 and logistic_m12["qwen3-omni"]["rows"][-1]["after"], COLORS["qwen3-omni"], "still inside when answering"),
                ("88 acoustic features alone", nested and nested["acoustics_only"], COLORS["floor"], "eGeMAPS baseline"),
                ("Crowd raters (majority)", real["human_majority"][0], COLORS["human"], "voice only, ~9 raters"),
                ("Qwen first-word probe", q["output_head"][0], COLORS["qwen3-omni"], "output head"),
                ("Qwen answer probabilities, recalibrated", fc and fc.get("calibrated_6_numbers"), COLORS["qwen3-omni"], "6 numbers, bias removed"),
                ("Qwen asked 'which emotion?'", q["asked"][0], COLORS["qwen3-omni"], f"says neutral {q['asked_counts'].get('neutral', 0)} of {real['clips']}")]
        blocks.append(section("Inside versus what it says", "Report",
                              "<p>Same real clips. Everything above the crowd line is information the model has. The bottom rows are what reaches its answer.</p>" + bars(rows, chance=1 / 6)))
    steer = load("out/emotions/qwen3-omni/steer/summary.json")
    if steer:
        rows = []
        for c in steer["conditions"]:
            if c["kind"] == "steer" and c["layer"] == 3:
                rows.append((f"{c['emotion']} direction x{c['strength']:g}: says {c['emotion']}", c["asked_is_target"], COLORS["qwen3-omni"], f"baseline {pct(c['asked_is_target_at_baseline'])}, first-word KL {c['first_word_kl']:.2f}"))
            if c["kind"] == "random" and c["layer"] == 3:
                rows.append((f"random direction x{c['strength']:g}: answer changes", c["asked_changed"], COLORS["floor"], f"first-word KL {c['first_word_kl']:.2f}"))
        blocks.append(section("Steering the emotion direction changes what Qwen reports, not how it replies", "Causal",
                              "<p>Adding the emotion-minus-neutral direction (learned on other voices) to the audio positions at layer 3 of neutral clips.</p>" + bars(rows)))
    blocks.extend(extra_sections())
    demo = demo_section()
    if demo:
        blocks.append(demo)
    blocks.append(section("What this does not show yet", "Limits", """<ul>
<li>Probe labels are the actors' intended emotions. Raters were untrained and unpaid crowd workers. "Above crowd raters" means the model's state carries the acted label better, not that it perceives better.</li>
<li>Synthetic clips come from Qwen3-TTS and are heard by Qwen3-Omni (same vendor). The headline numbers use real CREMA-D actors for that reason.</li>
<li>The adaptive model's targets and its judge are both Qwen3-Omni (text only). Human ratings and a second judge are still needed.</li>
<li>The Mac slept for 2 hours 20 minutes and a stray process swapped for 2 hours overnight. The conflict set, cue ablation, weight edit, MELD, RAVDESS, prompt variants, no-tag LoRA, LoRA arithmetic and Moshi steering ran the next day (17 Nov, 07:42-14:40) on the same code.</li>
<li>Small samples: the weight edit uses 8 clips per emotion, Moshi steering 6 base clips, the conflict set 4 synthetic voices.</li>
<li>Moshi stays silent on most single-turn clips, so its steering shows only that the state moves, not what it would say.</li>
<li>The Trelis laugh and turn-following tests (17 Nov evening) rely on the dataset's machine labels for laughs and emotions. Laugh-free control windows can come from the other speaker in two-speaker recordings. This may explain the slightly above-chance leakage check.</li>
</ul>"""))
    blocks_html = "\n".join(blocks)
    template = (ROOT / "scripts/overnight_report.html").read_text()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.html").write_text(template.replace("__BLOCKS__", blocks_html))
    print(OUT / "report.html", len(blocks), "sections")


def main():
    parser = argparse.ArgumentParser()
    build(parser.parse_args())


if __name__ == "__main__":
    main()
