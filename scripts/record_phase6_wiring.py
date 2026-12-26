from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase6_audio_dataset import (
    Phase6Example,
    build_32clip_wiring_template,
    save_manifest,
    validate_phase6_manifest,
)

TARGET_SR = 16000

DELIVERY_TIPS = {
    "firm": "Speak clearly and decisively—like you are 100% sure and locking it in.",
    "tentative": "Sound slightly hesitant or unsure—slight pause, softer or rising ending, like you might want another option.",
}

RECORDER_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Phase 6 · 32-Clip Wiring Recorder</title>
<style>
  :root {
    --bg: #0f1115;
    --card: #171a21;
    --border: #272c38;
    --text: #eef1f7;
    --muted: #98a2b3;
    --firm: #22c55e;
    --tent: #f59e0b;
    --rec: #ef4444;
    --accent: #6366f1;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    display: flex;
    justify-content: center;
    padding: 24px 16px 48px;
  }
  .wrap { width: 100%; max-width: 680px; }
  .top { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 14px; }
  h1 { font-size: 18px; margin: 0; font-weight: 600; }
  .controls-inline { display: flex; gap: 8px; align-items: center; }
  select, input[type="text"] {
    background: var(--card);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 13px;
  }
  .bar { height: 6px; background: var(--border); border-radius: 999px; overflow: hidden; margin-bottom: 18px; }
  .bar-fill { height: 100%; background: var(--accent); transition: width 0.2s ease; }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 24px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
  }
  .meta { display: flex; justify-content: space-between; align-items: center; font-size: 12px; color: var(--muted); margin-bottom: 14px; }
  .pill {
    display: inline-block;
    padding: 4px 10px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 12px;
    letter-spacing: 0.04em;
    text-transform: uppercase;
  }
  .pill.firm { background: rgba(34, 197, 94, 0.16); color: var(--firm); }
  .pill.tentative { background: rgba(245, 158, 11, 0.16); color: var(--tent); }
  .context {
    background: rgba(255, 255, 255, 0.03);
    border-left: 3px solid var(--border);
    padding: 10px 14px;
    border-radius: 8px;
    color: var(--muted);
    font-size: 14px;
    margin-bottom: 18px;
  }
  .script { font-size: 28px; font-weight: 650; line-height: 1.25; margin: 0 0 10px; }
  .tip { font-size: 13px; color: var(--muted); margin: 0 0 20px; }
  .meter { height: 10px; background: #0b0d12; border-radius: 999px; overflow: hidden; margin-bottom: 20px; border: 1px solid var(--border); }
  .meter-fill { height: 100%; width: 0%; background: var(--firm); transition: width 0.05s linear; }
  .btns { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; margin-bottom: 14px; }
  button {
    border: 1px solid var(--border);
    background: #20242e;
    color: var(--text);
    border-radius: 10px;
    padding: 12px 14px;
    font-size: 14px;
    font-weight: 600;
    cursor: pointer;
  }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  button.rec { background: var(--rec); border-color: var(--rec); color: #fff; }
  button.save { background: var(--accent); border-color: var(--accent); color: #fff; }
  .nav { display: flex; justify-content: space-between; align-items: center; margin-top: 14px; font-size: 13px; color: var(--muted); }
  .status { margin-top: 12px; font-size: 13px; min-height: 20px; color: var(--muted); }
  .saved-badge { color: var(--firm); font-weight: 600; }
  audio { width: 100%; margin-top: 10px; display: none; }
  .kbd { background: #262b36; padding: 2px 6px; border-radius: 5px; font-size: 11px; color: var(--text); }
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <h1>Phase 6 · 32-Clip Wiring Recorder</h1>
    <div class="controls-inline">
      <select id="speakerFilter">
        <option value="all">All speakers</option>
      </select>
      <span id="counter" style="font-size:13px;color:var(--muted)">0 / 32</span>
    </div>
  </div>
  <div class="bar"><div class="bar-fill" id="barFill" style="width:0%"></div></div>
  <div class="card">
    <div class="meta">
      <span id="cardId">—</span>
      <span id="deliveryPill" class="pill firm">FIRM</span>
    </div>
    <div class="context" id="contextBox">—</div>
    <p class="script" id="scriptBox">—</p>
    <p class="tip" id="tipBox">—</p>
    <div class="meter"><div class="meter-fill" id="meterFill"></div></div>
    <div class="btns">
      <button id="recBtn" class="rec">Record (Space)</button>
      <button id="playBtn" disabled>Replay (R)</button>
      <button id="saveBtn" class="save" disabled>Save & Next (Enter)</button>
    </div>
    <audio id="player" controls></audio>
    <div class="status" id="statusBox">Press Record or Space and speak the line naturally.</div>
    <div class="nav">
      <button id="prevBtn">← Prev</button>
      <span><span class="kbd">Space</span> Rec/Stop · <span class="kbd">R</span> Replay · <span class="kbd">Enter</span> Save</span>
      <button id="nextBtn">Next →</button>
    </div>
  </div>
</div>
<script>
let items = [];
let filtered = [];
let idx = 0;
let mediaStream = null;
let audioCtx = null;
let recorder = null;
let chunks = [];
let pendingWav = null;
let analyser = null;
let rafId = null;

function encodeWav16k(float32Samples, sampleRate) {
  const numSamples = float32Samples.length;
  const buf = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buf);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, numSamples * 2, true);
  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const s = Math.max(-1, Math.min(1, float32Samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buf], { type: "audio/wav" });
}

async function blobToWav16k(blob) {
  const arr = await blob.arrayBuffer();
  const decodeCtx = new (window.AudioContext || window.webkitAudioContext)();
  const decoded = await decodeCtx.decodeAudioData(arr);
  const targetRate = 16000;
  const frameCount = Math.max(1, Math.ceil(decoded.duration * targetRate));
  const offline = new OfflineAudioContext(1, frameCount, targetRate);
  const src = offline.createBufferSource();
  src.buffer = decoded;
  src.connect(offline.destination);
  src.start(0);
  const rendered = await offline.startRendering();
  await decodeCtx.close();
  return encodeWav16k(rendered.getChannelData(0), targetRate);
}

function render() {
  const recordedTotal = items.filter(x => x.recorded).length;
  document.getElementById("counter").textContent = recordedTotal + " / " + items.length;
  document.getElementById("barFill").style.width = (items.length ? (100 * recordedTotal / items.length) : 0) + "%";
  if (!filtered.length) return;
  const item = filtered[idx];
  document.getElementById("cardId").innerHTML = item.speaker + " · " + item.script_id + " (" + (idx + 1) + "/" + filtered.length + ")" + (item.recorded ? ' · <span class="saved-badge">Saved</span>' : "");
  const pill = document.getElementById("deliveryPill");
  pill.textContent = item.delivery.toUpperCase();
  pill.className = "pill " + item.delivery;
  document.getElementById("contextBox").textContent = "Assistant: " + (item.context || "");
  document.getElementById("scriptBox").textContent = '"' + item.script_text + '"';
  document.getElementById("tipBox").textContent = item.tip || "";
  pendingWav = null;
  document.getElementById("saveBtn").disabled = true;
  const player = document.getElementById("player");
  if (item.recorded) {
    player.src = "/api/audio?example_id=" + encodeURIComponent(item.example_id) + "&t=" + Date.now();
    player.style.display = "block";
    document.getElementById("playBtn").disabled = false;
  } else {
    player.removeAttribute("src");
    player.style.display = "none";
    document.getElementById("playBtn").disabled = true;
  }
  document.getElementById("statusBox").textContent = item.recorded ? "Already recorded. Replay or re-record anytime." : "Press Record or Space and speak the line naturally.";
}

function applyFilter() {
  const spk = document.getElementById("speakerFilter").value;
  filtered = spk === "all" ? items.slice() : items.filter(x => x.speaker === spk);
  const firstUnrecorded = filtered.findIndex(x => !x.recorded);
  idx = firstUnrecorded >= 0 ? firstUnrecorded : 0;
  render();
}

async function loadStatus() {
  const res = await fetch("/api/status");
  const data = await res.json();
  items = data.items;
  const sel = document.getElementById("speakerFilter");
  const speakers = [...new Set(items.map(x => x.speaker))];
  sel.innerHTML = '<option value="all">All speakers</option>' + speakers.map(s => '<option value="' + s + '">' + s + '</option>').join("");
  applyFilter();
}

function tickMeter() {
  if (!analyser) return;
  const data = new Uint8Array(analyser.fftSize);
  analyser.getByteTimeDomainData(data);
  let sum = 0;
  for (let i = 0; i < data.length; i++) {
    const v = (data[i] - 128) / 128;
    sum += v * v;
  }
  const rms = Math.sqrt(sum / data.length);
  document.getElementById("meterFill").style.width = Math.min(100, rms * 320) + "%";
  rafId = requestAnimationFrame(tickMeter);
}

async function toggleRecord() {
  const btn = document.getElementById("recBtn");
  if (recorder && recorder.state === "recording") {
    recorder.stop();
    btn.textContent = "Record (Space)";
    if (rafId) cancelAnimationFrame(rafId);
    document.getElementById("meterFill").style.width = "0%";
    return;
  }
  if (!mediaStream) {
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const src = audioCtx.createMediaStreamSource(mediaStream);
    analyser = audioCtx.createAnalyser();
    analyser.fftSize = 512;
    src.connect(analyser);
  }
  chunks = [];
  recorder = new MediaRecorder(mediaStream);
  recorder.ondataavailable = e => { if (e.data.size > 0) chunks.push(e.data); };
  recorder.onstop = async () => {
    document.getElementById("statusBox").textContent = "Encoding 16 kHz mono WAV...";
    const rawBlob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
    pendingWav = await blobToWav16k(rawBlob);
    const player = document.getElementById("player");
    player.src = URL.createObjectURL(pendingWav);
    player.style.display = "block";
    document.getElementById("playBtn").disabled = false;
    document.getElementById("saveBtn").disabled = false;
    document.getElementById("statusBox").textContent = "Take ready. Press R to replay or Enter to save & advance.";
  };
  recorder.start();
  btn.textContent = "Stop (Space)";
  document.getElementById("statusBox").textContent = "Recording...";
  tickMeter();
}

async function saveTake() {
  if (!pendingWav || !filtered.length) return;
  const item = filtered[idx];
  document.getElementById("statusBox").textContent = "Saving...";
  const res = await fetch("/api/upload?example_id=" + encodeURIComponent(item.example_id), {
    method: "POST",
    headers: { "Content-Type": "audio/wav" },
    body: pendingWav,
  });
  const data = await res.json();
  if (!res.ok) {
    document.getElementById("statusBox").textContent = "Error: " + (data.error || res.statusText);
    return;
  }
  item.recorded = true;
  if (idx + 1 < filtered.length) idx += 1;
  render();
  document.getElementById("statusBox").textContent = "Saved (" + data.duration_s.toFixed(2) + "s, peak " + data.peak.toFixed(2) + ").";
}

document.getElementById("speakerFilter").onchange = applyFilter;
document.getElementById("recBtn").onclick = toggleRecord;
document.getElementById("playBtn").onclick = () => { const p = document.getElementById("player"); p.currentTime = 0; p.play(); };
document.getElementById("saveBtn").onclick = saveTake;
document.getElementById("prevBtn").onclick = () => { if (idx > 0) { idx -= 1; render(); } };
document.getElementById("nextBtn").onclick = () => { if (idx + 1 < filtered.length) { idx += 1; render(); } };
window.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.code === "Space") { e.preventDefault(); toggleRecord(); }
  else if (e.key === "r" || e.key === "R") { const p = document.getElementById("player"); if (p.src) { p.currentTime = 0; p.play(); } }
  else if (e.code === "Enter" && !document.getElementById("saveBtn").disabled) { e.preventDefault(); saveTake(); }
  else if (e.code === "ArrowLeft" && idx > 0) { idx -= 1; render(); }
  else if (e.code === "ArrowRight" && idx + 1 < filtered.length) { idx += 1; render(); }
});
loadStatus();
</script>
</body>
</html>
"""


def save_recorded_wav(wav_bytes: bytes, dest: Path) -> dict[str, Any]:
    audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        raise ValueError(f"Expected {TARGET_SR} Hz WAV, got {sr} Hz")
    if len(audio) < int(0.15 * TARGET_SR):
        raise ValueError("Recording is too short (<0.15s)")
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-4:
        raise ValueError("Recording appears silent")
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest), np.ascontiguousarray(audio, dtype=np.float32), TARGET_SR, subtype="PCM_16")
    return {
        "path": str(dest),
        "samples": len(audio),
        "duration_s": float(len(audio) / TARGET_SR),
        "peak": peak,
    }


def build_recording_status(rows: list[Phase6Example]) -> dict[str, Any]:
    items = []
    recorded_count = 0
    for row in rows:
        exists = Path(row.audio_path).is_file() and Path(row.audio_path).stat().st_size > 44
        if exists:
            recorded_count += 1
        items.append(
            {
                "example_id": row.example_id,
                "pair_id": row.pair_id,
                "speaker": row.speaker,
                "script_id": row.script_id,
                "script_text": row.script_text,
                "delivery": row.delivery,
                "context": row.history[-1]["text"] if row.history else "",
                "tip": DELIVERY_TIPS.get(row.delivery, ""),
                "audio_path": row.audio_path,
                "recorded": exists,
            }
        )
    return {
        "total": len(rows),
        "recorded": recorded_count,
        "complete": recorded_count == len(rows),
        "items": items,
    }


def create_recorder_server(
    rows: list[Phase6Example],
    manifest_path: Path,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    by_id = {r.example_id: r for r in rows}
    save_manifest(rows, manifest_path)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                raw = RECORDER_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if parsed.path == "/api/status":
                self._send_json(HTTPStatus.OK, build_recording_status(rows))
                return
            if parsed.path == "/api/validate":
                try:
                    summary = validate_phase6_manifest(rows, check_files=True, allow_single_split=True)
                    self._send_json(HTTPStatus.OK, {"valid": True, "summary": summary})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"valid": False, "error": str(exc)})
                return
            if parsed.path == "/api/audio":
                q = urllib.parse.parse_qs(parsed.query)
                eid = (q.get("example_id") or [""])[0]
                row = by_id.get(eid)
                if row is None or not Path(row.audio_path).is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                raw = Path(row.audio_path).read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/api/upload":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            q = urllib.parse.parse_qs(parsed.query)
            eid = (q.get("example_id") or [""])[0]
            row = by_id.get(eid)
            if row is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown example_id: {eid}"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            try:
                info = save_recorded_wav(body, Path(row.audio_path))
                save_manifest(rows, manifest_path)
            except (ValueError, sf.SoundFileError, OSError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, info)

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-root", default="data/phase6_wiring")
    parser.add_argument("--manifest", type=Path, default=Path("out/phase6/wiring_32.jsonl"))
    parser.add_argument("--speakers", nargs=2, default=["spk_01", "spk_02"])
    parser.add_argument("--setup", default="close_mic_quiet")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    rows = build_32clip_wiring_template(
        audio_root=args.audio_root,
        speakers=(args.speakers[0], args.speakers[1]),
        recording_setup=args.setup,
    )
    server = create_recorder_server(rows, args.manifest, host=args.host, port=args.port)
    print(f"Phase 6 recorder ready at http://{args.host}:{args.port} (manifest: {args.manifest})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
