from __future__ import annotations

import argparse
import base64
import json
import re
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
SCENARIOS_PATH = HERE / "scenarios.json"
INDEX_PATH = HERE / "index.html"
SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_id(val: str, fallback: str = "anon") -> str:
    cleaned = SAFE_ID_RE.sub("_", (val or "").strip())[:64]
    return cleaned or fallback


def _audio_quality_check(wav_bytes: bytes) -> dict:
    """Decode WAV payload in memory and compute basic SNR/RMS/clipping diagnostics."""
    import io

    data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    dur_s = len(data) / max(1, sr)
    peak = float(np.max(np.abs(data))) if len(data) else 0.0
    rms = float(np.sqrt(np.mean(data * data))) if len(data) else 0.0
    rms_db = float(20.0 * np.log10(max(rms, 1e-7)))
    clip_frac = float(np.mean(np.abs(data) >= 0.99)) if len(data) else 0.0
    # Frame-level noise floor estimate (10th percentile RMS) vs speech peak (90th percentile RMS)
    hop = max(1, int(sr * 0.02))
    n_frames = len(data) // hop
    if n_frames >= 5:
        frames = data[: n_frames * hop].reshape(n_frames, hop)
        f_db = 10.0 * np.log10(np.maximum(1e-10, np.mean(frames * frames, axis=1)))
        snr_est = float(np.percentile(f_db, 90) - np.percentile(f_db, 10))
    else:
        snr_est = 0.0
    ok = (dur_s >= 0.35) and (dur_s <= 20.0) and (rms_db > -48.0) and (clip_frac < 0.03)
    return {
        "sample_rate": int(sr),
        "duration_s": round(dur_s, 3),
        "rms_db": round(rms_db, 2),
        "peak": round(peak, 4),
        "clip_frac": round(clip_frac, 5),
        "snr_est_db": round(snr_est, 2),
        "quality_ok": bool(ok),
    }


VALID_PREFERRED_ACTIONS = {
    "acknowledge",
    "clarify",
    "wait",
    "acknowledge_direct",
    "clarify_gentle",
    "empathize_support",
    "deescalate_ack",
    "match_warmth",
    "read_sarcasm",
    "wait_hold",
}


class PilotStore:
    def __init__(self, out_dir: Path, completion_code: str = "INKLING_PILOT_DONE"):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.completion_code = completion_code
        self.scenarios = json.loads(SCENARIOS_PATH.read_text())

    def save_consent(self, payload: dict) -> dict:
        pid = _safe_id(payload.get("participant_id", ""), f"p_{int(time.time())}")
        pdir = self.out_dir / "sessions" / pid
        pdir.mkdir(parents=True, exist_ok=True)
        record = {
            "participant_id": pid,
            "study_id": _safe_id(payload.get("study_id", ""), "local"),
            "session_id": _safe_id(payload.get("session_id", ""), "local"),
            "consent_audio_research": bool(payload.get("consent_audio_research")),
            "consent_timestamp": time.time(),
            "mic_check": payload.get("mic_check") or {},
        }
        (pdir / "consent.json").write_text(json.dumps(record, indent=2) + "\n")
        return {"ok": True, "participant_id": pid}

    def save_take(self, payload: dict) -> dict:
        pid = _safe_id(payload.get("participant_id", ""))
        scenario_id = _safe_id(payload.get("scenario_id", ""))
        take_key = _safe_id(payload.get("take_key", "A"))
        pref = str(payload.get("preferred_action", "")).strip()
        if pref not in VALID_PREFERRED_ACTIONS:
            raise ValueError(f"Invalid preferred_action: {pref!r}")
        audio_b64 = payload.get("wav_base64", "")
        if not audio_b64:
            raise ValueError("Missing wav_base64")
        wav_bytes = base64.b64decode(audio_b64)
        quality = _audio_quality_check(wav_bytes)

        pdir = self.out_dir / "sessions" / pid
        pdir.mkdir(parents=True, exist_ok=True)
        fname = f"{scenario_id}_{take_key}.wav"
        wav_path = pdir / fname
        wav_path.write_bytes(wav_bytes)

        rec = {
            "participant_id": pid,
            "study_id": _safe_id(payload.get("study_id", ""), "local"),
            "session_id": _safe_id(payload.get("session_id", ""), "local"),
            "scenario_id": scenario_id,
            "take_key": take_key,
            "intended_delivery": str(payload.get("intended_delivery", "")),
            "kind": str(payload.get("kind", "")),
            "domain": str(payload.get("domain", "")),
            "assistant_prompt": str(payload.get("assistant_prompt", "")),
            "spoken_phrase": str(payload.get("spoken_phrase", "")),
            "preferred_action": pref,
            "certainty_1_to_5": int(payload.get("certainty_1_to_5", 3)),
            "take_order_index": int(payload.get("take_order_index", 0)),
            "rerecord_count": int(payload.get("rerecord_count", 0)),
            "wav_file": fname,
            "quality": quality,
            "saved_at": time.time(),
        }
        with (pdir / "takes.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return {"ok": True, "wav_file": fname, "quality": quality, "completion_code": self.completion_code}

    def get_session(self, participant_id: str) -> dict:
        pid = _safe_id(participant_id, "")
        if not pid:
            return {"participant_id": "", "consented": False, "completed_keys": []}
        pdir = self.out_dir / "sessions" / pid
        consented = (pdir / "consent.json").is_file() and bool(
            json.loads((pdir / "consent.json").read_text()).get("consent_audio_research")
        )
        completed: list[str] = []
        seen: set[str] = set()
        takes_file = pdir / "takes.jsonl"
        if takes_file.is_file():
            for line in takes_file.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                k = f"{rec['scenario_id']}:{rec['take_key']}"
                if k not in seen:
                    seen.add(k)
                    completed.append(k)
        return {"participant_id": pid, "consented": consented, "completed_keys": completed}

    def status_summary(self) -> dict:
        sessions_dir = self.out_dir / "sessions"
        target_takes = int(self.scenarios.get("takes_per_speaker", 20))
        target_speakers = int(self.scenarios.get("target_speakers", 30))
        participants = []
        total_takes = 0
        ok_takes = 0
        completed_speakers = 0
        if sessions_dir.is_dir():
            for pdir in sorted(p for p in sessions_dir.iterdir() if p.is_dir()):
                consented = (pdir / "consent.json").is_file() and bool(
                    json.loads((pdir / "consent.json").read_text()).get("consent_audio_research")
                )
                latest: dict[tuple[str, str], dict] = {}
                tf = pdir / "takes.jsonl"
                if tf.is_file():
                    for line in tf.read_text().splitlines():
                        if not line.strip():
                            continue
                        rec = json.loads(line)
                        latest[(rec["scenario_id"], rec["take_key"])] = rec
                n_takes = len(latest)
                n_ok = sum(1 for r in latest.values() if r.get("quality", {}).get("quality_ok"))
                total_takes += n_takes
                ok_takes += n_ok
                done = consented and n_takes >= target_takes
                if done:
                    completed_speakers += 1
                participants.append(
                    {
                        "participant_id": pdir.name,
                        "consented": consented,
                        "unique_takes": n_takes,
                        "quality_ok_takes": n_ok,
                        "complete": done,
                    }
                )
        return {
            "target_speakers": target_speakers,
            "target_takes_per_speaker": target_takes,
            "participants_started": len(participants),
            "participants_completed": completed_speakers,
            "total_unique_takes": total_takes,
            "quality_ok_rate": round(ok_takes / max(1, total_takes), 4) if total_takes else None,
            "participants": participants,
        }


def make_handler(store: PilotStore):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                html = INDEX_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            elif path == "/api/config":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "completion_code": store.completion_code,
                        "study": store.scenarios,
                    },
                )
            elif path == "/api/session":
                from urllib.parse import parse_qs

                q = parse_qs(parsed.query)
                pid = (q.get("participant_id") or [""])[0]
                self._send_json(HTTPStatus.OK, store.get_session(pid))
            elif path == "/api/status":
                self._send_json(HTTPStatus.OK, store.status_summary())
            elif path == "/api/health":
                self._send_json(HTTPStatus.OK, {"status": "ok"})
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
                if path == "/api/consent":
                    self._send_json(HTTPStatus.OK, store.save_consent(payload))
                elif path == "/api/take":
                    self._send_json(HTTPStatus.OK, store.save_take(payload))
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})

        def log_message(self, fmt: str, *args) -> None:
            return

    return Handler


def create_server(host: str, port: int, out_dir: Path, completion_code: str = "INKLING_PILOT_DONE") -> ThreadingHTTPServer:
    store = PilotStore(out_dir=out_dir, completion_code=completion_code)
    return ThreadingHTTPServer((host, port), make_handler(store))


def main() -> None:
    p = argparse.ArgumentParser(description="Prolific 30-speaker Inkling voice & preference pilot server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--out", type=Path, default=Path("data/prolific_pilot"))
    p.add_argument("--completion-code", default="INKLING_PILOT_DONE")
    args = p.parse_args()
    srv = create_server(args.host, args.port, args.out, args.completion_code)
    print(f"Prolific pilot server listening on http://{args.host}:{args.port} -> saving to {args.out}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
