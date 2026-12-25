from __future__ import annotations

import base64
import io
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tools" / "prolific_pilot"))

from adaptive_s2s.delivery_model import RATE
from ingest_prolific_pilot import _synth_voice_take, ingest_pilot_dir
from server import _audio_quality_check, create_server


def test_audio_quality_check_rejects_silence_and_accepts_speech():
    rng = np.random.default_rng(0)
    buf = io.BytesIO()
    sf.write(buf, np.zeros(RATE, dtype=np.float32), RATE, format="WAV", subtype="PCM_16")
    silent_q = _audio_quality_check(buf.getvalue())
    assert silent_q["quality_ok"] is False

    good_wav = _synth_voice_take(160.0, hesitant=False, n_words=3, rng=rng)
    good_q = _audio_quality_check(good_wav)
    assert good_q["quality_ok"] is True
    assert good_q["sample_rate"] == RATE


def test_prolific_server_and_causal_ingestion_end_to_end(tmp_path):
    pilot_dir = tmp_path / "pilot"
    out_dir = tmp_path / "dataset"
    srv = create_server("127.0.0.1", 0, pilot_dir, completion_code="TEST_CODE_99")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    rng = np.random.default_rng(42)

    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/api/config") as r:
            cfg = json.loads(r.read().decode())
        assert cfg["completion_code"] == "TEST_CODE_99"
        scenarios = cfg["study"]["scenarios"][:4]  # fast subset covering pairs + controls

        # Invalid preferred_action must return 400
        bad_wav = base64.b64encode(_synth_voice_take(150.0, False, 2, rng)).decode()
        bad_req = urllib.request.Request(
            f"{base}/api/take",
            data=json.dumps({"participant_id": "p0", "scenario_id": "s1", "take_key": "A", "preferred_action": "invalid", "wav_base64": bad_wav}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(bad_req)
        assert exc.value.code == 400

        # 5 speakers so train / val / test are all non-empty and speaker-disjoint
        for spk_i in range(5):
            pid = f"PROLIFIC_UNIT_{spk_i:02d}"
            base_f0 = 120.0 + spk_i * 22.0
            req = urllib.request.Request(
                f"{base}/api/consent",
                data=json.dumps({"participant_id": pid, "consent_audio_research": True}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req) as r:
                assert json.loads(r.read().decode())["ok"]

            for sc in scenarios:
                for tk in sc["takes"]:
                    hes = tk["intended_delivery"] in ("hesitant", "sad", "fearful", "sarcastic")
                    wav_b64 = base64.b64encode(_synth_voice_take(base_f0, hes, len(sc["spoken_phrase"].split()), rng)).decode()
                    pref = (
                        "empathize_support"
                        if tk["intended_delivery"] == "sad"
                        else ("match_warmth" if tk["intended_delivery"] == "happy" else ("clarify_gentle" if hes else "acknowledge_direct"))
                    )
                    payload = {
                        "participant_id": pid,
                        "scenario_id": sc["scenario_id"],
                        "take_key": tk["take_key"],
                        "intended_delivery": tk["intended_delivery"],
                        "kind": sc["kind"],
                        "domain": sc["domain"],
                        "assistant_prompt": sc["assistant_prompt"],
                        "spoken_phrase": sc["spoken_phrase"],
                        "preferred_action": pref,
                        "certainty_1_to_5": 5,
                        "wav_base64": wav_b64,
                    }
                    req = urllib.request.Request(
                        f"{base}/api/take",
                        data=json.dumps(payload).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req) as r:
                        assert json.loads(r.read().decode())["ok"]

        # Verify session resume & live status endpoints
        with urllib.request.urlopen(f"{base}/api/session?participant_id=PROLIFIC_UNIT_00") as r:
            sess = json.loads(r.read().decode())
            assert sess["consented"] is True
            assert len(sess["completed_keys"]) == len(scenarios) * 2
        with urllib.request.urlopen(f"{base}/api/status") as r:
            st = json.loads(r.read().decode())
            assert st["participants_started"] == 5
            assert st["total_unique_takes"] == 5 * len(scenarios) * 2
            assert st["quality_ok_rate"] == 1.0
    finally:
        srv.shutdown()
        srv.server_close()

    summary = ingest_pilot_dir(pilot_dir, student_ckpt=None, out_dir=out_dir)
    assert summary["n_speakers_total"] == 5
    assert summary["speaker_disjoint_verified"] is True
    assert sum(summary["examples_by_split"].values()) == 5 * len(scenarios) * 2
    assert (out_dir / "train.jsonl").is_file()
    assert (out_dir / "test.jsonl").is_file()
