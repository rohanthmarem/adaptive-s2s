# Inkling 2 — Prolific 30-Speaker Voice & Preference Pilot

Self-contained recording and preference-collection kit for replacing written cue templates with real consenting human speech and ground-truth assistant action preferences.

## Protocol Design
- **Participants:** `30` native/fluent English speakers (`20` takes each = `600` total recordings; ~8 minutes per participant).
- **Audio format:** Uncompressed **16 kHz mono PCM16 WAV** recorded in-browser via Web Audio API (avoids Opus/MP3 pitch and HNR distortion), with automated RMS/clipping/SNR mic check before starting.
- **Scenarios (`10 × 2` randomized takes per speaker):**
  - **7 paired private-constraint contrasts:** Identical spoken phrase (e.g. `"Friday works"`, `"Sure, I can take that part"`) spoken twice under opposing private constraints (`free & ready` vs `conflict / tight bandwidth`).
  - **3 invariance controls:** Delivery changes across takes while the preferred assistant action stays identical (explicit confirm override, explicit hold/wait override, direct factual request).
- **Independent preference labeling:** After playing back each recording, participants separately label how Inkling should respond (**`acknowledge`**, **`clarify`**, or **`wait`**) plus 1–5 certainty.

## Running Locally or Behind HTTPS for Prolific

One-command local self-test (2-minute mic & UX check):
```bash
./tools/prolific_pilot/launch_tunnel.sh local
# Open http://127.0.0.1:8765/?PROLIFIC_PID=SELF_TEST_01
```

One-command HTTPS launch via Cloudflare Quick Tunnel (for Prolific):
```bash
COMPLETION_CODE=YOUR_PROLIFIC_CODE ./tools/prolific_pilot/launch_tunnel.sh tunnel
```
Built-in reliability features for live Prolific runs:
- **Automatic mid-study resume** (`/api/session?participant_id=...`): if a participant refreshes their browser, they resume right at their next uncompleted take.
- **Per-take audio quality gate**: takes that are silent, clipped (`≥3%`), or `<0.35s` warn the participant with one-click re-record before advancing.
- **Live progress & QA monitor**: `curl http://127.0.0.1:8765/api/status` reports completed participants, total unique takes, and audio quality pass rate.
- **Direct Prolific completion redirect**: shows both the completion code copy button and a direct `https://app.prolific.com/submissions/complete?cc=...` button.

Prolific study URL template:
```text
https://<your-trycloudflare-or-https-host>/?PROLIFIC_PID={{%PROLIFIC_PID%}}&STUDY_ID={{%STUDY_ID%}}&SESSION_ID={{%SESSION_ID%}}
```

### Recommended Prolific Settings
- **Sample size:** 30 participants (`18` train / `6` val / `6` held-out test speakers — strictly speaker-disjoint).
- **Estimated duration:** 8 minutes (~£1.20–£1.60/participant at £9–£12/hr + Prolific 33% fee ≈ **~$65–$85 total**).
- **Screening:** Primary language English, microphone required, desktop/laptop Chrome/Edge/Safari, approval rate ≥ 98%.

## Ingesting Collected Audio & Training Fireworks Small + Tinker Mini KL-GRPO
```bash
# 1. Decode collected WAVs with our promoted v3 causal prosody student into speaker-disjoint splits
PYTHONPATH=src:scripts .venv/bin/python scripts/ingest_prolific_pilot.py \
  --pilot-dir data/prolific_pilot \
  --out out/prolific_pilot_dataset

# 2. Full Prolific policy pipeline (Fireworks Small teacher before Jan 7 -> Tinker Mini KL-GRPO -> GGUF LoRA)
PYTHONPATH=src:scripts .venv/bin/python scripts/run_prolific_policy.py \
  --pilot-dir data/prolific_pilot \
  --out out/prolific_policy
```
To test the entire capture → HTTP upload → WAV quality check → real v3 causal decoding → speaker-disjoint dataset pipeline locally right now:
```bash
PYTHONPATH=src:scripts .venv/bin/python scripts/run_prolific_policy.py --dry-run
```
