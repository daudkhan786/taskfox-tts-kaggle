# taskfox-tts-kaggle

TaskFox Voice server — Kaggle CPU auto-start (GitHub Actions loop).

**PROBE 1 version.** Sab jagah TEST name `taskfox-probe1` hai (kernel +
zrok share), taake live backup (taskfox-voice) se takrao na ho.

## Production rename (Probe 1 pass ke baad, repo banate waqt)

| Probe 1 (TEST) | Production |
|---|---|
| Kernel `taskfoxpk/taskfox-probe1` | `taskfoxpk/taskfox-tts-server` |
| zrok name `taskfox-probe1` | `taskfox-voice` |
| Health URL `https://taskfox-probe1.shares.zrok.io/health` | `https://taskfox-voice.shares.zrok.io/health` |

## Files

- `.github/workflows/kaggle-tts-restart.yml` — GitHub Actions loop.
  **Schedule OFF hai** (cron commented) — Probe 1 sirf `workflow_dispatch`
  se chalta hai. Schedule alag approval se on hoga.
- `kaggle/kernel-metadata.json` — script kernel (CPU, internet ON),
  private dataset `taskfoxpk/zrok-env` mount hota hai.
- `kaggle/server.py` — kernel entry point: app.py + zrok share chalata hai.
  Probe 1 mein `ADMIN_WORKER` khaali hai (admin Worker abhi nahi bana),
  is liye self-report skip hota hai. `app.py`/`voices.json` pehle dataset
  se aate hain, fallback GitHub raw hai.
- `app.py` — TTS server (ModelScope wala code + `hindi-pack`/`elevenlabs`
  type patch, line 625).
- `use_onnx.py` — app.py ka sibling module (HF gaber repo se, md5
  709a4009…). app.py is ko `import use_onnx` se load karta hai; is ke
  baghair model load nahi hota.
- `voices.json` — 6,301 entries (Hindi 192 pehle, ElevenLabs 6,109).

**ONNX model files:** `server.py` step 3.5 mein HF repo
`gaber/OmniVoice-ONNX-CPU-INT8` se `snapshot_download` karke
`onnx-models/` banata hai (~1.7 GB) aur `use_onnx.py` ko app.py ke saath
copy karta hai. Ye fix Kaggle backup task se mila (9 Dec 00:08 PKT) —
is ke baghair pehli start par `No module named 'use_onnx'` error aata hai.
**Ahem:** `/health` ka `"status":"ok"` hamesha aata hai, model fail ho to
bhi — is liye health check mein `"model_loaded":true` bhi lazmi hai
(server.py + workflow dono mein).

## GitHub Secrets (repo banate waqt)

| Secret | Value kahan se |
|---|---|
| `KAGGLE_USERNAME` | Kaggle account `taskfoxpk` ka username |
| `KAGGLE_KEY` | `~/.kaggle/kaggle.json` ki `key` (kaggle.com/settings → API) |

**CORRECTION (Probe 1):** research report mein `KAGGLE_API_TOKEN` (KGAT_
token) env var likha tha — Kaggle CLI us se authenticate **nahi** hota.
CLI ko `kaggle.json` (username + key) chahiye. Workflow wahi likhta hai.

## Kaggle dataset `taskfoxpk/zrok-env` (private)

Kernel ko mount hota hai (`/kaggle/input/zrok-env/`). Probe 1 mein is mein
hain: `secrets.json` (`ZROK_ENABLE_TOKEN`), `app.py`, `voices.json`.
Production mein is mein `zrok2-home/` (ModelScope pod se) bhi aayega taake
har run par naya `zrok2 enable` na karna pare (free tier: 25 environments).

## Design / research

`~/workspace/research_notes/github-auto-session-start-20261208-1832/report.md`
