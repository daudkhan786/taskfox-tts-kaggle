# Probe 1 — Kaggle auto-start (GitHub loop) dry-run — REPORT

**Date:** 8–9 Dec 2026 (push v4: 9 Dec 00:12:41 PKT)
**Kernel:** `taskfoxpk/taskfox-probe1` (TEST name — live backup ka `taskfox-voice` NAHI)
**Test URL:** https://taskfox-probe1.shares.zrok.io/health
**Repo (local, GitHub par ABHI NAHI):** `~/workspace/kaggle-autostart-repo/` (taskfox-tts-kaggle)

## VERDICT: FAIL (health criterion, 50 min)

- v4 kernel **52 min** se RUNNING hai, lekin `/health` ne **kabhi** `status:ok` +
  `model_loaded:true` nahi diya (30 min poll + 20 min extended poll = 50 min).
- Direct curl abhi bhi **zrok interstitial HTML** deta hai (backend tunnel
  connect nahi hua) — server.py abhi tak zrok step tak nahi pahuncha, ya
  server healthy nahi hua.
- Kernel **crashed nahi** (RUNNING hai) — is liye ye "stuck/slow" hai, hard
  crash nahi. Live log CLI se nahi milta (`kaggle kernels output` RUNNING
  kernel par khaali deta hai) — diagnosis ke liye Kaggle web UI (browser)
  chahiye.
- Cold-start time: **naapa nahi ja saka** (health kabhi OK nahi hui).
- Schedule (cron) ON **nahi** kiya — Probe 1 sirf dry-run tha.

## Timeline (PKT)

| Time | Event |
|---|---|
| 23:40 | Probe 0 PASS — kernel se internet (example.com, huggingface.co, drive.google.com = HTTP 200) |
| 23:48 | Dataset `taskfoxpk/zrok-env` banaya (app.py, voices.json, secrets.json) |
| 23:48 | v1 push — ERROR (~2 min): dataset mount nahi hua tha (dataset sirf 9 s pehle bana tha) → GitHub raw 404 |
| 23:51 | v2 push — ERROR: dataset path ghalat (`/kaggle/input/zrok-env` mount nahi hota) |
| 23:55 | v3 push — RUNNING, health kabhi OK nahi (15 min poll ke baad roka) |
| 00:08 | Kaggle backup (slot 2, `taskfox-voice`) LIVE — us se fix mila (neeche) |
| 00:12 | **v4 push** (use_onnx fix ke saath) — RUNNING |
| 00:12–00:42 | Poll 30 min: health kabhi OK nahi |
| 00:42–01:02 | Extended poll 20 min: health kabhi OK nahi |
| 01:05 | Final check: kernel abhi bhi RUNNING, /health abhi bhi interstitial HTML |

## Fix jo v4 mein lagaya (Kaggle backup task se, 9 Dec 00:08 PKT)

- app.py ko **sibling module `use_onnx.py` + `onnx-models/` folder** chahiye.
  In ke baghair pehli start par `No module named 'use_onnx'` error aata hai.
- server.py step 3.5 (naya): HF repo `gaber/OmniVoice-ONNX-CPU-INT8` se
  `snapshot_download` → `onnx-models/` (~1.7 GB, 50 files), phir
  `onnx-models/use_onnx.py` ko app.py ke saath copy karo, aur fallback ke
  taur par GitHub raw se `use_onnx.py` download karo (no-op agar pehle se ho).
- `use_onnx.py` repo root mein bhi add kiya (HF se, md5 709a4009… — local
  copies se mukhtalif tha, is liye HF wala liya; backup task ka snapshot
  wahi use karta hai).
- pip install mein `huggingface_hub` bhi add kiya.

## Ahem khoj: /health ka "status":"ok" jhootha PASS deta hai

- app.py ka `/health` handler **hamesha** `"status": "ok"` deta hai — model
  fail ho to bhi (`model_state: "error"`, `model_loaded: false`,
  `model_error: "No module named 'use_onnx'"`). Is liye v3 ka poll sirf
  status check karta to **false-PASS** ho sakta tha.
- Fix: health check mein **`"model_loaded":true` bhi lazmi** hai — server.py
  `wait_local_health`, workflow YAML, aur poll script teeno mein lagaya.

## Research report se corrections (pehle se darj)

1. Report ka `KAGGLE_API_TOKEN` (KGAT_ token) env var Kaggle CLI ke liye
   **ghalat** hai — CLI ko `kaggle.json` (username+key) chahiye. Workflow
   ab `KAGGLE_USERNAME` + `KAGGLE_KEY` secrets se kaggle.json likhta hai.
2. Report ne kaha datasets `/kaggle/input/zrok-env/` par mount hote hain —
   **ghalat** (API-pushed script kernels ke liye). Asli mount:
   `/kaggle/input/datasets/taskfoxpk/zrok-env/` (diagnostic probe kernel se
   prove hua). server.py dono paths try karta hai.
3. app.py patch: `hindi-pack`/`elevenlabs` types line 625 par add kiye.
4. server.py Probe 1 adaptations: `ZROK_NAME = "taskfox-probe1"`,
   `ADMIN_WORKER = ""` (admin Worker abhi bana nahi), app.py/voices.json
   dataset se (GitHub repo abhi nahi hai, raw URLs 404), `wait_local_health`
   timeout 1500 s.

## GitHub wrapper — ABHI BAAQI HAI (browser chahiye)

- `gh auth status` → **"You are not logged into any GitHub hosts."**
- Is liye: repo `daudkhan786/taskfox-tts-kaggle` **nahi** bana, files push
  **nahi** huin, secrets set **nahi** huin, `workflow_dispatch` run
  **nahi** hua. GitHub token invent nahi kiya.
- **Agla step (browser):** GitHub par sign-in karo → public repo
  `daudkhan786/taskfox-tts-kaggle` banao → `~/workspace/kaggle-autostart-repo/`
  ki files push karo → secrets `KAGGLE_USERNAME` + `KAGGLE_KEY` set karo
  (pipe se `~/.kaggle/kaggle.json` se — values kabhi print mat karo) →
  `gh workflow run kaggle-tts-restart.yml` (workflow_dispatch) → run dekho.
- **Cron schedule ON mat karo** — alag approval chahiye.

## Agli diagnosis (v4 stuck kyun?)

1. Kaggle web UI (browser) par `taskfoxpk/taskfox-probe1` ka **live log**
   kholo — wahan dikhega ke kernel kis step par atka hai (Drive voices
   download 1.2 GB? snapshot_download 1.7 GB? model load? zrok?).
2. Mumkin suspects: Drive gdown download slow/throttled; ONNX model load +
   50-prompt prewarm Kaggle CPU par slow; ya snapshot_download mein rukawat.
3. Agar log mein koi step atka mile to server.py mein us step ka timeout /
   retry / progress log add karo, phir v5 push karo.

## Kya theek kaam kiya

- Probe 0 (internet) PASS. Dataset create + mount PASS. Kernel push +
  RUNNING PASS. zrok reserved name `taskfox-probe1` resolve hota hai
  (interstitial page aata hai) — naam reserve hai, backend abhi connect
  nahi hua. Repo files local tayyar hain (workflow, kernel-metadata,
  server.py, app.py, use_onnx.py, voices.json, README).
- Koi training nahi ki. Kaggle API key kahin print/copy/write nahi ki.
  zrok enable token kisi file ya is report mein nahi likha.
