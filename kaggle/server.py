#!/usr/bin/env python3
"""TaskFox TTS server kernel — Kaggle CPU (script kernel).

PROBE 1 version (TEST name taskfox-probe1).
Kaam: app.py server + zrok share (reserved name taskfox-probe1) chalana.
Script kernels tab tak chalte hain jab tak ye script wapas na aaye —
is liye aakhir mein hamesha block karta hai.

Probe 1 adaptations (production design se farq — report dekho):
- ZROK_NAME = "taskfox-probe1" (TEST). Production mein "taskfox-voice" hoga.
- Kernel slug = taskfoxpk/taskfox-probe1 (TEST). Production mein
  taskfoxpk/taskfox-tts-server hoga.
- ADMIN_WORKER khaali hai (admin Worker abhi bana nahi) — self-report
  skip hota hai, server phir bhi chalta hai.
- app.py / voices.json pehle dataset (/kaggle/input/zrok-env/) se aate
  hain (Probe 1 mein GitHub repo abhi nahi bana, is liye raw URL nahi
  chalega); fallback GitHub raw hai.
- wait_local_health timeout 1500s (cold start mein model download ke liye).
"""
import glob, json, os, shutil, subprocess, sys, threading, time, urllib.request

WORKDIR = "/kaggle/working"
PORT = 7860
ZROK_NAME = "taskfox-probe1"
ZROK_URL = f"https://{ZROK_NAME}.shares.zrok.io"
ADMIN_WORKER = ""   # Probe 1: admin Worker abhi nahi bana — report skip hoga
SLOT = 2            # Kaggle = slot 2 (ModelScope = slot 1)

REPO_RAW = "https://raw.githubusercontent.com/daudkhan786/taskfox-tts-kaggle/main"
DATASET_CANDIDATES = [
    "/kaggle/input/datasets/taskfoxpk/zrok-env",  # API-push script kernels (probe se verify)
    "/kaggle/input/zrok-env",                      # UI notebooks (legacy)
]
DATASET_DIR = DATASET_CANDIDATES[0]
DRIVE_FOLDER_ID = "1A3V4IetfJT4-EABiTER5GN_m8s-_GHTk"  # TaskFox-Voice-Swap (25 parts, 6,109 MP3s)
HINDI_ZIP_ID    = "1KGjig6u3xoB8cSfpq45TjQ1EHqbLarbE"  # hindi-pack-192-upload.zip (192 MP3s)
VOICES_JSON_ID  = "1ZiTgBoDX7vVvlJRN9jhEcMF22wZNGBuR"  # new-voices.json (6,301 entries)

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def sh(cmd, **kw):
    log("$ " + " ".join(cmd))
    return subprocess.run(cmd, **kw)

def get_secret(name):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception as e:
        log(f"Kaggle Secret {name} unavailable: {e}")
        return None

def dataset_secrets():
    p = os.path.join(DATASET_DIR, "secrets.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {}

def download(url, dest):
    # Probe 1: pehle dataset se lo (GitHub repo abhi nahi bana).
    ds_path = os.path.join(DATASET_DIR, os.path.basename(dest))
    if os.path.exists(ds_path):
        shutil.copyfile(ds_path, dest)
        log(f"copied from dataset: {dest} ({os.path.getsize(dest)} bytes)")
        return
    if os.path.exists(dest):
        log(f"already present: {dest}")
        return
    urllib.request.urlretrieve(url, dest)
    log(f"downloaded {dest} ({os.path.getsize(dest)} bytes)")

def wait_local_health(timeout=1500):
    """localhost:7860/health par status ok + voices_count 6301 ka wait."""
    import urllib.error
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=10) as r:
                body = json.load(r)
            if body.get("status") == "ok" and body.get("voices_count") == 6301 and body.get("model_loaded") is True:
                log(f"local /health OK: model_loaded={body.get('model_loaded')} state={body.get('model_state')} voices={body.get('voices_count')}")
                return True
        except Exception as e:
            log(f"health not ready yet: {e}")
        time.sleep(15)
    return False

def report(secret, note=""):
    """Admin Worker ko apna URL + slot batana (retry ke saath)."""
    if not ADMIN_WORKER:
        log("report skipped: no ADMIN_WORKER yet (Probe 1)")
        return False
    if not secret:
        log("report skipped: no ADMIN_REPORT_SECRET")
        return False
    payload = {"slot": SLOT, "url": ZROK_URL, "note": note}
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        ADMIN_WORKER.rstrip("/") + "/report", data=data, method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {secret}"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            log(f"reported to admin worker: HTTP {r.status}")
            return True
    except Exception as e:
        log(f"report failed: {e}")
        return False

def main():
    os.chdir(WORKDIR)
    os.makedirs("voices", exist_ok=True)
    # Diagnostic: dataset mount dhoondho (API-push par path alag hota hai)
    global DATASET_DIR
    for cand in DATASET_CANDIDATES:
        if os.path.isdir(cand):
            DATASET_DIR = cand
            break
    try:
        log(f"dataset dir {DATASET_DIR}: {sorted(os.listdir(DATASET_DIR)) if os.path.isdir(DATASET_DIR) else 'NOT MOUNTED'}")
    except Exception as e:
        log(f"dataset dir check failed: {e}")
    # Model cache /kaggle/working mein rakho taake agle run par dobara
    # 3.3 GB download na ho (docs ke mutabiq /kaggle/working same kernel
    # ke runs ke darmiyan mehfooz rehta hai — pehle re-run par verify karo).
    os.environ["HF_HOME"] = f"{WORKDIR}/hf-cache"
    os.environ["TRANSFORMERS_CACHE"] = f"{WORKDIR}/hf-cache"

    secrets = dataset_secrets()
    report_secret = get_secret("ADMIN_REPORT_SECRET") or secrets.get("ADMIN_REPORT_SECRET")

    # 1. Server code + voice list (dataset se; fallback GitHub raw)
    download(f"{REPO_RAW}/app.py", "app.py")
    download(f"{REPO_RAW}/voices.json", "voices.json")

    # 2. Voices (Drive, "Anyone with the link") — sirf agar pehle se nahi hain
    if len(glob.glob("voices/*.mp3")) < 6301:
        sh([sys.executable, "-m", "pip", "install", "-q", "gdown"])
        sh(["gdown", "--folder", f"https://drive.google.com/drive/folders/{DRIVE_FOLDER_ID}",
            "-O", "el-parts"])
        sh(["gdown", f"https://drive.google.com/uc?id={HINDI_ZIP_ID}", "-O", "hindi.zip"])
        for part in sorted(glob.glob("el-parts/*.zip")):
            sh(["unzip", "-o", "-q", part, "-d", "voices"])
        sh(["unzip", "-o", "-q", "hindi.zip", "-d", "voices"])
        log(f"voices on disk: {len(glob.glob('voices/*.mp3'))}")
    else:
        log("voices already cached from a previous run, skipping download")

    # 3. Deps
    sh([sys.executable, "-m", "pip", "install", "-q",
        "onnxruntime", "omnivoice==0.2.1", "huggingface_hub"])

    # 3.5. ONNX model files (gaber repo, ~1.7 GB) + use_onnx.py
    # app.py ko sibling module use_onnx.py + onnx-models/ folder chahiye —
    # in ke baghair model load nahi hota (backup task se seekha, 9 Dec 00:08).
    if not os.path.exists(os.path.join("onnx-models", "backbone.int8.onnx")):
        sh([sys.executable, "-c",
            "from huggingface_hub import snapshot_download; "
            "snapshot_download(repo_id='gaber/OmniVoice-ONNX-CPU-INT8', "
            "local_dir='onnx-models', local_dir_use_symlinks=False)"])
        log("onnx-models downloaded from HF")
    else:
        log("onnx-models already present, skipping download")
    if not os.path.exists("use_onnx.py") and os.path.exists(os.path.join("onnx-models", "use_onnx.py")):
        shutil.copyfile(os.path.join("onnx-models", "use_onnx.py"), "use_onnx.py")
        log("copied use_onnx.py next to app.py (from HF snapshot)")
    download(f"{REPO_RAW}/use_onnx.py", "use_onnx.py")  # fallback (no-op if already present)

    # 4. Server start (background), local /health ka wait
    server = subprocess.Popen(
        [sys.executable, "app.py"],
        stdout=open("server.log", "ab"), stderr=subprocess.STDOUT)
    log(f"server started, PID {server.pid}")
    if not wait_local_health():
        log("FATAL: local /health never became OK — exiting so the run is marked ERROR")
        server.terminate()
        sys.exit(1)

    # 5. zrok2 install + environment restore (v5 FIX — Probe 1 v4 bug:
    #    dataset v1 mein zrok2-home tha hi nahi (sirf app.py/secrets.json/
    #    voices.json), aur `zrok status` bina environment ke bhi 0 deta hai,
    #    is liye enable skip ho gaya aur share 519 dafa "unable to load
    #    environment" par loop karta raha. Ab: environment.json ka seedha
    #    check; na ho to token se enable; token na ho to FATAL exit —
    #    loop mein mat phanso.)
    zrok = os.path.join(WORKDIR, "zrok2")
    if not os.path.exists(zrok):
        sh(["curl", "-sSL",
            "https://github.com/openziti/zrok/releases/download/v2.0.11/zrok_2.0.11_linux_amd64.tar.gz",
            "-o", "zrok.tgz"])
        sh(["tar", "xzf", "zrok.tgz"])
        sh(["chmod", "+x", zrok])
    sh([zrok, "version"])
    zrok_home = os.path.expanduser("~/.zrok2")
    dataset_home = os.path.join(DATASET_DIR, "zrok2-home")
    env_file = os.path.join(zrok_home, "environment.json")
    # v6 FIX (unpushed): dataset v3 mein zrok2-home/ folder NAHI hai —
    # environment files dataset ROOT par hain (environment.json,
    # identities/, metadata.json). Is liye v5 ka restore skip ho gaya aur
    # kernel FATAL exit par ERROR hua. Dono layout support karo: pehle
    # zrok2-home/ subfolder, warna dataset root (sirf zrok files copy karo).
    if os.path.isdir(dataset_home):
        sh(["mkdir", "-p", zrok_home])
        sh(["cp", "-r", dataset_home + "/.", zrok_home + "/"])
        log("restored zrok environment from dataset (zrok2-home/ subfolder)")
    elif os.path.exists(os.path.join(DATASET_DIR, "environment.json")):
        sh(["mkdir", "-p", zrok_home])
        sh(["cp", os.path.join(DATASET_DIR, "environment.json"), zrok_home + "/"])
        if os.path.exists(os.path.join(DATASET_DIR, "metadata.json")):
            sh(["cp", os.path.join(DATASET_DIR, "metadata.json"), zrok_home + "/"])
        if os.path.isdir(os.path.join(DATASET_DIR, "identities")):
            sh(["cp", "-r", os.path.join(DATASET_DIR, "identities"), zrok_home + "/"])
        log("restored zrok environment from dataset (dataset root layout)")
    else:
        log(f"dataset zrok environment NOT found (no zrok2-home/, no environment.json in {DATASET_DIR}) — will try token enable")
    if not os.path.exists(env_file):
        token = get_secret("ZROK_ENABLE_TOKEN") or secrets.get("ZROK_ENABLE_TOKEN")
        if not token:
            log("FATAL: no zrok environment (dataset restore failed) and no ZROK_ENABLE_TOKEN — exiting so the run is marked ERROR")
            sys.exit(1)
        r = sh([zrok, "enable", token, "--headless"])
        if r.returncode != 0 or not os.path.exists(env_file):
            log("FATAL: zrok enable failed")
            sys.exit(1)
        log("zrok enabled with token (new environment — 25 ki limit yaad rakho)")
    else:
        log("zrok environment present (environment.json exists)")

    # 5b. v7 FIX (Probe 1 v6 bug): reserved name 'taskfox-probe1' kabhi
    #    reserve hi nahi hua tha — share 3 dafa "name 'taskfox-probe1' not
    #    found in namespace 'public'" par mara → FATAL. Share se pehle
    #    naam reserve karo (ModelScope flow jaisa).
    #    NOTE: `create name` ka -n flag namespace token hai (default
    #    "public") — naam positional argument hai, "public:<name>" NAHI.
    #    Naam pehle se maujood ho to "already exists" theek hai — aage barho.
    #    Kisi aur wajah se fail ho to FATAL (bina naam ke share pakka fail hoga).
    r = sh([zrok, "create", "name", "-n", "public", ZROK_NAME],
           capture_output=True, text=True)
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode == 0:
        log(f"reserved zrok name public:{ZROK_NAME}")
    elif "already exists" in out.lower() or "already in use" in out.lower():
        log(f"zrok name public:{ZROK_NAME} already exists — continuing")
    else:
        log(f"FATAL: zrok create name failed (code {r.returncode}): {out.strip()[:500]}")
        sys.exit(1)

    # 6. zrok share — supervised loop (share mare to dobara chalao; server ko haath na lagao)
    #    v5 FIX: agar share lagatar 3 dafa foran (60s se kam) mare, to ye config
    #    error hai (environment nahi) — infinite loop mat karo, FATAL exit karo
    #    taake run ERROR mark ho aur agla scheduled run saaf retry kare.
    share_ok = {"ever": False}
    def share_loop():
        quick_fails = 0
        while True:
            log("starting zrok share ...")
            t0 = time.time()
            p = subprocess.run(
                [zrok, "share", "public", f"localhost:{PORT}",
                 "-n", f"public:{ZROK_NAME}", "--headless"])
            alive = time.time() - t0
            if alive > 60:
                share_ok["ever"] = True
                quick_fails = 0
            else:
                quick_fails += 1
            log(f"zrok share exited (code {p.returncode}, alive {alive:.0f}s), restarting in 10s ...")
            if quick_fails >= 3:
                log("FATAL: zrok share died 3x in a row within seconds — config error, exiting so the run is marked ERROR")
                os._exit(1)
            time.sleep(10)
    threading.Thread(target=share_loop, daemon=True).start()

    # 7. Self-report loop — har 15 min dobara (pehli report miss ho to self-heal)
    def report_loop():
        while True:
            report(report_secret, note="kaggle-cpu-probe1")
            time.sleep(900)
    threading.Thread(target=report_loop, daemon=True).start()
    report(report_secret, note="kaggle-cpu-probe1-start")

    # 8. Hamesha block karo + heartbeat (papermill/IOPub timeout se bacho)
    #    v5 FIX: heartbeat jhooth na bole — share kabhi up nahi hua to wahi likho.
    while True:
        if server.poll() is not None:
            log(f"FATAL: server process died (code {server.returncode})")
            sys.exit(1)
        log(f"alive: server running, zrok share {'OK (up before)' if share_ok['ever'] else 'NOT UP YET'}")
        time.sleep(300)

if __name__ == "__main__":
    main()
