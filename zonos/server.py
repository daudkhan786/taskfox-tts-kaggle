#!/usr/bin/env python3
"""Voxano ZONOS3-Mini server — Kaggle CPU script kernel.

Kaam: ZONOS3-Mini ggml server (port 1919) + zrok share
(reserved name taskfox-voice) chalana. Script kernel tab tak
chalta hai jab tak ye script wapas na aaye — aakhir mein block.
"""
import json, os, shutil, subprocess, sys, threading, time, urllib.request

WORKDIR = "/kaggle/working"
PORT = 1919
ZROK_NAME = "taskfox-voice"
DATASET_CANDIDATES = [
    "/kaggle/input/datasets/taskfoxpk/zrok-env",
    "/kaggle/input/zrok-env",
]
DATASET_DIR = DATASET_CANDIDATES[0]
REPO = os.path.join(WORKDIR, "ZONOS3-Mini")
GGML = os.path.join(REPO, "servers", "ggml")

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def sh(cmd, **kw):
    log("$ " + " ".join(cmd))
    return subprocess.run(cmd, **kw)

def run_checked(cmd, **kw):
    r = sh(cmd, **kw)
    if r.returncode != 0:
        log(f"FATAL: command failed ({r.returncode}): {' '.join(cmd)}")
        sys.exit(1)
    return r

def dataset_secrets():
    p = os.path.join(DATASET_DIR, "secrets.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {}

def main():
    os.chdir(WORKDIR)
    global DATASET_DIR
    for cand in DATASET_CANDIDATES:
        if os.path.isdir(cand):
            DATASET_DIR = cand
            break
    log(f"dataset dir {DATASET_DIR}: "
        f"{sorted(os.listdir(DATASET_DIR)) if os.path.isdir(DATASET_DIR) else 'NOT MOUNTED'}")

    # 1. Repo + submodules (ggml + textnorm)
    if not os.path.isdir(REPO):
        run_checked(["git", "clone", "--depth", "1",
                     "https://github.com/Zyphra/ZONOS3-Mini.git", REPO])
    run_checked(["git", "-C", REPO, "submodule", "update", "--init",
                 "servers/ggml/ggml", "third_party/zyphra-textnorm"])

    # 2. Rust (textnorm build ke liye)
    cargo_bin = os.path.expanduser("~/.cargo/bin")
    if not os.path.exists(os.path.join(cargo_bin, "cargo")):
        run_checked(["bash", "-c",
                     "curl -sSf https://sh.rustup.rs | sh -s -- -y "
                     "--profile minimal --default-toolchain stable"])
    os.environ["PATH"] = cargo_bin + ":" + os.environ["PATH"]

    # 3. Build zonos3-server (CPU)
    server_bin = os.path.join(GGML, "build", "zonos3-server")
    if not os.path.exists(server_bin):
        run_checked(["cmake", "-S", GGML, "-B", os.path.join(GGML, "build"),
                     "-DCMAKE_BUILD_TYPE=Release"])
        run_checked(["cmake", "--build", os.path.join(GGML, "build"),
                     "-j4", "--target", "zonos3-server"])
    log("zonos3-server built")

    # 4. Model GGUFs (~1.16 GB)
    gguf_dir = os.path.join(GGML, "gguf")
    os.makedirs(gguf_dir, exist_ok=True)
    for f in ["backbone-ptq.gguf", "zac-keep2.gguf",
              "spk-encoder.gguf", "steer.gguf"]:
        dest = os.path.join(gguf_dir, f)
        if not os.path.exists(dest) or os.path.getsize(dest) < 100000:
            run_checked(["curl", "-sSL", "--retry", "3", "-o", dest,
                         f"https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/main/gguf/{f}"])
        log(f"model file {f}: {os.path.getsize(dest)} bytes")

    # 5. Server start
    server = subprocess.Popen(
        [server_bin, os.path.join(gguf_dir, "backbone-ptq.gguf"),
         "--tts-default-voices-dir", os.path.join(REPO, "assets", "default_voices"),
         "--port", str(PORT)],
        stdout=open(os.path.join(WORKDIR, "server.log"), "ab"),
        stderr=subprocess.STDOUT)
    log(f"server started, PID {server.pid}")

    # 6. Local health wait (/v2/capabilities)
    t0 = time.time()
    healthy = False
    while time.time() - t0 < 900:
        if server.poll() is not None:
            log("FATAL: server died during startup — server.log tail:")
            try:
                print(open(os.path.join(WORKDIR, "server.log")).read()[-3000:], flush=True)
            except Exception:
                pass
            sys.exit(1)
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{PORT}/v2/capabilities", timeout=10) as r:
                body = r.read().decode("utf-8", "replace")
                log(f"local /v2/capabilities HTTP {r.status}: {body[:300]}")
                healthy = True
                break
        except Exception as e:
            log(f"health not ready yet: {e}")
        time.sleep(10)
    if not healthy:
        log("FATAL: server never became healthy")
        sys.exit(1)

    # 7. zrok2 install + environment restore (zrok-env dataset se)
    zrok = os.path.join(WORKDIR, "zrok2")
    if not os.path.exists(zrok):
        run_checked(["curl", "-sSL",
                     "https://github.com/openziti/zrok/releases/download/v2.0.11/zrok_2.0.11_linux_amd64.tar.gz",
                     "-o", "zrok.tgz"])
        run_checked(["tar", "xzf", "zrok.tgz"])
        run_checked(["chmod", "+x", zrok])
    sh([zrok, "version"])
    zrok_home = os.path.expanduser("~/.zrok2")
    dataset_home = os.path.join(DATASET_DIR, "zrok2-home")
    env_file = os.path.join(zrok_home, "environment.json")
    if os.path.isdir(dataset_home):
        sh(["mkdir", "-p", zrok_home])
        sh(["cp", "-r", dataset_home + "/.", zrok_home + "/"])
        log("restored zrok environment from dataset (zrok2-home/)")
    elif os.path.exists(os.path.join(DATASET_DIR, "environment.json")):
        sh(["mkdir", "-p", zrok_home])
        sh(["cp", os.path.join(DATASET_DIR, "environment.json"), zrok_home + "/"])
        if os.path.exists(os.path.join(DATASET_DIR, "metadata.json")):
            sh(["cp", os.path.join(DATASET_DIR, "metadata.json"), zrok_home + "/"])
        if os.path.isdir(os.path.join(DATASET_DIR, "identities")):
            sh(["cp", "-r", os.path.join(DATASET_DIR, "identities"), zrok_home + "/"])
        log("restored zrok environment from dataset (root layout)")
    if not os.path.exists(env_file):
        token = dataset_secrets().get("ZROK_ENABLE_TOKEN") or os.environ.get("ZROK_ENABLE_TOKEN")
        if not token:
            log("FATAL: no zrok environment and no ZROK_ENABLE_TOKEN")
            sys.exit(1)
        r = sh([zrok, "enable", token, "--headless"])
        if r.returncode != 0 or not os.path.exists(env_file):
            log("FATAL: zrok enable failed")
            sys.exit(1)
        log("zrok enabled with token")

    # 8. Reserved name (pehle se ho to theek hai)
    r = sh([zrok, "create", "name", "-n", "public", ZROK_NAME],
           capture_output=True, text=True)
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode == 0:
        log(f"reserved zrok name public:{ZROK_NAME}")
    elif ("already exists" in out.lower() or "already in use" in out.lower()
          or "conflict" in out.lower() or "409" in out):
        log(f"zrok name public:{ZROK_NAME} already exists — continuing")
    else:
        log(f"FATAL: zrok create name failed ({r.returncode}): {out.strip()[:500]}")
        sys.exit(1)

    # 9. zrok share supervised loop
    share_ok = {"ever": False}
    def share_loop():
        import re
        quick_fails = 0
        while True:
            log("starting zrok share ...")
            t0 = time.time()
            p = subprocess.run(
                [zrok, "share", "public", f"localhost:{PORT}",
                 "-n", f"public:{ZROK_NAME}", "--headless"],
                capture_output=True, text=True)
            out = (p.stdout or "") + (p.stderr or "")
            if out.strip():
                log("zrok share output: " + out.strip()[:800])
            # Purani mari hui session ka share naam pakde ho to use release karo
            m = re.search(r"in use by share '([A-Za-z0-9]+)'", out)
            if m:
                log(f"releasing stale share {m.group(1)} holding {ZROK_NAME}")
                sh([zrok, "delete", "share", m.group(1)])
                quick_fails = 0
                time.sleep(5)
                continue
            alive = time.time() - t0
            if alive > 60:
                share_ok["ever"] = True
                quick_fails = 0
            else:
                quick_fails += 1
            log(f"zrok share exited (code {p.returncode}, alive {alive:.0f}s), restarting in 10s ...")
            if quick_fails >= 100:
                log("FATAL: zrok share died 100x quickly — config error, exiting")
                os._exit(1)
            time.sleep(10)
    threading.Thread(target=share_loop, daemon=True).start()
    log(f"PUBLIC URL: https://{ZROK_NAME}.shares.zrok.io")

    # 10. Block + heartbeat
    while True:
        if server.poll() is not None:
            log(f"FATAL: server process died (code {server.returncode})")
            sys.exit(1)
        log(f"alive: zonos server running, zrok share "
            f"{'OK (up before)' if share_ok['ever'] else 'NOT UP YET'}")
        time.sleep(300)

if __name__ == "__main__":
    main()
