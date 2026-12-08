"""TaskFox Voice modelscope-cpu 1.0 - Linux CPU port of v6.0-ONNX.

Engine: OmniVoice ONNX INT8 (gaber/OmniVoice-ONNX-CPU-INT8) - wahi
OmniVoice (600+ languages, zero-shot voice cloning), lekin INT8 ONNX
backbone se CPU par tez. API v5.1 jaisi hi hai - TaskFox app mein
kuch badalna nahi (wahi /health, /voices, /tts).

Sachhi baatein (chhupani nahi):
  * Model pehli dafa download hota hai (~1.75 GB, start.sh se, resume ke
    sath) - time lagega, phir save ho jata hai. ZIP mein model NAHI hai.
    Download start.sh karta hai, server start se pehle.
  * CPU par phir bhi second nahi. v6.0 mein Fast preset (8 steps)
    Balanced (16 steps) ke muqable mein aadha kaam karta hai, aur
    saved awaz ka prompt pehle se tayyar rehta hai - lekin chhoti
    line pehli dafa phir bhi minute le sakti hai, clone ~1-5 minute.
    Dobara wahi text mange to pehle wali audio foran milti hai (disk
    cache, 0 second). Seconds ka asal rasta Colab T4 GPU hai.
    (Guidance se waqt nahi badalta - omnivoice 0.2.1 source + VM
    measurement se verify.)
  * Streaming: lambe text ke liye job banta hai (hisson mein) - har
    hissa alag se bhi sun sakte ho (/tts/job/<id>/chunk/<n>) aur ab tak
    bane hisse jode hue (/tts/job/<id>/partial). Ek hi request ki poori
    audio aik saath banti hai (generate() streaming nahi deta), lekin
    pehla hissa milte hi sunna shuru kar sakte ho.
  * Weights CC BY-NC hain - apne kaam ke liye use karo, bechne ke liye nahi.
  * Kisi ki awaz uski marzi ke baghair clone mat karo.
  * Kam se kam 4 GB free RAM chahiye.

Endpoints (v5.1 jaisi hi):
  GET  /        - web UI (text, language, voice upload/select, play + download)
  GET  /health  - engine + model status
  GET  /voices  - voices.json mein saved awazein
  POST /tts     - form ya JSON: text + language + ref voice -> audio/wav
  (v4: Admin panel is build mein NAHI hai - jan ka faisla, 5 Dec 19:31 PKT.
   Na admin page, na admin code, na admin endpoint. End mein add hoga, jab jan kahe.
   Nayi awazein Muse tools/bulk_import.py se add karega.)
  (v5, 5 Dec 2026 - jan ke naye hukum:)
  * Text max 100,000 harf ek request mein. 2,000 se lamba text job ban kar
    hisson mein banta hai (chunking + stitching), progress /tts/job par.
  * Voice preview FREE: GET /preview/<name> - 3-4 second ka sample.
  * Backup: GET /backup - voices/ + voices.json ka ZIP download.
  * Lambi ref (10 min) encode na ho sake to trim wali clip fallback.
  (v5.1, 6 Dec 2026 - Settings mapping, OmniVoice source se verify:)
  * POST /tts naye optional fields: guidance (0-4, default 2.0 -
    Similarity), stability (robust|natural|creative -> class_temperature
    0.0/0.5/1.0), model (best|balanced|fast -> 32/16/8 steps, speed
    back-compat), format (wav|mp3, default wav; MP3 bundled ffmpeg.exe
    libmp3lame se). generate() ye params **kwargs se leta hai
    (OmniVoiceGenerationConfig.from_dict - omnivoice 0.2.1 source).
  * Cache key mein guidance/stability/model(format)/steps shamil; purane
    v5 fields (speed, pace, language, text, voice) waisi hi chalti hain.
  (v5.2-ONNX, 6 Dec 2026 - jan ka hukum: "Fast laptop server chahiye":)
  * Engine: torch OmniVoice -> ONNX INT8 OmniVoice (use_onnx.py,
    gaber/OmniVoice-ONNX-CPU-INT8 se verbatim). generate() ke kwargs
    wahi hain (num_step, guidance_scale, class_temperature, duration,
    speed, voice_clone_prompt) - app ka code wahi hai, sirf _load_model
    badla hai. Prompt cache alag folder (prompts-v52) taake v5.1 ke
    .pt prompts se takrao na ho; audio cache wahi hai (v5.1 ki bani
    audio dobara foran milegi).
  (v6.0, 6 Dec 2026 - jan ka hukum: "Omni hi hai... fast wala dekho",
   research report ke Phase 1 ke mutabiq. OmniVoice hi hai - Zonos NAHI:)
  * Fast preset = 8 steps (backbone forwards steps ke saath linear
    hain - 8 steps = 16 ke muqable mein aadha kaam). Presets: Best 32,
    Balanced 16 (default), Fast 8. GUIDANCE KOI SPEED LEVER NAHI:
    omnivoice 0.2.1 har step par conditional + unconditional dono
    halves aik hi forward mein compute karta hai (batch 2x) - guidance
    1.0 ho ya 2.0, waqt barabar hai (VM par naapa: 8 steps g=1.0
    24.4s vs g=2.0 24.7s; 16 steps 46.5s vs 50.5s). Is liye guidance
    hamesha caller ki setting (default 2.0) rehti hai - Fast preset
    use 1.0 par nahi le jata (quality kharab hoti, faida zero).
    Clone par steps ka floor 16 rehta hai (8-step clone se shuru ke
    jumle ghaib hote hain - v5.1 mein naapa hua; v6.0 VM check mein
    8-step clone ki audio/whisper se confirm karna hai).
  * Reference-code cache: saved voice ka prompt (encode shuda ref
    codes) pehli dafa banta hai, phir memory + disk (.pt) mein rehta
    hai - generate() use dobara encode NAHI karta (omnivoice 0.2.1
    source se verify: voice_clone_prompt ke ref_audio_tokens seedha
    use hote hain). v6.0 mein server start par saari saved awazon ke
    prompts background mein pehle se ban jate hain (pre-warm) - pehli
    request par encode ka waqt nahi lagta.
  * Warm-up: load ke baad ek chhoti generation (backbone warm) +
    prompts pre-warm. /health par warmup_seconds + prompts_cached.
  * Lambe text ke jobs mein har hissa alag se bhi milta hai:
    GET /tts/job/<id>/chunk/<n> (ek hissa) aur
    GET /tts/job/<id>/partial (ab tak bane hisse jode hue) - pehla
    hissa sunne ke liye poori kahani ka wait nahi. Job endpoint
    (POST /tts -> 202 + /tts/job/<id>) v5 se hai, waisa hi hai.
  * Engine wahi ONNX INT8 hai, API wahi hai, admin panel NAHI hai.
  (LINUX PORT - modelscope-cpu 1.0, 7 Dec 2026 - v6.0-ONNX ka Linux port:)
  * Windows cheezein hata di gayi: vendored onnx-libs/packages,
    ffmpeg.exe, START.bat, portable python. Sab kuch pip se
    (requirements.txt + start.sh).
  * Threads default 8 (ModelScope 8-core CPU) - TASKFOX_TTS_THREADS se badlo.
  * Default speed fast (16 steps) - research preset (CPU par 16-step floor).
  * Gradio UI bhi hai: /gradio par (FastAPI HTML UI / par waisi hi hai).
  * Riko ki 5 styles + Muhammad (ref_clip3.wav) - voices.json mein.
  * Ref clips EXACT 30s + exact ref_text, preprocess_prompt=False -
    omnivoice 0.2.1 source: preprocess_prompt=True mid-silence (>200ms)
    kaat deta hai (remove_silence) - jazbaat ke pauses bachane ke liye
    band hai. Ref audio ko koi loudness normalize nahi lagta.
  * Model download start.sh karta hai (snapshot_download, ~1.75 GB,
    HF mirror default) - ZIP mein model NAHI hai.
"""

# Linux port: koi vendored libs nahi - sab kuch pip se install hota hai
# (requirements.txt / start.sh). use_onnx.py isi folder mein hai.

import asyncio
import inspect
import io
import json
import os
import re
import secrets
import tempfile
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, Form, Request
from starlette.datastructures import UploadFile  # FastAPI 0.165 ka apna UploadFile alag class hai — form parser starlette wala banata hai
from fastapi.responses import HTMLResponse, JSONResponse, Response

BASE_DIR = Path(__file__).resolve().parent
VOICES_DIR = BASE_DIR / "voices"
VOICES_JSON = BASE_DIR / "voices.json"

# v5.2: engine badal gaya - torch OmniVoice ki jagah ONNX INT8 OmniVoice
# (gaber/OmniVoice-ONNX-CPU-INT8). API wahi hai (v5.1 jaisi), awaz wahi
# hai, sirf engine tez hai (~1.4-1.9x naapa gaya, second nahi).
MODEL_ID = "gaber/OmniVoice-ONNX-CPU-INT8"
ONNX_MODELS_DIR = BASE_DIR / "onnx-models"
# (file, kam se kam bytes) - download poora hua ya nahi, is se check hota hai.
# Sizes Hugging Face repo se verify (6 Dec 2026): kul ~1.75 GB.
ONNX_FILES = [
    ("backbone.int8.onnx", 900_000_000),
    ("encoder.fp32.onnx", 600_000_000),
    ("vocoder.fp32.onnx", 700_000),
    ("vocoder.fp32.onnx.data", 80_000_000),
    ("config.json", 1_000),
    ("tokenizer.json", 10_000_000),
    ("tokenizer_config.json", 100),
    ("chat_template.jinja", 1_000),
    ("preprocessor_config.json", 100),
]
SAMPLE_RATE = 24000
MAX_TEXT_CHARS = 100000  # v5: jan ka hukum — 100,000 harf ek request mein
LONG_TEXT_CHARS = 2000  # is se lamba text job ban kar hisson mein banta hai
CHUNK_TARGET_CHARS = 600  # har hissa ~600 harf (jumlon ke hisaab se)
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB - 10-min WAV ~28.8 MB hoti hai
LANG_RE = re.compile(r"^[a-z]{2,3}$")

# Speed tuning (Linux port, ONNX Runtime - repo ki guidance):
#  * threads = PHYSICAL cores (ModelScope CPU = 8 cores). ONNX Runtime
#    intra_op threads hain. Slow lage to env var se badlo:
#    TASKFOX_TTS_THREADS=4. (gaber README: threads = physical core count.)
#  * 8 steps = achhi quality ka floor (4-6 steps par awaz ghalat/garbled).
#  * Clone (ref voice) mein kam se kam 16 steps, warna awaz adhoori
#    (sirf aakhir sunai deta hai). Guidance 0 clone ko kharab karta hai.
TTS_THREADS = int(os.environ.get("TASKFOX_TTS_THREADS", "8") or 8)
NARRATION_PACE = 0.8  # narration style: 0.8 = aaram se, kahaani jaisi
CLONE_MIN_STEPS = 16
# v5.1: naye /tts fields (ElevenLabs settings mapping — OmniVoice 0.2.1
# source se verify: generate() **kwargs ko OmniVoiceGenerationConfig
# .from_dict se leta hai; guidance_scale default 2.0, class_temperature
# default 0.0 — is liye ye kwargs seedha generate() ko diye jate hain).
SERVER_VERSION = "1.0-modelscope-cpu"
GUIDANCE_DEFAULT = 2.0
GUIDANCE_MIN = 0.0
GUIDANCE_MAX = 4.0
STABILITY_TEMPS = {"robust": 0.0, "natural": 0.5, "creative": 1.0}
MODEL_STEPS = {"best": 32, "balanced": 16, "fast": 8}  # speed back-compat
# v6.0 NOTE: guidance koi speed lever NAHI hai (omnivoice 0.2.1 source +
# VM measurement se verify) - is liye preset mein sirf steps hain.
# Guidance hamesha caller ki setting (default 2.0) rehti hai.
AUDIO_FORMATS = ("wav", "mp3")
CACHE_DIR = BASE_DIR / "cache"
CACHE_AUDIO_DIR = CACHE_DIR / "audio"
# v5.2: alag folder - v5.1 (torch) ke .pt prompts se takrao na ho.
CACHE_PROMPT_DIR = CACHE_DIR / "prompts-v52"
CACHE_MAX_BYTES = 500 * 1024 * 1024  # 500 MB, phir sab se purani delete
JOB_DIR = CACHE_DIR / "jobs"  # v5: lambe text ke jobs + unki audio
PREVIEW_DIR = VOICES_DIR / "previews"  # v5: 3-4 s FREE preview samples
# Preview mein kya bola jaye (voice ki language ke hisaab se) - 3-4 second.
PREVIEW_TEXTS = {
    "ur": "Assalam o Alaikum, meri awaz suno.",
    "hi": "नमस्ते, मेरी आवाज़ सुनो।",
    "en": "Hello, this is my voice.",
    "ps": "سلام، زما آواز واورئ۔",
}
PREVIEW_DEFAULT_TEXT = "Assalam o Alaikum, meri awaz suno."

# Aksar use hone wali languages. OmniVoice mein 600+ hain - /tts par koi
# bhi 2-3 harf wala code bhejo (jaise skr = Saraiki), kaam karega.
LANGUAGES = [
    ("ur", "Urdu"),
    ("ps", "Pashto"),
    ("en", "English"),
    ("hi", "Hindi"),
    ("pa", "Panjabi"),
    ("pnb", "Western Panjabi"),
    ("sd", "Sindhi"),
    ("skr", "Saraiki"),
    ("fa", "Persian"),
    ("ar", "Arabic"),
    ("arb", "Standard Arabic"),
    ("bn", "Bengali"),
    ("tr", "Turkish"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("pt", "Portuguese"),
    ("it", "Italian"),
    ("nl", "Dutch"),
    ("ru", "Russian"),
    ("zh", "Chinese"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
]

app = FastAPI(title="TaskFox Voice")

_model = None
_model_error = None
_model_loading = False
_model_warmed = False
_warmup_seconds = None
_prompts_prewarmed = False
_gen_lock = threading.Lock()
_prompt_lock = threading.Lock()
_last_gen = {"seconds": None, "language": None, "steps": None}

# HTML/API jawab kabhi browser cache mein purane na rahein — har dafa
# server se taaza aayein (warna Chrome purana page dikhata hai aur
# Language/Character khaali lagte hain). Sirf HTML + chhoti API par.
NO_CACHE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}

_device_cache = {"value": None}


def _device():
    """cuda/cpu — ek dafa check karo, har /health par dobara nahi."""
    if _device_cache["value"] is None:
        import torch

        _device_cache["value"] = "cuda" if torch.cuda.is_available() else "cpu"
    return _device_cache["value"]


@app.on_event("startup")
def _preload_model():
    """Server start par model ek dafa background mein load ho - warm rahe.

    Pehli request par dobara load NAHI hota. Load hone tak /health
    "loading" batata hai; tab tak /tts request wait karke load hone dega.
    """

    def _load():
        global _model_loading
        _model_loading = True
        _load_model()
        _model_loading = False
        _warmup_model()

    threading.Thread(target=_load, daemon=True).start()


def _warmup_model():
    """Load ke baad ek chhoti generation - pehli asal request tez ho.

    Pehli generation hamesha slow hoti hai (warm-up). Ye background mein
    hoti hai, server start nahi rokti; fail ho to bhi server chalta hai.
    v6.0: Fast preset se warm karte hain (8 steps) - kam forwards,
    jaldi warm. Guidance default (2.0) rehti hai - guidance se waqt
    nahi badalta (omnivoice 0.2.1), is liye warm-up mein use badalna
    bekaar hai. Phir saari saved awazon ke prompts pre-warm
    hote hain (ref encode pehli request par nahi, abhi ho jata hai).
    """
    global _model_warmed, _warmup_seconds
    t0 = time.time()
    try:
        _synthesize("Assalam o Alaikum", "ur", 8)
        _model_warmed = True
        print("[model] warm-up ho gaya", flush=True)
    except Exception as exc:  # noqa: BLE001 - warm-up fail = slow pehli request
        print(f"[model] warm-up fail: {exc}", flush=True)
    _warmup_seconds = round(time.time() - t0, 1)
    _warmup_prompts()


def _warmup_prompts():
    """Saari saved awazon ke clone prompts pehle se banao (background).

    Har voice ka ref clip ek dafa encode hota hai (~3.5 s/voice), phir
    memory + disk (.pt) mein rehta hai - generate() use dobara encode
    NAHI karta. Pehli request par ye waqt nahi lagta. Aik voice fail ho
    to bhi baaki bante hain, server nahi rukta. 50 se zyada awazein hon
    to pehli 50 pre-warm hoti hain, baaki pehli use par (lazy).
    """
    global _prompts_prewarmed
    try:
        voices = _saved_voices()[:50]
        done = 0
        for voice in voices:
            try:
                _get_saved_voice_prompt(voice)
                done += 1
            except Exception as exc:  # noqa: BLE001 - aik voice fail to baaki
                print(f"[prompt-warmup] {voice['name']} fail: {exc}",
                      flush=True)
        _prompts_prewarmed = True
        print(f"[prompt-warmup] {done}/{len(voices)} prompts tayyar",
              flush=True)
    except Exception as exc:  # noqa: BLE001 - pre-warm fail = lazy fallback
        print(f"[prompt-warmup] fail: {exc}", flush=True)


def _onnx_models_ready():
    """ONNX model files (onnx-models/) poori download hui ya nahi.

    Har file ka size check hota hai - adhoori download (beech mein
    ruki) pakri jati hai. Files start.sh pehli dafa snapshot_download
    se download karta hai (~1.75 GB, resume ke sath). ZIP mein model NAHI hai.
    """
    if not ONNX_MODELS_DIR.is_dir():
        return False
    for name, min_bytes in ONNX_FILES:
        p = ONNX_MODELS_DIR / name
        if not p.is_file() or p.stat().st_size < min_bytes:
            return False
    return True


def _load_model():
    """ONNX INT8 model load karo (onnx-models/ se, pehle se download shuda).

    Download yahin NAHI hota - START.bat server start se pehle curl se
    download karta hai (~1.75 GB, resume ke sath). Files na hon to saaf
    error /health par dikhega, andaza nahi.
    """
    global _model, _model_error
    if _model is not None or _model_error is not None:
        return _model
    try:
        import torch
        import use_onnx  # gaber/OmniVoice-ONNX-CPU-INT8 ka runner, isi folder mein

        if not _onnx_models_ready():
            raise RuntimeError(
                "ONNX model files nahi mile (onnx-models/ adhoora hai) - "
                "start.sh se server chalao, pehli dafa ~1.75 GB download "
                "hoga (snapshot_download, resume ke sath), phir dobara chalao."
            )
        torch.set_num_threads(max(1, TTS_THREADS))
        print("[model] ONNX INT8 load ho raha hai...", flush=True)
        _model = use_onnx.load(ONNX_MODELS_DIR, TTS_THREADS)
        print("[model] ONNX INT8 load ho gaya", flush=True)
    except Exception as exc:  # noqa: BLE001 - error /health par dikhana hai
        _model_error = str(exc)
        _model = None
    return _model


def _cache_key(text, language, steps, pace, voice_key, duration,
               guidance=GUIDANCE_DEFAULT, class_temperature=0.0,
               fmt="wav"):
    """Wahi request dobara aaye to wahi audio — key mein sab kuch hai.

    v5.1: guidance + class_temperature (stability) + format bhi key mein
    hain — warna MP3 mangne par WAV cache se mil jata, ya Natural ki
    audio Robust ki request par.
    """
    import hashlib

    raw = json.dumps([text, language, steps, pace, voice_key, duration,
                      guidance, class_temperature, fmt],
                     ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cache_get(key, fmt="wav"):
    try:
        path = CACHE_AUDIO_DIR / (key + "." + fmt)
        if path.is_file():
            path.touch()  # use hua to LRU mein naya samjho
            return path.read_bytes()
    except Exception:
        return None
    return None


def _cache_put(key, data, fmt="wav"):
    try:
        CACHE_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        (CACHE_AUDIO_DIR / (key + "." + fmt)).write_bytes(data)
        _cache_prune()
    except Exception as exc:  # noqa: BLE001 - cache fail par bhi audio do
        print(f"[cache] save fail: {exc}", flush=True)


def _cache_prune():
    try:
        files = sorted(
            list(CACHE_AUDIO_DIR.glob("*.wav"))
            + list(CACHE_AUDIO_DIR.glob("*.mp3")),
            key=lambda p: p.stat().st_mtime)
        total = sum(p.stat().st_size for p in files)
        for p in files:
            if total <= CACHE_MAX_BYTES:
                break
            total -= p.stat().st_size
            p.unlink(missing_ok=True)
    except Exception:
        pass


def _cache_stats():
    try:
        files = (list(CACHE_AUDIO_DIR.glob("*.wav"))
                 + list(CACHE_AUDIO_DIR.glob("*.mp3")))
        return {"entries": len(files),
                "mb": round(sum(p.stat().st_size for p in files) / 1048576, 1)}
    except Exception:
        return {"entries": 0, "mb": 0}


def _trim_text(trim_path):
    """Trim clip ka transcript — sidecar JSON ho to us se, warna None.

    Sidecar: <name>-trim.json {"text": "..."} — import ke waqt banta hai.
    """
    sidecar = trim_path.with_name(trim_path.stem + ".json")
    try:
        if sidecar.is_file():
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            if isinstance(data, dict) and str(data.get("text", "")).strip():
                return str(data["text"]).strip()
    except Exception:
        pass
    return None


_prompt_cache = {}  # (path, mtime, size) -> VoiceClonePrompt


def _get_saved_voice_prompt(voice):
    """Saved voice ka clone prompt - pehli dafa banta hai, phir cache.

    Encode karne mein ~3.5 second lagte hain (lambi recording par aur
    zyada; is VM par 20 second se lambi ref encode karte hue RAM khatam
    ho jati hai) - is liye prompt ek dafa bana kar memory + disk (.pt)
    dono mein save karte hain. File badle to key badal jati hai.
    v6.0: prompt mein ref ke encode shuda codes hote hain (ref_audio_
    tokens) - generate() use dobara encode NAHI karta, is liye har
    request par encoder ka waqt bachta hai. Lock is liye ke do threads
    aik hi voice ko aik saath encode na karein (warm-up + request).
    """
    from omnivoice.models.omnivoice import VoiceClonePrompt

    path = VOICES_DIR / voice["file"]
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key in _prompt_cache:
        return _prompt_cache[key]
    with _prompt_lock:
        if key in _prompt_cache:  # lock ke wait mein ban gaya ho to
            return _prompt_cache[key]
        import hashlib

        disk_key = hashlib.sha256(json.dumps(
            [voice["name"], str(path), st.st_mtime_ns, st.st_size]).encode()
        ).hexdigest()
        pt_path = CACHE_PROMPT_DIR / (disk_key + ".pt")
        if pt_path.is_file():
            try:
                prompt = VoiceClonePrompt.load(str(pt_path))
                _prompt_cache[key] = prompt
                return prompt
            except Exception:
                pass
        model = _load_model()
        if model is None:
            raise RuntimeError(
                "Model load nahi hua: " + str(_model_error or "unknown error")
            )
        try:
            # preprocess_prompt=False: omnivoice 0.2.1 source ke mutabiq
            # preprocess_prompt=True remove_silence chalata hai (beech ki
            # >200ms khamoshi kaat deta hai) - Riko ke 30s clips ki
            # jazbaat wali pauses bachane ke liye band hai. ref_text
            # hamesha diya jata hai, is liye >20s trim bhi nahi hoti.
            # Ref audio par koi loudness normalize nahi lagta (sirf
            # mono downmix + 24kHz resample, load_audio mein).
            prompt = model.create_voice_clone_prompt(
                str(path), ref_text=voice["text"] or None,
                preprocess_prompt=False,
            )
        except Exception as exc:  # noqa: BLE001 - lambi ref fail to trim fallback
            # v5: poori 10-min recording encode na ho sake (RAM/time) to usi
            # voice ki trim wali clip (<name>-trim.wav) se prompt banao.
            # Trim + uska transcript import ke waqt banta hai. Fallback sirf
            # tab jab trim file maujood ho, warna asal ghalti dobara uthao.
            trim_path = path.with_name(path.stem + "-trim" + path.suffix)
            if not trim_path.is_file():
                raise
            print(
                f"[prompt-cache] full ref fail ({exc}) - trim use kar raha hoon",
                flush=True,
            )
            prompt = model.create_voice_clone_prompt(
                str(trim_path), ref_text=_trim_text(trim_path) or None,
                preprocess_prompt=False,
            )
        _prompt_cache[key] = prompt
        try:
            CACHE_PROMPT_DIR.mkdir(parents=True, exist_ok=True)
            prompt.save(str(pt_path))
        except Exception as exc:  # noqa: BLE001 - disk save fail to bhi chalta hai
            print(f"[prompt-cache] save fail: {exc}", flush=True)
        return prompt


def _clone_duration(text, pace):
    """Clone mode ke liye explicit duration (second).

    Naapa hua: 46 harf Urdu ~2.9s, 130 harf ~6.9s (no-ref, 8 steps).
    Formula usi se: har harf ~0.06s + 0.5s headroom. Pace slow ho to
    duration barh jati hai (0.8 pace = 1.25x). Bina is ke clone mode mein
    shuru ke jumle ghaib ho jate hain (VOICE-SPEED.md dekho).
    """
    pace = pace or 1.0
    return round(min(60.0, max(2.0, (len(text) * 0.06 + 0.5) / pace)), 1)


def _ffmpeg_bin():
    """MP3 convert ke liye ffmpeg — Windows par bundled ffmpeg.exe.

    Linux test par system ffmpeg (PATH) use hota hai; Windows par
    hamesha package ke andar wala ffmpeg.exe (libmp3lame verified).
    """
    import shutil

    bundled = BASE_DIR / "ffmpeg.exe"
    if os.name == "nt" and bundled.is_file():
        return str(bundled)
    found = shutil.which("ffmpeg")
    if found:
        return found
    if bundled.is_file():
        return str(bundled)
    return None


def _wav_to_mp3(wav_bytes):
    """WAV bytes -> MP3 bytes (libmp3lame, VBR q4 ~165 kbps).

    Pipes se — temp file nahi banti. ffmpeg na mile to saaf error.
    """
    import subprocess

    exe = _ffmpeg_bin()
    if not exe:
        raise RuntimeError(
            "MP3 ke liye ffmpeg nahi mila (ffmpeg.exe missing)")
    proc = subprocess.run(
        [exe, "-y", "-v", "error", "-i", "pipe:0",
         "-codec:a", "libmp3lame", "-q:a", "4", "-f", "mp3", "pipe:1"],
        input=wav_bytes, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, timeout=300,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(
            "ffmpeg MP3 convert fail: "
            + proc.stderr.decode("utf-8", "replace")[:300])
    return proc.stdout


def _audio_media_type(fmt):
    return "audio/mpeg" if fmt == "mp3" else "audio/wav"


_voices_cache = {"key": None, "entries": []}


def _saved_voices():
    """voices.json mein se sirf woh awazein jinki file voices/ mein hai.

    Cache: voices.json ya voices/ folder badle to dobara parho, warna
    pichli list do (1000 awazein bhi ho to 43 ms ki jagah ~0 ms).
    Nayi awaz add karte hi UI mein aa jati hai, server restart NAHI
    chahiye, code change NAHI.
    Entry: {"name": ..., "type": "admin"|"ladies"|"hindi-pack"|"elevenlabs", "file": ...,
            "text": "clip mein kya bola gaya", "language": "ur"}
    """
    try:
        st = VOICES_JSON.stat()
        dst = VOICES_DIR.stat()
        key = (st.st_mtime_ns, st.st_size, dst.st_mtime_ns)
    except Exception:
        return []
    if _voices_cache["key"] == key:
        return list(_voices_cache["entries"])
    try:
        entries = json.loads(VOICES_JSON.read_text(encoding="utf-8"))
    except Exception:
        return []
    out = []
    for e in entries if isinstance(entries, list) else []:
        if not isinstance(e, dict):
            continue
        name = str(e.get("name", "")).strip()
        fname = str(e.get("file", "")).strip()
        if not name or not fname:
            continue
        path = VOICES_DIR / fname
        if path.is_file():
            vtype = str(e.get("type", "") or "").strip().lower()
            if vtype not in ("admin", "ladies", "hindi-pack", "elevenlabs"):
                vtype = "other"
            out.append(
                {
                    "name": name,
                    "type": vtype,
                    "file": fname,
                    "text": str(e.get("text", "") or ""),
                    "language": str(e.get("language", "") or ""),
                    "purpose": str(e.get("purpose", "") or ""),
                }
            )
    _voices_cache.update({"key": key, "entries": out})
    return out


SPEED_STEPS = {"ultrafast": 8, "fast": 16, "quality": 32}


def _synthesize(text, language, steps, ref_audio_path=None, ref_text=None,
                pace=None, voice_prompt=None, duration=None,
                guidance=GUIDANCE_DEFAULT, class_temperature=None):
    """Ek hi waqt par ek generation - CPU par do saath nahi chal sakte.

    pace: narration ke liye 0.8 (engine ka speed factor, <1.0 = slow).
    voice_prompt: saved voice ka cached prompt (encode dobara nahi).
    duration: clone mode ke liye explicit seconds (warna shuru ghaib).
    guidance: Similarity — OmniVoice generate() ka guidance_scale kwarg
      (default 2.0; 0-4). class_temperature: stability — Robust 0.0 /
      Natural 0.5 / Creative 1.0; None ho to engine default (0.0) use
      ho, yani v5 jaisa behavior. Dono generate() ko **kwargs se jate
      hain (OmniVoiceGenerationConfig.from_dict — source se verify).
    """
    with _gen_lock:
        model = _load_model()
        if model is None:
            raise RuntimeError(
                "Model load nahi hua: " + str(_model_error or "unknown error")
            )
        kwargs = {"text": text, "num_step": steps}
        params = set(inspect.signature(model.generate).parameters)
        if "language" in params and language:
            kwargs["language"] = language
        if voice_prompt is not None:
            kwargs["voice_clone_prompt"] = voice_prompt
        elif ref_audio_path:
            kwargs["ref_audio"] = str(ref_audio_path)
            if ref_text and ref_text.strip():
                kwargs["ref_text"] = ref_text.strip()
        if pace and pace != 1.0:
            kwargs["speed"] = pace
        if duration:
            kwargs["duration"] = duration
        if guidance is not None:
            kwargs["guidance_scale"] = guidance
        if class_temperature is not None:
            kwargs["class_temperature"] = class_temperature
        t0 = time.time()
        audio = model.generate(**kwargs)
        secs = time.time() - t0
        _last_gen.update(
            {"seconds": round(secs, 1), "language": language, "steps": steps}
        )
        print(
            f"[gen] {secs:.1f}s lang={language} steps={steps} "
            f"guidance={guidance} class_temp={class_temperature} "
            f"chars={len(text)}",
            flush=True,
        )
        wave = np.asarray(audio[0], dtype=np.float32)
        buf = io.BytesIO()
        sf.write(buf, wave, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        return buf.getvalue(), secs


@app.get("/health")
def health():
    state = "ready" if _model is not None else (
        "loading" if _model_loading else (
            "error" if _model_error else "not_started"
        )
    )
    return JSONResponse({
        "status": "ok",
        "version": SERVER_VERSION,
        "engine": "omnivoice-onnx-int8",
        "onnx_models_ready": _onnx_models_ready(),
        "model": MODEL_ID,
        "model_state": state,
        "model_loaded": _model is not None,
        "model_warmed": _model_warmed,
        "model_error": _model_error,
        "device": _device(),
        "threads": TTS_THREADS,
        "voices_count": len(_saved_voices()),
        "cache": _cache_stats(),
        "warmup_seconds": _warmup_seconds,
        "prompts_cached": len(_prompt_cache),
        "prompts_prewarmed": _prompts_prewarmed,
        "presets": {
            name: {"steps": MODEL_STEPS[name],
                   "guidance": GUIDANCE_DEFAULT}
            for name in ("best", "balanced", "fast")
        },
        "narration_pace": NARRATION_PACE,
        "clone_min_steps": CLONE_MIN_STEPS,
        "guidance_default": GUIDANCE_DEFAULT,
        "guidance_range": [GUIDANCE_MIN, GUIDANCE_MAX],
        "stability_options": sorted(STABILITY_TEMPS),
        "model_options": sorted(MODEL_STEPS),
        "formats": list(AUDIO_FORMATS),
        "languages_shown": len(LANGUAGES),
        "languages_total": "600+",
        "sample_rate": SAMPLE_RATE,
        "last_generation": _last_gen,
    }, headers=NO_CACHE_HEADERS)


@app.get("/voices")
def voices():
    return JSONResponse({"voices": _saved_voices()},
                        headers=NO_CACHE_HEADERS)



# ---------------------------------------------------------------------------
# v5: lamba text (100,000 harf) - chunking + stitching + jobs
# ---------------------------------------------------------------------------

def _split_text_chunks(text, target=CHUNK_TARGET_CHARS):
    """Text ko jumlon ke hisaab se hisson mein todo (har hissa ~target harf).

    Jumla khatam hone ki nishani: . ! ? ۔ ؟ ya new line. Aik hi jumla
    target se lamba ho to lafzon ke hisaab se kaato (beech mein lafz
    na toote - aakhri space par).
    """
    sentences = []
    cur = ""
    for ch in text:
        cur += ch
        if ch in ".!?۔؟\n":
            if cur.strip():
                sentences.append(cur.strip())
            cur = ""
    if cur.strip():
        sentences.append(cur.strip())
    chunks = []
    cur = ""
    for s in sentences:
        if len(cur) + len(s) + 1 <= target:
            cur = (cur + " " + s).strip()
        else:
            if cur:
                chunks.append(cur)
                cur = ""
            rest = s
            while len(rest) > target:
                cut = rest.rfind(" ", 0, target)
                if cut <= 0:
                    cut = target
                chunks.append(rest[:cut].strip())
                rest = rest[cut:].strip()
            cur = rest
    if cur:
        chunks.append(cur)
    return [c for c in chunks if c]


def _stitch_wavs(arrays, fade_ms=40):
    """Chunk audios ko aik WAV mein jodo - jod par 40 ms crossfade.

    Har chunk mono float32 array hai (24 kHz). Bina crossfade ke jod
    par halki si 'kat' sunai de sakti hai; crossfade usay chhupata hai.
    """
    if not arrays:
        return np.zeros(0, dtype=np.float32)
    fade = int(SAMPLE_RATE * fade_ms / 1000)
    out = np.asarray(arrays[0], dtype=np.float32).copy()
    for arr in arrays[1:]:
        arr = np.asarray(arr, dtype=np.float32)
        if len(out) >= fade and len(arr) >= fade and fade > 0:
            ramp = np.linspace(0, 1, fade, dtype=np.float32)
            mixed = out[-fade:] * (1 - ramp) + arr[:fade] * ramp
            out = np.concatenate([out[:-fade], mixed, arr[fade:]])
        else:
            out = np.concatenate([out, arr])
    return out


def _generate_sync(text, language, steps, pace, ref_path, ref_text,
                   voice_key, match, duration, prompt=None,
                   guidance=GUIDANCE_DEFAULT, class_temperature=None,
                   fmt="wav"):
    """Aik generation, sync - cache + prompt cache ke saath.

    /tts (to_thread se) aur lambe-text jobs (job thread se) dono yahi
    bulate hain. match: aik voice dict ya None (list nahi).
    Returns (audio_bytes, seconds, steps, cached, steps_bumped).
    fmt mp3 ho to WAV ban kar ffmpeg se MP3 banta hai — cache mein MP3
    bytes save hote hain (key mein fmt shamil hai).
    """
    eff_temp = 0.0 if class_temperature is None else class_temperature
    cache_key = _cache_key(
        text, language, steps, pace or 1.0, voice_key, duration,
        guidance, eff_temp, fmt,
    )
    cached = _cache_get(cache_key, fmt)
    if cached is not None:
        return cached, 0.0, steps, True, False
    if prompt is None and match is not None and ref_path is not None:
        try:
            prompt = _get_saved_voice_prompt(match)
        except Exception as exc:  # noqa: BLE001 - fallback ref path
            print(f"[prompt-cache] fallback ref path: {exc}", flush=True)
            prompt = None
    wav_bytes, secs = _synthesize(
        text, language, steps, ref_path, ref_text,
        pace=pace, voice_prompt=prompt, duration=duration,
        guidance=guidance, class_temperature=class_temperature,
    )
    out_bytes = _wav_to_mp3(wav_bytes) if fmt == "mp3" else wav_bytes
    _cache_put(cache_key, out_bytes, fmt)
    return out_bytes, secs, steps, False, False


_jobs = {}  # job_id -> {status, total, done, chars, error, created}
_jobs_lock = threading.Lock()


def _prune_jobs():
    """24 ghante purane job files delete karo."""
    try:
        JOB_DIR.mkdir(parents=True, exist_ok=True)
        now = time.time()
        for p in (list(JOB_DIR.glob("*.wav"))
                  + list(JOB_DIR.glob("*.mp3"))):
            if now - p.stat().st_mtime > 24 * 3600:
                p.unlink(missing_ok=True)
    except Exception:
        pass


def _job_chunk_files(job_id):
    """Job ke chunk files, order mein (chunk-0, chunk-1, ...)."""
    try:
        files = sorted(
            JOB_DIR.glob(job_id + "-chunk-*.wav"),
            key=lambda p: int(p.stem.rsplit("-", 1)[1]),
        )
        return files
    except Exception:
        return []


def _job_chunks_ready(job_id):
    return len(_job_chunk_files(job_id))


def _run_long_job(job_id, chunks, full_text, language, speed, style,
                  voice, ref_text, guidance=GUIDANCE_DEFAULT,
                  class_temperature=None, model_name=None, fmt="wav"):
    """Lambe text ka job - background thread mein, hissa dar hissa.

    Har hissa _generate_sync se banta hai (alag se cache hota hai),
    phir sab stitch ho kar aik audio banti hai. Beech mein cancel ho
    to ruk jata hai. /tts/job/{id} par progress milti hai.
    v5.1: hisse hamesha WAV mein bante hain (stitch ke liye); aakhir
    mein format mp3 ho to poori stitched audio ffmpeg se MP3 banti hai.
    """
    job = _jobs.get(job_id)
    if job is None:
        return
    try:
        match = None
        ref_path = None
        voice_key = "none"
        if voice:
            found = [v for v in _saved_voices() if v["name"] == voice]
            if not found:
                raise RuntimeError(f"saved voice nahi mili: {voice}")
            match = found[0]
            ref_path = VOICES_DIR / match["file"]
            if not ref_text and match["text"]:
                ref_text = match["text"]
            st = ref_path.stat()
            voice_key = (
                f"saved:{match['name']}:{st.st_mtime_ns}:{st.st_size}"
            )
        steps = (MODEL_STEPS[model_name] if model_name
                 else SPEED_STEPS[speed])
        if ref_path is not None and steps < CLONE_MIN_STEPS:
            steps = CLONE_MIN_STEPS
        pace = NARRATION_PACE if style == "narration" else None
        prompt = None
        if match is not None and ref_path is not None:
            try:
                prompt = _get_saved_voice_prompt(match)
            except Exception as exc:  # noqa: BLE001 - fallback ref path
                print(f"[job] prompt fallback: {exc}", flush=True)
                prompt = None
        audios = []
        for i, chunk in enumerate(chunks):
            with _jobs_lock:
                if job.get("cancelled"):
                    job["status"] = "cancelled"
                    return
                job["status"] = "running"
                job["done"] = i
            duration = (
                _clone_duration(chunk, pace or 1.0)
                if ref_path is not None else None
            )
            wav_bytes, _secs, _st, _cached, _b = _generate_sync(
                chunk, language, steps, pace, ref_path, ref_text,
                voice_key, match, duration, prompt=prompt,
                guidance=guidance, class_temperature=class_temperature,
                fmt="wav",
            )
            # v6.0: har hissa alag se bhi save karo - pehla hissa sunne
            # ke liye poori kahani ka wait nahi (chunk/partial endpoints).
            try:
                JOB_DIR.mkdir(parents=True, exist_ok=True)
                (JOB_DIR / (job_id + f"-chunk-{i}.wav")).write_bytes(wav_bytes)
            except Exception:
                pass
            data, _sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
            audios.append(np.asarray(data, dtype=np.float32))
            with _jobs_lock:
                job["done"] = i + 1
                job["chunks_ready"] = i + 1
        stitched = _stitch_wavs(audios)
        buf = io.BytesIO()
        sf.write(buf, stitched, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        out_bytes = (_wav_to_mp3(buf.getvalue()) if fmt == "mp3"
                     else buf.getvalue())
        JOB_DIR.mkdir(parents=True, exist_ok=True)
        (JOB_DIR / (job_id + "." + fmt)).write_bytes(out_bytes)
        # Poora text dobara aaye to stitch dobara na karna pare - cache.
        eff_temp = 0.0 if class_temperature is None else class_temperature
        full_key = _cache_key(
            full_text, language, steps, pace or 1.0, voice_key, None,
            guidance, eff_temp, fmt,
        )
        _cache_put(full_key, out_bytes, fmt)
        with _jobs_lock:
            job["status"] = "done"
            job["audio_bytes"] = len(out_bytes)
    except Exception as exc:  # noqa: BLE001 - job ki ghalti status mein
        with _jobs_lock:
            job["status"] = "error"
            job["error"] = str(exc)
        print(f"[job] {job_id} error: {exc}", flush=True)


def _safe_job_id(job_id):
    return bool(re.match(r"^[A-Za-z0-9_-]{1,64}$", job_id or ""))


def _preview_slug(name):
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", (name or "").strip()).strip("_")
    return slug or "voice"



@app.post("/tts")
async def tts(request: Request):
    """Form (voice upload ke saath) ya JSON - dono chalte hain.

    Form fields: text*, language (default ur), speed (ultrafast/fast/quality,
    default fast), style (normal/narration, default normal), voice (saved
    voice ka name), ref_text, ref_audio (file upload).
    JSON fields: text*, language, speed, style, voice, ref_text.
    v5.1 naye optional fields (JSON + form dono): guidance (0-4, default
    2.0 — Similarity), stability (robust|natural|creative — na ho to
    engine default 0.0, yani v5 jaisa), model (best|balanced|fast —
    32/16/8 steps; ho to speed ki jagah ye chalta hai), format
    (wav|mp3, default wav).
    Chhota text (<=2,000 harf): jawab audio/wav file, seedha.
    Lamba text (>2,000 harf, max 100,000): jawab 202 + job_id — hisson
    mein banta hai, progress GET /tts/job/{id} par, audio
    GET /tts/job/{id}/audio par. Poora text pehle se cache mein ho to
    foran audio milti hai (job nahi banta).
    Headers: X-TaskFox-Gen-Seconds (time), X-TaskFox-Cache (hit/miss),
    X-TaskFox-Steps (asal steps).
    Clone (voice/ref) mein steps kam se kam 16 hote hain (8 par awaz
    adhoori banti hai) - chahe ultrafast chuno. Dobara wahi request
    aaye to cache se foran audio milti hai (Gen-Seconds 0).
    """
    content_type = request.headers.get("content-type", "")
    text = ""
    language = "ur"
    speed = "fast"
    style = "normal"
    voice = ""
    ref_text = ""
    upload = None
    guidance_raw = None
    stability = ""
    model_name = ""
    fmt = "wav"

    if "application/json" in content_type:
        data = await request.json()
        text = str(data.get("text", "") or "")
        language = str(data.get("language", "ur") or "ur").strip().lower()
        speed = str(data.get("speed", "fast") or "fast").strip().lower()
        style = str(data.get("style", "narration") or "narration").strip().lower()
        voice = str(data.get("voice", "") or "").strip()
        ref_text = str(data.get("ref_text", "") or "")
        guidance_raw = data.get("guidance")
        stability = str(data.get("stability", "") or "").strip().lower()
        model_name = str(data.get("model", "") or "").strip().lower()
        fmt = str(data.get("format", "wav") or "wav").strip().lower()
    else:
        form = await request.form()
        text = str(form.get("text", "") or "")
        language = str(form.get("language", "ur") or "ur").strip().lower()
        speed = str(form.get("speed", "") or "").strip().lower()
        if not speed:
            speed = "fast"  # Linux port default: 16 steps (research preset)
        style = str(form.get("style", "narration") or "narration").strip().lower()
        voice = str(form.get("voice", "") or "").strip()
        ref_text = str(form.get("ref_text", "") or "")
        guidance_raw = form.get("guidance")
        stability = str(form.get("stability", "") or "").strip().lower()
        model_name = str(form.get("model", "") or "").strip().lower()
        fmt = str(form.get("format", "wav") or "wav").strip().lower()
        upload = form.get("ref_audio")
        if upload is not None and not isinstance(upload, UploadFile):
            upload = None

    if speed not in SPEED_STEPS:
        return JSONResponse(
            {"error": "speed ghalat hai - ultrafast, fast ya quality."},
            status_code=400,
        )
    if style not in ("normal", "narration"):
        return JSONResponse(
            {"error": "style ghalat hai - normal ya narration."},
            status_code=400,
        )
    # v5.1: naye fields validate karo — ghalat value par 400, andaza nahi.
    guidance = GUIDANCE_DEFAULT
    guidance_explicit = (guidance_raw is not None
                         and str(guidance_raw).strip() != "")
    if guidance_explicit:
        try:
            guidance = float(guidance_raw)
        except (TypeError, ValueError):
            return JSONResponse(
                {"error": "guidance number honi chahiye - 0 se 4."},
                status_code=400,
            )
        guidance = min(GUIDANCE_MAX, max(GUIDANCE_MIN, guidance))
    class_temperature = None
    if stability:
        if stability not in STABILITY_TEMPS:
            return JSONResponse(
                {"error": "stability ghalat hai - robust, natural ya creative."},
                status_code=400,
            )
        class_temperature = STABILITY_TEMPS[stability]
    if model_name and model_name not in MODEL_STEPS:
        return JSONResponse(
            {"error": "model ghalat hai - best, balanced ya fast."},
            status_code=400,
        )
    if fmt not in AUDIO_FORMATS:
        return JSONResponse(
            {"error": "format ghalat hai - wav ya mp3."},
            status_code=400,
        )
    # v6.0 NOTE: preset sirf steps badalta hai - guidance nahi. omnivoice
    # 0.2.1 har step par conditional + unconditional dono halves aik hi
    # forward mein compute karta hai, is liye guidance 1.0 ho ya 2.0,
    # waqt barabar hai (VM par naapa gaya). Guidance caller ki setting
    # (default 2.0) rehti hai.
    eff_temp = 0.0 if class_temperature is None else class_temperature

    text = text.strip()
    if not text:
        return JSONResponse(
            {"error": "text khaali hai - pehle text likho."}, status_code=400
        )
    if len(text) > MAX_TEXT_CHARS:
        return JSONResponse(
            {"error": f"text zyada lamba hai - max {MAX_TEXT_CHARS} harf."},
            status_code=400,
        )
    if not LANG_RE.match(language):
        return JSONResponse(
            {"error": "language code ghalat hai - jaise 'ur', 'ps', 'en'."},
            status_code=400,
        )

    ref_path = None
    tmp_file = None
    voice_key = "none"
    match = None
    try:
        if upload is not None and upload.filename:
            suffix = Path(upload.filename).suffix.lower() or ".wav"
            if suffix not in (".wav", ".mp3", ".ogg", ".flac", ".m4a"):
                return JSONResponse(
                    {"error": "voice file wav/mp3/ogg/flac/m4a honi chahiye."},
                    status_code=400,
                )
            data = await upload.read()
            if len(data) > MAX_UPLOAD_BYTES:
                return JSONResponse(
                    {"error": "voice file 50 MB se bari nahi honi chahiye."},
                    status_code=400,
                )
            import hashlib

            voice_key = "upload:" + hashlib.sha256(data).hexdigest()
            tmp_file = tempfile.NamedTemporaryFile(
                suffix=suffix, delete=False
            )
            tmp_file.write(data)
            tmp_file.close()
            ref_path = Path(tmp_file.name)
        elif voice:
            found = [v for v in _saved_voices() if v["name"] == voice]
            if not found:
                return JSONResponse(
                    {"error": f"saved voice nahi mili: {voice}"},
                    status_code=400,
                )
            match = found
            ref_path = VOICES_DIR / match[0]["file"]
            if not ref_text and match[0]["text"]:
                ref_text = match[0]["text"]
            st = ref_path.stat()
            voice_key = (
                f"saved:{match[0]['name']}:{st.st_mtime_ns}:{st.st_size}"
            )

        # Lamba text (>2,000 harf): job banao, hisson mein banega.
        # Upload ke saath lamba text nahi — pehle voice select karo.
        if len(text) > LONG_TEXT_CHARS:
            if upload is not None and upload.filename:
                return JSONResponse(
                    {"error": "lamba text (2,000+ harf) ke saath voice upload nahi - pehle voice select karo ya chhota text bhejo."},
                    status_code=400,
                )
            chunks = _split_text_chunks(text)
            if not chunks:
                return JSONResponse(
                    {"error": "text khaali hai - pehle text likho."},
                    status_code=400,
                )
            steps_probe = (MODEL_STEPS[model_name] if model_name
                           else SPEED_STEPS[speed])
            if ref_path is not None and steps_probe < CLONE_MIN_STEPS:
                steps_probe = CLONE_MIN_STEPS
            pace_probe = NARRATION_PACE if style == "narration" else None
            full_key = _cache_key(
                text, language, steps_probe, pace_probe or 1.0,
                voice_key, None, guidance, eff_temp, fmt,
            )
            cached_full = _cache_get(full_key, fmt)
            if cached_full is not None:
                return Response(
                    content=cached_full,
                    media_type=_audio_media_type(fmt),
                    headers={"X-TaskFox-Gen-Seconds": "0",
                             "X-TaskFox-Cache": "hit",
                             "X-TaskFox-Steps": str(steps_probe),
                             "X-TaskFox-Format": fmt},
                )
            _prune_jobs()
            job_id = "job" + secrets.token_hex(8)
            with _jobs_lock:
                _jobs[job_id] = {"status": "queued",
                                 "total": len(chunks), "done": 0,
                                 "chunks_ready": 0,
                                 "chars": len(text), "error": None,
                                 "format": fmt,
                                 "created": time.time()}
            threading.Thread(
                target=_run_long_job,
                args=(job_id, chunks, text, language, speed, style,
                      voice, ref_text, guidance, class_temperature,
                      model_name or None, fmt),
                daemon=True,
            ).start()
            return JSONResponse(
                {"job_id": job_id, "status": "queued",
                 "chunks": len(chunks), "chars": len(text),
                 "poll": f"/tts/job/{job_id}"},
                status_code=202,
            )

        # Chhota text: v4 jaisa sync path (to_thread ke andar).
        steps = (MODEL_STEPS[model_name] if model_name
                 else SPEED_STEPS[speed])
        steps_bumped = False
        if ref_path is not None and steps < CLONE_MIN_STEPS:
            steps = CLONE_MIN_STEPS
            steps_bumped = True
        pace = NARRATION_PACE if style == "narration" else None
        duration = (
            _clone_duration(text, pace or 1.0)
            if ref_path is not None else None
        )
        try:
            # Generation event loop par NAHI chalti — model.generate()
            # 30-700 second CPU khata hai aur loop ko poora rok deta hai
            # (is liye generation ke doran /health + /voices timeout
            # hote the). to_thread mein loop khaali rehta hai aur
            # /health + /voices jawab dete rehte hain.
            wav_bytes, secs, _st, cached_flag, _b = await asyncio.to_thread(
                _generate_sync,
                text, language, steps, pace, ref_path, ref_text,
                voice_key, match[0] if match else None, duration,
                None, guidance, class_temperature, fmt,
            )
        except RuntimeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=503)
        except Exception as exc:  # noqa: BLE001 - ghalti user ko dikhani hai
            return JSONResponse(
                {"error": f"generation fail ho gaya: {exc}"}, status_code=500
            )
        headers = {"X-TaskFox-Gen-Seconds": str(round(secs, 1)),
                   "X-TaskFox-Cache": "hit" if cached_flag else "miss",
                   "X-TaskFox-Steps": str(steps),
                   "X-TaskFox-Format": fmt,
                   "X-TaskFox-Guidance": str(guidance),
                   "X-TaskFox-Stability": stability or "default"}
        if steps_bumped:
            headers["X-TaskFox-Steps-Note"] = "clone-ke-liye-16-steps"
        return Response(
            content=wav_bytes,
            media_type=_audio_media_type(fmt),
            headers={**headers, "Content-Disposition":
                     f'attachment; filename="taskfox-voice.{fmt}"'},
        )
    finally:
        if tmp_file is not None:
            Path(tmp_file.name).unlink(missing_ok=True)


@app.get("/tts/job/{job_id}")
def tts_job_status(job_id: str):
    """Lambe text ke job ki progress: done/total + status."""
    if not _safe_job_id(job_id):
        return JSONResponse({"error": "job id ghalat hai."}, status_code=400)
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            p = JOB_DIR / (job_id + ".wav")
            if p.is_file():
                return JSONResponse(
                    {"job_id": job_id, "status": "done", "done": 0,
                     "total": 0, "audio": f"/tts/job/{job_id}/audio"},
                    headers=NO_CACHE_HEADERS)
            return JSONResponse({"error": "job nahi mila"}, status_code=404)
        out = {"job_id": job_id, "status": job["status"],
               "done": job["done"], "total": job["total"],
               "chunks_ready": job.get("chunks_ready", job["done"]),
               "chars": job.get("chars"), "error": job.get("error"),
               "format": job.get("format", "wav")}
        if job["status"] == "done":
            out["audio"] = f"/tts/job/{job_id}/audio"
        if job.get("chunks_ready", 0) > 0:
            out["partial"] = f"/tts/job/{job_id}/partial"
        return JSONResponse(out, headers=NO_CACHE_HEADERS)


@app.get("/tts/job/{job_id}/audio")
def tts_job_audio(job_id: str):
    """Job poora ho to uski audio (WAV ya MP3 — job ke format ke hisaab se)."""
    if not _safe_job_id(job_id):
        return JSONResponse({"error": "job id ghalat hai."}, status_code=400)
    p = JOB_DIR / (job_id + ".mp3")
    fmt = "mp3"
    if not p.is_file():
        p = JOB_DIR / (job_id + ".wav")
        fmt = "wav"
    if not p.is_file():
        return JSONResponse({"error": "audio abhi tayyar nahi"}, status_code=409)
    return Response(
        content=p.read_bytes(),
        media_type=_audio_media_type(fmt),
        headers={"Content-Disposition":
                 f'attachment; filename="taskfox-voice-{job_id}.{fmt}"'},
    )


@app.get("/tts/job/{job_id}/chunk/{n}")
def tts_job_chunk(job_id: str, n: int):
    """Job ka aik hissa (WAV) - pehla hissa sunne ke liye poora wait nahi.

    n = 0, 1, 2, ... Hissa abhi bana na ho to 409. Job poora ho to bhi
    hisse milte rehte hain (chunk files 24 ghante rehti hain).
    """
    if not _safe_job_id(job_id) or n < 0 or n > 10000:
        return JSONResponse({"error": "job id ya hissa ghalat hai."},
                            status_code=400)
    p = JOB_DIR / (job_id + f"-chunk-{n}.wav")
    if not p.is_file():
        return JSONResponse({"error": "yeh hissa abhi tayyar nahi"},
                            status_code=409)
    return Response(
        content=p.read_bytes(),
        media_type="audio/wav",
        headers={"X-TaskFox-Chunk": str(n),
                 "Content-Disposition":
                 f'attachment; filename="taskfox-voice-{job_id}-part-{n + 1}.wav"'},
    )


@app.get("/tts/job/{job_id}/partial")
def tts_job_partial(job_id: str):
    """Ab tak bane hisse, jode hue (WAV) - pehli awaz jaldi suno.

    Job chal raha ho to jitne hisse ban chuke hain, un ki stitched
    audio milti hai (X-TaskFox-Done-Chunks header mein count). Job
    poora ho to poori audio hi milti hai. Koi hissa bana na ho to 409.
    """
    if not _safe_job_id(job_id):
        return JSONResponse({"error": "job id ghalat hai."}, status_code=400)
    final = JOB_DIR / (job_id + ".mp3")
    if final.is_file():
        return Response(
            content=final.read_bytes(),
            media_type="audio/mpeg",
            headers={"X-TaskFox-Done-Chunks": str(_job_chunks_ready(job_id))},
        )
    final = JOB_DIR / (job_id + ".wav")
    if final.is_file():
        return Response(
            content=final.read_bytes(),
            media_type="audio/wav",
            headers={"X-TaskFox-Done-Chunks": str(_job_chunks_ready(job_id))},
        )
    files = _job_chunk_files(job_id)
    if not files:
        return JSONResponse({"error": "koi hissa abhi tayyar nahi"},
                            status_code=409)
    try:
        arrays = []
        for p in files:
            data, _sr = sf.read(str(p), dtype="float32")
            arrays.append(np.asarray(data, dtype=np.float32))
        stitched = _stitch_wavs(arrays)
        buf = io.BytesIO()
        sf.write(buf, stitched, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        return Response(
            content=buf.getvalue(),
            media_type="audio/wav",
            headers={"X-TaskFox-Done-Chunks": str(len(files))},
        )
    except Exception as exc:  # noqa: BLE001 - stitch fail par saaf error
        return JSONResponse({"error": f"partial fail: {exc}"}, status_code=500)


@app.delete("/tts/job/{job_id}")
def tts_job_delete(job_id: str):
    """Job cancel karo (beech mein ruk jata hai) + file delete."""
    if not _safe_job_id(job_id):
        return JSONResponse({"error": "job id ghalat hai."}, status_code=400)
    with _jobs_lock:
        job = _jobs.pop(job_id, None)
        if job is not None:
            job["cancelled"] = True
    (JOB_DIR / (job_id + ".wav")).unlink(missing_ok=True)
    (JOB_DIR / (job_id + ".mp3")).unlink(missing_ok=True)
    for p in _job_chunk_files(job_id):  # v6.0: hisse bhi delete karo
        p.unlink(missing_ok=True)
    return JSONResponse({"ok": True, "job_id": job_id},
                        headers=NO_CACHE_HEADERS)


@app.get("/preview/{name}")
async def preview(name: str):
    """Voice ka 3-4 second ka FREE preview sample.

    Pehli dafa banta hai (clone generation, time lagega), phir
    voices/previews/ mein save rehta hai — dobara foran milta hai.
    Koi token nahi kat-ta — server local hai, preview hamesha free.
    """
    found = [v for v in _saved_voices() if v["name"] == name]
    if not found:
        return JSONResponse(
            {"error": f"saved voice nahi mili: {name}"}, status_code=404
        )
    voice = found[0]
    slug = _preview_slug(voice["name"])
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    path = PREVIEW_DIR / (slug + ".wav")
    if path.is_file():
        return Response(
            content=path.read_bytes(),
            media_type="audio/wav",
            headers={"Cache-Control": "public, max-age=86400"},
        )
    lang = (voice.get("language") or "ur").strip().lower() or "ur"
    text = PREVIEW_TEXTS.get(lang, PREVIEW_DEFAULT_TEXT)
    ref_path = VOICES_DIR / voice["file"]
    ref_text = voice["text"] or None
    st = ref_path.stat()
    voice_key = f"saved:{voice['name']}:{st.st_mtime_ns}:{st.st_size}"
    steps = CLONE_MIN_STEPS
    pace = NARRATION_PACE
    duration = _clone_duration(text, pace)
    try:
        wav_bytes, _secs, _st2, _cached, _b = await asyncio.to_thread(
            _generate_sync, text, lang, steps, pace, ref_path, ref_text,
            voice_key, voice, duration)
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)
    except Exception as exc:  # noqa: BLE001 - ghalti user ko dikhani hai
        return JSONResponse(
            {"error": f"preview fail ho gaya: {exc}"}, status_code=500
        )
    try:
        path.write_bytes(wav_bytes)
    except Exception:
        pass
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/backup")
def backup():
    """voices/ + voices.json ka ZIP download — backup ke liye.

    Koi admin panel nahi — sirf backup file. ZIP ko Drive par rakh lo
    taake laptop/server kharab ho to awazein bach jayein.
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        if VOICES_JSON.is_file():
            zf.write(VOICES_JSON, "voices.json")
        if VOICES_DIR.is_dir():
            for p in sorted(VOICES_DIR.rglob("*")):
                if p.is_file():
                    zf.write(p, str(p.relative_to(BASE_DIR)))
    buf.seek(0)
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition":
                 'attachment; filename="taskfox-voice-backup.zip"'},
    )




UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TaskFox Voice</title>
<style>
  * { box-sizing: border-box; }
  body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; margin: 0; background: #fff7f2; color: #222; }
  .hero { background: linear-gradient(135deg, #F76224, #ff8a3d); color: #fff; text-align: center; padding: 22px 16px 18px; }
  .hero h1 { margin: 0; font-size: 30px; letter-spacing: .5px; }
  .hero p { margin: 6px 0 0; opacity: .95; font-size: 15px; }
  .chips { display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; margin-top: 12px; }
  .badge { display: inline-block; background: rgba(255,255,255,.22); color: #fff; border: 1px solid rgba(255,255,255,.45); border-radius: 20px; padding: 4px 12px; font-size: 13px; font-weight: 600; }
  .box { max-width: 640px; margin: 0 auto; padding: 18px 16px 28px; }
  .card { background: #fff; border: 1px solid #ffe0d1; border-radius: 14px; padding: 16px; margin-top: 14px; box-shadow: 0 2px 10px rgba(247,98,36,.07); }
  label { font-weight: 700; display: block; margin: 14px 0 5px; font-size: 15px; }
  label:first-child { margin-top: 0; }
  textarea, select, input[type=text] { width: 100%; padding: 11px 12px; font-size: 16px; border: 1.5px solid #e8c9b8; border-radius: 10px; background: #fff; }
  textarea:focus, select:focus, input[type=text]:focus { outline: none; border-color: #F76224; box-shadow: 0 0 0 3px rgba(247,98,36,.15); }
  textarea { min-height: 110px; resize: vertical; }
  #voiceSearch { margin-bottom: 6px; }
  .vgrid { display: grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap: 8px; margin-top: 8px; }
  .vcard { border: 2px solid #ffe0d1; border-radius: 12px; padding: 10px 8px; text-align: center; cursor: pointer; background: #fff; }
  .vcard:hover { border-color: #F76224; }
  .vcard.sel { border-color: #F76224; background: #fff0e8; box-shadow: 0 2px 8px rgba(247,98,36,.25); }
  .vcard .avatar { width: 44px; height: 44px; margin: 0 auto 6px; border-radius: 50%; background: linear-gradient(135deg, #F76224, #ff8a3d); color: #fff; font-size: 22px; font-weight: 800; line-height: 44px; }
  .vcard .vname { font-weight: 700; font-size: 14px; word-break: break-word; }
  .vcard .vmeta { font-size: 12px; color: #666; margin-top: 2px; }
  .prevBtn { width: auto; padding: 6px 10px; font-size: 13px; font-weight: 700; color: #F76224; background: #fff; border: 1.5px solid #F76224; border-radius: 20px; margin-top: 8px; box-shadow: none; cursor: pointer; }
  .prevBtn:active { transform: scale(.97); }
  #charCount { font-size: 13px; color: #666; margin-top: 4px; font-weight: 600; }
  #backup { display: block; margin-top: 10px; font-weight: 700; color: #F76224; }
  button { width: 100%; padding: 16px; font-size: 19px; font-weight: 800; color: #fff; background: linear-gradient(135deg, #F76224, #ff8a3d); border: 0; border-radius: 12px; margin-top: 18px; cursor: pointer; box-shadow: 0 4px 14px rgba(247,98,36,.35); }
  button:active { transform: scale(.98); }
  button:disabled { opacity: .55; cursor: wait; box-shadow: none; }
  #progressWrap { display: none; margin-top: 14px; }
  #progressTrack { height: 10px; background: #ffe4d6; border-radius: 6px; overflow: hidden; }
  #progressBar { height: 100%; width: 30%; background: linear-gradient(90deg, #F76224, #ffb37a); border-radius: 6px; animation: slide 1.2s ease-in-out infinite alternate; }
  @keyframes slide { from { margin-left: 0; } to { margin-left: 70%; } }
  #timer { font-size: 13px; color: #b33d00; margin-top: 6px; font-weight: 600; }
  #status { margin-top: 14px; font-weight: 700; line-height: 1.5; }
  #player { width: 100%; margin-top: 12px; }
  #download { display: none; margin-top: 10px; font-weight: 700; color: #F76224; }
  .note { font-size: 13px; color: #666; margin-top: 18px; line-height: 1.6; }
  .note b { color: #333; }
</style>
</head>
<body>
<div class="hero">
  <h1>&#129418; TaskFox Voice</h1>
  <p>Apna TTS system &mdash; apna brand. Free.</p>
  <div class="chips"><span class="badge" id="health">status check ho raha hai...</span><span class="badge" id="voicesBadge">awazein: ...</span></div>
</div>
<div class="box">
  <div class="card">
  <label for="text">Text</label>
  <textarea id="text" placeholder="Assalam o Alaikum, ye TaskFox Voice hai. (max 100,000 harf)"></textarea>
  <div id="charCount">0 / 100,000 harf</div>

  <label for="lang">Language</label>
  <select id="lang">
    <option value="ur" selected>Urdu (ur)</option>
    <option value="ps">Pashto (ps)</option>
    <option value="en">English (en)</option>
    <option value="hi">Hindi (hi)</option>
    <option value="pa">Panjabi (pa)</option>
    <option value="pnb">Western Panjabi (pnb)</option>
    <option value="sd">Sindhi (sd)</option>
    <option value="skr">Saraiki (skr)</option>
    <option value="fa">Persian (fa)</option>
    <option value="ar">Arabic (ar)</option>
    <option value="arb">Standard Arabic (arb)</option>
    <option value="bn">Bengali (bn)</option>
    <option value="tr">Turkish (tr)</option>
    <option value="es">Spanish (es)</option>
    <option value="fr">French (fr)</option>
    <option value="de">German (de)</option>
    <option value="pt">Portuguese (pt)</option>
    <option value="it">Italian (it)</option>
    <option value="nl">Dutch (nl)</option>
    <option value="ru">Russian (ru)</option>
    <option value="zh">Chinese (zh)</option>
    <option value="ja">Japanese (ja)</option>
    <option value="ko">Korean (ko)</option>
  </select>
  <input type="text" id="langOther" placeholder="Aur language? code likho, jaise: skr" style="margin-top:6px">

  <label for="voice">Character chuno — awaz select karo</label>
  <input type="text" id="voiceSearch" placeholder="Awaz dhoondho... naam likho">
  <select id="voice" style="display:none"><option value="">-- koi nahi (random voice) --</option></select>
  <div id="voiceCards" class="vgrid"></div>

  <label for="refAudio">Apni awaz upload karo, 1-10 minute (optional)</label>
  <input type="file" id="refAudio" accept="audio/*">
  <input type="text" id="refText" placeholder="Clip mein kya bola gaya hai? (optional)" style="margin-top:6px">

  <label for="speed">Speed</label>
  <select id="speed">
    <option value="ultrafast">Super tez (8 steps)</option>
    <option value="fast" selected>Tez (16 steps - default, voice/clone ke liye)</option>
    <option value="quality">Behtar quality (32 steps - sab se slow)</option>
  </select>

  <label for="style">Style</label>
  <select id="style">
    <option value="normal">Normal</option>
    <option value="narration" selected>Narration — aaram se, kahaani jaisi (jazbaat wali)</option>
  </select>

  <label for="format">Format</label>
  <select id="format">
    <option value="wav" selected>WAV</option>
    <option value="mp3">MP3 (chhoti file, wahi awaz)</option>
  </select>

  <label for="stability">Stability</label>
  <select id="stability">
    <option value="" selected>Default (v5 jaisi)</option>
    <option value="robust">Robust — stable, seedhi awaz</option>
    <option value="natural">Natural — tawazun</option>
    <option value="creative">Creative — zyada tabdeeli</option>
  </select>

  <label for="guidance">Similarity (guidance) — <span id="guidanceVal">2.0</span></label>
  <input type="range" id="guidance" min="0" max="4" step="0.1" value="2" style="width:100%">

  <button id="go">&#127911; Generate — Awaz Banao</button>
  <div id="progressWrap"><div id="progressTrack"><div id="progressBar"></div></div><div id="timer"></div></div>
  <div id="status"></div>
  <audio id="player" controls style="display:none"></audio>
  <a id="download" href="#" download="taskfox-voice.wav">&#11015; Download WAV</a>
  <a id="backup" href="/backup" download="taskfox-voice-backup.zip">&#128190; Backup download karo (awazein + list)</a>
  <div id="downloads"></div>
  </div>

  <p class="note"><b>Sachhi baat (v6.0-ONNX, tuned):</b> Fast preset (8 steps) Balanced (16 steps) se aadha kaam karta hai, aur saved awaz ka prompt pehle se tayyar rehta hai (dobara encode nahi hota). Phir bhi ModelScope CPU par second nahi: chhoti line pehli dafa minute le sakti hai, clone ~1-5 minute — sabar rakho, page band mat karo. Dobara wahi text mange to pehle wali audio foran milti hai (cache). Generation chalte hue bhi page aur status upar se jawab dete rehte hain. Voice chuno to 16 steps auto-use hote hain (8-step clone se shuru ghaib hota hai). Narration style mein awaz aaram se, jazbaat ke saath bolti hai. <b>Text max 100,000 harf</b> — 2,000 se lamba text hisson mein ban kar aik awaz mein jodta hai, progress upar dikhega — pehla hissa bante hi "Pehla hissa suno" se sun sakte ho, poori kahani ka wait nahi. Har voice card par <b>Preview (free)</b> dabao to 3-4 second ka sample suno — bilkul free. <b>Format</b> mein MP3 chun lo to file chhoti milegi (WAV jaisi hi awaz). <b>Backup</b> se awazein + list ka ZIP download karo aur Drive par rakh lo. Mobile/app link ke liye ngrok free domain use karo (permanent link) — README.md mein tareeqa hai.</p>
</div>
<script>
const LANGS = __LANGS__;
const langSel = document.getElementById('lang');
langSel.innerHTML = '';
LANGS.forEach(([code, name]) => {
  const o = document.createElement('option');
  o.value = code; o.textContent = name + ' (' + code + ')';
  langSel.appendChild(o);
});
langSel.value = 'ur';

const textEl = document.getElementById('text');
const ccEl = document.getElementById('charCount');
function updCount() { const n = textEl.value.length; ccEl.textContent = n.toLocaleString('en-US') + ' / 100,000 harf' + (n > 2000 ? ' — lamba text, hisson mein banega' : ''); }
textEl.addEventListener('input', updCount); updCount();
document.getElementById('guidance').addEventListener('input', (e) => { document.getElementById('guidanceVal').textContent = e.target.value; });

let __prevAudio = null;
function playPreview(name) {
  if (!name) return;
  if (__prevAudio) { __prevAudio.pause(); }
  document.getElementById('status').textContent = 'Preview suno... (pehli dafa bante hue time lagega)';
  __prevAudio = new Audio('/preview/' + encodeURIComponent(name));
  __prevAudio.play().catch(() => {});
}

// fetch dobara koshish kare — page warm-up ya generation ke doran khule
// to pehli fetch fail ho sakti hai (server busy hota hai, network nahi).
// 5 dafa tak, har dafa 1.5 second ruk kar.
function fetchJsonRetry(url, tries) {
  return fetch(url).then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
    .catch(e => {
      if (tries > 1) return new Promise(res => setTimeout(res, 1500)).then(() => fetchJsonRetry(url, tries - 1));
      throw e;
    });
}

let __t0 = 0, __tint = null;
function startProgress() {
  __t0 = Date.now();
  document.getElementById('progressBar').style.animation = '';
  document.getElementById('progressBar').style.width = '30%';
  document.getElementById('progressWrap').style.display = 'block';
  document.getElementById('timer').textContent = '0 second...';
  __tint = setInterval(() => {
    document.getElementById('timer').textContent = Math.round((Date.now() - __t0) / 1000) + ' second ho gaye... sabar rakho, awaz ban rahi hai.';
  }, 1000);
}
function stopProgress() {
  if (__tint) clearInterval(__tint);
  __tint = null;
  document.getElementById('progressWrap').style.display = 'none';
}

fetchJsonRetry('/health', 4).then(h => {
  document.getElementById('health').textContent =
    h.model_loaded ? 'Model ready - ' + h.device.toUpperCase()
    : h.model_state === 'loading' ? 'Model load ho raha hai... thoda sabar karo'
    : 'Model abhi load nahi - start.sh se chalao (pehli dafa ~1.75 GB ONNX model download hoga)';
  document.getElementById('voicesBadge').textContent = 'Awazein: ' + (h.voices_count != null ? h.voices_count : '...');
}).catch(() => { document.getElementById('health').textContent = 'Status nahi mila'; });

let ALL_VOICES = [];
function renderVoices() {
  const q = (document.getElementById('voiceSearch').value || '').trim().toLowerCase();
  const sel = document.getElementById('voice');
  const keep = sel.value;
  sel.innerHTML = '<option value="">-- koi nahi (random voice) --</option>';
  const groups = { admin: 'Admin awazein', ladies: 'Ladies awazein', other: 'Aur awazein' };
  for (const [type, label] of Object.entries(groups)) {
    const list = ALL_VOICES.filter(v => v.type === type && (!q || v.name.toLowerCase().indexOf(q) >= 0));
    if (!list.length) continue;
    const g = document.createElement('optgroup');
    g.label = label + ' (' + list.length + ')';
    list.forEach(v => {
      const o = document.createElement('option');
      o.value = v.name; o.textContent = v.name;
      g.appendChild(o);
    });
    sel.appendChild(g);
  }
  if (keep) sel.value = keep;
  document.getElementById('voicesBadge').textContent = 'Awazein: ' + ALL_VOICES.length;
  // Character cards: user ek card chune, text likhe, Generate dabaye
  const grid = document.getElementById('voiceCards');
  grid.innerHTML = '';
  const mk = (val, name, meta, letter) => {
    const c = document.createElement('div');
    c.className = 'vcard' + (sel.value === val ? ' sel' : '');
    c.innerHTML = '<div class="avatar"></div><div class="vname"></div><div class="vmeta"></div>';
    c.querySelector('.avatar').textContent = letter;
    c.querySelector('.vname').textContent = name;
    c.querySelector('.vmeta').textContent = meta;
    c.onclick = () => { sel.value = val; renderVoices(); };
    if (val) {
      const pb = document.createElement('button');
      pb.className = 'prevBtn';
      pb.textContent = '▶ Preview (free)';
      pb.onclick = (e) => { e.stopPropagation(); playPreview(val); };
      c.appendChild(pb);
    }
    grid.appendChild(c);
  };
  mk('', 'Random Voice', 'koi bhi awaz', '?');
  const shown = ALL_VOICES.filter(v => !q || v.name.toLowerCase().indexOf(q) >= 0);
  const limit = window.__voiceLimit || 100;
  shown.slice(0, limit).forEach(v => mk(v.name, v.name, (v.type === 'admin' ? 'Admin' : v.type === 'ladies' ? 'Ladies' : 'Other') + ' \u00b7 ' + v.language, (v.name || '?').trim().charAt(0).toUpperCase()));
  if (shown.length > limit) {
    const more = document.createElement('div');
    more.className = 'vcard';
    more.innerHTML = '<div class="vname">Aur dikhao</div><div class="vmeta"></div>';
    more.querySelector('.vmeta').textContent = (shown.length - limit) + ' aur awazein';
    more.onclick = () => { window.__voiceLimit = limit + 100; renderVoices(); };
    grid.appendChild(more);
  }
}
document.getElementById('voiceSearch').addEventListener('input', () => { window.__voiceLimit = 100; renderVoices(); });
fetchJsonRetry('/voices', 5).then(d => {
  ALL_VOICES = d.voices || [];
  renderVoices();
}).catch(() => { renderVoices(); });

function splitSentences(t) {
  const out = [];
  let cur = '';
  for (const ch of t) {
    cur += ch;
    if ('.!?۔؟'.indexOf(ch) >= 0) { if (cur.trim().length > 1) out.push(cur.trim()); cur = ''; }
    else if (ch === '\n') { if (cur.trim().length > 1) out.push(cur.trim()); cur = ''; }
  }
  if (cur.trim().length > 1) out.push(cur.trim());
  return out;
}

function buildForm(text, lang) {
  const fd = new FormData();
  fd.append('text', text);
  fd.append('language', lang);
  fd.append('speed', document.getElementById('speed').value);
  fd.append('style', document.getElementById('style').value);
  fd.append('format', document.getElementById('format').value);
  fd.append('stability', document.getElementById('stability').value);
  fd.append('guidance', document.getElementById('guidance').value);
  fd.append('voice', document.getElementById('voice').value);
  fd.append('ref_text', document.getElementById('refText').value);
  const file = document.getElementById('refAudio').files[0];
  if (file) fd.append('ref_audio', file);
  return fd;
}

document.getElementById('go').onclick = async () => {
  const text = document.getElementById('text').value.trim();
  if (!text) { alert('Pehle text likho.'); return; }
  const other = document.getElementById('langOther').value.trim().toLowerCase();
  const lang = other || langSel.value;
  const btn = document.getElementById('go');
  const status = document.getElementById('status');
  const player = document.getElementById('player');
  const dl = document.getElementById('download');
  const dls = document.getElementById('downloads');
  btn.disabled = true;
  startProgress();
  dl.style.display = 'none';
  dls.innerHTML = '';
  const voice = document.getElementById('voice').value;
  const hasFile = !!document.getElementById('refAudio').files[0];
  const fmtSel = document.getElementById('format').value || 'wav';
  dl.download = 'taskfox-voice.' + fmtSel;
  // Lamba text (2,000+ harf): server job — hisson mein banega, progress dikhega.
  if (text.length > 2000) {
    status.textContent = 'Lamba text — job ban raha hai, hisson mein banega...';
    try {
      const res = await fetch('/tts', { method: 'POST', body: buildForm(text, lang) });
      if (res.status === 202) {
        const job = await res.json();
        let st = job;
        document.getElementById('progressBar').style.animation = 'none';
        while (st.status === 'queued' || st.status === 'running') {
          await new Promise(r => setTimeout(r, 2000));
          st = await fetch('/tts/job/' + job.job_id).then(r => r.json());
          const pct = st.total ? Math.round(100 * st.done / st.total) : 0;
          document.getElementById('progressBar').style.width = pct + '%';
          status.textContent = 'Hissa ' + st.done + '/' + st.total + ' ban raha hai... (' + pct + '%)';
          document.getElementById('timer').textContent = 'Lamba text — sabar rakho, ' + st.total + ' hisse bante hain.';
          // v6.0: pehla hissa bante hi suno — poori kahani ka wait nahi.
          if (st.chunks_ready > 0) {
            let pl = document.getElementById('partialLink');
            if (!pl) {
              pl = document.createElement('a');
              pl.id = 'partialLink';
              pl.href = '/tts/job/' + job.job_id + '/partial';
              pl.style.display = 'block'; pl.style.marginTop = '6px';
              pl.style.fontWeight = '700'; pl.style.color = '#F76224';
              dls.appendChild(pl);
            }
            pl.textContent = '▶ Pehla hissa suno (' + st.chunks_ready + ' hisse tayyar)';
          }
        }
        if (st.status === 'done') {
          const ares = await fetch(st.audio);
          const blob = await ares.blob();
          const url = URL.createObjectURL(blob);
          player.src = url; player.style.display = 'block';
          dl.href = url; dl.style.display = 'block';
          status.textContent = 'Ho gaya! ' + st.total + ' hisse jod kar aik awaz bani.';
        } else {
          status.textContent = 'Ghalti: ' + (st.error || st.status);
        }
      } else if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        status.textContent = 'Ghalti: ' + (err.error || res.status);
      } else {
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        player.src = url; player.style.display = 'block';
        dl.href = url; dl.style.display = 'block';
        status.textContent = 'Ho gaya! (cache se foran mila)';
      }
    } catch (e) {
      status.textContent = 'Ghalti: ' + e.message;
    }
    stopProgress();
    btn.disabled = false;
    return;
  }
  const parts = splitSentences(text);
  // Lambi kahaani, bina voice ke: jumlon mein todo - pehla hissa jaldi suno.
  if (parts.length >= 2 && !voice && !hasFile) {
    const urls = [];
    let playing = 0;
    player.onended = () => {
      playing++;
      if (playing < urls.length) { player.src = urls[playing]; player.play().catch(() => {}); }
    };
    try {
      for (let i = 0; i < parts.length; i++) {
        status.textContent = 'Hissa ' + (i + 1) + '/' + parts.length + ' ban raha hai...' + (i === 0 ? ' pehli dafa model load mein time lagega.' : ' pehla milte hi sunai dega.');
        const res = await fetch('/tts', { method: 'POST', body: buildForm(parts[i], lang) });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          status.textContent = 'Ghalti (hissa ' + (i + 1) + '): ' + (err.error || res.status);
          break;
        }
        const blob = await res.blob();
        urls.push(URL.createObjectURL(blob));
        const a = document.createElement('a');
        a.href = urls[i]; a.download = 'taskfox-voice-part-' + (i + 1) + '.' + fmtSel;
        a.textContent = 'Hissa ' + (i + 1) + ' download';
        a.style.display = 'block'; a.style.marginTop = '6px';
        dls.appendChild(a);
        if (i === 0) {
          player.src = urls[0]; player.style.display = 'block';
          player.play().catch(() => {});
          status.textContent = 'Hissa 1 suno — baaki ' + (parts.length - 1) + ' ban rahe hain...';
        }
      }
      if (urls.length === parts.length) status.textContent = 'Ho gaya! ' + parts.length + ' hisse, ek ke baad ek suno.';
    } catch (e) {
      status.textContent = 'Ghalti: ' + e.message;
    }
    stopProgress();
    btn.disabled = false;
    return;
  }
  status.textContent = 'Ban raha hai... pehli dafa model download/load mein time lagega, page band mat karo.';
  try {
    const res = await fetch('/tts', { method: 'POST', body: buildForm(text, lang) });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      status.textContent = 'Ghalti: ' + (err.error || res.status);
    } else {
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      player.src = url; player.style.display = 'block';
      dl.href = url; dl.style.display = 'block';
      const secs = res.headers.get('X-TaskFox-Gen-Seconds');
      const cached = res.headers.get('X-TaskFox-Cache');
      status.textContent = 'Ho gaya!' + (cached === 'hit' ? ' (cache se foran mila)' : secs ? ' (' + secs + ' second lage)' : '') + ' Neeche suno ya download karo.';
    }
  } catch (e) {
    status.textContent = 'Ghalti: ' + e.message;
  }
  stopProgress();
  btn.disabled = false;
};
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    langs_json = json.dumps(LANGUAGES)
    return HTMLResponse(
        content=UI_HTML.replace("__LANGS__", langs_json),
        headers=NO_CACHE_HEADERS)


# ---------------------------------------------------------------------------
# Linux port: Gradio UI (/gradio) - FastAPI HTML UI (/) ke saath, usi port
# 7860 par. Gradio na ho to sirf ye UI skip hota hai, server chalta hai.
# ---------------------------------------------------------------------------

def _gradio_generate(text, language, voice, guidance, steps):
    """Gradio handler - wahi _generate_sync, wahi cached prompts."""
    text = (text or "").strip()
    if not text:
        raise ValueError("Pehle text likho.")
    if len(text) > 2000:
        raise ValueError(
            "Text 2,000 harf se lamba hai - lambe text ke liye POST /tts "
            "job API use karo (README.md dekho).")
    match = None
    ref_path = None
    ref_text = ""
    voice_key = "none"
    if voice:
        found = [v for v in _saved_voices() if v["name"] == voice]
        if not found:
            raise ValueError(f"saved voice nahi mili: {voice}")
        match = found[0]
        ref_path = VOICES_DIR / match["file"]
        ref_text = match["text"] or ""
        st = ref_path.stat()
        voice_key = f"saved:{match['name']}:{st.st_mtime_ns}:{st.st_size}"
    steps = int(steps)
    if ref_path is not None and steps < CLONE_MIN_STEPS:
        steps = CLONE_MIN_STEPS
    pace = NARRATION_PACE  # Gradio UI: narration style (jazbaat wali)
    duration = (_clone_duration(text, pace) if ref_path is not None
                else None)
    wav_bytes, _secs, _st, _cached, _b = _generate_sync(
        text, language, steps, pace, ref_path, ref_text,
        voice_key, match, duration, None, float(guidance), None, "wav",
    )
    data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    return (sr, np.asarray(data, dtype=np.float32))


def _build_gradio_ui():
    import gradio as gr

    names = [v["name"] for v in _saved_voices()]
    with gr.Blocks(title="TaskFox Voice") as demo:
        gr.Markdown(
            "# \U0001f98a TaskFox Voice — ModelScope CPU\n"
            "Text likho, awaz chuno, Generate dabao. "
            "ONNX INT8, 16 steps default, Riko ki 5 styles + Muhammad.")
        text_in = gr.Textbox(
            label="Text", lines=6,
            placeholder="Yahan apna text likho — Urdu script mein (max 2,000 harf, Gradio UI par)...")
        lang_in = gr.Dropdown(
            choices=[c for c, _n in LANGUAGES], value="ur", label="Language")
        voice_in = gr.Dropdown(
            choices=names, value=(names[0] if names else None),
            label="Voice / Character")
        guidance_in = gr.Slider(
            minimum=0.0, maximum=4.0, step=0.1, value=GUIDANCE_DEFAULT,
            label="Similarity (guidance) — 2.0 default, zyada = ref awaz se zyada milti")
        steps_in = gr.Dropdown(
            choices=[8, 16, 32], value=16,
            label="Steps — 16 default (clone ke liye kam se kam 16)")
        btn = gr.Button("Generate — Awaz Banao", variant="primary")
        audio_out = gr.Audio(label="Awaz suno", type="numpy")
        btn.click(fn=_gradio_generate,
                  inputs=[text_in, lang_in, voice_in, guidance_in, steps_in],
                  outputs=[audio_out])
    return demo


try:
    _gradio_demo = _build_gradio_ui()
    import gradio as _gr
    _gr.mount_gradio_app(app, _gradio_demo, path="/gradio")
    print("[ui] Gradio UI /gradio par lag gaya", flush=True)
except Exception as _gradio_exc:  # noqa: BLE001 - Gradio na ho to bhi server chale
    print(f"[ui] Gradio UI nahi laga (FastAPI UI / par phir bhi chalega): "
          f"{_gradio_exc}", flush=True)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=7860)
