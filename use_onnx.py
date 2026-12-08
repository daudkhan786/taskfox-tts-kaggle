#!/usr/bin/env python
"""Self-contained OmniVoice on CPU: INT8 ONNX backbone + FP32 ONNX encoder/vocoder.

Everything needed (graphs, tokenizer, configs) is in this repo; nothing is pulled from any other model repo.
The `omnivoice` pip package supplies only the sampling loop / text front-end code (no weights).

    pip install omnivoice onnxruntime soundfile huggingface_hub
    python use_onnx.py "Hello from the ONNX model." out.wav [--lang en] [--ref ref.wav --ref-text "..."] [--threads 4]

--threads: set to the PHYSICAL core count of the CPU (4 on an Oracle A1.Flex 4-OCPU VM).
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from omnivoice import OmniVoice
from omnivoice.models.omnivoice import OmniVoiceConfig
from omnivoice.utils.duration import RuleDurationEstimator
from transformers import AutoTokenizer

REPO = "gaber/OmniVoice-ONNX-CPU-INT8"
FILES = ["backbone.int8.onnx", "encoder.fp32.onnx", "vocoder.fp32.onnx*", "config.json", "tokenizer.json",
         "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json"]


class OnnxAudioTokenizer:
    """Stands in for HiggsAudioV2TokenizerModel: encode (wav -> codes) and decode (codes -> wav) via ONNX."""

    device = torch.device("cpu")

    def __init__(self, enc, voc, sample_rate, hop):
        self._enc, self._voc = enc, voc
        self.config = SimpleNamespace(hop_length=hop, frame_rate=sample_rate // hop)

    def encode(self, wav):                       # [B,1,N] float, N % hop == 0 -> audio_codes [B,8,T]
        codes = self._enc.run(None, {"wav": wav.cpu().numpy().astype(np.float32)})[0]
        return SimpleNamespace(audio_codes=torch.from_numpy(codes))

    def decode(self, codes):                     # [B,8,T] -> audio_values [B,1,N]
        out = self._voc.run(None, {"audio_codes": codes.cpu().numpy()})[0]
        return SimpleNamespace(audio_values=torch.from_numpy(out))


class _StubLLM(nn.Module):
    """Placeholder for the 0.6B transformer (its weights live inside backbone.int8.onnx)."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(_attn_implementation="sdpa")


def load(model_dir: Path, threads: int) -> OmniVoice:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads            # physical cores, not hyperthreads
    so.inter_op_num_threads = 1
    mk = lambda f: ort.InferenceSession(str(model_dir / f), so, providers=["CPUExecutionProvider"])
    backbone = mk("backbone.int8.onnx")
    pre = json.loads((model_dir / "preprocessor_config.json").read_text())

    model = OmniVoice(OmniVoiceConfig.from_pretrained(model_dir), llm=_StubLLM()).eval()
    model.text_tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.sampling_rate = pre["sampling_rate"]
    model.duration_estimator = RuleDurationEstimator()
    model.audio_tokenizer = OnnxAudioTokenizer(mk("encoder.fp32.onnx"), mk("vocoder.fp32.onnx"),
                                               pre["sampling_rate"], pre["hop_length"])

    def forward(input_ids=None, audio_mask=None, attention_mask=None, **_):
        out = backbone.run(None, {"input_ids": input_ids.numpy(), "audio_mask": audio_mask.numpy(),
                                  "attention_mask": attention_mask.numpy()})[0]
        return SimpleNamespace(logits=torch.from_numpy(out))

    model.forward = forward                      # replaces the transformer pass
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text"); ap.add_argument("out")
    ap.add_argument("--lang", default="en"); ap.add_argument("--ref"); ap.add_argument("--ref-text")
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--dir", help="local folder with the repo files (default: download from the Hub)")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    d = Path(a.dir) if a.dir else Path(snapshot_download(REPO, allow_patterns=FILES))
    model = load(d, a.threads)
    if a.seed is not None:
        torch.manual_seed(a.seed)
    kw = dict(text=a.text, language=a.lang, num_step=a.steps, guidance_scale=3.0)
    if a.ref:
        kw.update(ref_audio=a.ref, ref_text=a.ref_text)
    wav = model.generate(**kw)[0]
    sf.write(a.out, wav, 24000)
    print(f"wrote {a.out}: {len(wav) / 24000:.2f}s")


if __name__ == "__main__":
    main()
