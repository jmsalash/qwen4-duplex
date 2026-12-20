#!/usr/bin/env python3
"""Step 1: design the assistant's voice (an original synthetic voice, not a clone of any real person) with
Qwen3-TTS-12Hz-1.7B-VoiceDesign. Writes N candidates; pick one in the notebook and copy it to
OUT/voice.wav (it is used for the teacher data AND at runtime as --tts-speaker-file)."""
import argparse, os

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--instruct", default=(
    "A calm, warm and friendly adult voice with a natural southern British accent (Received Pronunciation), "
    "medium-low pitch, relaxed unhurried pace, clear articulation, composed and gently witty, not overly cheerful."))
from make_voice_text import DEFAULT_TEXT
ap.add_argument("--text", default=DEFAULT_TEXT)
ap.add_argument("--device", default="cuda:0")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map=a.device,
                                  dtype=torch.bfloat16 if a.device.startswith("cuda") else torch.float32, attn_implementation="sdpa")
for i in range(a.n):
    torch.manual_seed(1000 + i)
    wavs, sr = m.generate_voice_design(text=a.text, language="English", instruct=a.instruct)
    path = f"{a.out}/voice_candidate_{i}.wav"
    sf.write(path, wavs[0], sr)
    print(path, f"{len(wavs[0]) / sr:.1f}s")
open(f"{a.out}/voice_text.txt", "w").write(a.text)
