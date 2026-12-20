#!/usr/bin/env python3
"""Step 4: fold the trained adapter into one talker-space row per qwen4 token
(rows = text_projection(adapter(E4))). The result goes back to the PC, where
mouth/tools/build_mouth_gguf.py turns it into the qwen4-mouth GGUF for llama.cpp."""
import argparse

import torch
from safetensors.torch import load_file, save_file
from qwen_tts import Qwen3TTSModel

from common import Adapter

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True)
ap.add_argument("--qwen4-embed", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cuda:0")
a = ap.parse_args()
dev = a.device

model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-Base", device_map=dev,
                                      dtype=torch.bfloat16 if dev.startswith("cuda") else torch.float32,
                                      attn_implementation="sdpa").model
ad = Adapter().to(dev)
ad.load_state_dict(load_file(a.adapter))
E4 = load_file(a.qwen4_embed)["embed"].to(dev)
rows = torch.empty(E4.shape[0], model.config.talker_config.hidden_size, dtype=torch.float16)
with torch.no_grad():
    for s in range(0, E4.shape[0], 8192):
        rows[s:s + 8192] = model.talker.text_projection(ad(E4[s:s + 8192]).to(model.dtype)).half().cpu()
save_file({"rows": rows.contiguous()}, a.out)
print("saved", a.out, tuple(rows.shape))
