#!/usr/bin/env python3
"""Download ONLY qwen4's input embedding table (bf16, 248320 x 2048, ~1 GB) from the official
HF checkpoint with an HTTP range request, and save it as safetensors {"embed": tensor}.
Usage: fetch_qwen4_embed.py OUT.safetensors [--repo Qwen/Qwen4-35B-A3B]"""
import argparse, json, struct, urllib.request
import torch
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
ap.add_argument("--tensor", default="model.language_model.embed_tokens.weight")
a = ap.parse_args()

base = f"https://huggingface.co/{a.repo}/resolve/main/"
index = json.load(urllib.request.urlopen(base + "model.safetensors.index.json"))
shard = index["weight_map"][a.tensor]
url = base + shard

def get_range(start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    return urllib.request.urlopen(req).read()

n = struct.unpack("<Q", get_range(0, 7))[0]
header = json.loads(get_range(8, 8 + n - 1))
meta = header[a.tensor]
assert meta["dtype"] == "BF16", meta["dtype"]
s, e = meta["data_offsets"]
print(f"{a.tensor} in {shard}: shape {meta['shape']}, {(e - s) / 1e9:.2f} GB")
raw = bytearray()
chunk = 64 << 20
for off in range(s, e, chunk):
    raw += get_range(8 + n + off, 8 + n + min(off + chunk, e) - 1)
t = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(meta["shape"]).clone()
save_file({"embed": t}, a.out)
print("saved", a.out, tuple(t.shape))
