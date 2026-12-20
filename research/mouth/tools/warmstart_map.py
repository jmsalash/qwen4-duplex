#!/usr/bin/env python3
"""Warm start for the mouth adapter (no GPU needed).

Fits an affine map  E3 ~= E4 @ W + b  between qwen4's input embeddings (E4) and the
Qwen3-TTS talker's text embeddings (E3), using the token strings both vocabularies share
(byte-level BPE strings, compared exactly). Then pushes ALL qwen4 tokens through the map and
the frozen Qwen3-TTS text_projection, giving one talker-space row (1024-d) per qwen4 token.

Outputs (safetensors):
  --out-map   {"W": [2048,2048], "b": [2048]}            -> init for the Colab adapter
  --out-rows  {"rows": [n_qwen4_vocab, 1024] (fp16)}     -> input to build_mouth_gguf.py (mouth v0)
"""
import argparse, json, math, sys

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file, load_file

ap = argparse.ArgumentParser()
ap.add_argument("--tts-dir", required=True, help="Qwen3-TTS-12Hz-0.6B-Base HF dir")
ap.add_argument("--qwen4-embed", required=True, help="safetensors from fetch_qwen4_embed.py")
ap.add_argument("--qwen4-gguf", required=True, help="qwen4 GGUF (first shard) for the exact runtime vocab")
ap.add_argument("--gguf-py", default="/llama.cpp/gguf-py")
ap.add_argument("--ridge", type=float, default=1e-2)
ap.add_argument("--out-map", required=True)
ap.add_argument("--out-rows", required=True)
a = ap.parse_args()
sys.path.insert(0, a.gguf_py)
import gguf  # noqa: E402

torch.manual_seed(0)

# --- vocabularies -------------------------------------------------------------------------
r4 = gguf.GGUFReader(a.qwen4_gguf)
tok4 = r4.fields["tokenizer.ggml.tokens"].contents()
typ4 = r4.fields["tokenizer.ggml.token_type"].contents()
vocab3 = json.load(open(f"{a.tts_dir}/vocab.json", encoding="utf-8"))  # regular tokens only
print(f"qwen4 vocab {len(tok4)}, qwen3 regular vocab {len(vocab3)}")

pairs = [(i4, vocab3[s]) for i4, (s, t) in enumerate(zip(tok4, typ4)) if t == 1 and s in vocab3]
print(f"shared regular token strings: {len(pairs)}")
idx4 = torch.tensor([p[0] for p in pairs])
idx3 = torch.tensor([p[1] for p in pairs])

# --- embeddings ---------------------------------------------------------------------------
E4 = load_file(a.qwen4_embed)["embed"].float()                       # [248320, 2048]
with safe_open(f"{a.tts_dir}/model.safetensors", "pt") as f:
    E3 = f.get_tensor("talker.model.text_embedding.weight").float()  # [151936, 2048]
    fc1_w = f.get_tensor("talker.text_projection.linear_fc1.weight").float()
    fc1_b = f.get_tensor("talker.text_projection.linear_fc1.bias").float()
    fc2_w = f.get_tensor("talker.text_projection.linear_fc2.weight").float()
    fc2_b = f.get_tensor("talker.text_projection.linear_fc2.bias").float()
assert E4.shape[0] == len(tok4), (E4.shape, len(tok4))

def text_projection(x):  # Qwen3TTSTalkerResizeMLP, hidden_act = silu
    return F.linear(F.silu(F.linear(x, fc1_w, fc1_b)), fc2_w, fc2_b)

# --- ridge regression on 95% of the shared tokens, evaluate on the rest --------------------
perm = torch.randperm(len(pairs))
n_val = max(1000, len(pairs) // 20)
val, tr = perm[:n_val], perm[n_val:]
X, Y = E4[idx4[tr]].double(), E3[idx3[tr]].double()
xm, ym = X.mean(0), Y.mean(0)
Xc, Yc = X - xm, Y - ym
lam = a.ridge * Xc.pow(2).sum(0).mean()
W = torch.linalg.solve(Xc.T @ Xc + lam * torch.eye(X.shape[1], dtype=X.dtype), Xc.T @ Yc)
b = ym - xm @ W
W, b = W.float(), b.float()

def report(name, sel):
    x, y = E4[idx4[sel]], E3[idx3[sel]]
    pred = x @ W + b
    cos_emb = F.cosine_similarity(pred, y).mean().item()
    cos_row = F.cosine_similarity(text_projection(pred), text_projection(y)).mean().item()
    print(f"  {name:5s}: cos(mapped, qwen3 embed) = {cos_emb:.3f} | cos in talker space = {cos_row:.3f}")

print("fit quality (1.0 = identical to the original Qwen3-TTS input):")
report("train", tr)
report("val", val)

# --- rows for every qwen4 token -----------------------------------------------------------
rows = torch.empty(E4.shape[0], fc2_w.shape[0])
for s in range(0, E4.shape[0], 16384):
    rows[s:s + 16384] = text_projection(E4[s:s + 16384] @ W + b)
# exact copies where the string is shared: the talker sees precisely its original row there
rows[idx4] = text_projection(E3[idx3])
print(f"rows: {tuple(rows.shape)} (shared tokens copied exactly, the rest mapped)")

save_file({"W": W.contiguous(), "b": b.contiguous()}, a.out_map)
save_file({"rows": rows.half().contiguous(),
           "shared_qwen4_ids": idx4.contiguous(), "shared_qwen3_ids": idx3.contiguous()}, a.out_rows)
print("saved", a.out_map, a.out_rows)
