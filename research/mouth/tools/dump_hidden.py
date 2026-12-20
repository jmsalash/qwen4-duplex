#!/usr/bin/env python3
"""Mouth v2 training data: qwen4's final hidden state (hc-wide residual, 8192 = 4 x 2048) for every token of each
transcript, spoken as one of the assistant's replies, reduced to D dims with PCA.

Server: patched llama-server (qwen4exp embeddings fix + LLAMA_EMBD_B64_F16=1), qwen4 Q4 production weights,
--embeddings --pooling none, slots of >= 4096 tokens.
Speed: qwen4 is a hybrid (recurrent DeltaNet) model, so llama.cpp processes each sequence on its own; ~25-token
items would each be a tiny batch (~130 tok/s). Items are therefore PACKED as consecutive assistant turns of one
conversation (system, then "user: Go on." / "assistant: <transcript>" pairs, ~1800 tokens), ~1400 tok/s.
That is also realistic: at runtime the assistant's replies sit inside a conversation too.

Output (OUT dir):
  pca.safetensors          mean [8192], proj [8192, D]; runtime applies the same: (h - mean) @ proj
  hidden_XXXX.safetensors  h [n_tokens, D] f16, starts [n_items + 1] int64
  meta.jsonl               per item: id, file, speaker, text, q4_ids, pieces, shard, index
Usage: dump_hidden.py --texts libritts_train.jsonl --out DIR [--url http://127.0.0.1:8096]"""
import argparse, base64, json, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument("--texts", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--url", default="http://127.0.0.1:8096")
ap.add_argument("--dim", type=int, default=1024)
ap.add_argument("--pca-items", type=int, default=3000)
ap.add_argument("--pack", type=int, default=1800, help="tokens per packed sequence")
ap.add_argument("--per-request", type=int, default=4, help="packed sequences per request (= server slots)")
ap.add_argument("--shard", type=int, default=4000)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

SYSTEM = ("You are a friendly, slightly witty assistant living on the user's own computer. "
          "You are talking out loud: answer in short, natural spoken sentences, no markdown, no lists, no emojis.")

def post(path, body):
    r = urllib.request.Request(a.url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=900))

def tok(s, special=True):
    return post("/tokenize", {"content": s, "add_special": False, "parse_special": special})["tokens"]

head = tok(f"<|im_start|>system\n{SYSTEM}<|im_end|>\n")
turn = tok("<|im_start|>user\nGo on.<|im_end|>\n<|im_start|>assistant\n")
end = tok("<|im_end|>\n")

items = [json.loads(l) for l in open(a.texts)]
if a.limit:
    items = items[: a.limit]

def pack(chunk):
    """-> list of (token ids, [(item_idx, start, length)])"""
    seqs, cur, spans = [], list(head), []
    for i, it in chunk:
        cur += turn
        spans.append((i, len(cur), len(it["q4_ids"])))
        cur += it["q4_ids"] + end
        if len(cur) >= a.pack:
            seqs.append((cur, spans)); cur, spans = list(head), []
    if spans:
        seqs.append((cur, spans))
    return seqs

def embed(seqs):
    """-> {item_idx: float32 [len, 8192]} for the transcript tokens of the given packed sequences"""
    res = post("/embeddings", {"content": [s for s, _ in seqs]})
    res = res if isinstance(res, list) else res["data"]
    res = sorted(res, key=lambda r: r.get("index", 0))
    out = {}
    for (ids, spans), r in zip(seqs, res):
        e = np.frombuffer(base64.b64decode(r["embedding_f16_b64"]), dtype=np.float16).reshape(r["n_rows"], r["n_embd"])
        assert e.shape[0] == len(ids), (e.shape, len(ids))
        for i, s, n in spans:
            out[i] = e[s:s + n].astype(np.float32)
    return out

def run(chunk_items, fn):
    """embed a list of (idx, item) with a few requests in flight; fn(dict) is called per request result"""
    seqs = pack(chunk_items)
    groups = [seqs[k:k + a.per_request] for k in range(0, len(seqs), a.per_request)]
    with ThreadPoolExecutor(2) as ex:   # keep the server busy while the client decodes
        for d in ex.map(embed, groups):
            fn(d)

# 1) PCA on the first items
pca_path = f"{a.out}/pca.safetensors"
if not os.path.exists(pca_path):
    X = []
    run(list(enumerate(items[: a.pca_items])), lambda d: X.extend(d.values()))
    X = torch.from_numpy(np.concatenate(X)).double()
    mean = X.mean(0)
    cov = (X - mean).T @ (X - mean) / (X.shape[0] - 1)
    evals, evecs = torch.linalg.eigh(cov)
    order = evals.argsort(descending=True)
    proj = evecs[:, order[: a.dim]]
    kept = (evals[order[: a.dim]].sum() / evals.sum()).item()
    save_file({"mean": mean.float().contiguous(), "proj": proj.float().contiguous()}, pca_path)
    print(f"PCA on {X.shape[0]} tokens: {a.dim} dims keep {kept:.1%} of the variance", flush=True)
    del X, cov
pca = load_file(pca_path)
mean, proj = pca["mean"].numpy(), pca["proj"].numpy()

# 2) all items, resumable by shard
meta_path = f"{a.out}/meta.jsonl"
done = sum(1 for _ in open(meta_path)) if os.path.exists(meta_path) else 0
if done % a.shard:
    raise SystemExit(f"{meta_path} ends in a partial shard ({done} lines): delete its last {done % a.shard} lines")
t0 = time.time()
with open(meta_path, "a") as meta:
    for sh in range(done // a.shard, (len(items) + a.shard - 1) // a.shard):
        lo = sh * a.shard
        chunk = list(enumerate(items[lo:lo + a.shard], start=lo))
        got = {}
        with ThreadPoolExecutor(16) as tex:     # token pieces (for char offsets), fetched while the GPU works
            pieces_f = tex.map(lambda it: post("/tokenize", {"content": it[1]["text"], "add_special": False,
                                                             "with_pieces": True})["tokens"], chunk)
            run(chunk, got.update)
            all_pcs = list(pieces_f)
        H, starts, lines = [], [0], []
        for (i, it), pcs in zip(chunk, all_pcs):
            h = got[i]
            H.append(((h - mean) @ proj).astype(np.float16))
            starts.append(starts[-1] + h.shape[0])
            pieces = [p["piece"] for p in pcs] if pcs and isinstance(pcs[0], dict) else None
            if pieces is not None and [p["id"] for p in pcs] != it["q4_ids"]:
                pieces = None   # tokenization differs from the stored ids: no char offsets for this item
            lines.append({**{k: it[k] for k in ("id", "file", "speaker", "text", "q4_ids") if k in it},
                          "pieces": pieces, "shard": sh, "index": len(starts) - 2})
        save_file({"h": torch.from_numpy(np.concatenate(H)), "starts": torch.tensor(starts, dtype=torch.int64)},
                  f"{a.out}/hidden_{sh:04d}.safetensors")
        meta.writelines(json.dumps(l) + "\n" for l in lines); meta.flush()
        print(f"shard {sh}: {min(lo + a.shard, len(items))}/{len(items)} items, {time.time() - t0:.0f}s", flush=True)
print("done", a.out)
