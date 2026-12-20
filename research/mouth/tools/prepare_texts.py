#!/usr/bin/env python3
"""Build the mouth training texts: short, speakable, assistant-style English utterances, with
their qwen4 token ids taken from llama.cpp's own tokenizer (/tokenize of a server that loads a
GGUF with qwen4's vocab, e.g. the qwen4-mouth server), so ids match the runtime exactly.

Source: HuggingFaceH4/ultrachat_200k assistant turns (MIT). Only public text goes to Colab.
Output JSONL lines: {"text": str, "q4_ids": [int, ...]}
"""
import argparse, json, random, re

import pyarrow.parquet as pq
import requests
from huggingface_hub import hf_hub_download, list_repo_files

ap = argparse.ArgumentParser()
ap.add_argument("--tokenize-url", default="http://127.0.0.1:8092")
ap.add_argument("--n-train", type=int, default=24000)
ap.add_argument("--n-val", type=int, default=300)
ap.add_argument("--out-train", required=True)
ap.add_argument("--out-val", required=True)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
random.seed(a.seed)

repo = "HuggingFaceH4/ultrachat_200k"
files = sorted(f for f in list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet") and "train_sft" in f)
BAD = re.compile(r"[`*#_|<>\[\]{}\\/@=^~]|https?:|\d+\.\d+\.\d+|\n\s*[-•]")
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'])")

def utterances(text):
    # split paragraphs into sentences, then group 1-3 consecutive sentences into an utterance
    for para in text.split("\n"):
        para = para.strip()
        if not para or BAD.search(para) or not para[0].isalpha():
            continue
        sents = [s.strip() for s in SENT.split(para) if s.strip()]
        i = 0
        while i < len(sents):
            k = random.choice([1, 1, 2, 2, 3])
            u = " ".join(sents[i:i + k]); i += k
            n = len(u.split())
            if 5 <= n <= 45 and u[-1] in ".!?" and u.isascii():
                yield u

pool, seen = [], set()
need = (a.n_train + a.n_val) * 2
for f in files:
    t = pq.read_table(hf_hub_download(repo, f, repo_type="dataset"), columns=["messages"]).column("messages").to_pylist()
    random.shuffle(t)
    for msgs in t:
        for m in msgs:
            if m["role"] != "assistant":
                continue
            for u in utterances(m["content"]):
                if u not in seen:
                    seen.add(u); pool.append(u)
        if len(pool) >= need:
            break
    if len(pool) >= need:
        break
random.shuffle(pool)
pool = pool[: a.n_train + a.n_val]
print(f"selected {len(pool)} utterances")

def q4_ids(text):
    r = requests.post(a.tokenize_url + "/tokenize", json={"content": text, "add_special": False, "parse_special": False})
    r.raise_for_status()
    return r.json()["tokens"]

with open(a.out_val, "w") as fv, open(a.out_train, "w") as ft:
    for i, u in enumerate(pool):
        line = json.dumps({"text": u, "q4_ids": q4_ids(u)}) + "\n"
        (fv if i < a.n_val else ft).write(line)
        if i % 2000 == 0:
            print(i, flush=True)
print("done", a.out_train, a.out_val)
