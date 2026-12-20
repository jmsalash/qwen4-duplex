#!/usr/bin/env python3
"""Mouth v2 data, text side: LibriTTS-R transcripts (CC BY 4.0, real human speech) read column-wise from the HF
parquet files (no audio download), filtered, and tokenized by llama.cpp's qwen4 tokenizer (/tokenize).
Colab later loads the matching audio by (file, id). Output JSONL: id, file, speaker, text, q4_ids."""
import argparse, json, re, urllib.request

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--val-out", required=True)
ap.add_argument("--url", default="http://127.0.0.1:8090", help="llama-server with qwen4 (for /tokenize)")
ap.add_argument("--n360", type=int, default=20, help="how many train.clean.360 files to add to train.clean.100")
a = ap.parse_args()

REPO = "datasets/mythicinfinity/libritts_r/data"
fs = HfFileSystem()
files = sorted(fs.ls(f"{REPO}/train.clean.100", detail=False)) + sorted(fs.ls(f"{REPO}/train.clean.360", detail=False))[: a.n360]
val_files = sorted(fs.ls(f"{REPO}/dev.clean", detail=False))

def tok(text):
    r = urllib.request.Request(a.url + "/tokenize", data=json.dumps({"content": text, "add_special": False}).encode(),
                               headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=60))["tokens"]

def ok(t):
    w = t.split()
    return 3 <= len(w) <= 40 and t.isascii() and not re.search(r"[\[\]{}<>|_*#@]", t)

def run(file_list, out):
    n = 0
    with open(out, "w") as f:
        for fn in file_list:
            with fs.open(fn, block_size=1 << 20) as fh:
                t = pq.ParquetFile(fh).read(columns=["id", "speaker_id", "text_normalized"]).to_pylist()
            rel = fn.split("/data/", 1)[1]
            for r in t:
                text = r["text_normalized"].strip()
                if not ok(text):
                    continue
                f.write(json.dumps({"id": r["id"], "file": rel, "speaker": r["speaker_id"], "text": text,
                                    "q4_ids": tok(text)}) + "\n")
                n += 1
            print(f"{rel}: {n} utterances so far", flush=True)
    return n

print("val", run(val_files, a.val_out))
print("train", run(files, a.out))
