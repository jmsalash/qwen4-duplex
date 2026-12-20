#!/usr/bin/env python3
"""Default voice: one 7.7 s utterance of LibriTTS-R (CC BY 4.0; Koizumi et al., 2023, derived from LibriTTS and
LibriSpeech/LibriVox), speaker 84, utterance 84_121550_000064_000000, read from the Hugging Face copy at a pinned
revision. Only the needed part of one Parquet file is fetched (~35 MB). The timbre is cloned, not the delivery.
Usage: get_voice.py OUT.wav"""
import hashlib
import io
import sys

import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfFileSystem

FILE = ("datasets/mythicinfinity/libritts_r@0d1718db351207d5a493135a62d5ed8cc4733830/"
        "data/dev.clean/dev.clean-00000-of-00004.parquet")
UTT = "84_121550_000064_000000"
SHA256 = "f28e50a43383df35bd10395a63252f31978ddfe26ec4c5607a3673701391ffd4"   # of the clip's audio bytes

f = pq.ParquetFile(HfFileSystem().open(FILE, block_size=2**20))
row = next(r for r in f.read_row_group(0, columns=["audio", "id"]).to_pylist() if r["id"] == UTT)
data = row["audio"]["bytes"]
digest = hashlib.sha256(data).hexdigest()
if digest != SHA256:
    sys.exit(f"checksum mismatch for {UTT}: {digest}")
audio, sr = sf.read(io.BytesIO(data))
sf.write(sys.argv[1], audio, sr, subtype="PCM_16")
print(f"wrote {sys.argv[1]}: LibriTTS-R {UTT}, {len(audio) / sr:.1f} s, {sr} Hz, sha256 {digest}")
