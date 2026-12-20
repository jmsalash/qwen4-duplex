"""faster-whisper on the GPU if it really works, else CPU.
Colab's current image lacks the CUDA 12 cuBLAS/cuDNN that ctranslate2 (faster-whisper) is built against
("libcublas.so.12 is not found"). Fix: pip-install them as wheels and preload them by soname before loading
the model, so ctranslate2's dlopen finds them already in the process."""
import ctypes, glob, os, site, subprocess, sys

import numpy as np
from faster_whisper import WhisperModel


def _preload():
    roots = site.getsitepackages() + [site.getusersitepackages()]
    for name in ["libcublasLt.so.12", "libcublas.so.12", "libcudnn_ops.so.9", "libcudnn_cnn.so.9", "libcudnn.so.9"]:
        for r in roots:
            hits = glob.glob(os.path.join(r, "nvidia", "*", "lib", name))
            if hits:
                ctypes.CDLL(hits[0], mode=ctypes.RTLD_GLOBAL)
                break

def _try_gpu(name):
    m = WhisperModel(name, device="cuda", compute_type="float16")
    list(m.transcribe(np.zeros(16000, dtype=np.float32), language="en")[0])  # forces the CUDA kernels to load
    return m

def load_whisper(name, device="cuda"):
    if device.startswith("cuda"):
        try:
            m = _try_gpu(name)
            print("faster-whisper on GPU", flush=True)
            return m
        except Exception as e:  # noqa: BLE001
            print(f"faster-whisper GPU failed ({type(e).__name__}: {e}); installing CUDA 12 cuBLAS/cuDNN wheels", flush=True)
        try:
            subprocess.run([sys.executable, "-m", "pip", "-q", "install", "nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*"],
                           check=True)
            _preload()
            m = _try_gpu(name)
            print("faster-whisper on GPU (with pip CUDA 12 libs)", flush=True)
            return m
        except Exception as e:  # noqa: BLE001
            print(f"faster-whisper GPU still failed ({type(e).__name__}: {e})", flush=True)
    # CPU: a large model would take ~10 h for 24k clips, so use small.en (fine as a filter for gross errors)
    cpu_name = "small.en" if "large" in name else name
    print(f"faster-whisper on CPU int8 with {cpu_name}", flush=True)
    return WhisperModel(cpu_name, device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 8)
