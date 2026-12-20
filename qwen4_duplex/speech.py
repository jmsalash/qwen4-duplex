"""Text -> speech: what to say, when to say it, and the Qwen3-TTS call (llama.cpp /tts)."""
import array
import base64
import io
import re
import unicodedata
import wave

_md = re.compile(r"[*_`#>|~]+|\[([^\]]*)\]\([^)]*\)")


def clean_for_speech(s):
    """markdown, links, bullets and symbols the voice model can't say are removed; accented letters keep their
    base letter (é -> e) instead of disappearing"""
    s = _md.sub(lambda m: m.group(1) or "", s)
    s = re.sub(r"https?://\S+", "", s)
    s = re.sub(r"^\s*[-•]\s+", "", s, flags=re.M)
    s = unicodedata.normalize("NFKD", s.replace("€", " euros ").replace("ñ", "ny").replace("Ñ", "Ny"))
    s = s.encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", s).strip()


_end = re.compile(r"([.!?;:]+[\"')\]]*)(\s+)")
_clause = re.compile(r"([,\u2014]|\s-)(\s+)")


def pop_sentences(buf, final=False, first=False):
    """Split complete sentences off a streaming text buffer; very short ones are merged into the next. For the
    first chunk of an answer it also cuts at a comma or dash once there are >= 4 words, so speech starts sooner.
    Returns (sentences, rest_of_buffer)."""
    out, start = [], 0
    for m in _end.finditer(buf):
        cand = buf[start:m.end(1)]
        if len(cand.strip()) >= 12:
            out.append(cand.strip())
            start = m.end()
    if first and not out:
        for m in _clause.finditer(buf):
            cand = buf[:m.end(1)]
            if len(cand.split()) >= 4:
                out.append(cand.strip())
                start = m.end()
                break
    rest = buf[start:]
    if final and rest.strip():
        out.append(rest.strip())
        rest = ""
    return out, rest


def trim_noise(wav_bytes, frame_ms=20, rel=0.12, lead_ms=40, tail_ms=120):
    """Cut the low-level hiss or breath Qwen3-TTS sometimes produces before the first word and after the last
    (frames quieter than rel x the loudest frame), keeping a short natural margin."""
    with wave.open(io.BytesIO(wav_bytes)) as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        pcm = w.readframes(n)
    if sw != 2 or ch != 1 or n == 0:
        return wav_bytes
    x = array.array("h", pcm)
    f = max(1, sr * frame_ms // 1000)
    rms = [(sum(v * v for v in x[i:i + f]) / len(x[i:i + f])) ** 0.5 for i in range(0, len(x), f)]
    peak = max(rms)
    if peak < 300:
        return wav_bytes
    loud = [i for i, r in enumerate(rms) if r >= rel * peak]
    a = max(0, loud[0] * f - sr * lead_ms // 1000)
    b = min(len(x), (loud[-1] + 1) * f + sr * tail_ms // 1000)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(x[a:b].tobytes())
    return out.getvalue()


def wav_seconds(wav_bytes):
    with wave.open(io.BytesIO(wav_bytes)) as w:
        return w.getnframes() / w.getframerate()


class Mouth:
    """Qwen3-TTS-12Hz served by llama-server (--tts-lang): one sentence in, one WAV out, in the voice of a short
    reference clip (voice cloning from speaker_ref_b64)."""

    FRAME_HZ = 12.5

    def __init__(self, url, speaker_wav, lang="en"):
        self.url = url.rstrip("/")
        self.lang = lang
        self.speaker_b64 = base64.b64encode(speaker_wav).decode() if speaker_wav else None

    async def speak(self, http, text, seed=1):
        """Returns (wav_bytes, seconds). Takes that run on without an end-of-speech token are capped by a frame
        budget from the word count and retried once with another seed."""
        words = max(1, len(text.split()))
        cap = int(self.FRAME_HZ * (words / 1.2 + 1.5)) + 12
        wav = b""
        for attempt in range(2):
            body = {"input": text, "lang": self.lang, "seed": seed + attempt, "n_predict": cap}
            if self.speaker_b64:
                body["speaker_ref_b64"] = self.speaker_b64
            async with http.post(self.url + "/tts", json=body) as r:
                r.raise_for_status()
                wav = await r.read()
            if wav_seconds(wav) < 0.95 * cap / self.FRAME_HZ:      # ended by itself: a good take
                break
        wav = trim_noise(wav)
        return wav, wav_seconds(wav)
