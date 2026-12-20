"""qwen4-duplex: full-duplex speech-to-speech with Qwen4 (hears through an Ultravox audio projector, thinks in the
same pass) and Qwen3-TTS (speaks), both served by llama.cpp."""
from .speech import Mouth, clean_for_speech, pop_sentences, trim_noise
from .llm import LLM, trim_history, without_old_media
from .engine import run_turn

__all__ = ["Mouth", "LLM", "run_turn", "clean_for_speech", "pop_sentences", "trim_noise", "trim_history",
           "without_old_media"]
__version__ = "0.1.0"
