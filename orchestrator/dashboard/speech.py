"""Local speech: speech-to-text and text-to-speech, both on this PC (no cloud).

STT  NVIDIA Parakeet TDT 0.6B v2 (English), int8 ONNX, through `onnx-asr` + ONNX Runtime.
     (faster-whisper / CTranslate2 is blocked by Windows Application Control on this laptop;
     ONNX Runtime is Microsoft-signed and loads fine.)
TTS  Kokoro 82M v1.0, int8 ONNX, through `kokoro-onnx`.

Models must already exist under models/ (gitignored):
  models/stt/nemo-parakeet-tdt-0.6b-v2/
  models/voice/kokoro-v1.0.int8.onnx + voices-v1.0.bin

Both engines load in background threads only when the user enables voice. No downloads.
"""
from __future__ import annotations

import io
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from ..config import ROOT

MODELS = ROOT / "models"
KOKORO_FILES = ("kokoro-v1.0.int8.onnx", "voices-v1.0.bin")
STT_SR = 16000


@dataclass
class SpeechStatus:
    stt: str = "off"        # off | loading | ready | error
    tts: str = "off"
    stt_model: str = ""
    tts_voice: str = ""
    error: str = ""
    stt_ms: list[int] = field(default_factory=list)   # recent transcription latencies
    tts_ms: list[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        avg = lambda xs: int(sum(xs) / len(xs)) if xs else None  # noqa: E731
        return {"stt": self.stt, "tts": self.tts, "stt_model": self.stt_model, "tts_voice": self.tts_voice,
                "error": self.error, "stt_avg_ms": avg(self.stt_ms[-10:]), "tts_avg_ms": avg(self.tts_ms[-10:])}


class Speech:
    def __init__(self, stt_model: str = "nemo-parakeet-tdt-0.6b-v2", voice: str = "am_michael",
                 speed: float = 1.08, enabled: bool = True):
        self.status = SpeechStatus(stt_model=stt_model, tts_voice=voice)
        self.stt_name = stt_model
        self.voice = voice
        self.speed = speed
        self._stt = None
        self._tts = None
        self._stt_lock = threading.Lock()
        self._tts_lock = threading.Lock()
        self._cache: OrderedDict[str, bytes] = OrderedDict()
        self.enabled = enabled
        self.on_change = lambda: None  # set by the server to broadcast status

    # ------------------------------------------------------------------ loading
    def load_async(self) -> None:
        if not self.enabled:
            return
        threading.Thread(target=self._load_tts, daemon=True, name="tts-load").start()
        threading.Thread(target=self._load_stt, daemon=True, name="stt-load").start()

    def _set(self, **kw) -> None:
        for k, v in kw.items():
            setattr(self.status, k, v)
        try:
            self.on_change()
        except Exception:
            pass

    def _load_tts(self) -> None:
        self._set(tts="loading")
        try:
            from kokoro_onnx import Kokoro
            vdir = MODELS / "voice"
            for name in KOKORO_FILES:
                if not (vdir / name).exists():
                    raise FileNotFoundError(f"Local voice model missing: {vdir / name}")
            self._tts = Kokoro(str(vdir / "kokoro-v1.0.int8.onnx"), str(vdir / "voices-v1.0.bin"))
            self._tts.create("Ready.", voice=self.voice, speed=self.speed, lang="en-us")  # warm up
            self._set(tts="ready")
        except Exception as e:  # keep the console usable without a voice
            self._set(tts="error", error=f"TTS: {e!r}"[:300])

    def _load_stt(self) -> None:
        self._set(stt="loading")
        try:
            import onnx_asr
            quant = None if self.stt_name.startswith("whisper") else "int8"
            path = MODELS / "stt" / self.stt_name.replace("/", "_")
            if not path.is_dir() or not any(path.glob("*.onnx")):
                raise FileNotFoundError(f"Local speech model missing: {path}")
            self._stt = onnx_asr.load_model(self.stt_name, str(path), quantization=quant)
            self._stt.recognize(np.zeros(STT_SR // 2, dtype=np.float32), sample_rate=STT_SR)  # warm up
            self._set(stt="ready")
        except Exception as e:
            self._set(stt="error", error=f"STT: {e!r}"[:300])

    # ------------------------------------------------------------------ STT
    def transcribe_wav(self, wav: bytes) -> str:
        """Blocking. 16-bit/float WAV at any rate, mono or stereo -> text."""
        if self._stt is None:
            raise RuntimeError(f"speech-to-text is {self.status.stt}")
        import soundfile as sf
        audio, sr = sf.read(io.BytesIO(wav), dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if sr != STT_SR:
            n = int(len(audio) * STT_SR / sr)
            audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
        if len(audio) < STT_SR * 0.25:
            return ""
        peak = float(np.abs(audio).max()) or 1.0
        audio = (audio / peak * 0.9).astype(np.float32)  # normalize quiet laptop mics
        t = time.perf_counter()
        with self._stt_lock:
            text = self._stt.recognize(audio, sample_rate=STT_SR)
        self.status.stt_ms.append(int((time.perf_counter() - t) * 1000))
        del self.status.stt_ms[:-10]
        return str(text).strip()

    # ------------------------------------------------------------------ TTS
    def synthesize(self, text: str) -> bytes:
        """Blocking. text -> WAV bytes (cached)."""
        if self._tts is None:
            raise RuntimeError(f"text-to-speech is {self.status.tts}")
        text = clean_for_speech(text)
        if text in self._cache:
            self._cache.move_to_end(text)
            return self._cache[text]
        import soundfile as sf
        t = time.perf_counter()
        with self._tts_lock:
            samples, sr = self._tts.create(text, voice=self.voice, speed=self.speed, lang="en-us")
        self.status.tts_ms.append(int((time.perf_counter() - t) * 1000))
        del self.status.tts_ms[:-10]
        buf = io.BytesIO()
        sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
        data = buf.getvalue()
        self._cache[text] = data
        while len(self._cache) > 32:
            self._cache.popitem(last=False)
        return data


def clean_for_speech(text: str) -> str:
    """Make log text pronounceable: ids -> words, no underscores / brackets / long numbers."""
    text = text.replace("_", " ").replace("overview-cam", "overview camera").replace("t-shirt", "T-shirt")
    text = re.sub(r"[\[\]{}<>`*#|]", " ", text)
    text = re.sub(r"(\d+\.\d)\d+", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()[:400] or "."
