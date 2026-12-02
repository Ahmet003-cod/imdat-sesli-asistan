"""
Yerel Çevrimdışı Türkçe Konuşma Tanıma (Vosk) ve Bulut Yedek (Google STT) Motoru.
"""

import ctypes
import json
import os
import threading
from typing import Optional, Tuple

import speech_recognition as sr

from imdat_assistant.config import SAMPLE_RATE, VOSK_MODEL_DIR


def _vosk_safe_path(path: str) -> str:
    """Vosk C++ katmanı Windows'ta Unicode (ü/ı) tam yolları açamadığı için kısa/göreli yol döndürür."""
    try:
        rel = os.path.relpath(path)
        if rel.isascii() and os.path.exists(rel):
            return rel
    except Exception:
        pass
    if os.name == "nt":
        try:
            buf = ctypes.create_unicode_buffer(1024)
            res = ctypes.windll.kernel32.GetShortPathNameW(os.path.abspath(path), buf, 1024)
            if res > 0:
                return buf.value
        except Exception:
            pass
    return path

try:
    import vosk

    vosk.SetLogLevel(-1)
    VOSK_AVAILABLE = True
except Exception:
    vosk = None
    VOSK_AVAILABLE = False


class LocalTurkishSTT:
    """
    Öncelikli olarak çevrimdışı `vosk-model-small-tr-0.3` modelini kullanan,
    isteğe göre `auto` veya `google` modunda Google Speech API yedeği sunan thread-safe STT motoru.
    """

    def __init__(self, model_dir: str = VOSK_MODEL_DIR, sample_rate: int = SAMPLE_RATE):
        self.model_dir = model_dir
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self._vosk_model = None
        self.google_recognizer = sr.Recognizer()
        self._load_vosk()

    def _load_vosk(self) -> None:
        if not VOSK_AVAILABLE or vosk is None:
            return
        if os.path.isdir(self.model_dir):
            try:
                safe_dir = _vosk_safe_path(self.model_dir)
                self._vosk_model = vosk.Model(safe_dir)
            except Exception as exc:
                print("Vosk Türkçe model yükleme uyarısı:", exc)
                self._vosk_model = None

    def is_vosk_ready(self) -> bool:
        """Yerel Türkçe Vosk modelinin kullanıma hazır olup olmadığını döndürür."""
        return self._vosk_model is not None

    def transcribe_pcm(self, pcm_bytes: bytes, engine_mode: str = "auto") -> Tuple[Optional[str], str]:
        """
        16 kHz 16-bit mono PCM ses verisini metne çevirir.

        Args:
            pcm_bytes: Ham PCM ses baytları.
            engine_mode: 'vosk' (yalnızca çevrimdışı), 'auto' (önce Vosk, boşsa Google), 'google'.

        Returns:
            (metin, kullanılan_motor): Metin bulunamazsa (None, motor_adı).
        """
        if not pcm_bytes:
            return None, engine_mode

        mode = engine_mode if engine_mode in ("vosk", "auto", "google") else "auto"

        if mode in ("vosk", "auto") and self.is_vosk_ready():
            text = self._transcribe_vosk(pcm_bytes)
            if text:
                return text, "vosk"
            if mode == "vosk":
                return None, "vosk"

        if mode in ("google", "auto"):
            text = self._transcribe_google(pcm_bytes)
            if text:
                return text, "google"
            return None, "google"

        return None, "vosk"

    def _transcribe_vosk(self, pcm_bytes: bytes) -> Optional[str]:
        with self._lock:
            try:
                rec = vosk.KaldiRecognizer(self._vosk_model, self.sample_rate)
                rec.SetWords(False)
                step = 8000
                for i in range(0, len(pcm_bytes), step):
                    rec.AcceptWaveform(pcm_bytes[i : i + step])
                res = json.loads(rec.FinalResult())
                text = (res.get("text") or "").strip().lower()
                return text or None
            except Exception:
                return None

    def _transcribe_google(self, pcm_bytes: bytes) -> Optional[str]:
        try:
            audio_data = sr.AudioData(pcm_bytes, self.sample_rate, 2)
            text = self.google_recognizer.recognize_google(audio_data, language="tr-TR").lower().strip()
            return text or None
        except (sr.UnknownValueError, sr.RequestError):
            return None
        except Exception:
            return None
