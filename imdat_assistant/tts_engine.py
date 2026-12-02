"""
Windows Türkçe OneCore (Tolga) öncelikli thread-safe Ses Sentezi (TTS) motoru.
"""

import math
import threading
import time
from typing import Callable, Optional

import pyttsx3 as tts


class TTSEngine:
    """pyttsx3 tabanlı, eşzamanlı çağrılara karşı kilitli (thread-safe) Türkçe konuşma motoru."""

    ONECORE_TOLGA = (
        r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices\Tokens\MSTTS_V110_trTR_Tolga"
    )

    def __init__(self, rate: int = 160):
        self._lock = threading.Lock()
        self._speaking = False
        self.speaker = None
        try:
            self.speaker = tts.init()
            self.speaker.setProperty("rate", rate)
            self._configure_turkish_voice()
        except Exception as exc:
            print("TTS başlatma uyarısı (yalnızca yazılı mod):", exc)
            self.speaker = None

    def _configure_turkish_voice(self) -> None:
        """Sistemde kurulu Türkçe sesi (Tolga) bulup bağlar."""
        try:
            voices = self.speaker.getProperty("voices")
            selected_id = None
            for voice in voices:
                langs = getattr(voice, "languages", [""]) or [""]
                if "tolga" in voice.id.lower() or "tr" in str(langs[0]).lower():
                    selected_id = voice.id
                    break
            if not selected_id:
                selected_id = self.ONECORE_TOLGA
            self.speaker.setProperty("voice", selected_id)
        except Exception as exc:
            print("Ses motoru yapılandırma notu:", exc)

    def speak(
        self,
        text: str,
        on_level: Optional[Callable[[float], None]] = None,
    ) -> None:
        """Verilen metni senkron olarak seslendirir ve isteğe bağlı ses dalgası animasyonu besler."""
        if not text:
            return

        with self._lock:
            self._speaking = True
            stop_pulse = threading.Event()

            if on_level is not None:
                def _pulse_loop():
                    phase = 0.0
                    while not stop_pulse.is_set():
                        # Konuşma ritmine benzer doğal genlik modülasyonu
                        level = 0.45 + 0.40 * abs(math.sin(phase))
                        on_level(level)
                        phase += 0.55
                        time.sleep(0.05)
                    on_level(0.0)

                threading.Thread(target=_pulse_loop, daemon=True).start()

            try:
                if self.speaker is not None:
                    self.speaker.say(text)
                    self.speaker.runAndWait()
                else:
                    time.sleep(min(1.5, max(0.3, len(text) * 0.02)))
            except Exception as exc:
                print("TTS konuşma hatası:", exc)
            finally:
                stop_pulse.set()
                self._speaking = False

    def stop(self) -> None:
        """Konuşmayı durdurur."""
        if self.speaker is None:
            return
        try:
            self.speaker.stop()
        except Exception:
            pass
