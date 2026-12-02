"""
Silero VAD, openWakeWord (ONNX), Dairesel Kara Kutu Ses Ön-Belleği (Ring Buffer)
ve Kişisel Akustik Ses İzi Doğrulayıcı içeren Ses Motoru.
"""

import datetime
import os
import threading
import time
import wave
from collections import deque
from typing import Callable, Deque, List, Optional, Tuple

import numpy as np
import pyaudio

from imdat_assistant.config import (
    CHUNK_SAMPLES,
    IMDAT_ONNX_PATH,
    MODELS_DIR,
    RING_BUFFER_CHUNKS,
    SAMPLE_RATE,
    SOS_DIR,
    VOICE_PROFILE_PATH,
    WAKE_WORDS,
    AppConfig,
)
from imdat_assistant.panic_detector import PanicAnalysis, PanicDetector
from imdat_assistant.stt_engine import LocalTurkishSTT

try:
    import openwakeword
    from openwakeword.model import Model as OWWModel
    from openwakeword.utils import AudioFeatures

    OWW_AVAILABLE = True
except Exception as exc:
    OWW_AVAILABLE = False
    OWWModel = None
    AudioFeatures = None
    print("openWakeWord yükleme notu:", exc)


def compute_rms_level(pcm_int16: np.ndarray) -> float:
    """16-bit PCM ses çerçevesinden 0.0-1.0 aralığında normalize RMS genliği hesaplar."""
    if pcm_int16.size == 0:
        return 0.0
    float_samples = pcm_int16.astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(np.square(float_samples))))
    return min(1.0, rms * 4.5)


def pool_embedding_window(window: np.ndarray) -> np.ndarray:
    """(frames, 96) şeklindeki AudioFeatures penceresinden L2-normalize 192 boyutlu ses imzası üretir."""
    if window.ndim == 3:
        window = window[0]
    mean_vec = np.mean(window, axis=0)
    max_vec = np.max(window, axis=0)
    combined = np.concatenate([mean_vec, max_vec]).astype(np.float32)
    norm = float(np.linalg.norm(combined))
    if norm > 1e-8:
        combined /= norm
    return combined


class CustomWakeVerifier:
    """
    openWakeWord'ün Google Speech Embedding (embedding_model.onnx) özelliklerini
    kullanarak kullanıcının kendi sesinden öğrettiği 'İmdat' kelimesini çevrimdışı tanır.
    """

    def __init__(self, profile_path: str = VOICE_PROFILE_PATH):
        self.profile_path = profile_path
        self.pos_embeddings: Optional[np.ndarray] = None
        self.noise_floor: float = 0.35
        self.consecutive_hits: int = 0
        self.load_profile()

    def has_profile(self) -> bool:
        return self.pos_embeddings is not None and len(self.pos_embeddings) > 0

    def load_profile(self) -> bool:
        if not os.path.exists(self.profile_path):
            self.pos_embeddings = None
            return False
        try:
            data = np.load(self.profile_path)
            self.pos_embeddings = data["pos_embeddings"].astype(np.float32)
            self.noise_floor = float(data["noise_floor"]) if "noise_floor" in data else 0.35
            return self.has_profile()
        except Exception:
            self.pos_embeddings = None
            return False

    def delete_profile(self) -> None:
        self.pos_embeddings = None
        if os.path.exists(self.profile_path):
            os.remove(self.profile_path)

    def save_from_clips(
        self,
        clips_int16: List[np.ndarray],
        noise_clip: Optional[np.ndarray],
        audio_features: "AudioFeatures",
    ) -> float:
        """Kaydedilen 'İmdat' örneklerinden akustik ses profili oluşturup kaydeder."""
        os.makedirs(MODELS_DIR, exist_ok=True)
        sigs: List[np.ndarray] = []

        target_len = int(SAMPLE_RATE * 1.4)
        for clip in clips_int16:
            padded = self._pad_or_trim(clip, target_len)
            emb = audio_features.embed_clips(padded.reshape(1, -1))
            sigs.append(pool_embedding_window(emb))

        pos_mat = np.stack(sigs, axis=0)

        noise_sim = 0.35
        if noise_clip is not None and len(noise_clip) >= CHUNK_SAMPLES * 4:
            noise_padded = self._pad_or_trim(noise_clip, target_len)
            noise_emb = pool_embedding_window(audio_features.embed_clips(noise_padded.reshape(1, -1)))
            noise_sim = float(np.max(pos_mat @ noise_emb))

        self.pos_embeddings = pos_mat
        self.noise_floor = noise_sim
        np.savez(self.profile_path, pos_embeddings=pos_mat, noise_floor=np.array(noise_sim, dtype=np.float32))
        return noise_sim

    @staticmethod
    def _pad_or_trim(clip: np.ndarray, target_len: int) -> np.ndarray:
        if len(clip) >= target_len:
            return clip[:target_len].astype(np.int16)
        out = np.zeros(target_len, dtype=np.int16)
        out[: len(clip)] = clip
        return out

    def score_live_window(self, window: np.ndarray, vad_score: float, rms_level: float, threshold: float) -> Tuple[bool, float]:
        """Canlı embedding penceresini kayıtlı 'İmdat' ses profiliyle karşılaştırır."""
        if not self.has_profile() or vad_score < 0.55 or rms_level < 0.04:
            self.consecutive_hits = 0
            return False, 0.0

        sig = pool_embedding_window(window)
        sim = float(np.max(self.pos_embeddings @ sig))
        effective_threshold = min(0.92, max(threshold, self.noise_floor + 0.10))

        if sim >= effective_threshold:
            self.consecutive_hits += 1
        else:
            self.consecutive_hits = 0

        if self.consecutive_hits >= 2:
            self.consecutive_hits = 0
            return True, sim
        return False, sim


class AudioEngine:
    """
    Tek bir 16 kHz PyAudio akışı üzerinden:
      - 5 saniyelik dairesel Kara Kutu ses ön-belleği,
      - Silero VAD konuşma algılama,
      - openWakeWord ONNX & Kişisel 'İmdat' Ses İzi taraması,
      - Sıfır kırpmalı (pre-roll) Türkçe komut yakalama
    sağlayan bütünleşik ses motoru.
    """

    def __init__(
        self,
        config: AppConfig,
        on_telemetry: Optional[Callable[[float, float, bool, Optional[PanicAnalysis]], None]] = None,
        on_log: Optional[Callable[[str, str, str], None]] = None,
        on_wake: Optional[Callable[[str, str, Optional[PanicAnalysis]], None]] = None,
    ):
        self.config = config
        self.on_telemetry = on_telemetry
        self.on_log = on_log
        self.on_wake = on_wake

        self.stt = LocalTurkishSTT()
        self.panic_detector = PanicDetector(threshold=self.config.panic_threshold)
        self.last_panic_analysis: Optional[PanicAnalysis] = None
        self.last_stt_source: str = self.config.stt_engine

        self.oww_model: Optional["OWWModel"] = None
        self.oww_models_loaded: List[str] = []
        self.verifier = CustomWakeVerifier()

        self._ring_lock = threading.Lock()
        self._ring_buffer: Deque[bytes] = deque(maxlen=RING_BUFFER_CHUNKS)

        self._running = threading.Event()
        self._listening_enabled = True
        self._busy_lock = threading.Lock()
        self._command_queue_frames: Optional[List[bytes]] = None
        self._last_trigger_time = 0.0
        self._mic_error_reported = False

        self._pyaudio: Optional[pyaudio.PyAudio] = None
        self._stream = None
        self._stream_lock = threading.Lock()

    def init_models(self) -> List[str]:
        """openWakeWord ONNX (öncelikli models/imdat.onnx) + Silero VAD modellerini yükler."""
        if not OWW_AVAILABLE or OWWModel is None:
            return []

        models_to_load: List[str] = []
        seen = set()
        for custom in (IMDAT_ONNX_PATH, "imdat.onnx", "imdat.tflite"):
            if os.path.exists(custom):
                abs_c = os.path.abspath(custom)
                if abs_c not in seen:
                    models_to_load.append(custom)
                    seen.add(abs_c)

        for built_in in self.config.custom_models:
            if built_in not in seen:
                models_to_load.append(built_in)
                seen.add(built_in)

        self.oww_model = OWWModel(
            wakeword_models=models_to_load,
            vad_threshold=self.config.vad_threshold,
            inference_framework="onnx",
        )
        self.oww_models_loaded = list(self.oww_model.models.keys())
        return self.oww_models_loaded

    def set_stt_engine(self, stt_engine: str) -> None:
        self.config.stt_engine = stt_engine

    def set_listening_enabled(self, enabled: bool) -> None:
        self._listening_enabled = enabled

    def set_wake_mode(self, mode: str) -> None:
        self.config.wake_mode = mode

    def start(self) -> None:
        """Arka plan sürekli dinleme döngüsünü başlatır."""
        self._running.set()
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self) -> None:
        """Motoru ve mikrofon akışını güvenle kapatır."""
        self._running.clear()
        self._close_stream()

    def _open_stream(self) -> bool:
        with self._stream_lock:
            if self._stream is not None:
                return True
            try:
                self._pyaudio = pyaudio.PyAudio()
                self._stream = self._pyaudio.open(
                    format=pyaudio.paInt16,
                    channels=1,
                    rate=SAMPLE_RATE,
                    input=True,
                    frames_per_buffer=CHUNK_SAMPLES,
                )
                self._mic_error_reported = False
                return True
            except Exception as exc:
                if not self._mic_error_reported and self.on_log:
                    self.on_log("Sistem", f"Mikrofon açılamadı (yazılı mod aktif): {exc}", "sys")
                    self._mic_error_reported = True
                self._close_stream_unlocked()
                return False

    def _close_stream(self) -> None:
        with self._stream_lock:
            self._close_stream_unlocked()

    def _close_stream_unlocked(self) -> None:
        if self._stream is not None:
            try:
                if self._stream.is_active():
                    self._stream.stop_stream()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._pyaudio is not None:
            try:
                self._pyaudio.terminate()
            except Exception:
                pass
            self._pyaudio = None

    def save_sos_audio(self) -> Optional[str]:
        """5 saniyelik dairesel ön-bellekteki son sesleri WAV kara kutu dosyası olarak kaydeder."""
        with self._ring_lock:
            frames = list(self._ring_buffer)

        if not frames:
            return None

        os.makedirs(SOS_DIR, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        wav_path = os.path.join(SOS_DIR, f"sos_ses_{stamp}.wav")
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(b"".join(frames))
        return wav_path

    def capture_utterance(self, max_seconds: float = 6.5, silence_chunks: int = 9) -> Optional[str]:
        """
        Aktif PyAudio akışından Silero VAD kullanarak kullanıcının tek bir konuşma cümlesini
        kırpmadan yakalar ve Türkçe Google STT ile metne çevirir.
        """
        if not self._open_stream():
            return None

        collected: List[bytes] = []
        speech_started = False
        silent_count = 0
        max_chunks = int((max_seconds * SAMPLE_RATE) / CHUNK_SAMPLES)

        # Ön-bellekten kısa pre-roll al (ilk hecelerin kesilmesini önler)
        with self._ring_lock:
            pre_roll = list(self._ring_buffer)[-4:]

        for _ in range(max_chunks):
            if not self._running.is_set():
                break
            try:
                raw = self._stream.read(CHUNK_SAMPLES, exception_on_overflow=False)
            except Exception:
                break

            arr = np.frombuffer(raw, dtype=np.int16)
            rms = compute_rms_level(arr)
            vad_score = self._get_vad_score(arr, rms)

            if self.on_telemetry:
                self.on_telemetry(rms, vad_score, vad_score >= self.config.vad_threshold, None)

            with self._ring_lock:
                self._ring_buffer.append(raw)

            if vad_score >= self.config.vad_threshold or rms >= 0.14:
                if not speech_started:
                    collected.extend(pre_roll)
                    speech_started = True
                collected.append(raw)
                silent_count = 0
            elif speech_started:
                collected.append(raw)
                silent_count += 1
                if silent_count >= silence_chunks:
                    break

        if not speech_started or len(collected) < 4:
            return None

        pcm_bytes = b"".join(collected)
        pcm_arr = np.frombuffer(pcm_bytes, dtype=np.int16)
        self.last_panic_analysis = self.panic_detector.analyze_pcm(pcm_arr, SAMPLE_RATE)
        return self._transcribe_pcm(pcm_bytes)

    def record_calibration_sample(self, duration_sec: float = 1.5) -> Optional[np.ndarray]:
        """Kişisel 'İmdat' ses profili eğitimi için mikrofondan sabit süreli ses kaydı alır."""
        with self._busy_lock:
            if not self._open_stream():
                return None

            n_chunks = max(4, int((duration_sec * SAMPLE_RATE) / CHUNK_SAMPLES))
            chunks: List[np.ndarray] = []
            for _ in range(n_chunks):
                try:
                    raw = self._stream.read(CHUNK_SAMPLES, exception_on_overflow=False)
                    arr = np.frombuffer(raw, dtype=np.int16)
                    chunks.append(arr)
                    if self.on_telemetry:
                        self.on_telemetry(compute_rms_level(arr), 1.0, True, None)
                except Exception:
                    return None
            return np.concatenate(chunks) if chunks else None

    def train_personal_wake_profile(self, clips: List[np.ndarray], noise_clip: Optional[np.ndarray]) -> float:
        """Alınan örneklerle yerel AudioFeatures embedding profilini kaydeder."""
        if self.oww_model is not None:
            af = self.oww_model.preprocessor
        elif OWW_AVAILABLE and AudioFeatures is not None:
            af = AudioFeatures(inference_framework="onnx")
        else:
            raise RuntimeError("openWakeWord AudioFeatures modülü kullanılamıyor.")

        return self.verifier.save_from_clips(clips, noise_clip, af)

    def _get_vad_score(self, pcm_int16: np.ndarray, rms: float) -> float:
        """Silero VAD varsa konuşma olasılığını döndürür, yoksa RMS tabanlı kestirim yapar."""
        if self.oww_model is not None and hasattr(self.oww_model, "vad"):
            try:
                self.oww_model.vad(pcm_int16)
                return float(self.oww_model.vad.prediction_buffer[-1])
            except Exception:
                pass
        return min(1.0, rms * 1.4)

    def _transcribe_pcm(self, pcm_bytes: bytes) -> Optional[str]:
        """Ham 16kHz PCM verisini yapılandırılan STT motoruyla (Vosk / Oto / Google) çözer."""
        text, src = self.stt.transcribe_pcm(pcm_bytes, engine_mode=self.config.stt_engine)
        self.last_stt_source = src
        return text

    def _analyze_recent_panic(self, max_chunks: int = 18) -> Optional[PanicAnalysis]:
        with self._ring_lock:
            recent = list(self._ring_buffer)[-max_chunks:]
        if len(recent) < 4:
            return None
        arr = np.frombuffer(b"".join(recent), dtype=np.int16)
        return self.panic_detector.analyze_pcm(arr, SAMPLE_RATE)

    def _loop(self) -> None:
        """Sürekli arka plan uyandırma, Silero VAD ve canlı SER panik izleme döngüsü."""
        time.sleep(1.0)
        utt_frames: List[bytes] = []
        utt_active = False
        utt_silence = 0
        ser_tick = 0
        live_panic: Optional[PanicAnalysis] = None

        while self._running.is_set():
            if not self._listening_enabled:
                if self.on_telemetry:
                    self.on_telemetry(0.0, 0.0, False, None)
                time.sleep(0.25)
                continue

            if self._busy_lock.locked():
                time.sleep(0.08)
                continue

            if not self._open_stream():
                time.sleep(2.0)
                continue

            try:
                raw = self._stream.read(CHUNK_SAMPLES, exception_on_overflow=False)
            except Exception:
                self._close_stream()
                time.sleep(0.5)
                continue

            arr = np.frombuffer(raw, dtype=np.int16)
            rms = compute_rms_level(arr)

            with self._ring_lock:
                self._ring_buffer.append(raw)

            vad_score = 0.0
            triggered_source: Optional[str] = None
            triggered_detail: Optional[str] = None

            # 1. openWakeWord ONNX + Silero VAD değerlendirmesi
            if self.oww_model is not None:
                try:
                    self.oww_model.predict(arr)
                    if hasattr(self.oww_model, "vad") and len(self.oww_model.vad.prediction_buffer) > 0:
                        vad_score = float(self.oww_model.vad.prediction_buffer[-1])
                    else:
                        vad_score = min(1.0, rms * 1.4)

                    if self.config.wake_mode in ("hybrid", "openwakeword"):
                        for mdl in self.oww_model.prediction_buffer.keys():
                            buf = self.oww_model.prediction_buffer[mdl]
                            if len(buf) >= 2:
                                score = min(float(buf[-1]), float(buf[-2]))
                            else:
                                score = float(buf[-1])
                            if score > self.config.oww_threshold:
                                triggered_source = "openWakeWord"
                                triggered_detail = f"'{mdl}' (%{int(score * 100)})"
                                self.oww_model.reset()
                                break

                        # Özel kullanıcı ses izi ('İmdat') kontrolü
                        if triggered_source is None and self.verifier.has_profile():
                            try:
                                feats = self.oww_model.preprocessor.get_features(12)
                                if feats.shape[1] >= 12:
                                    matched, sim = self.verifier.score_live_window(
                                        feats[0], vad_score, rms, self.config.voiceprint_threshold
                                    )
                                    if matched:
                                        triggered_source = "Kişisel Ses İzi"
                                        triggered_detail = f"'İmdat' (%{int(sim * 100)})"
                            except Exception:
                                pass
                except Exception:
                    vad_score = min(1.0, rms * 1.4)
            else:
                vad_score = min(1.0, rms * 1.4)

            is_speech = vad_score >= self.config.vad_threshold or rms >= 0.18
            ser_tick += 1
            if is_speech and ser_tick % 5 == 0:
                live_panic = self._analyze_recent_panic(14)
            elif not is_speech and ser_tick % 10 == 0:
                live_panic = None

            if self.on_telemetry:
                self.on_telemetry(rms, vad_score, is_speech, live_panic)

            now = time.time()
            if triggered_source and (now - self._last_trigger_time) > 2.5:
                self._last_trigger_time = now
                wake_panic = self._analyze_recent_panic(22)
                self.last_panic_analysis = wake_panic
                utt_frames.clear()
                utt_active = False
                utt_silence = 0
                if self.on_wake:
                    with self._busy_lock:
                        self.on_wake(triggered_source, triggered_detail or "", wake_panic)
                continue

            # 2. Hibrit ve STT modunda: Silero VAD konuşma yakaladıysa Türkçe 'İmdat' kontrolü yap
            if self.config.wake_mode in ("hybrid", "stt"):
                if is_speech:
                    if not utt_active:
                        with self._ring_lock:
                            utt_frames = list(self._ring_buffer)[-5:]
                        utt_active = True
                    utt_frames.append(raw)
                    utt_silence = 0
                    if len(utt_frames) >= 48:  # ~3.8 saniyede zorunlu değerlendir
                        self._evaluate_stt_wake(utt_frames)
                        utt_frames.clear()
                        utt_active = False
                        utt_silence = 0
                elif utt_active:
                    utt_frames.append(raw)
                    utt_silence += 1
                    if utt_silence >= 6:  # ~0.48s sessizlik -> cümle bitti
                        self._evaluate_stt_wake(utt_frames)
                        utt_frames.clear()
                        utt_active = False
                        utt_silence = 0

    def _evaluate_stt_wake(self, frames: List[bytes]) -> None:
        if len(frames) < 6:
            return
        if (time.time() - self._last_trigger_time) < 2.0:
            return

        pcm = b"".join(frames)
        text = self._transcribe_pcm(pcm)
        if not text:
            return

        if any(w in text for w in WAKE_WORDS):
            self._last_trigger_time = time.time()
            wake_panic = self.panic_detector.analyze_pcm(np.frombuffer(pcm, dtype=np.int16), SAMPLE_RATE)
            self.last_panic_analysis = wake_panic
            if self.on_wake:
                with self._busy_lock:
                    self.on_wake(f"STT ({self.last_stt_source})", text, wake_panic)
