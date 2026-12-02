"""
Akustik Panik ve Stres Sesi Tanıma Modülü (Speech Emotion / Panic Recognition - SER).
Konuşma enerjisi, temel frekans (F0), spektral ağırlık merkezi, yüksek bant enerji
oranı, sıfır geçiş oranı (ZCR) ve hece patlama hızı özniteliklerini çıkarır.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.fft import rfft, rfftfreq


@dataclass
class PanicAnalysis:
    """Tek bir ses penceresi için akustik panik/stres analiz sonucu."""

    panic_score: float
    label: str
    is_panic: bool
    rms_db: float
    pitch_hz: float
    spectral_centroid_hz: float
    zcr: float
    high_band_ratio: float
    onset_rate: float


def _sigmoid(x: float) -> float:
    x = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-x))


class PanicDetector:
    """
    Akustik öznitelikler (dBFS, F0 perde, spektral centroid, yüksek frekans oranı,
    ZCR ve enerji patlama hızı) üzerinden gerçek zamanlı panik/bağırma tespiti yapar.
    """

    def __init__(self, threshold: float = 0.68):
        self.threshold = threshold

    def analyze_pcm(self, pcm_int16: np.ndarray, sample_rate: int = 16000) -> PanicAnalysis:
        """16-bit PCM ses dizisinden 6 akustik öznitelik çıkarıp kalibre panik skoru üretir."""
        if pcm_int16 is None or len(pcm_int16) < 400:
            return PanicAnalysis(0.0, "Sessiz", False, -90.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        x = pcm_int16.astype(np.float32) / 32768.0
        abs_x = np.abs(x)
        active_idx = np.where(abs_x > 0.015)[0]
        if len(active_idx) < 320:
            return PanicAnalysis(0.0, "Sessiz", False, -60.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        active = x[active_idx[0] : active_idx[-1] + 1]
        active = active - np.mean(active)

        # 1. RMS Ses Şiddeti (dBFS)
        rms = float(np.sqrt(np.mean(active**2)) + 1e-9)
        rms_db = 20.0 * math.log10(rms)

        # 2. Sıfır Geçiş Oranı (ZCR)
        signs = np.signbit(active)
        zcr = float(np.mean(signs[1:] != signs[:-1])) if len(active) > 1 else 0.0

        # 3 & 4. Spektral Ağırlık Merkezi & Yüksek Bant Enerji Oranı (1500-6000 Hz / 100-1500 Hz)
        windowed = active * np.hanning(len(active))
        mag = np.abs(rfft(windowed))
        freqs = rfftfreq(len(active), d=1.0 / sample_rate)
        power = mag**2
        total_power = float(np.sum(power)) + 1e-12

        spectral_centroid_hz = float(np.sum(freqs * power) / total_power)

        low_mask = (freqs >= 100.0) & (freqs < 1500.0)
        high_mask = (freqs >= 1500.0) & (freqs <= 6000.0)
        low_energy = float(np.sum(power[low_mask])) + 1e-12
        high_energy = float(np.sum(power[high_mask]))
        high_band_ratio = float(min(3.0, high_energy / low_energy))

        # 5. Otokorelasyon ile Temel Frekans F0 (80-550 Hz)
        pitch_hz = self._estimate_pitch(active, sample_rate)

        # 6. Saniye Başına Enerji Patlama Hızı (Onset Rate)
        onset_rate = self._estimate_onset_rate(active, sample_rate)

        # Literatür tabanlı ağırlıklı panik indeksi
        # Bağırma/panik: yüksek dBFS (> -18), tiz perde (> 220 Hz), yukarı kaymış centroid (> 1350 Hz),
        # artan yüksek bant enerjisi (> 0.35), hızlı hece patlaması (> 3.5 Hz).
        z_loud = (rms_db + 20.0) / 7.5
        z_pitch = (pitch_hz - 205.0) / 75.0 if pitch_hz > 0 else -0.6
        z_cent = (spectral_centroid_hz - 1250.0) / 480.0
        z_hbr = (high_band_ratio - 0.32) / 0.25
        z_zcr = (zcr - 0.11) / 0.06
        z_onset = (onset_rate - 3.8) / 2.2

        logit = (
            1.15 * z_loud
            + 0.90 * z_pitch
            + 0.95 * z_cent
            + 0.85 * z_hbr
            + 0.45 * z_zcr
            + 0.40 * z_onset
            - 0.35
        )
        panic_score = float(_sigmoid(logit))

        is_panic = panic_score >= self.threshold
        if is_panic:
            label = "PANİK / TEHLİKE"
        elif panic_score >= 0.45:
            label = "Gergin / Yüksek Ton"
        else:
            label = "Sakin"

        return PanicAnalysis(
            panic_score=round(panic_score, 4),
            label=label,
            is_panic=is_panic,
            rms_db=round(rms_db, 2),
            pitch_hz=round(pitch_hz, 1),
            spectral_centroid_hz=round(spectral_centroid_hz, 1),
            zcr=round(zcr, 4),
            high_band_ratio=round(high_band_ratio, 3),
            onset_rate=round(onset_rate, 2),
        )

    @staticmethod
    def _estimate_pitch(signal_arr: np.ndarray, sample_rate: int) -> float:
        seg_len = min(len(signal_arr), int(0.08 * sample_rate))
        if seg_len < 320:
            return 0.0

        # En yüksek enerjili 80ms bölgeden F0 ölç
        step = max(160, seg_len // 2)
        best_seg = signal_arr[:seg_len]
        best_e = -1.0
        for s in range(0, len(signal_arr) - seg_len + 1, step):
            chunk = signal_arr[s : s + seg_len]
            e = float(np.sum(chunk**2))
            if e > best_e:
                best_e = e
                best_seg = chunk

        best_seg = best_seg * np.hanning(len(best_seg))
        ac = np.correlate(best_seg, best_seg, mode="full")[len(best_seg) - 1 :]
        if ac[0] <= 1e-9:
            return 0.0

        min_lag = max(1, int(sample_rate / 550.0))
        max_lag = min(len(ac) - 1, int(sample_rate / 80.0))
        if max_lag <= min_lag:
            return 0.0

        sub = ac[min_lag : max_lag + 1]
        peak_idx = int(np.argmax(sub)) + min_lag
        if ac[peak_idx] < 0.22 * ac[0]:
            return 0.0
        return float(sample_rate / peak_idx)

    @staticmethod
    def _estimate_onset_rate(signal_arr: np.ndarray, sample_rate: int) -> float:
        hop = int(0.02 * sample_rate)
        if len(signal_arr) < hop * 3:
            return 0.0
        n_frames = len(signal_arr) // hop
        frames = signal_arr[: n_frames * hop].reshape(n_frames, hop)
        env = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
        diff = np.maximum(0.0, np.diff(env))
        thresh = max(0.02, float(np.mean(env) * 0.45))
        peaks = int(np.sum(diff > thresh))
        duration_sec = max(0.2, len(signal_arr) / sample_rate)
        return float(peaks / duration_sec)
