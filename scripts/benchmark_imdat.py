"""
İMDAT v3.0 Deneysel Değerlendirme (FAR / FRR / SNR Dayanıklılığı / Gecikme / SER) Betiği
------------------------------------------------------------------------------------
Ayrılmış (held-out) test veri seti (data/eval_dataset.npz) ve models/imdat.onnx üzerinde:
  1. Farklı güven eşiklerinde FAR (%), FRR (%), Precision (%), Recall (%), F1 (%) ve FA/saat,
  2. Farklı gürültü seviyelerinde (Temiz, 15 dB, 10 dB, 5 dB, 0 dB SNR) performans,
  3. Bileşen bazlı CPU gecikmeleri (Silero VAD, imdat.onnx, SER Panik, Vosk STT, Niyet Motoru),
  4. SER Panik ayrıştırma testi (sakin vs panik/bağırma ses sinyalleri)
ölçümlerini gerçekleştirir ve benchmarks/results.json dosyasına kaydeder.
"""

import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import onnxruntime as ort

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from openwakeword.model import Model as OWWModel
from openwakeword.vad import VAD

from imdat_assistant.config import BENCHMARKS_DIR, BENCHMARK_RESULTS_PATH, IMDAT_ONNX_PATH
from imdat_assistant.intent_engine import HybridIntentEngine
from imdat_assistant.panic_detector import PanicDetector
from imdat_assistant.stt_engine import LocalTurkishSTT

EVAL_DATA_PATH = os.path.join(ROOT_DIR, "data", "eval_dataset.npz")


def compute_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float, clip_duration_sec: float = 2.40) -> Dict[str, float]:
    y_pred = (scores >= threshold).astype(np.int32)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    total_pos = max(1, tp + fn)
    total_neg = max(1, fp + tn)

    far = (fp / total_neg) * 100.0
    frr = (fn / total_pos) * 100.0
    recall = (tp / total_pos) * 100.0
    precision = (tp / max(1, tp + fp)) * 100.0 if (tp + fp) > 0 else 100.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    neg_hours = (total_neg * clip_duration_sec) / 3600.0
    fa_per_hour = fp / max(1e-6, neg_hours)

    return {
        "threshold": round(threshold, 2),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "far_pct": round(far, 2),
        "frr_pct": round(frr, 2),
        "precision_pct": round(precision, 2),
        "recall_pct": round(recall, 2),
        "f1_pct": round(f1, 2),
        "fa_per_hour": round(fa_per_hour, 2),
    }


def measure_latency_ms(fn, runs: int = 30) -> Dict[str, float]:
    # Isınma
    for _ in range(3):
        fn()
    times: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


def streaming_clip_scores(oww: OWWModel, raw_clips: np.ndarray, min_consec: int = 2) -> np.ndarray:
    """
    Gerçek openWakeWord akış modunu (1280 örnek / 80ms çerçeve) tüm klipler üzerinde
    simüle eder; her klip için `min_consec` ardışık karede ulaşılan en yüksek eşiği döndürür.
    """
    clip_scores = np.zeros(len(raw_clips), dtype=np.float32)
    for idx, clip in enumerate(raw_clips):
        oww.reset()
        frame_preds = []
        for i in range(0, len(clip) - 1280 + 1, 1280):
            pred = oww.predict(clip[i : i + 1280])
            frame_preds.append(float(pred.get("imdat", 0.0)))
        if len(frame_preds) >= min_consec:
            # 2 ardışık karenin minimumu = 2 ardışık karede de aşılan en büyük eşik
            pair_mins = [min(frame_preds[j], frame_preds[j + 1]) for j in range(len(frame_preds) - 1)]
            clip_scores[idx] = float(max(pair_mins))
        elif frame_preds:
            clip_scores[idx] = float(max(frame_preds))
    return clip_scores


def main() -> None:
    if not os.path.exists(EVAL_DATA_PATH):
        raise FileNotFoundError(f"Eval verisi bulunamadı: {EVAL_DATA_PATH}. Önce scripts/train_imdat_onnx.py çalıştırın.")
    if not os.path.exists(IMDAT_ONNX_PATH):
        raise FileNotFoundError(f"ONNX modeli bulunamadı: {IMDAT_ONNX_PATH}")

    data = np.load(EVAL_DATA_PATH)
    X_eval = data["X_eval"].astype(np.float32)
    y_eval = data["y_eval"].astype(np.int32)
    snr_eval = data["snr_eval"].astype(np.int32)
    raw_clips = data["raw_eval_clips"]

    sess = ort.InferenceSession(IMDAT_ONNX_PATH, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    oww = OWWModel(wakeword_models=[IMDAT_ONNX_PATH], inference_framework="onnx")
    scores = streaming_clip_scores(oww, raw_clips, min_consec=2)

    # 1. Eşik Tarama Tablosu (0.1 - 0.9)
    thresholds = [round(0.1 * i, 1) for i in range(1, 10)]
    threshold_sweep = [compute_metrics(y_eval, scores, thr) for thr in thresholds]

    # 2. SNR Seviyelerine Göre Performans (Varsayılan Eşik = 0.50)
    snr_labels = {99: "Temiz (Clean)", 15: "15 dB SNR", 10: "10 dB SNR", 5: "5 dB SNR", 0: "0 dB SNR"}
    snr_breakdown: List[Dict[str, Any]] = []
    for snr_val, snr_name in snr_labels.items():
        mask = snr_eval == snr_val
        if np.sum(mask) == 0:
            continue
        m = compute_metrics(y_eval[mask], scores[mask], threshold=0.50)
        m["snr_label"] = snr_name
        m["snr_db"] = snr_val
        m["n_samples"] = int(np.sum(mask))
        snr_breakdown.append(m)

    # 3. Bileşen Gecikme Ölçümleri
    vad = VAD()
    vad_chunk = np.zeros(1280, dtype=np.int16)
    single_emb = X_eval[:1]
    panic_det = PanicDetector()
    pos_clip = raw_clips[int(np.where(y_eval == 1)[0][0])]

    stt = LocalTurkishSTT()
    intent_eng = HybridIntentEngine()
    intent_eng.load_or_train()

    latencies: Dict[str, Dict[str, float]] = {
        "silero_vad_80ms": measure_latency_ms(lambda: vad(vad_chunk), runs=50),
        "imdat_onnx_infer": measure_latency_ms(lambda: sess.run(None, {input_name: single_emb}), runs=60),
        "panic_ser_2_4s": measure_latency_ms(lambda: panic_det.analyze_pcm(pos_clip, 16000), runs=40),
        "intent_hybrid_predict": measure_latency_ms(lambda: intent_eng.predict("Acil durum lütfen yardım et"), runs=20),
    }
    if stt.is_vosk_ready():
        pcm_15s = pos_clip[:24000].tobytes()
        latencies["vosk_stt_1_5s"] = measure_latency_ms(lambda: stt.transcribe_pcm(pcm_15s, engine_mode="vosk"), runs=10)

    # 4. SER Sakin vs Panik Ayrıştırma Benchmarkı
    rng = np.random.default_rng(7)
    t = np.arange(16000, dtype=np.float32) / 16000.0
    calm_scores = []
    panic_scores = []
    for k in range(10):
        # Sakin sinyal: düşük-orta seviye, düşük F0 (125-155 Hz), düşük harmonik
        f_calm = 125.0 + k * 3.0
        calm_sig = 0.06 * np.sin(2 * np.pi * f_calm * t) + 0.015 * np.sin(2 * np.pi * 2 * f_calm * t)
        calm_pcm = np.clip(calm_sig * 32767.0, -32768, 32767).astype(np.int16)
        calm_scores.append(panic_det.analyze_pcm(calm_pcm, 16000).panic_score)

        # Panik/bağırma sinyali: yüksek ses (-7 dBFS), tiz F0 (300-410 Hz), güçlü üst harmonikler & hece patlaması
        f_pan = 300.0 + k * 11.0
        mod = 0.55 + 0.45 * np.maximum(0.0, np.sin(2 * np.pi * 5.5 * t))
        panic_sig = mod * (
            0.30 * np.sin(2 * np.pi * f_pan * t)
            + 0.25 * np.sin(2 * np.pi * 5 * f_pan * t)
            + 0.20 * np.sin(2 * np.pi * 7 * f_pan * t)
            + 0.05 * rng.standard_normal(len(t)).astype(np.float32)
        )
        panic_pcm = np.clip(panic_sig * 32767.0, -32768, 32767).astype(np.int16)
        panic_scores.append(panic_det.analyze_pcm(panic_pcm, 16000).panic_score)

    ser_benchmark = {
        "calm_mean_score": round(float(np.mean(calm_scores)), 4),
        "panic_mean_score": round(float(np.mean(panic_scores)), 4),
        "separation_margin": round(float(np.mean(panic_scores) - np.mean(calm_scores)), 4),
    }

    results = {
        "dataset": {
            "total_eval_samples": int(len(y_eval)),
            "positive_samples": int(np.sum(y_eval == 1)),
            "negative_samples": int(np.sum(y_eval == 0)),
            "onnx_model_kb": round(os.path.getsize(IMDAT_ONNX_PATH) / 1024.0, 2),
        },
        "default_threshold_metrics": compute_metrics(y_eval, scores, threshold=0.50),
        "threshold_sweep": threshold_sweep,
        "snr_breakdown": snr_breakdown,
        "latencies_ms": latencies,
        "ser_benchmark": ser_benchmark,
    }

    os.makedirs(BENCHMARKS_DIR, exist_ok=True)
    with open(BENCHMARK_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("=== İMDAT v3.0 DENEYSEL BENCHMARK SONUÇLARI ===")
    print(f"Held-Out Veri: {results['dataset']['positive_samples']} pozitif / {results['dataset']['negative_samples']} negatif")
    print("\n--- Eşik Tarama (Threshold Sweep) ---")
    print("| Eşik | FAR (%) | FRR (%) | Precision (%) | Recall (%) | F1 (%) | FA/Saat |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for row in threshold_sweep:
        print(
            f"| {row['threshold']:.1f} | {row['far_pct']:.2f} | {row['frr_pct']:.2f} | "
            f"{row['precision_pct']:.2f} | {row['recall_pct']:.2f} | {row['f1_pct']:.2f} | {row['fa_per_hour']:.2f} |"
        )

    print("\n--- SNR Gürültü Dayanıklılığı (Eşik = 0.50) ---")
    print("| Koşul | Örnek | FAR (%) | FRR (%) | Recall (%) | F1 (%) |")
    print("|---|---:|---:|---:|---:|---:|")
    for row in snr_breakdown:
        print(
            f"| {row['snr_label']} | {row['n_samples']} | {row['far_pct']:.2f} | "
            f"{row['frr_pct']:.2f} | {row['recall_pct']:.2f} | {row['f1_pct']:.2f} |"
        )

    print("\n--- Bileşen Gecikmeleri (CPU) ---")
    for k, v in latencies.items():
        print(f"  - {k}: ortalama {v['mean_ms']} ms (p95: {v['p95_ms']} ms)")

    print("\n--- SER Panik Ayrıştırma ---")
    print(
        f"  Sakin Ort: {ser_benchmark['calm_mean_score']} | "
        f"Panik Ort: {ser_benchmark['panic_mean_score']} | "
        f"Ayrım Farkı: +{ser_benchmark['separation_margin']}"
    )
    print(f"\nKaydedildi -> {BENCHMARK_RESULTS_PATH}")


if __name__ == "__main__":
    main()
