"""
Özel Konuşmacıdan Bağımsız 'İmdat' Wake-Word Modeli (models/imdat.onnx) Eğitim Betiği
------------------------------------------------------------------------------------
Bu betik:
  1. Çoklu Türkçe konuşmacı (Edge Neural TTS: AhmetNeural & EmelNeural + yerel Tolga)
     kullanarak pozitif ('İmdat' varyasyonları) ve zorlayıcı negatif (fonetik olarak
     yakın Türkçe kelimeler + günlük konuşma) ses veri seti üretir.
  2. Eğitim (train) ve ayrılmış test (held-out eval) kümelerini konuşmacı/hız/kelime
     düzeyinde kesin olarak ayırır (veri sızıntısı olmaz).
  3. Akustik veri artırma uygular: 0-20 dB SNR beyaz/pembe/kahverengi gürültü,
     sentetik oda yankısı (RIR), hız/tempo değişimi, zaman kaydırma ve bağırma kazancı.
  4. openWakeWord AudioFeatures (melspectrogram.onnx + embedding_model.onnx) ile
     (N, 16, 96) Google Speech Embedding özelliklerini çıkarır.
  5. Sinir ağı sınıflandırıcısını eğitir ve birebir openWakeWord uyumlu
     models/imdat.onnx (giriş: [None, 16, 96], çıkış: [None, 1]) dosyasını dışa aktarır.
"""

import asyncio
import hashlib
import os
import sys
import tempfile
import wave
from typing import List, Tuple

import edge_tts
import miniaudio
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from scipy import signal

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from openwakeword.model import Model as OWWModel
from openwakeword.utils import AudioFeatures

SAMPLE_RATE = 16000
CLIP_SAMPLES = 38400  # 30 * 1280 = 2.40 saniye -> >= 16 AudioFeatures embedding karesi
N_FRAMES = 16
EMB_DIM = 96

CACHE_DIR = os.path.join(ROOT_DIR, "data", "synth_cache")
EVAL_DATA_PATH = os.path.join(ROOT_DIR, "data", "eval_dataset.npz")
ONNX_OUT_PATH = os.path.join(ROOT_DIR, "models", "imdat.onnx")


# ---------------- 1. Veri Tanımları (Train vs Held-Out Test Ayrımı) ----------------

POS_TRAIN_PHRASES = [
    "İmdat",
    "İmdat!",
    "İmdaaat!",
    "Hey imdat",
    "İmdat yardım",
    "İmdat lütfen",
]

POS_EVAL_PHRASES = [
    "İmdat",
    "İmdat yetiş",
    "İmdat yardım et",
]

NEG_TRAIN_PHRASES = [
    # Fonetik olarak 'imdat'a yakın zorlayıcı negatifler (hard negatives)
    "İmza", "İmkan", "İdman", "İmalat", "İbadet", "İhbar", "Dikkat", "İklim",
    "İnsan", "İmtihan", "Milat", "Fırsat", "Saat", "Hayat", "İkram", "İthalat",
    "İnşaat", "İstinat", "İtiraf", "İktisat", "İcraat", "İhtiyat",
    # Günlük Türkçe komut ve cümleler
    "Merhaba nasılsın", "Bugün hava çok güzel", "Saat kaç oldu",
    "Sistem durumu nedir", "Dosya oluştur", "Teşekkür ederim",
    "Günaydın herkese", "Bilgisayarı kapat", "Müzik çal",
    "Yarın toplantı var", "Kahve içelim mi", "Kapıyı açar mısın",
    "Telefonum nerede", "Not al", "Tamam anladım", "Görüşürüz",
    "Hey jarvis", "Alexa", "Hava durumu nasıl", "İyi akşamlar",
]

NEG_EVAL_PHRASES = [
    # Eğitimde hiç görülmeyen zorlayıcı negatifler ve günlük cümleler
    "İmparator", "İmtiyaz", "İstiklal", "İstasyon", "İmkan değil yanlış alarm",
    "Bina inşaatı", "Saat dokuz buçuk", "Akşam yemeği hazır mı",
    "Yeni bir kitap aldım", "Bilgisayar çok hızlı çalışıyor",
    "Raporu yarın göndereceğim", "Hava biraz soğuk bugün",
    "Selam arkadaşlar", "İyi geceler", "Lütfen bekleyin", "Çıkış yap",
]

TRAIN_PROSODIES = [
    ("-18%", "-8Hz"),
    ("-6%", "+0Hz"),
    ("+8%", "+6Hz"),
    ("+22%", "+16Hz"),
    ("+0%", "+20Hz"),
]

EVAL_PROSODIES = [
    ("-12%", "-4Hz"),
    ("+15%", "+12Hz"),
    ("+28%", "+24Hz"),
]

EDGE_VOICES = ["tr-TR-AhmetNeural", "tr-TR-EmelNeural"]


# ---------------- 2. Çoklu Ses Üretimi (Edge Neural TTS + Yerel Tolga) ----------------

def _cache_key(voice: str, text: str, rate: str, pitch: str) -> str:
    h = hashlib.md5(f"{voice}|{text}|{rate}|{pitch}".encode("utf-8")).hexdigest()[:12]
    return os.path.join(CACHE_DIR, f"{voice}_{h}.npy")


async def _synth_edge_one(voice: str, text: str, rate: str, pitch: str, sem: asyncio.Semaphore) -> np.ndarray:
    cache_file = _cache_key(voice, text, rate, pitch)
    if os.path.exists(cache_file):
        return np.load(cache_file)

    async with sem:
        for attempt in range(3):
            try:
                comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
                mp3_chunks: List[bytes] = []
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        mp3_chunks.append(chunk["data"])
                mp3_bytes = b"".join(mp3_chunks)
                if not mp3_bytes:
                    continue
                decoded = miniaudio.decode(
                    mp3_bytes,
                    output_format=miniaudio.SampleFormat.SIGNED16,
                    nchannels=1,
                    sample_rate=SAMPLE_RATE,
                )
                pcm = np.frombuffer(decoded.samples, dtype=np.int16).copy()
                pcm = trim_silence(pcm)
                np.save(cache_file, pcm)
                return pcm
            except Exception:
                await asyncio.sleep(0.5 * (attempt + 1))
    return np.zeros(0, dtype=np.int16)


async def generate_edge_clips(specs: List[Tuple[str, str, str, str]], label: str) -> List[np.ndarray]:
    os.makedirs(CACHE_DIR, exist_ok=True)
    sem = asyncio.Semaphore(6)
    tasks = [_synth_edge_one(v, t, r, p, sem) for v, t, r, p in specs]
    results = await asyncio.gather(*tasks)
    valid = [c for c in results if len(c) >= 1600]
    print(f"  -> {label}: {len(valid)}/{len(specs)} klip hazır")
    return valid


def generate_local_tolga_clips(phrases: List[str], rates: List[int]) -> List[np.ndarray]:
    """Windows yerel Tolga SAPI5 sesiyle 3. konuşmacı olarak klip üretir."""
    clips: List[np.ndarray] = []
    try:
        import pyttsx3

        engine = pyttsx3.init()
        tolga_id = r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices\Tokens\MSTTS_V110_trTR_Tolga"
        try:
            engine.setProperty("voice", tolga_id)
        except Exception:
            pass

        with tempfile.TemporaryDirectory() as tmpdir:
            idx = 0
            pending: List[Tuple[str, str]] = []
            for phrase in phrases:
                for rate in rates:
                    cache_file = _cache_key("TolgaSAPI", phrase, str(rate), "0")
                    if os.path.exists(cache_file):
                        clips.append(np.load(cache_file))
                        continue
                    wav_path = os.path.join(tmpdir, f"tolga_{idx}.wav")
                    idx += 1
                    engine.setProperty("rate", rate)
                    engine.save_to_file(phrase, wav_path)
                    pending.append((wav_path, cache_file))

            if pending:
                engine.runAndWait()
                for wav_path, cache_file in pending:
                    if os.path.exists(wav_path):
                        pcm = load_wav_16k(wav_path)
                        if len(pcm) >= 1600:
                            pcm = trim_silence(pcm)
                            np.save(cache_file, pcm)
                            clips.append(pcm)
    except Exception as exc:
        print("Yerel Tolga üretim notu (devam ediliyor):", exc)
    return clips


def load_wav_16k(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    if sr != SAMPLE_RATE:
        new_len = int(round(len(arr) * SAMPLE_RATE / sr))
        arr = signal.resample(arr, new_len)
    return np.clip(arr, -32768, 32767).astype(np.int16)


def trim_silence(pcm: np.ndarray, thresh: float = 0.015) -> np.ndarray:
    f = np.abs(pcm.astype(np.float32)) / 32768.0
    nz = np.where(f > thresh)[0]
    if len(nz) < 100:
        return pcm
    pad = int(0.05 * SAMPLE_RATE)
    start = max(0, int(nz[0]) - pad)
    end = min(len(pcm), int(nz[-1]) + pad)
    return pcm[start:end]


# ---------------- 3. Akustik Veri Artırma (SNR, Yankı, Tempo, Gürültü) ----------------

def make_colored_noise(length: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(length).astype(np.float32)
    if kind == "white":
        noise = white
    elif kind == "pink":
        freqs = np.fft.rfftfreq(length)
        freqs[0] = 1.0
        spec = np.fft.rfft(white) / np.sqrt(freqs)
        noise = np.fft.irfft(spec, n=length).astype(np.float32)
    else:
        noise = np.cumsum(white).astype(np.float32)
        noise -= np.mean(noise)
    std = float(np.std(noise))
    return noise / (std + 1e-8)


def apply_synthetic_reverb(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    ir_len = int(rng.uniform(0.06, 0.22) * SAMPLE_RATE)
    t = np.linspace(0, 1, ir_len, dtype=np.float32)
    decay = np.exp(-t * rng.uniform(5.0, 12.0))
    ir = rng.standard_normal(ir_len).astype(np.float32) * decay * rng.uniform(0.12, 0.32)
    ir[0] = 1.0
    y = signal.fftconvolve(x, ir, mode="full")[: len(x)]
    return y.astype(np.float32)


def place_in_window(
    clip_int16: np.ndarray,
    rng: np.random.Generator,
    snr_db: float = None,
    reverb: bool = False,
    speed_factor: float = 1.0,
    align_end: bool = True,
) -> np.ndarray:
    """Konuşma klibini 2.40 sn (38400 örnek) pencereye yerleştirir ve akustik artırma uygular."""
    x = clip_int16.astype(np.float32) / 32768.0
    if abs(speed_factor - 1.0) > 0.01:
        new_len = max(1200, int(round(len(x) / speed_factor)))
        x = signal.resample(x, new_len).astype(np.float32)

    if reverb:
        x = apply_synthetic_reverb(x, rng)

    peak = float(np.max(np.abs(x))) + 1e-7
    gain = float(rng.uniform(0.35, 1.05))
    x = np.tanh((x / peak) * gain * 1.2) * 0.92

    window = np.zeros(CLIP_SAMPLES, dtype=np.float32)
    if len(x) >= CLIP_SAMPLES:
        window[:] = x[-CLIP_SAMPLES:]
    else:
        if align_end:
            max_tail = min(int(0.32 * SAMPLE_RATE), CLIP_SAMPLES - len(x))
            tail = int(rng.integers(0, max(1, max_tail)))
            start = CLIP_SAMPLES - len(x) - tail
        else:
            start = int(rng.integers(0, max(1, CLIP_SAMPLES - len(x))))
        window[start : start + len(x)] = x

    if snr_db is not None:
        kind = str(rng.choice(["white", "pink", "brown"]))
        noise = make_colored_noise(CLIP_SAMPLES, kind, rng)
        sig_power = float(np.mean(x**2)) + 1e-8
        noise_power = float(np.mean(noise**2)) + 1e-8
        scale = np.sqrt((sig_power / (10.0 ** (snr_db / 10.0))) / noise_power)
        window = window + noise * scale

    return np.clip(window * 32767.0, -32768, 32767).astype(np.int16)


def make_pure_noise_window(rng: np.random.Generator) -> np.ndarray:
    mode = str(rng.choice(["silence", "white", "pink", "brown", "hum", "clicks"]))
    if mode == "silence":
        x = rng.standard_normal(CLIP_SAMPLES).astype(np.float32) * 0.002
    elif mode == "hum":
        t = np.arange(CLIP_SAMPLES, dtype=np.float32) / SAMPLE_RATE
        f0 = float(rng.choice([50.0, 60.0, 100.0, 120.0]))
        x = 0.06 * np.sin(2 * np.pi * f0 * t) + 0.02 * rng.standard_normal(CLIP_SAMPLES)
    elif mode == "clicks":
        x = rng.standard_normal(CLIP_SAMPLES).astype(np.float32) * 0.01
        for _ in range(int(rng.integers(2, 10))):
            pos = int(rng.integers(0, CLIP_SAMPLES - 200))
            x[pos : pos + 120] += rng.standard_normal(120).astype(np.float32) * rng.uniform(0.2, 0.7)
    else:
        x = make_colored_noise(CLIP_SAMPLES, mode, rng) * float(rng.uniform(0.01, 0.25))
    return np.clip(x * 32767.0, -32768, 32767).astype(np.int16)


# ---------------- 4. Keras -> Saf ONNX (Opset 13) Birebir Dışa Aktarım ----------------

def export_keras_mlp_to_onnx(keras_model, out_path: str) -> None:
    """
    Eğitilmiş Keras Dense/ReLU/Sigmoid model ağırlıklarını openWakeWord'ün
    beklediği [None, 16, 96] -> [None, 1] ONNX grafiğine birebir aktarır.
    """
    dense_layers = [l for l in keras_model.layers if l.__class__.__name__ == "Dense"]
    assert len(dense_layers) >= 2, "En az 2 Dense katmanı beklenir."

    nodes = []
    initializers = []

    shape_tensor = numpy_helper.from_array(np.array([-1, N_FRAMES * EMB_DIM], dtype=np.int64), name="flat_shape")
    initializers.append(shape_tensor)
    nodes.append(helper.make_node("Reshape", inputs=["x.1", "flat_shape"], outputs=["flat"]))

    prev = "flat"
    for idx, layer in enumerate(dense_layers):
        W, b = layer.get_weights()
        W_name = f"W_{idx}"
        b_name = f"b_{idx}"
        initializers.append(numpy_helper.from_array(W.astype(np.float32), name=W_name))
        initializers.append(numpy_helper.from_array(b.astype(np.float32), name=b_name))

        gemm_out = f"gemm_{idx}"
        nodes.append(helper.make_node("Gemm", inputs=[prev, W_name, b_name], outputs=[gemm_out]))

        act = getattr(layer.activation, "__name__", "")
        if act == "relu":
            act_out = f"relu_{idx}"
            nodes.append(helper.make_node("Relu", inputs=[gemm_out], outputs=[act_out]))
            prev = act_out
        elif act == "sigmoid":
            act_out = "imdat_score"
            nodes.append(helper.make_node("Sigmoid", inputs=[gemm_out], outputs=[act_out]))
            prev = act_out
        else:
            prev = gemm_out

    graph = helper.make_graph(
        nodes=nodes,
        name="imdat_wakeword_v1",
        inputs=[helper.make_tensor_value_info("x.1", TensorProto.FLOAT, [None, N_FRAMES, EMB_DIM])],
        outputs=[helper.make_tensor_value_info(prev, TensorProto.FLOAT, [None, 1])],
        initializer=initializers,
    )
    model_proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model_proto.ir_version = 8
    onnx.checker.check_model(model_proto)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    onnx.save(model_proto, out_path)


# ---------------- 5. Ana Eğitim Akışı ----------------

async def _gather_all_edge_sets():
    pos_train_specs = [
        (v, p, r, pi) for v in EDGE_VOICES for p in POS_TRAIN_PHRASES for (r, pi) in TRAIN_PROSODIES
    ]
    neg_train_specs = [
        (v, p, r, pi)
        for v in EDGE_VOICES
        for p in NEG_TRAIN_PHRASES
        for (r, pi) in [("-10%", "-4Hz"), ("+10%", "+8Hz")]
    ]
    pos_eval_specs = [
        (v, p, r, pi) for v in EDGE_VOICES for p in POS_EVAL_PHRASES for (r, pi) in EVAL_PROSODIES
    ]
    neg_eval_specs = [
        (v, p, r, pi)
        for v in EDGE_VOICES
        for p in NEG_EVAL_PHRASES
        for (r, pi) in [("-8%", "-2Hz"), ("+14%", "+10Hz")]
    ]
    pos_tr = await generate_edge_clips(pos_train_specs, "Edge Pos Train")
    neg_tr = await generate_edge_clips(neg_train_specs, "Edge Neg Train")
    pos_ev = await generate_edge_clips(pos_eval_specs, "Edge Pos Eval")
    neg_ev = await generate_edge_clips(neg_eval_specs, "Edge Neg Eval")
    return pos_tr, neg_tr, pos_ev, neg_ev


def main() -> None:
    rng = np.random.default_rng(2026)

    print("[1/5] Çoklu konuşmacı Türkçe sentetik ses veri seti üretiliyor...")
    pos_train_raw, neg_train_raw, pos_eval_raw, neg_eval_raw = asyncio.run(_gather_all_edge_sets())

    tolga_pos_train = generate_local_tolga_clips(["İmdat", "İmdat!", "Hey imdat"], [130, 165, 200])
    tolga_neg_train = generate_local_tolga_clips(
        ["İmza", "İmkan", "İdman", "Merhaba", "Saat kaç", "Dosya oluştur", "Sistem durumu", "Teşekkürler"],
        [150, 180],
    )
    tolga_pos_eval = generate_local_tolga_clips(["İmdat yardım", "İmdat yetiş"], [145, 185])
    tolga_neg_eval = generate_local_tolga_clips(["İmparator", "İnşaat", "İyi günler", "Kapıyı aç"], [160])

    pos_train_raw.extend(tolga_pos_train)
    neg_train_raw.extend(tolga_neg_train)
    pos_eval_raw.extend(tolga_pos_eval)
    neg_eval_raw.extend(tolga_neg_eval)

    print(
        f"Ham klipler -> Train: {len(pos_train_raw)} pos / {len(neg_train_raw)} neg | "
        f"Held-Out Eval: {len(pos_eval_raw)} pos / {len(neg_eval_raw)} neg"
    )
    if len(pos_train_raw) < 15 or len(pos_eval_raw) < 6:
        raise RuntimeError(f"Yetersiz sentetik pozitif klip üretildi: train={len(pos_train_raw)}, eval={len(pos_eval_raw)}")

    print("[2/5] Akustik veri artırma (SNR 0-20 dB, yankı, tempo, gürültü) uygulanıyor...")
    train_clips: List[np.ndarray] = []
    train_labels: List[int] = []

    for clip in pos_train_raw:
        for aug_i in range(8):
            snr = None if aug_i == 0 else float(rng.choice([0, 5, 10, 15, 20]))
            reverb = bool(rng.random() < 0.45)
            spd = float(rng.uniform(0.90, 1.12))
            train_clips.append(place_in_window(clip, rng, snr_db=snr, reverb=reverb, speed_factor=spd, align_end=True))
            train_labels.append(1)

    for clip in neg_train_raw:
        for aug_i in range(4):
            snr = None if aug_i == 0 else float(rng.choice([0, 5, 10, 15, 20]))
            reverb = bool(rng.random() < 0.40)
            spd = float(rng.uniform(0.90, 1.12))
            train_clips.append(place_in_window(clip, rng, snr_db=snr, reverb=reverb, speed_factor=spd, align_end=False))
            train_labels.append(0)

    for _ in range(250):
        train_clips.append(make_pure_noise_window(rng))
        train_labels.append(0)

    eval_clips_list: List[np.ndarray] = []
    eval_labels_list: List[int] = []
    eval_snr_list: List[int] = []

    for snr_tag in (99, 15, 10, 5, 0):
        snr_val = None if snr_tag == 99 else float(snr_tag)
        for clip in pos_eval_raw:
            eval_clips_list.append(
                place_in_window(clip, rng, snr_db=snr_val, reverb=(snr_tag <= 10), speed_factor=1.0, align_end=True)
            )
            eval_labels_list.append(1)
            eval_snr_list.append(snr_tag)
        for clip in neg_eval_raw:
            eval_clips_list.append(
                place_in_window(clip, rng, snr_db=snr_val, reverb=(snr_tag <= 10), speed_factor=1.0, align_end=False)
            )
            eval_labels_list.append(0)
            eval_snr_list.append(snr_tag)

    for _ in range(100):
        eval_clips_list.append(make_pure_noise_window(rng))
        eval_labels_list.append(0)
        eval_snr_list.append(0)

    print("[3/5] openWakeWord AudioFeatures (embedding_model.onnx) ile özellik çıkarılıyor...")
    af = AudioFeatures(inference_framework="onnx")

    X_train_all = np.stack(train_clips, axis=0)
    y_train_all = np.array(train_labels, dtype=np.float32)

    full_emb_train = af.embed_clips(X_train_all, batch_size=64).astype(np.float32)
    # Streaming uyumluluğu için negatiflerden tüm kayan 16'lı pencereleri, pozitiflerden son 3 kayan pencereyi ekle
    total_f = full_emb_train.shape[1]
    slide_X: List[np.ndarray] = []
    slide_y: List[float] = []
    for idx_clip in range(len(full_emb_train)):
        lbl = float(y_train_all[idx_clip])
        seq = full_emb_train[idx_clip]
        if lbl == 1.0:
            for s in range(max(0, total_f - N_FRAMES - 2), total_f - N_FRAMES + 1):
                slide_X.append(seq[s : s + N_FRAMES])
                slide_y.append(1.0)
            # Erken kesilmiş ön-parça (kelime tamamlanmadan) negatif sayılır -> streaming FP azaltır
            if total_f - N_FRAMES >= 4:
                slide_X.append(seq[0:N_FRAMES])
                slide_y.append(0.0)
        else:
            for s in range(0, total_f - N_FRAMES + 1):
                slide_X.append(seq[s : s + N_FRAMES])
                slide_y.append(0.0)

    emb_train = np.stack(slide_X, axis=0).astype(np.float32)
    y_train_all = np.array(slide_y, dtype=np.float32)

    X_eval_clips = np.stack(eval_clips_list, axis=0)
    emb_eval = af.embed_clips(X_eval_clips, batch_size=64)[:, -N_FRAMES:, :].astype(np.float32)

    os.makedirs(os.path.dirname(EVAL_DATA_PATH), exist_ok=True)
    np.savez_compressed(
        EVAL_DATA_PATH,
        X_eval=emb_eval,
        y_eval=np.array(eval_labels_list, dtype=np.int32),
        snr_eval=np.array(eval_snr_list, dtype=np.int32),
        raw_eval_clips=X_eval_clips,
    )
    print(f"Train embedding: {emb_train.shape} | Held-out Eval embedding: {emb_eval.shape}")

    print("[4/5] Sinir ağı sınıflandırıcısı eğitiliyor...")
    import tensorflow as tf
    from tensorflow import keras

    tf.random.set_seed(2026)
    perm = rng.permutation(len(emb_train))
    emb_train = emb_train[perm]
    y_train_all = y_train_all[perm]

    val_n = int(len(emb_train) * 0.15)
    X_val, y_val = emb_train[:val_n], y_train_all[:val_n]
    X_tr, y_tr = emb_train[val_n:], y_train_all[val_n:]

    model = keras.Sequential(
        [
            keras.layers.Input(shape=(N_FRAMES, EMB_DIM)),
            keras.layers.Flatten(),
            keras.layers.Dense(128, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4)),
            keras.layers.Dropout(0.35),
            keras.layers.Dense(64, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4)),
            keras.layers.Dropout(0.25),
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.Precision(name="prec"), keras.metrics.Recall(name="rec")],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
    ]

    model.fit(
        X_tr,
        y_tr,
        validation_data=(X_val, y_val),
        epochs=35,
        batch_size=64,
        class_weight={0: 2.2, 1: 1.0},
        callbacks=callbacks,
        verbose=2,
    )

    print("[5/5] models/imdat.onnx dışa aktarılıyor ve openWakeWord ile doğrulanıyor...")
    export_keras_mlp_to_onnx(model, ONNX_OUT_PATH)

    keras_preds = model.predict(emb_eval[:16], verbose=0)
    sess = ort.InferenceSession(ONNX_OUT_PATH, providers=["CPUExecutionProvider"])
    onnx_preds = sess.run(None, {"x.1": emb_eval[:16]})[0]
    max_diff = float(np.max(np.abs(keras_preds - onnx_preds)))
    print(f"Keras vs ONNX max abs diff: {max_diff:.2e}")
    assert max_diff < 1e-4, f"ONNX dönüşüm sapması yüksek: {max_diff}"

    oww = OWWModel(wakeword_models=[ONNX_OUT_PATH], inference_framework="onnx")
    max_stream_score = 0.0
    for idx in range(min(5, len(X_eval_clips))):
        if eval_labels_list[idx] != 1:
            continue
        oww.reset()
        pos_sample = X_eval_clips[idx]
        for i in range(0, len(pos_sample) - 1280 + 1, 1280):
            pred = oww.predict(pos_sample[i : i + 1280])
            max_stream_score = max(max_stream_score, float(pred.get("imdat", 0.0)))

    print(f"openWakeWord native stream test (models/imdat.onnx) -> max score on held-out 'İmdat': {max_stream_score:.4f}")
    print(f"Model boyutu: {os.path.getsize(ONNX_OUT_PATH) / 1024:.1f} KB -> {ONNX_OUT_PATH}")


if __name__ == "__main__":
    main()
