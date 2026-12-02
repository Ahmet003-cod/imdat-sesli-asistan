"""
İmdat Asistanı için merkezi yapılandırma ve sabitler.
"""

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List


def resolve_project_root() -> str:
    """Proje kök dizinini bulur (intents.json / imdat_model.keras konumu)."""
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(pkg_dir)
    if os.path.exists(os.path.join(root_dir, "intents.json")):
        return root_dir
    files_dir = os.path.join(root_dir, "files")
    if os.path.exists(os.path.join(files_dir, "intents.json")):
        return files_dir
    return root_dir


PROJECT_ROOT = resolve_project_root()
INTENTS_PATH = os.path.join(PROJECT_ROOT, "intents.json")
MODEL_BASE_PATH = os.path.join(PROJECT_ROOT, "imdat_model")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
VOSK_MODEL_DIR = os.path.join(MODELS_DIR, "vosk-model-small-tr-0.3")
IMDAT_ONNX_PATH = os.path.join(MODELS_DIR, "imdat.onnx")
VOICE_PROFILE_PATH = os.path.join(MODELS_DIR, "imdat_voice_profile.npz")
SOS_DIR = os.path.join(PROJECT_ROOT, "sos_kayitlari")
NOTES_DIR = os.path.join(PROJECT_ROOT, "notlar")
BENCHMARKS_DIR = os.path.join(PROJECT_ROOT, "benchmarks")
BENCHMARK_RESULTS_PATH = os.path.join(BENCHMARKS_DIR, "results.json")
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config.json")

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1280  # 80 ms @ 16 kHz (openWakeWord standart pencere boyutu)
RING_BUFFER_SECONDS = 5
RING_BUFFER_CHUNKS = int((SAMPLE_RATE * RING_BUFFER_SECONDS) / CHUNK_SAMPLES)  # ~62 chunk

WAKE_WORDS: List[str] = [
    "imdat",
    "hey imdat",
    "imdat dinle",
    "imdat yardım",
    "yardım et",
    "yardım",
    "eyvah",
    "insan",
    "hey jarvis",
]

STOP_WORDS: List[str] = [
    "stop",
    "dur",
    "kapat",
    "çıkış",
    "çık",
    "kapan",
    "güle güle",
    "baybay",
    "sonlandır",
]

AVATAR_THEMES: Dict[str, Dict[str, str]] = {
    "idle": {"aura": "#0284c7", "glow": "#38bdf8", "iris": "#38bdf8", "label": "Hazır"},
    "listening": {"aura": "#059669", "glow": "#10b981", "iris": "#34d399", "label": "Dinliyor"},
    "sos": {"aura": "#be123c", "glow": "#f43f5e", "iris": "#fb7185", "label": "ACİL İMDAT"},
    "thinking": {"aura": "#7c3aed", "glow": "#c084fc", "iris": "#a855f7", "label": "Düşünüyor"},
    "speaking": {"aura": "#d97706", "glow": "#fbbf24", "iris": "#f59e0b", "label": "Konuşuyor"},
    "calibrating": {"aura": "#0891b2", "glow": "#22d3ee", "iris": "#06b6d4", "label": "Ses Öğreniyor"},
}


@dataclass
class AppConfig:
    """Kullanıcı tarafından config.json üzerinden özelleştirilebilen ayarlar."""

    vad_threshold: float = 0.40
    oww_threshold: float = 0.50
    voiceprint_threshold: float = 0.80
    intent_confidence_threshold: float = 0.42
    tts_rate: int = 160
    emergency_contact_note: str = "Acil Çağrı: 112 (Sağlık / Polis / İtfaiye)"
    emergency_contact_name: str = "Acil Durum Kişisi"
    wake_mode: str = "hybrid"  # 'hybrid', 'openwakeword', 'stt'
    stt_engine: str = "vosk"   # 'vosk', 'auto', 'google'
    panic_threshold: float = 0.68
    auto_sos_on_panic: bool = True
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_from_number: str = ""
    twilio_to_number: str = ""
    webhook_url: str = ""
    custom_models: List[str] = field(default_factory=lambda: ["hey_jarvis", "alexa", "hey_mycroft"])


def load_config(config_path: str = CONFIG_PATH) -> AppConfig:
    """config.json varsa okur, yoksa varsayılan ayarları döndürür."""
    cfg = AppConfig()
    if os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for key, val in data.items():
                if hasattr(cfg, key):
                    setattr(cfg, key, val)
        except Exception:
            pass
    return cfg


def save_config(cfg: AppConfig, config_path: str = CONFIG_PATH) -> None:
    """Kullanıcı ayarlarını güvenli biçimde config.json dosyasına yazar."""
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)


def ensure_runtime_dirs() -> None:
    """Çalışma zamanı klasörlerini (notlar, sos_kayitlari, models, benchmarks) oluşturur."""
    for d in (MODELS_DIR, SOS_DIR, NOTES_DIR, BENCHMARKS_DIR):
        os.makedirs(d, exist_ok=True)
