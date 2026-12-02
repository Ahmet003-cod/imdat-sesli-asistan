"""
Türkçe Duyarlı Hibrit Niyet (Keras NeuralIntents + Bulanık Türkçe Eşleştirme)
ve Yerleşik Beceri (SOS, Sistem Teşhisi, Zaman, Not/Dosya) Motoru.
"""

import ctypes
import datetime
import difflib
import json
import os
import random
import re
import shutil
import socket
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import nltk
import numpy as np
from neuralintents import GenericAssistant

from imdat_assistant.alert_service import EmergencyAlertService, fetch_approximate_location
from imdat_assistant.config import INTENTS_PATH, MODEL_BASE_PATH, NOTES_DIR, SOS_DIR
from imdat_assistant.panic_detector import PanicAnalysis

TURKISH_DAYS = [
    "Pazartesi",
    "Salı",
    "Çarşamba",
    "Perşembe",
    "Cuma",
    "Cumartesi",
    "Pazar",
]

TURKISH_MONTHS = [
    "",
    "Ocak",
    "Şubat",
    "Mart",
    "Nisan",
    "Mayıs",
    "Haziran",
    "Temmuz",
    "Ağustos",
    "Eylül",
    "Ekim",
    "Kasım",
    "Aralık",
]

ASCII_MAP = str.maketrans("çğıöşü", "cgiosu")


def normalize_turkish(text: str) -> str:
    """Türkçe büyük/küçük harf kurallarına göre metni temizler ve noktalama işaretlerini kaldırır."""
    lowered = text.replace("İ", "i").replace("I", "ı").lower().strip()
    cleaned = re.sub(r"[^\w\sçğıöşü]", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


def fold_ascii(text: str) -> str:
    """Türkçe karakterleri ASCII karşılıklarına dönüştürür (ekstra tolerans için)."""
    return normalize_turkish(text).translate(ASCII_MAP)


@dataclass
class IntentResult:
    """Niyet sınıflandırma ve aksiyon yürütme sonucu."""

    tag: str
    response: str
    confidence: float
    source: str  # 'hybrid', 'skill', 'fallback'
    action_triggered: Optional[str] = None


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_system_diagnostics() -> Dict[str, Any]:
    """Windows/Linux RAM, disk ve internet bağlantı durumunu hafif ve güvenli şekilde okur."""
    ram_total_gb = 0.0
    ram_used_pct = 0
    if os.name == "nt":
        mem = _MemoryStatusEx()
        mem.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            ram_total_gb = round(mem.ullTotalPhys / (1024**3), 1)
            ram_used_pct = int(mem.dwMemoryLoad)
        disk_path = os.path.splitdrive(os.path.abspath(__file__))[0] + "\\"
    else:
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as mf:
                info = {}
                for line in mf:
                    parts = line.split(":")
                    if len(parts) == 2:
                        info[parts[0].strip()] = int(parts[1].strip().split()[0])
                total_kb = info.get("MemTotal", 0)
                avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
                if total_kb > 0:
                    ram_total_gb = round(total_kb / (1024**2), 1)
                    ram_used_pct = int(round(((total_kb - avail_kb) / total_kb) * 100))
        except Exception:
            pass
        disk_path = "/"

    usage = shutil.disk_usage(disk_path)
    disk_free_gb = round(usage.free / (1024**3), 1)
    disk_total_gb = round(usage.total / (1024**3), 1)

    online = False
    try:
        with socket.create_connection(("8.8.8.8", 53), timeout=1.5):
            online = True
    except OSError:
        online = False

    return {
        "ram_total_gb": ram_total_gb,
        "ram_used_pct": ram_used_pct,
        "disk_drive": disk_path,
        "disk_free_gb": disk_free_gb,
        "disk_total_gb": disk_total_gb,
        "internet_online": online,
    }


class HybridIntentEngine:
    """
    Keras (neuralintents) sinir ağı tahminini Türkçe kalıp benzerlik skorlamasıyla
    birleştirerek güvenilirlik puanı üreten ve becerileri yöneten motor.
    """

    def __init__(
        self,
        intents_path: str = INTENTS_PATH,
        model_base: str = MODEL_BASE_PATH,
        confidence_threshold: float = 0.42,
    ):
        self.intents_path = intents_path
        self.model_base = model_base
        self.confidence_threshold = confidence_threshold
        self.assistant: Optional[GenericAssistant] = None
        self.intents_data: Dict[str, Any] = {"intents": []}
        self._normalized_patterns: Dict[str, List[Tuple[str, str]]] = {}

    def load_or_train(self) -> str:
        """Eğitilmiş Keras modelini yükler, yoksa intents.json üzerinden eğitip kaydeder."""
        with open(self.intents_path, "r", encoding="utf-8") as f:
            self.intents_data = json.load(f)

        self._index_patterns()

        self.assistant = GenericAssistant(
            self.intents_path,
            intent_methods={},
            model_name=self.model_base,
        )

        keras_file = f"{self.model_base}.keras"
        words_file = f"{self.model_base}_words.pkl"
        intents_file = f"{self.model_base}_intents.pkl"

        if os.path.exists(keras_file) and os.path.exists(words_file) and os.path.exists(intents_file):
            self.assistant.load_model()
            # Modelin intents listesi güncellenen intents.json ile uyuşmuyorsa yeniden eğit
            json_tags = sorted([item["tag"] for item in self.intents_data.get("intents", [])])
            model_tags = sorted(list(self.assistant.intents))
            if json_tags == model_tags:
                return "loaded"

        self.assistant.train_model(epochs=35)
        self.assistant.save_model()
        return "trained"

    def _index_patterns(self) -> None:
        self._normalized_patterns.clear()
        for intent in self.intents_data.get("intents", []):
            tag = intent["tag"]
            pairs: List[Tuple[str, str]] = []
            for p in intent.get("patterns", []):
                norm = normalize_turkish(p)
                folded = fold_ascii(p)
                if norm:
                    pairs.append((norm, folded))
            self._normalized_patterns[tag] = pairs

    def _safe_tokenize(self, raw_text: str) -> List[str]:
        try:
            return nltk.word_tokenize(raw_text)
        except LookupError:
            return re.findall(r"[\wçğıöşü]+", raw_text.lower())

    def _neural_probabilities(self, raw_text: str) -> Dict[str, float]:
        """Keras modelinden her niyet sınıfı için olasılık dağılımını alır."""
        if not self.assistant or not self.assistant.model:
            return {}
        try:
            tokens = self._safe_tokenize(raw_text)
            try:
                lemmas = [self.assistant.lemmatizer.lemmatize(w.lower()) for w in tokens]
            except LookupError:
                lemmas = [w.lower() for w in tokens]
            bow = [1 if w in lemmas else 0 for w in self.assistant.words]
            if sum(bow) == 0:
                return {}
            preds = self.assistant.model.predict(np.array([bow]), verbose=0)[0]
            return {tag: float(prob) for tag, prob in zip(self.assistant.intents, preds)}
        except Exception:
            return {}

    def _pattern_similarity(self, norm_text: str, folded_text: str, tag: str) -> float:
        """Türkçe normalize metinler üzerinde token kesişimi + dizi benzerliği hesaplar."""
        patterns = self._normalized_patterns.get(tag, [])
        if not patterns or not norm_text:
            return 0.0

        input_tokens = set(folded_text.split())
        best = 0.0
        for p_norm, p_fold in patterns:
            if norm_text == p_norm or folded_text == p_fold:
                return 1.0
            if len(p_fold) >= 4 and p_fold in folded_text:
                best = max(best, 0.88)

            seq_ratio = difflib.SequenceMatcher(None, folded_text, p_fold).ratio()
            p_tokens = set(p_fold.split())
            if input_tokens and p_tokens:
                jaccard = len(input_tokens & p_tokens) / len(input_tokens | p_tokens)
            else:
                jaccard = 0.0

            score = max(seq_ratio * 0.92, jaccard * 0.95)
            if score > best:
                best = score
        return best

    def predict(self, text: str) -> Tuple[str, float]:
        """En olası niyet etiketini ve 0.0-1.0 arası güven skorunu döndürür."""
        norm_text = normalize_turkish(text)
        folded_text = fold_ascii(text)
        if not norm_text:
            return "unknown", 0.0

        neural_probs = self._neural_probabilities(norm_text)

        best_tag = "unknown"
        best_score = 0.0

        for intent in self.intents_data.get("intents", []):
            tag = intent["tag"]
            n_prob = neural_probs.get(tag, 0.0)
            p_sim = self._pattern_similarity(norm_text, folded_text, tag)

            # Türkçe kelime ekleri nedeniyle desen benzerliği güçlü olduğunda öncelik alır
            if p_sim >= 0.72:
                score = max(p_sim, 0.45 * n_prob + 0.55 * p_sim)
            elif neural_probs:
                score = 0.55 * n_prob + 0.45 * p_sim
            else:
                score = p_sim

            if score > best_score:
                best_score = score
                best_tag = tag

        if best_score < self.confidence_threshold:
            return "unknown", best_score

        return best_tag, min(1.0, best_score)

    def get_random_response(self, tag: str) -> Optional[str]:
        """Etikete ait intents.json yanıtlarından rastgele birini seçer."""
        for intent in self.intents_data.get("intents", []):
            if intent["tag"] == tag:
                responses = intent.get("responses", [])
                if responses:
                    return random.choice(responses)
        return None


class SkillDispatcher:
    """Niyetlere bağlı aksiyonları (SOS Kara Kutu, Not/Dosya, Saat, Sistem Durumu) yürütür."""

    def __init__(
        self,
        intent_engine: HybridIntentEngine,
        ask_filename_fn: Optional[Callable[[], Optional[str]]] = None,
        save_sos_audio_fn: Optional[Callable[[], Optional[str]]] = None,
        get_history_fn: Optional[Callable[[], List[Tuple[str, str]]]] = None,
        alert_service: Optional[EmergencyAlertService] = None,
        emergency_note: str = "Acil Çağrı: 112",
    ):
        self.engine = intent_engine
        self.ask_filename_fn = ask_filename_fn
        self.save_sos_audio_fn = save_sos_audio_fn
        self.get_history_fn = get_history_fn
        self.alert_service = alert_service
        self.emergency_note = emergency_note
        self.last_assistant_reply: str = ""

        self._handlers: Dict[str, Callable[[str], Tuple[str, str]]] = {
            "sos_emergency": self._handle_sos,
            "file": self._handle_file,
            "time_date": self._handle_time_date,
            "system_status": self._handle_system_status,
            "first_aid": self._handle_first_aid,
            "repeat_last": self._handle_repeat_last,
            "export_chat": self._handle_export_chat,
        }

    def execute(self, raw_text: str, panic_analysis: Optional[PanicAnalysis] = None) -> IntentResult:
        """Gelen metni sınıflandırır ve ilgili beceri veya yanıtı üretir."""
        tag, confidence = self.engine.predict(raw_text)

        if tag in self._handlers:
            if tag == "sos_emergency":
                reply, action_name = self._handle_sos(raw_text, panic_analysis=panic_analysis)
            else:
                reply, action_name = self._handlers[tag](raw_text)
            self.last_assistant_reply = reply
            return IntentResult(
                tag=tag,
                response=reply,
                confidence=confidence,
                source="skill",
                action_triggered=action_name,
            )

        if tag == "unknown":
            reply = (
                "Bunu tam anlayamadım. 'İmdat', 'sistem durumu', 'saat kaç', "
                "'dosya oluştur' veya 'yardım et' diyebilirsiniz."
            )
            self.last_assistant_reply = reply
            return IntentResult(tag="unknown", response=reply, confidence=confidence, source="fallback")

        reply = self.engine.get_random_response(tag) or "Sizi dinliyorum, nasıl yardımcı olabilirim?"
        self.last_assistant_reply = reply
        return IntentResult(tag=tag, response=reply, confidence=confidence, source="hybrid")

    def trigger_sos_protocol(
        self,
        reason: str = "Manuel / Sesli SOS",
        panic_analysis: Optional[PanicAnalysis] = None,
    ) -> IntentResult:
        """Acil durum kara kutu kaydını, konum ve dış uyarıları tetikler."""
        reply, action_name = self._handle_sos(reason, panic_analysis=panic_analysis)
        self.last_assistant_reply = reply
        return IntentResult(
            tag="sos_emergency",
            response=reply,
            confidence=1.0,
            source="skill",
            action_triggered=action_name,
        )

    def _handle_sos(
        self,
        trigger_text: str,
        panic_analysis: Optional[PanicAnalysis] = None,
    ) -> Tuple[str, str]:
        os.makedirs(SOS_DIR, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        wav_path = self.save_sos_audio_fn() if self.save_sos_audio_fn else None
        diag = get_system_diagnostics()

        if self.alert_service is not None:
            dispatch = self.alert_service.send_sos_alerts(trigger_text, panic_analysis, wav_path, diag)
            dispatch_dict = dispatch.to_dict()
        else:
            loc = fetch_approximate_location(timeout=1.5) if diag.get("internet_online") else None
            dispatch = None
            dispatch_dict = {
                "channels_attempted": [],
                "channels_succeeded": [],
                "errors": {},
                "location": loc.to_dict() if loc else {"source": "offline"},
            }

        report = {
            "timestamp": datetime.datetime.now().isoformat(),
            "trigger": trigger_text,
            "emergency_note": self.emergency_note,
            "blackbox_audio_file": os.path.basename(wav_path) if wav_path else None,
            "panic_analysis": panic_analysis.__dict__ if panic_analysis else None,
            "alert_dispatch": dispatch_dict,
            "system_diagnostics": diag,
            "recent_dialogue": self.get_history_fn()[-6:] if self.get_history_fn else [],
        }

        report_path = os.path.join(SOS_DIR, f"sos_rapor_{stamp}.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        channel_note = ""
        if dispatch and dispatch.channels_succeeded:
            ch_str = ", ".join(dispatch.channels_succeeded)
            channel_note = f" Konum ve ses kaydı {ch_str} üzerinden iletildi."

        if wav_path:
            msg = (
                "Acil durum modu aktif edildi! Son beş saniyelik ses kaydı ve olay raporu "
                f"kara kutuya kaydedildi.{channel_note} {self.emergency_note}. Sakin olun, sizi dinliyorum."
            )
        else:
            msg = (
                f"Acil durum raporu oluşturuldu!{channel_note} "
                f"{self.emergency_note}. Sakin olun, size nasıl yardımcı olabilirim?"
            )
        return msg, f"sos_saved:{os.path.basename(report_path)}"

    def _handle_file(self, raw_text: str) -> Tuple[str, str]:
        os.makedirs(NOTES_DIR, exist_ok=True)
        asked_name = self.ask_filename_fn() if self.ask_filename_fn else None

        if not asked_name:
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            asked_name = f"not_{stamp}"

        valid_name = "".join(c for c in asked_name.replace(" ", "_") if c.isalnum() or c in ("_", "-")).strip("._")
        if not valid_name:
            valid_name = "acil_not"

        file_name = f"{valid_name}.txt"
        full_path = os.path.join(NOTES_DIR, file_name)
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(
                f"Bu belge İmdat Asistanı tarafından oluşturuldu.\n"
                f"Tarih: {datetime.datetime.now().strftime('%d.%m.%Y %H:%M:%S')}\n"
                f"İstek: {raw_text}\n"
            )
        return f"Harika! {file_name} adlı dosyayı notlar klasörüne kaydettim.", f"file_created:{file_name}"

    def _handle_time_date(self, _raw_text: str) -> Tuple[str, str]:
        now = datetime.datetime.now()
        day_name = TURKISH_DAYS[now.weekday()]
        month_name = TURKISH_MONTHS[now.month]
        msg = f"Bugün {now.day} {month_name} {now.year} {day_name}, saat {now.strftime('%H:%M')}."
        return msg, "time_date"

    def _handle_system_status(self, _raw_text: str) -> Tuple[str, str]:
        d = get_system_diagnostics()
        net_text = "İnternet bağlantısı aktif" if d["internet_online"] else "Çevrimdışı (internet yok)"
        msg = (
            f"Sistem durumu normal. Bellek kullanımı yüzde {d['ram_used_pct']}, "
            f"toplam {d['ram_total_gb']} gigabayt. Diskte {d['disk_free_gb']} gigabayt boş yer var. "
            f"{net_text}."
        )
        return msg, "system_status"

    def _handle_first_aid(self, _raw_text: str) -> Tuple[str, str]:
        msg = (
            "Acil bir sağlık veya güvenlik durumunda derhal 112 Acil Çağrı Merkezini arayın. "
            "Kişi bilincini kaybettiyse sırtüstü yatırıp solunumunu kontrol edin ve profesyonel destek gelene kadar yerinden oynatmayın."
        )
        return msg, "first_aid"

    def _handle_repeat_last(self, _raw_text: str) -> Tuple[str, str]:
        if self.last_assistant_reply:
            return f"Son söylediğim şuydu: {self.last_assistant_reply}", "repeat_last"
        return "Henüz sizinle bir mesaj paylaşmadım.", "repeat_last"

    def _handle_export_chat(self, _raw_text: str) -> Tuple[str, str]:
        os.makedirs(NOTES_DIR, exist_ok=True)
        history = self.get_history_fn() if self.get_history_fn else []
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(NOTES_DIR, f"sohbet_{stamp}.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            for sender, msg in history:
                f.write(f"{sender}: {msg}\n")
        return f"Sohbet geçmişi notlar klasörüne {os.path.basename(out_path)} olarak kaydedildi.", f"export_chat:{os.path.basename(out_path)}"
