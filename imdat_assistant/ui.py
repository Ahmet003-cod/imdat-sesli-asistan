"""
İmdat Asistanı Grafik Kullanıcı Arayüzü (Tkinter) ve Yaşam Döngüsü Yöneticisi.
"""

import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox
from typing import List, Optional, Tuple

from imdat_assistant.alert_service import EmergencyAlertService
from imdat_assistant.audio_engine import AudioEngine, OWW_AVAILABLE
from imdat_assistant.avatar import HumanAvatarCanvas
from imdat_assistant.config import STOP_WORDS, ensure_runtime_dirs, load_config, save_config
from imdat_assistant.intent_engine import HybridIntentEngine, IntentResult, SkillDispatcher, get_system_diagnostics
from imdat_assistant.panic_detector import PanicAnalysis
from imdat_assistant.tts_engine import TTSEngine


class AssistantApp:
    """Tüm alt motorları (Avatar, Ses/VAD/OWW, TTS, Niyet/Beceri) birleştiren ana uygulama."""

    def __init__(self, start_audio: bool = True):
        ensure_runtime_dirs()
        self.config = load_config()
        self.start_audio = start_audio

        self.tts = TTSEngine(rate=self.config.tts_rate)
        self.intent_engine = HybridIntentEngine(
            confidence_threshold=self.config.intent_confidence_threshold
        )
        self.dialogue_history: List[Tuple[str, str]] = []
        self._history_lock = threading.Lock()
        self._is_listening = True
        self._is_calibrating = False
        self._last_telemetry_ts = 0.0

        self.root = tk.Tk()
        self.root.title("İMDAT v3.0 — Özel imdat.onnx • Çevrimdışı Vosk STT • SER Panik & SOS")
        self.root.geometry("740x860")
        self.root.minsize(660, 760)
        self.root.configure(bg="#0b0f19")

        self.wake_mode = tk.StringVar(value=self.config.wake_mode)
        self.stt_mode = tk.StringVar(value=self.config.stt_engine)
        self.alert_service = EmergencyAlertService(self.config)

        self.audio_engine = AudioEngine(
            config=self.config,
            on_telemetry=self._on_audio_telemetry,
            on_log=self.append_log,
            on_wake=self._on_wake_triggered,
        )

        self.dispatcher = SkillDispatcher(
            intent_engine=self.intent_engine,
            ask_filename_fn=self._ask_filename_by_voice,
            save_sos_audio_fn=self.audio_engine.save_sos_audio,
            get_history_fn=self._get_history_snapshot,
            alert_service=self.alert_service,
            emergency_note=self.config.emergency_contact_note,
        )

        self._build_ui()
        threading.Thread(target=self._initialize_engines, daemon=True).start()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.mainloop()

    def _build_ui(self) -> None:
        # 1. Üst Başlık ve Mod Seçimi
        header = tk.Frame(self.root, bg="#0f172a", pady=10)
        header.pack(fill=tk.X)

        tk.Label(
            header,
            text="İ M D A T",
            font=("Segoe UI", 21, "bold"),
            fg="#f43f5e",
            bg="#0f172a",
        ).pack()

        tk.Label(
            header,
            text="imdat.onnx • Silero VAD • Çevrimdışı Vosk STT • SER Panik & Konum SOS",
            font=("Segoe UI", 9),
            fg="#94a3b8",
            bg="#0f172a",
        ).pack()

        mode_frame = tk.Frame(header, bg="#1e293b", padx=8, pady=4)
        mode_frame.pack(pady=(6, 3))

        modes = [
            ("⚡ Hibrit (imdat.onnx+VAD)", "hybrid", "#38bdf8"),
            ("🔒 Çevrimdışı (imdat.onnx)", "openwakeword", "#10b981"),
            ("🌐 Yerel STT ('İmdat')", "stt", "#f43f5e"),
        ]
        for label, val, color in modes:
            tk.Radiobutton(
                mode_frame,
                text=label,
                variable=self.wake_mode,
                value=val,
                bg="#1e293b",
                fg=color,
                selectcolor="#0f172a",
                activebackground="#1e293b",
                activeforeground=color,
                font=("Segoe UI", 9, "bold"),
                cursor="hand2",
                command=self._on_mode_change,
            ).pack(side=tk.LEFT, padx=5)

        stt_frame = tk.Frame(header, bg="#162033", padx=8, pady=2)
        stt_frame.pack(pady=(0, 4))
        tk.Label(
            stt_frame, text="STT:", font=("Segoe UI", 8, "bold"), fg="#94a3b8", bg="#162033"
        ).pack(side=tk.LEFT, padx=(2, 4))
        for stt_lbl, stt_val, stt_col in [
            ("Vosk (Çevrimdışı)", "vosk", "#34d399"),
            ("Oto (Vosk->Google)", "auto", "#38bdf8"),
            ("Google", "google", "#fbbf24"),
        ]:
            tk.Radiobutton(
                stt_frame,
                text=stt_lbl,
                variable=self.stt_mode,
                value=stt_val,
                bg="#162033",
                fg=stt_col,
                selectcolor="#0f172a",
                activebackground="#162033",
                activeforeground=stt_col,
                font=("Segoe UI", 8, "bold"),
                cursor="hand2",
                command=self._on_stt_change,
            ).pack(side=tk.LEFT, padx=4)

        self.status_badge = tk.Label(
            header,
            text="⏳ Yapay Zeka ve Ses Motorları Hazırlanıyor...",
            font=("Segoe UI", 10, "bold"),
            fg="#38bdf8",
            bg="#1e293b",
            padx=14,
            pady=4,
        )
        self.status_badge.pack(pady=4)

        # 2. Canlı Telemetri Şeridi (VU Metre, Silero VAD LED, SER Panik, Güven Skoru)
        tele_frame = tk.Frame(self.root, bg="#111827", padx=16, pady=6)
        tele_frame.pack(fill=tk.X)

        tk.Label(
            tele_frame, text="Mikrofon:", font=("Segoe UI", 8, "bold"), fg="#94a3b8", bg="#111827"
        ).pack(side=tk.LEFT, padx=(0, 6))

        self.vu_canvas = tk.Canvas(
            tele_frame, width=95, height=10, bg="#1e293b", highlightthickness=0
        )
        self.vu_canvas.pack(side=tk.LEFT, padx=(0, 10))
        self.vu_bar = self.vu_canvas.create_rectangle(0, 0, 2, 10, fill="#38bdf8", outline="")

        self.vad_label = tk.Label(
            tele_frame,
            text="○ VAD: Sessiz",
            font=("Segoe UI", 8, "bold"),
            fg="#64748b",
            bg="#111827",
        )
        self.vad_label.pack(side=tk.LEFT, padx=(0, 10))

        self.ser_badge = tk.Label(
            tele_frame,
            text="SER: Sakin (%0)",
            font=("Segoe UI", 8, "bold"),
            fg="#34d399",
            bg="#064e3b",
            padx=8,
            pady=2,
        )
        self.ser_badge.pack(side=tk.LEFT, padx=(0, 8))

        self.intent_badge = tk.Label(
            tele_frame,
            text="Niyet: Hazır",
            font=("Segoe UI", 8, "bold"),
            fg="#c084fc",
            bg="#1e293b",
            padx=8,
            pady=2,
        )
        self.intent_badge.pack(side=tk.RIGHT)

        # 3. Canlı İnsan Avatarı
        avatar_frame = tk.Frame(self.root, bg="#0b0f19")
        avatar_frame.pack(fill=tk.X, pady=2)

        self.avatar = HumanAvatarCanvas(avatar_frame, width=520, height=254, bg="#0b0f19")
        self.avatar.pack(anchor=tk.CENTER)

        # 4. Hızlı Aksiyon Düğmeleri
        actions_frame = tk.Frame(self.root, bg="#0b0f19", padx=18, pady=4)
        actions_frame.pack(fill=tk.X)

        action_specs = [
            ("🚨 ACİL SOS", "#be123c", "#9f1239", self.on_sos_click),
            ("🎙️ 'İmdat' Öğret", "#0e7490", "#155e75", self.on_calibrate_click),
            ("📊 Sistem", "#4338ca", "#3730a3", self.on_system_status_click),
            ("💾 Kaydet", "#334155", "#1e293b", self.on_export_chat_click),
            ("⚙️ SOS Bildirim", "#b45309", "#92400e", self.on_open_alert_settings),
        ]
        for text, bg_c, act_c, cmd in action_specs:
            tk.Button(
                actions_frame,
                text=text,
                font=("Segoe UI", 8, "bold"),
                bg=bg_c,
                fg="#ffffff",
                activebackground=act_c,
                activeforeground="#ffffff",
                relief=tk.FLAT,
                padx=6,
                pady=5,
                cursor="hand2",
                command=cmd,
            ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=3)

        # 5. Diyalog & Olay Geçmişi
        chat_frame = tk.Frame(self.root, bg="#0b0f19", padx=18)
        chat_frame.pack(fill=tk.BOTH, expand=True, pady=4)

        tk.Label(
            chat_frame,
            text="DİYALOG & OLAY GÜNLÜĞÜ",
            font=("Segoe UI", 8, "bold"),
            fg="#64748b",
            bg="#0b0f19",
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 2))

        self.chat_box = tk.Text(
            chat_frame,
            wrap=tk.WORD,
            height=7,
            bg="#0f172a",
            fg="#f1f5f9",
            font=("Segoe UI", 10),
            relief=tk.FLAT,
            padx=10,
            pady=8,
            highlightbackground="#1e293b",
            highlightthickness=1,
        )
        self.chat_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scrollbar = tk.Scrollbar(chat_frame, command=self.chat_box.yview, bg="#0f172a")
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.chat_box.config(yscrollcommand=scrollbar.set)

        self.chat_box.tag_config("user", foreground="#38bdf8", font=("Segoe UI", 10, "bold"))
        self.chat_box.tag_config("bot", foreground="#34d399", font=("Segoe UI", 10, "bold"))
        self.chat_box.tag_config("alert", foreground="#f43f5e", font=("Segoe UI", 10, "bold"))
        self.chat_box.tag_config("sys", foreground="#94a3b8", font=("Segoe UI", 9, "italic"))

        # 6. Alt Giriş & Mikrofon Kontrol Çubuğu
        bottom = tk.Frame(self.root, bg="#0f172a", padx=16, pady=10)
        bottom.pack(fill=tk.X)

        self.entry_var = tk.StringVar()
        self.entry = tk.Entry(
            bottom,
            textvariable=self.entry_var,
            font=("Segoe UI", 10),
            bg="#1e293b",
            fg="#ffffff",
            insertbackground="#38bdf8",
            relief=tk.FLAT,
            highlightbackground="#334155",
            highlightthickness=1,
        )
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6, padx=(0, 8))
        self.entry.bind("<Return>", lambda _e: self.send_text_message())

        tk.Button(
            bottom,
            text="Gönder",
            font=("Segoe UI", 9, "bold"),
            bg="#2563eb",
            fg="#ffffff",
            activebackground="#1d4ed8",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            padx=14,
            pady=6,
            cursor="hand2",
            command=self.send_text_message,
        ).pack(side=tk.LEFT, padx=(0, 6))

        self.mic_toggle_btn = tk.Button(
            bottom,
            text="🎤 Dinleme: Açık",
            font=("Segoe UI", 9, "bold"),
            bg="#059669",
            fg="#ffffff",
            activebackground="#047857",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            padx=10,
            pady=6,
            cursor="hand2",
            command=self.toggle_mic,
        )
        self.mic_toggle_btn.pack(side=tk.LEFT)

    def _initialize_engines(self) -> None:
        """Arka planda openWakeWord, Silero VAD ve Keras niyet modelini yükler."""
        try:
            loaded_oww = self.audio_engine.init_models()
            if loaded_oww:
                self.append_log(
                    "Sistem",
                    f"⚡ openWakeWord + Silero VAD aktif ({', '.join(loaded_oww)}).",
                    "sys",
                )
            elif not OWW_AVAILABLE:
                self.append_log("Sistem", "openWakeWord bulunamadı, ses tanıma modunda çalışıyor.", "sys")
        except Exception as exc:
            self.append_log("Sistem", f"openWakeWord başlatma uyarısı: {exc}", "sys")

        if self.audio_engine.stt.is_vosk_ready():
            self.append_log("Sistem", "🇹🇷 Çevrimdışı Türkçe Vosk STT modeli (vosk-model-small-tr-0.3) hazır.", "sys")
        else:
            self.append_log("Sistem", "Vosk modeli bulunamadı; bulut Google STT yedeği kullanılacak.", "sys")

        if self.audio_engine.verifier.has_profile():
            self.append_log("Sistem", "🎙️ Kişisel çevrimdışı 'İmdat' ses izi profili yüklendi.", "sys")

        try:
            status = self.intent_engine.load_or_train()
            msg = (
                "Keras + Türkçe hibrit niyet modeli yüklendi."
                if status == "loaded"
                else "Keras niyet modeli yeniden eğitildi ve kaydedildi."
            )
            self.append_log("Sistem", msg, "sys")
        except Exception as exc:
            self.append_log("Sistem", f"Niyet modeli yükleme uyarısı: {exc}", "sys")

        self.set_state("idle")
        if self.start_audio:
            self.audio_engine.start()
            self.append_log(
                "Sistem",
                "5 sn Kara Kutu ses ön-belleği ve Silero VAD dinlemesi hazır.",
                "sys",
            )

    def _on_mode_change(self) -> None:
        mode = self.wake_mode.get()
        self.audio_engine.set_wake_mode(mode)
        desc = {
            "hybrid": "Hibrit Mod: imdat.onnx + Silero VAD + Türkçe STT aktif.",
            "openwakeword": "Çevrimdışı Mod: Yalnızca imdat.onnx / openWakeWord ONNX & Ses İzi aktif (İnternetsiz).",
            "stt": "Ses Tanıma Modu: Silero VAD filtreli yerel Vosk/Google STT aktif.",
        }
        self.append_log("Sistem", desc.get(mode, ""), "sys")
        self.set_state("idle")

    def _on_stt_change(self) -> None:
        stt = self.stt_mode.get()
        self.audio_engine.set_stt_engine(stt)
        desc = {
            "vosk": "STT Motoru: Yalnızca Çevrimdışı Vosk (Türkçe).",
            "auto": "STT Motoru: Otomatik (Önce Vosk, gerekirse Google).",
            "google": "STT Motoru: Google Speech-to-Text (tr-TR).",
        }
        self.append_log("Sistem", desc.get(stt, ""), "sys")

    def _update_ser_badge(self, panic: Optional[PanicAnalysis]) -> None:
        if panic is None:
            return
        pct = int(panic.panic_score * 100)
        if panic.is_panic:
            self.ser_badge.config(text=f"🚨 SER: PANİK (%{pct})", fg="#fecdd3", bg="#881337")
        elif panic.panic_score >= 0.45:
            self.ser_badge.config(text=f"SER: Gergin (%{pct})", fg="#fde68a", bg="#78350f")
        else:
            self.ser_badge.config(text=f"SER: Sakin (%{pct})", fg="#34d399", bg="#064e3b")

    def _on_audio_telemetry(
        self,
        rms: float,
        vad_score: float,
        is_speech: bool,
        live_panic: Optional[PanicAnalysis] = None,
    ) -> None:
        """Ses akışından gelen RMS, Silero VAD ve canlı SER panik bilgisini arayüze yansıtır."""
        now = time.time()
        if (now - self._last_telemetry_ts) < 0.06:
            return
        self._last_telemetry_ts = now

        def _apply():
            self.avatar.set_audio_level(rms)
            self.avatar.set_vad_active(is_speech)
            bar_w = max(2, int(95 * rms))
            bar_color = "#f43f5e" if rms > 0.72 else ("#fbbf24" if rms > 0.40 else "#10b981")
            self.vu_canvas.coords(self.vu_bar, 0, 0, bar_w, 10)
            self.vu_canvas.itemconfig(self.vu_bar, fill=bar_color)

            if is_speech:
                self.vad_label.config(text=f"● VAD: Ses (%{int(vad_score * 100)})", fg="#10b981")
            else:
                self.vad_label.config(text=f"○ VAD: Sessiz (%{int(vad_score * 100)})", fg="#64748b")

            if live_panic is not None:
                self._update_ser_badge(live_panic)

        try:
            self.root.after(0, _apply)
        except Exception:
            pass

    def set_state(self, state: str, custom_badge: Optional[str] = None) -> None:
        """Avatar ve üst durum rozetini thread-safe olarak günceller."""
        def _update():
            self.avatar.set_state(state)
            mode = self.wake_mode.get()
            if mode == "openwakeword":
                prompt = "'Hey Jarvis'" + (" veya 'İmdat' (Ses İzi)" if self.audio_engine.verifier.has_profile() else "")
            else:
                prompt = "'İmdat' / 'Hey Jarvis'"

            badges = {
                "idle": (f"💤 Hazır • Çağırmak için {prompt} deyin", "#38bdf8", "#1e293b"),
                "listening": ("👂 Çağrı Algılandı! Komutunuzu dinliyorum...", "#10b981", "#064e3b"),
                "sos": ("🚨 ACİL İMDAT MODU • Kara Kutu Kaydı Alındı", "#fecdd3", "#881337"),
                "thinking": ("🧠 Düşünüyorum...", "#c084fc", "#3b0764"),
                "speaking": ("🗣️ Konuşuyor...", "#fbbf24", "#451a03"),
                "calibrating": ("🎙️ 'İmdat' Ses İzi Öğreniliyor...", "#22d3ee", "#164e63"),
            }
            text, fg_c, bg_c = badges.get(state, badges["idle"])
            if custom_badge:
                text = custom_badge
            self.status_badge.config(text=text, fg=fg_c, bg=bg_c)

        try:
            self.root.after(0, _update)
        except Exception:
            pass

    def _update_intent_badge(self, result: IntentResult) -> None:
        def _apply():
            pct = int(result.confidence * 100)
            self.intent_badge.config(text=f"Niyet: {result.tag} (%{pct})")

        try:
            self.root.after(0, _apply)
        except Exception:
            pass

    def append_log(self, sender: str, message: str, tag: str = "bot") -> None:
        """Diyalog alanına mesaj ekler ve geçmiş listesinde tutar."""
        with self._history_lock:
            self.dialogue_history.append((sender, message))

        def _append():
            self.chat_box.insert(tk.END, f"{sender}: ", tag)
            self.chat_box.insert(tk.END, f"{message}\n\n")
            self.chat_box.see(tk.END)

        try:
            self.root.after(0, _append)
        except Exception:
            pass

    def _get_history_snapshot(self) -> List[Tuple[str, str]]:
        with self._history_lock:
            return list(self.dialogue_history)

    def say(self, text: str, post_state: str = "idle") -> None:
        """Metni konuşma motoruna iletir ve avatar dudak/ses animasyonunu yönetir."""
        self.set_state("speaking")
        self.append_log("İmdat", text, "bot")
        self.tts.speak(text, on_level=lambda lvl: self.root.after(0, lambda: self.avatar.set_audio_level(lvl)))
        self.set_state(post_state)

    def _ask_filename_by_voice(self) -> Optional[str]:
        """Dosya oluşturma komutu sırasında kullanıcıdan sesli dosya adı ister."""
        self.say("Oluşturmak istediğiniz dosyanın adı ne olsun?", post_state="listening")
        if self.start_audio:
            return self.audio_engine.capture_utterance(max_seconds=5.0)
        return None

    def _on_wake_triggered(
        self,
        source: str,
        detail: str,
        panic_analysis: Optional[PanicAnalysis] = None,
    ) -> None:
        """Wake-word tetiklendiğinde ses akışından çağrılır; SER panik analiziyle SOS eskalasyonu yapabilir."""
        panic_note = f" | SER: {panic_analysis.label} (%{int(panic_analysis.panic_score * 100)})" if panic_analysis else ""
        self.append_log("Siz", f"🚨 [{source}]: {detail}{panic_note}", "alert")
        if panic_analysis is not None:
            self.root.after(0, lambda: self._update_ser_badge(panic_analysis))

        is_direct_imdat = "imdat" in detail.lower() or "yardım" in detail.lower()
        is_panic_trigger = bool(panic_analysis and panic_analysis.is_panic and self.config.auto_sos_on_panic)

        self.set_state("sos" if (is_direct_imdat or is_panic_trigger) else "listening")

        # Yüksek panik saptandıysa doğrudan kara kutu + dış uyarıyı tetikle
        if is_panic_trigger and is_direct_imdat:
            res = self.dispatcher.trigger_sos_protocol(
                f"Yüksek Panik Algılandı ({source}: {detail})",
                panic_analysis=panic_analysis,
            )
            self._update_intent_badge(res)
            self.say(res.response)
            return

        command_text = self.audio_engine.capture_utterance(max_seconds=6.5)
        cmd_panic = self.audio_engine.last_panic_analysis or panic_analysis
        if cmd_panic is not None:
            self.root.after(0, lambda: self._update_ser_badge(cmd_panic))

        if not command_text:
            if is_direct_imdat or is_panic_trigger:
                res = self.dispatcher.trigger_sos_protocol(
                    f"Sesli Uyandırma ({source}: {detail})",
                    panic_analysis=cmd_panic,
                )
                self._update_intent_badge(res)
                self.say(res.response)
            else:
                self.say("Sizi dinliyorum, nasıl yardımcı olabilirim?")
            return

        self.append_log("Siz", f"[{self.audio_engine.last_stt_source}] {command_text}", "user")
        self._handle_command_text(command_text, panic_analysis=cmd_panic)

    def _handle_command_text(self, text: str, panic_analysis: Optional[PanicAnalysis] = None) -> None:
        clean = text.lower().strip()
        if any(w in clean for w in STOP_WORDS):
            self.say("Görüşmek üzere, kendinize çok iyi bakın!")
            self.root.after(300, self.on_close)
            return

        self.set_state("thinking")
        result = self.dispatcher.execute(clean, panic_analysis=panic_analysis)
        self._update_intent_badge(result)

        if result.tag == "sos_emergency":
            self.set_state("sos")
            self.say(result.response)
        else:
            self.say(result.response)

    def send_text_message(self) -> None:
        text = self.entry_var.get().strip()
        if not text:
            return
        self.entry_var.set("")
        self.append_log("Siz", text, "user")
        threading.Thread(target=self._handle_command_text, args=(text,), daemon=True).start()

    def toggle_mic(self) -> None:
        self._is_listening = not self._is_listening
        self.audio_engine.set_listening_enabled(self._is_listening)
        if self._is_listening:
            self.mic_toggle_btn.config(text="🎤 Dinleme: Açık", bg="#059669")
            self.append_log("Sistem", "Mikrofon dinlemesi aktif edildi.", "sys")
        else:
            self.mic_toggle_btn.config(text="🔇 Dinleme: Duraklatıldı", bg="#dc2626")
            self.append_log("Sistem", "Mikrofon dinlemesi duraklatıldı.", "sys")

    def on_sos_click(self) -> None:
        """Acil SOS düğmesine basıldığında Kara Kutu kaydını ve SOS protokolünü başlatır."""
        def _run():
            self.set_state("sos")
            self.append_log("Siz", "🚨 [Manuel Acil SOS Tetiklendi]", "alert")
            res = self.dispatcher.trigger_sos_protocol("Manuel SOS Butonu")
            self._update_intent_badge(res)
            self.say(res.response)

        threading.Thread(target=_run, daemon=True).start()

    def on_system_status_click(self) -> None:
        threading.Thread(target=lambda: self._handle_command_text("sistem durumu"), daemon=True).start()

    def on_export_chat_click(self) -> None:
        threading.Thread(target=lambda: self._handle_command_text("sohbeti kaydet"), daemon=True).start()

    def on_open_alert_settings(self) -> None:
        """Telegram, Twilio SMS ve Webhook bildirim ayarları penceresini açar."""
        win = tk.Toplevel(self.root)
        win.title("Acil SOS Bildirim & Konum Ayarları")
        win.geometry("480x500")
        win.configure(bg="#0f172a")
        win.transient(self.root)
        win.grab_set()

        tk.Label(
            win,
            text="🚨 SOS Dış Bildirim Kanalları",
            font=("Segoe UI", 13, "bold"),
            fg="#f43f5e",
            bg="#0f172a",
            pady=10,
        ).pack()

        fields = [
            ("Acil Kişi / Not:", "emergency_contact_name", False),
            ("Telegram Bot Token:", "telegram_bot_token", True),
            ("Telegram Chat ID:", "telegram_chat_id", False),
            ("Twilio Account SID:", "twilio_account_sid", False),
            ("Twilio Auth Token:", "twilio_auth_token", True),
            ("Twilio Gönderen (+...):", "twilio_from_number", False),
            ("Twilio Alıcı (+...):", "twilio_to_number", False),
            ("Webhook URL (n8n/IFTTT):", "webhook_url", False),
        ]

        vars_map = {}
        form = tk.Frame(win, bg="#0f172a", padx=18)
        form.pack(fill=tk.BOTH, expand=True)

        for row_idx, (lbl_txt, attr_name, is_secret) in enumerate(fields):
            tk.Label(
                form, text=lbl_txt, font=("Segoe UI", 9, "bold"), fg="#cbd5e1", bg="#0f172a", anchor="w"
            ).grid(row=row_idx, column=0, sticky="w", pady=5, padx=(0, 8))
            var = tk.StringVar(value=str(getattr(self.config, attr_name, "")))
            vars_map[attr_name] = var
            tk.Entry(
                form,
                textvariable=var,
                show="*" if is_secret else "",
                font=("Segoe UI", 9),
                bg="#1e293b",
                fg="#ffffff",
                insertbackground="#38bdf8",
                relief=tk.FLAT,
                width=32,
            ).grid(row=row_idx, column=1, sticky="ew", pady=5, ipady=4)

        form.columnconfigure(1, weight=1)

        def _apply_vars():
            for attr_name, var in vars_map.items():
                setattr(self.config, attr_name, var.get().strip())
            self.config.wake_mode = self.wake_mode.get()
            self.config.stt_engine = self.stt_mode.get()
            save_config(self.config)

        def _save_and_close():
            _apply_vars()
            self.append_log("Sistem", "⚙️ Acil SOS bildirim ayarları config.json dosyasına kaydedildi.", "sys")
            win.destroy()

        def _test_alert():
            _apply_vars()
            if not self.alert_service.has_external_channels():
                messagebox.showinfo("Bilgi", "Lütfen önce en az bir Telegram, Twilio SMS veya Webhook alanı doldurun.", parent=win)
                return

            def _send():
                diag = get_system_diagnostics()
                res = self.alert_service.send_sos_alerts("Ayarlardan Test Bildirimi", None, None, diag)
                ok_ch = ", ".join(res.channels_succeeded) or "Yok"
                err_ch = str(res.errors) if res.errors else "Yok"
                self.append_log("Sistem", f"Test Uyarısı -> Başarılı: [{ok_ch}] | Hatalar: {err_ch}", "sys")

            threading.Thread(target=_send, daemon=True).start()
            messagebox.showinfo("Gönderiliyor", "Test bildirimi arka planda gönderiliyor, günlükten takip edebilirsiniz.", parent=win)

        btn_bar = tk.Frame(win, bg="#0f172a", pady=14, padx=18)
        btn_bar.pack(fill=tk.X)
        tk.Button(
            btn_bar,
            text="💾 Kaydet",
            font=("Segoe UI", 9, "bold"),
            bg="#059669",
            fg="#ffffff",
            relief=tk.FLAT,
            padx=14,
            pady=6,
            cursor="hand2",
            command=_save_and_close,
        ).pack(side=tk.RIGHT, padx=(6, 0))
        tk.Button(
            btn_bar,
            text="🔔 Test Uyarısı Gönder",
            font=("Segoe UI", 9, "bold"),
            bg="#2563eb",
            fg="#ffffff",
            relief=tk.FLAT,
            padx=12,
            pady=6,
            cursor="hand2",
            command=_test_alert,
        ).pack(side=tk.LEFT)

    def on_calibrate_click(self) -> None:
        """Kullanıcının kendi sesiyle çevrimdışı 'İmdat' akustik profilini eğitir."""
        if self._is_calibrating:
            return
        self._is_calibrating = True

        def _calibrate():
            try:
                self.set_state("calibrating", "🎙️ Adım 0/3: Oda sessizliği ölçülüyor...")
                self.append_log("Sistem", "Kişisel 'İmdat' ses profili eğitimi başladı. Lütfen kısa süre sessiz kalın.", "sys")
                noise = self.audio_engine.record_calibration_sample(duration_sec=1.2)
                if noise is None:
                    self.append_log("Sistem", "Mikrofon kaydı alınamadı, kalibrasyon iptal edildi.", "sys")
                    self.set_state("idle")
                    return

                clips = []
                for idx in range(1, 4):
                    self.set_state("calibrating", f"🎙️ Adım {idx}/3: Şimdi net bir şekilde 'İMDAT' deyin...")
                    self.append_log("Sistem", f"Örnek {idx}/3: Şimdi 'İmdat' deyin...", "sys")
                    time.sleep(0.4)
                    sample = self.audio_engine.record_calibration_sample(duration_sec=1.5)
                    if sample is not None:
                        clips.append(sample)

                if len(clips) < 2:
                    self.append_log("Sistem", "Yeterli ses örneği alınamadı.", "sys")
                    self.set_state("idle")
                    return

                noise_sim = self.audio_engine.train_personal_wake_profile(clips, noise)
                self.append_log(
                    "Sistem",
                    f"✅ Kişisel 'İmdat' ses izi kaydedildi (gürültü tabanı: %{int(noise_sim * 100)}). Artık Çevrimdışı modda da çalışır!",
                    "sys",
                )
                self.say("Sesinizi öğrendim! Artık çevrimdışı modda da imdat dediğinizde sizi tanıyacağım.")
            except Exception as exc:
                self.append_log("Sistem", f"Ses kalibrasyonu hatası: {exc}", "sys")
                self.set_state("idle")
            finally:
                self._is_calibrating = False

        threading.Thread(target=_calibrate, daemon=True).start()

    def on_close(self) -> None:
        self._is_listening = False
        self.avatar.anim_running = False
        self.audio_engine.stop()
        self.tts.stop()
        try:
            self.root.destroy()
        except Exception:
            pass
        sys.exit(0)
