"""
İmdat v3.0 modüler bileşenleri için kapsamlı doğrulama testleri.
"""

import json
import os
import tempfile
import tkinter as tk
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import onnxruntime as ort

from imdat_assistant import config
from imdat_assistant.alert_service import EmergencyAlertService, LocationInfo
from imdat_assistant.audio_engine import (
    AudioEngine,
    CustomWakeVerifier,
    OWW_AVAILABLE,
    compute_rms_level,
    pool_embedding_window,
)
from imdat_assistant.avatar import HumanAvatarCanvas
from imdat_assistant.intent_engine import (
    HybridIntentEngine,
    SkillDispatcher,
    fold_ascii,
    get_system_diagnostics,
    normalize_turkish,
)
from imdat_assistant.panic_detector import PanicAnalysis, PanicDetector
from imdat_assistant.stt_engine import LocalTurkishSTT
from imdat_assistant.ui import AssistantApp


class TestIntentAndSkills(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = HybridIntentEngine()
        cls.engine.load_or_train()

    def test_turkish_normalization(self):
        self.assertEqual(normalize_turkish("İMDAT! Saat Kaç?"), "imdat saat kaç")
        self.assertEqual(fold_ascii("Teşekkürler, Işık!"), "tesekkurler isik")

    def test_intent_predictions_and_confidence(self):
        cases = [
            ("Merhaba", "greeting"),
            ("Sen kimsin?", "name"),
            ("Teşekkür ederim", "thanks"),
            ("Saat kaç?", "time_date"),
            ("Sistem durumu nedir?", "system_status"),
            ("Acil durum SOS başlat", "sos_emergency"),
            ("Dosya oluştur", "file"),
        ]
        for text, expected_tag in cases:
            tag, conf = self.engine.predict(text)
            self.assertEqual(tag, expected_tag, f"'{text}' için beklenen: {expected_tag}, gelen: {tag} (skor={conf})")
            self.assertGreaterEqual(conf, 0.42)

    def test_unknown_fallback_for_gibberish(self):
        tag, conf = self.engine.predict("zxqwe plmko uytre")
        self.assertEqual(tag, "unknown")
        self.assertLess(conf, 0.42)

    def test_system_diagnostics(self):
        diag = get_system_diagnostics()
        self.assertGreater(diag["ram_total_gb"], 0)
        self.assertGreater(diag["disk_total_gb"], 0)
        self.assertIsInstance(diag["internet_online"], bool)

    def test_config_save_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = os.path.join(tmpdir, "config.json")
            cfg = config.AppConfig(
                stt_engine="vosk",
                telegram_bot_token="123:ABC",
                telegram_chat_id="99999",
                emergency_contact_name="Ahmet",
            )
            config.save_config(cfg, config_path=cfg_path)
            loaded = config.load_config(config_path=cfg_path)
            self.assertEqual(loaded.stt_engine, "vosk")
            self.assertEqual(loaded.telegram_bot_token, "123:ABC")
            self.assertEqual(loaded.telegram_chat_id, "99999")
            self.assertEqual(loaded.emergency_contact_name, "Ahmet")

    def test_skills_and_sos_protocol(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_sos = config.SOS_DIR
            orig_notes = config.NOTES_DIR
            try:
                import imdat_assistant.intent_engine as ie

                ie.SOS_DIR = tmpdir
                ie.NOTES_DIR = tmpdir

                fake_wav = os.path.join(tmpdir, "sos_ses_test.wav")
                with open(fake_wav, "wb") as f:
                    f.write(b"RIFFtest")

                history = [("Siz", "İmdat"), ("İmdat", "Buradayım")]
                dispatcher = SkillDispatcher(
                    intent_engine=self.engine,
                    ask_filename_fn=lambda: "test_notu",
                    save_sos_audio_fn=lambda: fake_wav,
                    get_history_fn=lambda: history,
                )

                res_time = dispatcher.execute("Saat kaç")
                self.assertEqual(res_time.tag, "time_date")
                self.assertIn("saat", res_time.response.lower())

                res_repeat = dispatcher.execute("Tekrar et")
                self.assertEqual(res_repeat.tag, "repeat_last")
                self.assertIn("saat", res_repeat.response.lower())

                res_file = dispatcher.execute("Dosya oluştur")
                self.assertEqual(res_file.tag, "file")
                self.assertTrue(os.path.exists(os.path.join(tmpdir, "test_notu.txt")))

                res_chat = dispatcher.execute("Sohbeti kaydet")
                self.assertEqual(res_chat.tag, "export_chat")

                panic_sample = PanicAnalysis(0.85, "PANİK / TEHLİKE", True, -8.5, 340.0, 2100.0, 0.22, 0.75, 6.0)
                res_sos = dispatcher.trigger_sos_protocol("UnitTest SOS", panic_analysis=panic_sample)
                self.assertEqual(res_sos.tag, "sos_emergency")
                sos_reports = [n for n in os.listdir(tmpdir) if n.startswith("sos_rapor_") and n.endswith(".json")]
                self.assertEqual(len(sos_reports), 1)
                with open(os.path.join(tmpdir, sos_reports[0]), "r", encoding="utf-8") as rf:
                    data = json.load(rf)
                self.assertEqual(data["trigger"], "UnitTest SOS")
                self.assertEqual(data["blackbox_audio_file"], "sos_ses_test.wav")
                self.assertEqual(data["panic_analysis"]["is_panic"], True)
            finally:
                import imdat_assistant.intent_engine as ie

                ie.SOS_DIR = orig_sos
                ie.NOTES_DIR = orig_notes


class TestV3ModelsAndAlerts(unittest.TestCase):
    def test_imdat_onnx_schema_and_oww_loading(self):
        self.assertTrue(os.path.exists(config.IMDAT_ONNX_PATH), "models/imdat.onnx bulunamadı")
        sess = ort.InferenceSession(config.IMDAT_ONNX_PATH, providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        out = sess.get_outputs()[0]
        self.assertEqual(inp.name, "x.1")
        self.assertEqual(inp.shape[1:], [16, 96])
        self.assertEqual(out.shape[1:], [1])

        if OWW_AVAILABLE:
            from openwakeword.model import Model as OWWModel

            oww = OWWModel(wakeword_models=[config.IMDAT_ONNX_PATH], inference_framework="onnx")
            self.assertIn("imdat", oww.models)
            pred = oww.predict(np.zeros(1280, dtype=np.int16))
            self.assertIn("imdat", pred)

    def test_local_turkish_vosk_stt(self):
        stt = LocalTurkishSTT()
        self.assertTrue(stt.is_vosk_ready(), "vosk-model-small-tr-0.3 yüklenemedi")
        silence_pcm = np.zeros(16000, dtype=np.int16).tobytes()
        text, src = stt.transcribe_pcm(silence_pcm, engine_mode="vosk")
        self.assertIsNone(text)
        self.assertEqual(src, "vosk")

    def test_panic_detector_separates_calm_vs_panic(self):
        detector = PanicDetector(threshold=0.68)
        t = np.arange(16000, dtype=np.float32) / 16000.0
        calm_pcm = np.clip(0.05 * np.sin(2 * np.pi * 130.0 * t) * 32767.0, -32768, 32767).astype(np.int16)
        calm_res = detector.analyze_pcm(calm_pcm, 16000)

        mod = 0.55 + 0.45 * np.maximum(0.0, np.sin(2 * np.pi * 6.0 * t))
        panic_sig = mod * (
            0.35 * np.sin(2 * np.pi * 340.0 * t)
            + 0.28 * np.sin(2 * np.pi * 1700.0 * t)
            + 0.22 * np.sin(2 * np.pi * 2400.0 * t)
        )
        panic_pcm = np.clip(panic_sig * 32767.0, -32768, 32767).astype(np.int16)
        panic_res = detector.analyze_pcm(panic_pcm, 16000)

        self.assertLess(calm_res.panic_score, 0.45)
        self.assertGreaterEqual(panic_res.panic_score, 0.68)
        self.assertTrue(panic_res.is_panic)

    def test_emergency_alert_service_mocked_dispatch(self):
        cfg = config.AppConfig(
            telegram_bot_token="123:TEST",
            telegram_chat_id="456",
            twilio_account_sid="AC123",
            twilio_auth_token="tok",
            twilio_from_number="+1000",
            twilio_to_number="+90555",
            webhook_url="https://example.com/hook",
        )
        svc = EmergencyAlertService(cfg)
        self.assertTrue(svc.has_external_channels())

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = os.path.join(tmpdir, "clip.wav")
            with open(wav_path, "wb") as wf:
                wf.write(b"RIFFdemo")

            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.raise_for_status = MagicMock()

            fake_loc = LocationInfo("İstanbul", "İstanbul", "TR", 41.0082, 28.9784, "https://www.google.com/maps?q=41.00820,28.97840", "mock")
            panic = PanicAnalysis(0.91, "PANİK / TEHLİKE", True, -7.2, 360.0, 2200.0, 0.24, 0.80, 6.2)

            with patch("imdat_assistant.alert_service.fetch_approximate_location", return_value=fake_loc), patch(
                "imdat_assistant.alert_service.requests.post", return_value=mock_resp
            ) as mock_post:
                res = svc.send_sos_alerts("Mock SOS", panic, wav_path, {"ram_used_pct": 42, "disk_free_gb": 100})

            self.assertEqual(set(res.channels_succeeded), {"telegram", "twilio_sms", "webhook"})
            self.assertEqual(res.errors, {})
            # Telegram (sendMessage + sendAudio) + Twilio + Webhook = 4 POST çağrısı
            self.assertEqual(mock_post.call_count, 4)
            called_urls = [c.args[0] for c in mock_post.call_args_list]
            self.assertTrue(any("sendMessage" in u for u in called_urls))
            self.assertTrue(any("sendAudio" in u for u in called_urls))
            self.assertTrue(any("Messages.json" in u for u in called_urls))
            self.assertTrue(any("example.com/hook" in u for u in called_urls))


class TestAudioAndAvatar(unittest.TestCase):
    def test_rms_and_embedding_pooling(self):
        silence = np.zeros(1280, dtype=np.int16)
        loud = np.full(1280, 16000, dtype=np.int16)
        self.assertEqual(compute_rms_level(silence), 0.0)
        self.assertGreater(compute_rms_level(loud), 0.5)

        win = np.ones((1, 12, 96), dtype=np.float32)
        sig = pool_embedding_window(win)
        self.assertEqual(sig.shape, (192,))
        self.assertAlmostEqual(float(np.linalg.norm(sig)), 1.0, places=5)

    def test_custom_wake_verifier_roundtrip(self):
        if not OWW_AVAILABLE:
            self.skipTest("openWakeWord not available")

        from openwakeword.utils import AudioFeatures

        af = AudioFeatures(inference_framework="onnx")
        with tempfile.TemporaryDirectory() as tmpdir:
            profile_path = os.path.join(tmpdir, "voice.npz")
            verifier = CustomWakeVerifier(profile_path=profile_path)
            self.assertFalse(verifier.has_profile())

            rng = np.random.default_rng(42)
            clips = [rng.integers(-5000, 5000, size=22400, dtype=np.int16) for _ in range(2)]
            noise = np.zeros(22400, dtype=np.int16)
            verifier.save_from_clips(clips, noise, af)

            verifier2 = CustomWakeVerifier(profile_path=profile_path)
            self.assertTrue(verifier2.has_profile())

            emb = af.embed_clips(clips[0].reshape(1, -1))
            matched, _ = verifier2.score_live_window(emb[0], vad_score=0.9, rms_level=0.3, threshold=0.5)
            self.assertFalse(matched)
            matched2, sim2 = verifier2.score_live_window(emb[0], vad_score=0.9, rms_level=0.3, threshold=0.5)
            self.assertTrue(matched2)
            self.assertGreater(sim2, 0.8)

    def test_ring_buffer_sos_wav_save(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            import imdat_assistant.audio_engine as ae

            orig_sos = ae.SOS_DIR
            try:
                ae.SOS_DIR = tmpdir
                engine = AudioEngine(config=config.AppConfig())
                for _ in range(5):
                    engine._ring_buffer.append(np.zeros(1280, dtype=np.int16).tobytes())
                wav_path = engine.save_sos_audio()
                self.assertIsNotNone(wav_path)
                self.assertTrue(os.path.exists(wav_path))
                self.assertGreater(os.path.getsize(wav_path), 1000)
            finally:
                ae.SOS_DIR = orig_sos

    def test_avatar_all_states_render(self):
        root = tk.Tk()
        root.withdraw()
        try:
            canvas = HumanAvatarCanvas(root, width=520, height=236)
            for state in ("idle", "listening", "sos", "thinking", "speaking", "calibrating"):
                canvas.set_state(state)
                canvas.set_audio_level(0.7)
                canvas.set_vad_active(True)
                canvas.draw_scene()
                self.assertGreater(len(canvas.find_all()), 10)
            canvas.anim_running = False
        finally:
            root.destroy()

    def test_app_lifecycle_without_mic_blocking(self):
        orig_mainloop = tk.Tk.mainloop

        def patched_mainloop(self_tk):
            self_tk.after(700, self_tk.destroy)
            orig_mainloop(self_tk)

        tk.Tk.mainloop = patched_mainloop
        try:
            app = AssistantApp(start_audio=False)
            self.assertIsNotNone(app.avatar)
            app.avatar.anim_running = False
        finally:
            tk.Tk.mainloop = orig_mainloop


if __name__ == "__main__":
    unittest.main()
