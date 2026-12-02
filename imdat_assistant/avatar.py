"""
Ses şiddetine duyarlı (Audio-Reactive) ve canlı ifadeli İnsan Avatarı Canvas bileşeni.
"""

import math
import random
import tkinter as tk

from imdat_assistant.config import AVATAR_THEMES


class HumanAvatarCanvas(tk.Canvas):
    """
    Tkinter Canvas üzerinde çizilen; doğal aralıklarla göz kırpan,
    gerçek mikrofon ses seviyesine (RMS) göre ses dalgası ve aura yayan,
    konuşurken dudak oynatan (lip-sync) canlı İnsan Avatarı.
    """

    def __init__(self, parent, width=500, height=252, bg="#0b0f19", **kwargs):
        super().__init__(parent, width=width, height=height, bg=bg, highlightthickness=0, **kwargs)
        self.w = width
        self.h = height
        self.cx = width // 2
        self.cy = 122

        self.state = "idle"
        self.audio_level = 0.0
        self.smoothed_level = 0.0
        self.vad_active = False

        self.blink_progress = 0.0
        self.is_blinking = False
        self.mouth_frame = 0
        self.wave_phase = 0.0
        self.breath_phase = 0.0
        self.glow_radius = 96.0
        self.glow_dir = 1
        self.anim_running = True

        self._blink_after_id = None
        self._anim_after_id = None
        self.bind("<Destroy>", self._on_destroy)

        self._schedule_next_blink()
        self._animate()

    def _on_destroy(self, _event=None) -> None:
        self.anim_running = False
        for aid in (self._blink_after_id, self._anim_after_id):
            if aid is not None:
                try:
                    self.after_cancel(aid)
                except Exception:
                    pass

    def set_state(self, new_state: str) -> None:
        """Avatar durumunu günceller ('idle', 'listening', 'sos', 'thinking', 'speaking', 'calibrating')."""
        self.state = new_state
        if new_state != "speaking":
            self.mouth_frame = 0

    def set_audio_level(self, level: float) -> None:
        """Mikrofon veya konuşma ses şiddetini (0.0 - 1.0) günceller."""
        self.audio_level = max(0.0, min(1.0, float(level)))

    def set_vad_active(self, active: bool) -> None:
        """Silero VAD insan konuşması algıladığında görsel tepkiyi tetikler."""
        self.vad_active = bool(active)

    def _schedule_next_blink(self) -> None:
        if not self.anim_running:
            return
        delay_ms = random.randint(2400, 4400)
        self._blink_after_id = self.after(delay_ms, self._start_blink)

    def _start_blink(self) -> None:
        if not self.anim_running:
            return
        self.is_blinking = True
        self.blink_progress = 0.0
        self._step_blink(closing=True)

    def _step_blink(self, closing: bool = True) -> None:
        if not self.anim_running:
            return
        if closing:
            self.blink_progress += 0.35
            if self.blink_progress >= 1.0:
                self.blink_progress = 1.0
                self._blink_after_id = self.after(35, lambda: self._step_blink(closing=False))
            else:
                self._blink_after_id = self.after(20, lambda: self._step_blink(closing=True))
        else:
            self.blink_progress -= 0.35
            if self.blink_progress <= 0.0:
                self.blink_progress = 0.0
                self.is_blinking = False
                self._schedule_next_blink()
            else:
                self._blink_after_id = self.after(20, lambda: self._step_blink(closing=False))

    def _animate(self) -> None:
        if not self.anim_running:
            return

        # Yumuşatılmış ses şiddeti (EMA)
        self.smoothed_level = (self.smoothed_level * 0.65) + (self.audio_level * 0.35)

        pulse_speed = 1.1 if self.state == "sos" else (0.7 if self.state == "listening" else 0.35)
        self.glow_radius += pulse_speed * self.glow_dir
        if self.glow_radius > 103:
            self.glow_dir = -1
        elif self.glow_radius < 93:
            self.glow_dir = 1

        self.wave_phase += 0.22
        self.breath_phase += 0.08

        if self.state == "speaking":
            if int(self.wave_phase * 2.2) % 2 == 0:
                self.mouth_frame = (self.mouth_frame + 1) % 4
        else:
            self.mouth_frame = 0

        self.draw_scene()
        self._anim_after_id = self.after(40, self._animate)

    def draw_scene(self) -> None:
        """Avatar sahnesini mevcut durum ve ses enerjisine göre çizer."""
        self.delete("all")
        theme = AVATAR_THEMES.get(self.state, AVATAR_THEMES["idle"])

        bob_y = math.sin(self.breath_phase) * 1.5
        cx = self.cx
        cy = self.cy + bob_y

        # Ses şiddetine bağlı ekstra aura genişlemesi
        energy_boost = self.smoothed_level * 12.0
        base_r = self.glow_radius + energy_boost

        # 1. Dış Enerji Aurası & Durum Halkaları
        for r_offset, color, w in [
            (15, "#1e293b", 2),
            (8, theme["aura"], 2),
            (0, theme["glow"], 3 if self.vad_active or self.state in ("sos", "speaking") else 2),
        ]:
            r = base_r + r_offset
            self.create_oval(cx - r, cy - r, cx + r, cy + r, outline=color, width=w)

        # SOS Modunda ekstra acil durum radar halkası
        if self.state == "sos":
            pulse_r = base_r + 20 + (math.sin(self.wave_phase * 1.5) * 4)
            self.create_oval(
                cx - pulse_r, cy - pulse_r, cx + pulse_r, cy + pulse_r,
                outline="#fb7185", width=1, dash=(4, 4)
            )

        # 2. Omuzlar ve Boyun
        self.create_rectangle(cx - 22, cy + 48, cx + 22, cy + 92, fill="#fed7aa", outline="")
        self.create_polygon(
            cx - 92, cy + 124,
            cx - 38, cy + 82,
            cx + 38, cy + 82,
            cx + 92, cy + 124,
            cx + 92, cy + 142,
            cx - 92, cy + 142,
            fill="#1e293b", outline="#334155", width=2, smooth=True
        )
        self.create_line(cx - 20, cy + 86, cx, cy + 110, fill=theme["glow"], width=2)
        self.create_line(cx + 20, cy + 86, cx, cy + 110, fill=theme["glow"], width=2)

        # 3. Kulaklar
        self.create_oval(cx - 54, cy - 8, cx - 42, cy + 22, fill="#fcd34d", outline="#f59e0b", width=1)
        self.create_oval(cx + 42, cy - 8, cx + 54, cy + 22, fill="#fcd34d", outline="#f59e0b", width=1)

        # 4. Yüz Ovali
        face_color = "#ffedd5"
        self.create_oval(cx - 46, cy - 56, cx + 46, cy + 64, fill="#fed7aa", outline="")
        self.create_oval(cx - 44, cy - 58, cx + 44, cy + 58, fill=face_color, outline="#f59e0b", width=1)

        # 5. Saç Modeli
        hair_color = "#1e1b4b"
        self.create_arc(
            cx - 50, cy - 72, cx + 50, cy + 14,
            start=0, extent=180, fill=hair_color, outline="#312e81", width=2
        )
        self.create_polygon(cx - 48, cy - 28, cx - 42, cy + 10, cx - 34, cy - 18, fill=hair_color, smooth=True)
        self.create_polygon(cx + 48, cy - 28, cx + 42, cy + 10, cx + 34, cy - 18, fill=hair_color, smooth=True)

        # 6. Kaşlar (Duygu İfadesi)
        eyebrow_y = cy - 18
        if self.state in ("listening", "sos", "calibrating"):
            eyebrow_y -= 4
        elif self.state == "thinking":
            eyebrow_y += 1

        self.create_line(cx - 34, eyebrow_y + 2, cx - 12, eyebrow_y - 2, fill="#312e81", width=3, capstyle=tk.ROUND)
        self.create_line(cx + 12, eyebrow_y - 2, cx + 34, eyebrow_y + 2, fill="#312e81", width=3, capstyle=tk.ROUND)

        # 7. Gözler (Canlı iris + Göz Kırpma)
        eye_y = cy - 2
        eye_spacing = 22
        eye_w = 13
        eye_h = 10 if self.state in ("sos", "listening") else 9

        for ex in (cx - eye_spacing, cx + eye_spacing):
            self.create_oval(
                ex - eye_w, eye_y - eye_h, ex + eye_w, eye_y + eye_h,
                fill="#ffffff", outline="#cbd5e1", width=1
            )
            iris_r = 6
            self.create_oval(ex - iris_r, eye_y - iris_r, ex + iris_r, eye_y + iris_r, fill=theme["iris"], outline="")
            pupil_r = 3
            self.create_oval(ex - pupil_r, eye_y - pupil_r, ex + pupil_r, eye_y + pupil_r, fill="#0f172a", outline="")
            self.create_oval(ex - 3, eye_y - 3, ex - 1, eye_y - 1, fill="#ffffff", outline="")

            if self.blink_progress > 0.05:
                lid_h = int((eye_h * 2 + 4) * self.blink_progress)
                self.create_rectangle(
                    ex - eye_w - 2, eye_y - eye_h - 2,
                    ex + eye_w + 2, eye_y - eye_h + lid_h,
                    fill=face_color, outline="#f59e0b", width=1
                )

        # 8. Burun
        self.create_line(cx, cy + 2, cx + 3, cy + 15, fill="#f59e0b", width=2, capstyle=tk.ROUND)
        self.create_line(cx - 3, cy + 17, cx + 3, cy + 17, fill="#f59e0b", width=2, capstyle=tk.ROUND)

        # 9. Dudak & Ağız (Lip-Sync)
        mouth_y = cy + 36
        if self.state == "speaking":
            if self.mouth_frame == 0:
                self.create_oval(cx - 14, mouth_y - 4, cx + 14, mouth_y + 4, fill="#e11d48", outline="#be123c", width=1)
                self.create_rectangle(cx - 8, mouth_y - 2, cx + 8, mouth_y, fill="#ffffff", outline="")
            elif self.mouth_frame == 1:
                self.create_oval(cx - 16, mouth_y - 6, cx + 16, mouth_y + 7, fill="#9f1239", outline="#be123c", width=1)
                self.create_rectangle(cx - 10, mouth_y - 3, cx + 10, mouth_y - 1, fill="#ffffff", outline="")
            elif self.mouth_frame == 2:
                self.create_oval(cx - 10, mouth_y - 7, cx + 10, mouth_y + 7, fill="#881337", outline="#be123c", width=1)
            else:
                self.create_arc(cx - 15, mouth_y - 6, cx + 15, mouth_y + 6, start=0, extent=-180, fill="#e11d48", outline="#be123c", width=1)
        elif self.state in ("listening", "sos", "calibrating"):
            self.create_oval(cx - 12, mouth_y - 2, cx + 12, mouth_y + 5, fill="#e11d48", outline="#be123c", width=1)
            self.create_rectangle(cx - 6, mouth_y, cx + 6, mouth_y + 2, fill="#ffffff", outline="")
        else:
            self.create_arc(
                cx - 15, mouth_y - 8, cx + 15, mouth_y + 6,
                start=200, extent=140, style=tk.ARC, outline="#be123c", width=3
            )

        # 10. Alt Bölüm: Gerçek Ses Şiddetine Duyarlı Equalizer (20 Çubuk)
        bar_count = 20
        bar_w = 5
        spacing = 11
        start_x = cx - ((bar_count * spacing) // 2) + 3
        base_y = self.cy + 114

        for i in range(bar_count):
            bx = start_x + (i * spacing)
            center_weight = 1.0 - (abs(i - (bar_count - 1) / 2.0) / (bar_count / 2.0)) * 0.45
            if self.state == "speaking":
                amp = (math.sin(self.wave_phase * 2.6 + i * 0.6) * 10 + 12 + self.smoothed_level * 12) * center_weight
            elif self.state in ("sos", "listening", "calibrating"):
                live_gain = 18 * self.smoothed_level
                amp = (math.sin(self.wave_phase * 2.0 + i * 0.5) * 4 + 6 + live_gain) * center_weight
            elif self.state == "thinking":
                amp = (math.sin(self.wave_phase * 1.4 + i * 0.8) * 5 + 6) * center_weight
            else:
                live_gain = 14 * self.smoothed_level if self.vad_active else 4 * self.smoothed_level
                amp = (math.sin(self.wave_phase * 0.8 + i * 0.3) * 2.5 + 3.5 + live_gain) * center_weight

            self.create_line(
                bx, base_y - amp, bx, base_y + amp,
                fill=theme["glow"], width=bar_w, capstyle=tk.ROUND
            )
