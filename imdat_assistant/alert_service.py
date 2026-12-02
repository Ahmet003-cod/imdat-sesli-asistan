"""
Gerçek Acil Durum Bildirim (Telegram Bot, Twilio SMS, Webhook) ve Konum Servisi.
"""

import datetime
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import requests

from imdat_assistant.config import AppConfig
from imdat_assistant.panic_detector import PanicAnalysis


@dataclass
class LocationInfo:
    """IP tabanlı yaklaşık konum ve Google Haritalar bağlantısı."""

    city: str = "Bilinmiyor"
    region: str = "Bilinmiyor"
    country: str = "TR"
    lat: Optional[float] = None
    lon: Optional[float] = None
    maps_url: str = ""
    source: str = "offline"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "city": self.city,
            "region": self.region,
            "country": self.country,
            "lat": self.lat,
            "lon": self.lon,
            "maps_url": self.maps_url,
            "source": self.source,
        }


@dataclass
class AlertDispatchResult:
    """Dış acil durum bildirimlerinin gönderim özeti."""

    channels_attempted: List[str] = field(default_factory=list)
    channels_succeeded: List[str] = field(default_factory=list)
    errors: Dict[str, str] = field(default_factory=dict)
    location: LocationInfo = field(default_factory=LocationInfo)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "channels_attempted": self.channels_attempted,
            "channels_succeeded": self.channels_succeeded,
            "errors": self.errors,
            "location": self.location.to_dict(),
        }


def fetch_approximate_location(timeout: float = 2.5) -> LocationInfo:
    """IP tabanlı yaklaşık koordinat ve Google Haritalar bağlantısını alır."""
    providers = [
        ("https://ipapi.co/json/", "ipapi.co"),
        ("http://ip-api.com/json/", "ip-api.com"),
    ]
    for url, src_name in providers:
        try:
            resp = requests.get(url, timeout=timeout)
            if resp.status_code != 200:
                continue
            data = resp.json()
            lat = data.get("latitude") if "latitude" in data else data.get("lat")
            lon = data.get("longitude") if "longitude" in data else data.get("lon")
            city = data.get("city") or "Bilinmiyor"
            region = data.get("region") or data.get("regionName") or "Bilinmiyor"
            country = data.get("country_code") or data.get("countryCode") or "TR"
            if lat is not None and lon is not None:
                lat_f, lon_f = float(lat), float(lon)
                return LocationInfo(
                    city=str(city),
                    region=str(region),
                    country=str(country),
                    lat=lat_f,
                    lon=lon_f,
                    maps_url=f"https://www.google.com/maps?q={lat_f:.5f},{lon_f:.5f}",
                    source=src_name,
                )
        except Exception:
            continue

    return LocationInfo(source="offline")


class EmergencyAlertService:
    """Telegram, Twilio SMS ve Webhook üzerinden gerçek konum + kara kutu ses bildirimi gönderir."""

    def __init__(self, config: AppConfig):
        self.config = config

    def has_external_channels(self) -> bool:
        return bool(
            (self.config.telegram_bot_token and self.config.telegram_chat_id)
            or (
                self.config.twilio_account_sid
                and self.config.twilio_auth_token
                and self.config.twilio_from_number
                and self.config.twilio_to_number
            )
            or self.config.webhook_url
        )

    def send_sos_alerts(
        self,
        reason: str,
        panic_analysis: Optional[PanicAnalysis],
        wav_path: Optional[str],
        diagnostics: Dict[str, Any],
    ) -> AlertDispatchResult:
        """Yapılandırılmış tüm acil durum kanallarını çalıştırır ve sonucu döndürür."""
        location = fetch_approximate_location()
        result = AlertDispatchResult(location=location)

        timestamp = datetime.datetime.now().strftime("%d.%m.%Y %H:%M:%S")
        panic_line = (
            f"{panic_analysis.label} (%{int(panic_analysis.panic_score * 100)}, "
            f"F0={panic_analysis.pitch_hz}Hz, {panic_analysis.rms_db}dBFS)"
            if panic_analysis
            else "Bilinmiyor"
        )
        loc_text = (
            f"{location.city}, {location.region} ({location.maps_url})"
            if location.maps_url
            else "Çevrimdışı (konum alınamadı)"
        )

        message_text = (
            f"🚨 *ACİL İMDAT ÇAĞRISI*\n"
            f"👤 Kişi/Not: {self.config.emergency_contact_name}\n"
            f"🕒 Zaman: {timestamp}\n"
            f"📌 Tetikleyici: {reason}\n"
            f"🎙️ Ses/Duygu (SER): {panic_line}\n"
            f"📍 Yaklaşık Konum: {loc_text}\n"
            f"💻 Sistem: RAM %{diagnostics.get('ram_used_pct', '?')} | "
            f"Disk {diagnostics.get('disk_free_gb', '?')} GB boş"
        )

        # 1. Telegram Bot API
        if self.config.telegram_bot_token and self.config.telegram_chat_id:
            result.channels_attempted.append("telegram")
            try:
                self._send_telegram(message_text, wav_path)
                result.channels_succeeded.append("telegram")
            except Exception as exc:
                result.errors["telegram"] = str(exc)

        # 2. Twilio SMS API
        if (
            self.config.twilio_account_sid
            and self.config.twilio_auth_token
            and self.config.twilio_from_number
            and self.config.twilio_to_number
        ):
            result.channels_attempted.append("twilio_sms")
            sms_body = (
                f"ACIL IMDAT! Tetik: {reason}. SER: {panic_line}. "
                f"Konum: {location.maps_url or 'Cevrimdisi'} ({timestamp})"
            )[:300]
            try:
                self._send_twilio_sms(sms_body)
                result.channels_succeeded.append("twilio_sms")
            except Exception as exc:
                result.errors["twilio_sms"] = str(exc)

        # 3. Genel Webhook (n8n / IFTTT / Make)
        if self.config.webhook_url:
            result.channels_attempted.append("webhook")
            payload = {
                "event": "imdat_sos",
                "timestamp": datetime.datetime.now().isoformat(),
                "reason": reason,
                "contact_name": self.config.emergency_contact_name,
                "panic": panic_analysis.__dict__ if panic_analysis else None,
                "location": location.to_dict(),
                "diagnostics": diagnostics,
                "audio_file": os.path.basename(wav_path) if wav_path else None,
            }
            try:
                resp = requests.post(self.config.webhook_url, json=payload, timeout=5)
                resp.raise_for_status()
                result.channels_succeeded.append("webhook")
            except Exception as exc:
                result.errors["webhook"] = str(exc)

        return result

    def _send_telegram(self, text: str, wav_path: Optional[str]) -> None:
        token = self.config.telegram_bot_token.strip()
        chat_id = self.config.telegram_chat_id.strip()
        base_url = f"https://api.telegram.org/bot{token}"

        resp = requests.post(
            f"{base_url}/sendMessage",
            json={"chat_id": chat_id, "text": text, "parse_mode": "Markdown"},
            timeout=6,
        )
        resp.raise_for_status()

        if wav_path and os.path.exists(wav_path):
            with open(wav_path, "rb") as af:
                files = {"audio": (os.path.basename(wav_path), af, "audio/wav")}
                audio_resp = requests.post(
                    f"{base_url}/sendAudio",
                    data={"chat_id": chat_id, "caption": "🎙️ 5 sn Kara Kutu Acil Ses Kaydı"},
                    files=files,
                    timeout=10,
                )
            if audio_resp.status_code >= 400:
                with open(wav_path, "rb") as df:
                    doc_resp = requests.post(
                        f"{base_url}/sendDocument",
                        data={"chat_id": chat_id, "caption": "🎙️ 5 sn Kara Kutu Acil Ses Kaydı"},
                        files={"document": (os.path.basename(wav_path), df, "audio/wav")},
                        timeout=10,
                    )
                    doc_resp.raise_for_status()

    def _send_twilio_sms(self, body: str) -> None:
        sid = self.config.twilio_account_sid.strip()
        token = self.config.twilio_auth_token.strip()
        url = f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"
        resp = requests.post(
            url,
            auth=(sid, token),
            data={
                "From": self.config.twilio_from_number.strip(),
                "To": self.config.twilio_to_number.strip(),
                "Body": body,
            },
            timeout=6,
        )
        resp.raise_for_status()
