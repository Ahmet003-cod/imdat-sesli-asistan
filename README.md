<div align="center">

![İMDAT v3.0 Banner](assets/banner.png)

# 🚨 İMDAT v3.0 — Çevrimdışı Türkçe KWS, Panik Analizli (SER) & Konumlu SOS Acil Yardım Asistanı

**Özel Konuşmacıdan Bağımsız `imdat.onnx` Uyandırma Modeli · Yerel Çevrimdışı Vosk Türkçe STT · Akustik Panik Sesi Tanıma (SER) · 5 Saniyelik Kara Kutu + Telegram / Twilio SMS / Webhook Konum Bildirimi**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![openWakeWord](https://img.shields.io/badge/KWS-imdat.onnx%20(801%20KB)-005F9E?style=for-the-badge)](models/imdat.onnx)
[![Vosk Offline](https://img.shields.io/badge/STT-Vosk%20Türkçe%20Offline-008055?style=for-the-badge)](https://alphacephei.com/vosk/models)
[![Silero VAD](https://img.shields.io/badge/VAD-Silero%20ONNX-6E40C9?style=for-the-badge)](https://github.com/snakers4/silero-vad)
[![TensorFlow](https://img.shields.io/badge/NLP-Hibrit%20Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

</div>

---

**İMDAT v3.0**, özellikle acil durumlarda internete veya bulut API'lerine bağımlı kalmadan **tamamen yerel CPU üzerinde** çalışabilen, Türkçe konuşabilen ve tehlike/bağırma anlarını ses akustiğinden otomatik algılayabilen gerçek zamanlı bir acil yardım asistanıdır.

Klasik "kayıt al → Google'a gönder → bekle" tabanlı öğrenci projelerinden farklı olarak; **konuşmacıdan bağımsız özel eğitilmiş ONNX uyandırma modeli (`models/imdat.onnx`)**, **çevrimdışı Türkçe Vosk STT**, **6 öznitelikli akustik panik dedektörü (`PanicDetector`)**, **5 saniyelik kesintisiz RAM Kara Kutu tamponu** ve **Telegram / Twilio SMS / Webhook harita konum uyarısı** aynı tek-akışlı mimaride birleştirilmiştir.

---

## 🔥 Projeyi Benzerlerinden Ayıran 6 Özgün Özellik

| Özellik | Klasik Sesli Asistanlar | **İMDAT v3.0** |
| :--- | :--- | :--- |
| **1. Türkçe `"İmdat"` KWS (`imdat.onnx`)** | Hazır İngilizce `"Alexa/Jarvis"` veya her şeyi buluta gönderen STT döngüsü | Çoklu Türkçe konuşmacı + `0-20 dB` SNR gürültü ve oda yankısı ile eğitilmiş **801.4 KB `models/imdat.onnx`** (`openWakeWord` uyumlu) |
| **2. İnternetsiz Türkçe STT (`LocalTurkishSTT`)** | Yalnızca Google Web Speech API (internet kesilince tamamen durur) | Öncelikli çevrimdışı **`vosk-model-small-tr-0.3`** + isteğe bağlı Google yedeği (`vosk` / `auto` / `google`) + Türkçe yol/kısa-yol (`GetShortPathNameW`) koruması |
| **3. Akustik Panik Sesi Tanıma (`SER`)** | Ne söylendiğine bakar; bağırma veya korku tonunu ayırt edemez | `dBFS`, `F0` perde, spektral centroid, yüksek bant enerji oranı, `ZCR` ve hece patlama hızı ile **%68+** panikte **otomatik SOS** yükseltmesi |
| **4. 5 sn Dairesel Kara Kutu & VAD Sıfır Kırpma** | Tetikleme sonrası kayda başlar, ilk kelimeler kesilir | `deque(maxlen=62)` RAM tamponu ile geçmiş 5 sn + `0.4 sn` Pre-Roll + **Silero VAD** ile cümle sonu algılama |
| **5. Gerçek Konum + Telegram / SMS / Webhook SOS** | Yalnızca ekrana yazı veya yerel ses uyarısı verir | Yaklaşık koordinat / **Google Haritalar** linki + son 5 sn `.wav` kaydı + `.json` raporunu Telegram, Twilio SMS ve Webhook'a iletir |
| **6. Ölçülmüş FAR / FRR / Gecikme Kıyaslaması** | Yalnızca "çalışıyor" iddiası içerir | Ayrılmış `550` kliplik değerlendirme kümesinde **FAR/FRR eşik taraması, SNR dayanıklılığı ve CPU gecikme** ölçümü (`benchmarks/results.json`) |

---

## 🖥️ Arayüz ve Canlı Avatar Ön İzlemesi

![İMDAT v3.0 Uygulama Arayüzü](assets/ui_preview.png)

> **v3.0 Arayüz Yenilikleri:** Üst bölümde **3 modlu Uyandırma Seçici** (`Hibrit`, `Çevrimdışı imdat.onnx`, `Yerel STT`), **3 modlu STT Seçici** (`Vosk Çevrimdışı`, `Oto Vosk->Google`, `Google`), gerçek zamanlı **SER Panik Göstergesi** (`SER: Sakin` / `SER: PANİK`) ve **`⚙️ SOS Bildirim`** yapılandırma penceresi yer alır.

### 🎭 Duygu ve Ses Şiddetine Duyarlı Canlı İnsan Avatarı
Avatar yalnızca dekoratif bir simge değil; anlık durum ve ses genliğine bağlı fiziksel animasyon üretir:

![Canlı Avatar Durumları](assets/avatar_states.png)

- **🔵 Hazır (Bekleme):** Doğal göz kırpma döngüsü ve hafif nefes alma animasyonu.
- **🟢 Dinliyor (VAD Aktif):** Göz bebekleri odaklanır, ses şiddeti barları anlık mikrofon enerjisiyle yükselir.
- **🔴 ACİL İMDAT / PANİK (SOS):** Kırmızı uyarı halkaları büyür, kaş ve göz ifadesi endişe/tehlike moduna geçer.
- **🟡 Konuşuyor (Lip-Sync):** Windows Türkçe TTS (`Tolga`) çıkışına senkronize ağız açıklığı ve vurgu animasyonu.

---

## 🧠 Sistem Mimarisi (v3.0)

![İMDAT v3.0 Sistem Mimarisi](assets/architecture.png)

### Katmanların Çalışma Akışı

1. **Tek Akışlı Ses Motoru (`imdat_assistant/audio_engine.py`):**
   - `16000 Hz`, 16-bit mono, `1280` örneklik (`80 ms`) karelerle mikrofonu okur.
   - Her kare kesintisiz olarak **5 saniyelik dairesel tampona (`deque(maxlen=62)`)** kaydedilir.
   - **Silero VAD** her karede insan konuşma olasılığını ölçer; sessizlikte STT/NLP kaynak tüketimi sıfırdır.
2. **Özel `models/imdat.onnx` + Kişisel Ses İzi (`CustomWakeVerifier`):**
   - `openWakeWord` içindeki `AudioFeatures` (`melspectrogram.onnx` + `embedding_model.onnx`) boru hattından geçen **`(16, 96)`** konuşma gömme tensörü üzerinde çalışır; arka arkaya `2` kare doğrulama ile yanlış pozitifleri bastırır.
   - Ek olarak kullanıcı **`🎙️ 'İmdat' Öğret`** düğmesiyle 3 örnek vererek **192 boyutlu L2-normalize kişisel ses izini** (`models/imdat_voice_profile.npz`) yerel olarak oluşturabilir.
3. **Çevrimdışı Türkçe STT Motoru (`imdat_assistant/stt_engine.py`):**
   - **`vosk-model-small-tr-0.3`** modelini internetsiz çalıştırır; `LocalTurkishSTT._vosk_safe_path()` ile Windows'ta Türkçe/Unicode dizin yollarında (`Masaüstü\yardım` gibi) C++ Vosk yükleme hatalarını göreli yol / `GetShortPathNameW` üzerinden çözer.
   - İsteğe bağlı `auto` modunda önce Vosk'u dener, sonuç boşsa Google STT yedeğine düşer.
4. **Akustik Panik Sesi Tanıma — SER (`imdat_assistant/panic_detector.py`):**
   - Konuşmanın ham içeriğinden bağımsız olarak 6 akustik öznitelik çıkarır:
     - `rms_db` (RMS enerji şiddeti, dBFS)
     - `pitch_hz` (otokorelasyon ile `80–550 Hz` temel frekans `F0`)
     - `spectral_centroid_hz` (spektral ağırlık merkezi)
     - `high_band_ratio` (`1500–6000 Hz` / `100–1500 Hz` tiz gerilim oranı)
     - `zcr` (sıfır geçiş oranı)
     - `onset_rate` (enerji / hece patlama hızı)
   - Panik skoru `>= %68` olduğunda sıradan komutlar bile **otomatik SOS yükseltmesine** alınabilir.
5. **Türkçe Hibrit Niyet & Beceri Motoru (`imdat_assistant/intent_engine.py`):**
   - `imdat_model.keras` yapay sinir ağı çıktısını Türkçe karakter normalizasyonu (`İ→i`, `çğıöşü`) ve token/dizi benzerliği ile birleştirir.
6. **Kara Kutu + Gerçek Acil Bildirim Servisi (`imdat_assistant/alert_service.py`):**
   - Tetikleme anında `sos_kayitlari/` içine son 5 sn `.wav` kaydı ve sistem teşhisi + konum + SER raporunu içeren `.json` dosyası yazar.
   - Yapılandırıldıysa yaklaşık koordinat / Google Haritalar linkiyle birlikte **Telegram (`sendMessage` + `sendAudio`/`sendDocument`)**, **Twilio SMS** ve özel **Webhook** uç noktalarına bildirim gönderir.

---

## 📊 Deneysel Değerlendirme ve Benchmark Sonuçları

![İMDAT v3.0 Performans Grafikleri](assets/benchmark_chart.png)

> **Değerlendirme Metodolojisi ve Şeffaflık Notu:** Aşağıdaki ölçümler [`scripts/benchmark_imdat.py`](scripts/benchmark_imdat.py) ile [`benchmarks/results.json`](benchmarks/results.json) içine kaydedilmiştir. Test kümesi (`data/eval_dataset.npz`), eğitim verisinden ifade/konuşmacı/tempo bazında ayrılmış **550 değerlendirme klibinden** (`110` pozitif `"İmdat"` varyasyonu, `440` fonetik olarak yakın zorlu Türkçe negatif ve günlük konuşma) oluşur. Çoklu konuşmacı Edge Neural TTS (`tr-TR-AhmetNeural`, `tr-TR-EmelNeural`) + yerel SAPI5 (`Tolga`) üzerinde sentetik oda yankısı (RIR) ve `0–20 dB` SNR gürültü uygulanmıştır; değerler gerçek çok kişili stüdyo korpusu yerine kontrollü çoklu-konuşmacı sentetik/akustik test setini temsil eder.

### 1. Streaming `imdat.onnx` Eşik (Threshold) Taraması (`min_consec = 2`, 550 Klip)

| Eşik | FAR (%) | FRR (%) | Precision (%) | Recall (%) | F1 (%) | FA / Saat |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.10` | `20.45%` | `10.00%` | `52.38%` | `90.00%` | `66.22%` | `306.82` |
| `0.20` | `10.68%` | `12.73%` | `67.13%` | `87.27%` | `75.89%` | `160.23` |
| `0.30` | `7.27%` | `20.91%` | `73.11%` | `79.09%` | `75.98%` | `109.09` |
| `0.40` | `4.55%` | `28.18%` | `79.80%` | `71.82%` | `75.60%` | `68.18` |
| **`0.50` (Varsayılan)** | **`3.41%`** | **`32.73%`** | **`83.15%`** | **`67.27%`** | **`74.37%`** | **`51.14`** |
| `0.60` | `0.23%` | `76.36%` | `96.30%` | `23.64%` | `37.96%` | `3.41` |
| `0.70` | `0.23%` | `79.09%` | `95.83%` | `20.91%` | `34.33%` | `3.41` |
| `0.80` | `0.00%` | `86.36%` | `100.00%` | `13.64%` | `24.00%` | `0.00` |
| `0.90` | `0.00%` | `98.18%` | `100.00%` | `1.82%` | `3.57%` | `0.00` |

### 2. Gürültü (SNR) Seviyelerine Göre Dayanıklılık (`Eşik = 0.50`)

| Koşul | Örnek Sayısı | FAR (%) | FRR (%) | Precision (%) | Recall (%) | F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Temiz (Clean)** | `90` | `1.47%` | `27.27%` | `94.12%` | `72.73%` | `82.05%` |
| **15 dB SNR** | `90` | `1.47%` | `9.09%` | `95.24%` | `90.91%` | `93.02%` |
| **10 dB SNR** | `90` | `7.35%` | `36.36%` | `73.68%` | `63.64%` | `68.29%` |
| **5 dB SNR** | `90` | `7.35%` | `40.91%` | `72.22%` | `59.09%` | `65.00%` |
| **0 dB SNR** | `190` | `1.79%` | `50.00%` | `78.57%` | `50.00%` | `61.11%` |

### 3. Bileşen CPU Gecikmeleri ve SER Ayrıştırma Performansı

| Bileşen | Ortalama Gecikme | p95 Gecikme | Açıklama |
| :--- | :---: | :---: | :--- |
| `imdat.onnx` Çıkarım | **`0.05 ms`** | `0.06 ms` | `ONNX Runtime` üzerinde gömme sınıflandırması |
| `Silero VAD` (`80 ms` kare) | **`0.57 ms`** | `0.87 ms` | Konuşma / sessizlik kapısı |
| `PanicDetector` (SER `2.4 sn`) | **`1.24 ms`** | `1.96 ms` | 6 akustik öznitelik çıkarımı |
| Hibrit Niyet Motoru (`Keras`) | **`83.29 ms`** | `92.04 ms` | Türkçe normalizasyon + NLP sınıflandırma |
| `Vosk` Türkçe STT (`1.5 sn`) | **`320.48 ms`** | `373.50 ms` | Tamamen çevrimdışı kelime çözme |

- **SER Panik Ayrıştırma Skoru:** Sakin konuşma ortalaması **`0.001`**, panik/bağırma konuşma ortalaması **`0.9887`**, ayrım farkı **`+0.9877`**.

---

## 🗣️ Desteklenen Komutlar ve Beceriler

| Kategori | Örnek Sesli / Yazılı Komutlar | Asistanın Yaptığı İşlem |
| :--- | :--- | :--- |
| **🚨 Acil SOS (Kara Kutu & Bildirim)** | `"Acil durum"`, `"SOS başlat"`, `"İmdat"`, yüksek panik skoru | 5 sn ses (`.wav`) + sistem/konum/SER olay raporu (`.json`) kaydeder; Telegram / Twilio SMS / Webhook iletilebilir |
| **🏥 İlk Yardım & 112** | `"İlk yardım"`, `"Ambulans numarası"`, `"112"` | 112 acil yönlendirmesi ve temel güvenli ilk yardım rehberi verir |
| **📊 Sistem Teşhisi** | `"Sistem durumu"`, `"RAM ne kadar"`, `"İnternet var mı"` | Anlık RAM yüzdesi, boş disk alanı ve internet erişim durumunu raporlar |
| **📝 Not / Dosya Oluşturma** | `"Dosya oluştur"`, `"Not al"`, `"Yeni dosya aç"` | Dosya adını sorar ve `notlar/` klasörüne tarihli `.txt` kaydeder |
| **🕐 Saat & Tarih** | `"Saat kaç"`, `"Bugün günlerden ne"` | Güncel Türkçe tarih, gün ve saat bilgisini seslendirir |
| **🔁 Hafıza & Dışa Aktarma** | `"Tekrar et"`, `"Sohbeti kaydet"` | Son yanıtı yineler veya sohbet geçmişini `notlar/` altına kaydeder |
| **👋 Kapatma** | `"Kapat"`, `"Dur"`, `"Çıkış"`, `"Stop"` | Ses akışı ve tüm kaynakları temiz kapatır |

---

## 🚀 Kurulum ve Çalıştırma (Sanal Ortam / `venv`)

### 1. Depoyu İndirin ve Sanal Ortamı Kurun

```powershell
git clone https://github.com/Ahmet003-cod/imdat-sesli-asistan.git
cd imdat-sesli-asistan

python -m venv files/venv
.\files\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Çevrimdışı Türkçe Vosk Modelini Kurun

Depo boyutunu küçük tutmak için `models/vosk-model-small-tr-0.3/` klasörü `.gitignore` ile hariç tutulmuştur (`models/imdat.onnx` ise doğrudan depoda gelir). Çevrimdışı Türkçe STT için modeli indirip çıkarın:

```powershell
Invoke-WebRequest -Uri "https://alphacephei.com/vosk/models/vosk-model-small-tr-0.3.zip" -OutFile "models\vosk-model-small-tr-0.3.zip"
Expand-Archive -Path "models\vosk-model-small-tr-0.3.zip" -DestinationPath "models" -Force
Remove-Item "models\vosk-model-small-tr-0.3.zip"
```

### 3. Uygulamayı Başlatın

**Yöntem A (Çift Tıkla):** `baslat.bat` dosyasını çalıştırın.  
**Yöntem B (Sanal Ortamdan):**
```powershell
.\files\venv\Scripts\python.exe main.py
```
> **Not:** `main.py`, global `python` ile başlatılsa bile `files\venv` sanal ortamını otomatik algılayıp kendini doğru Python yorumlayıcısı ile yeniden başlatır.

### 4. Telegram / Twilio SMS / Webhook Konum Bildirimi Ayarlama

Uygulamadaki **`⚙️ SOS Bildirim`** düğmesini açarak ayarları kaydedebilirsiniz (`config.json` yerel kalır, `.gitignore` tarafından Git'e gönderilmez):
- **Telegram Bot:** Bot Token (`BotFather`) + Chat ID (`userinfobot`) girerek mesaj, Google Haritalar bağlantısı ve son 5 sn `.wav` ses kaydı gönderebilirsiniz.
- **Twilio SMS:** Account SID, Auth Token, gönderici Twilio numarası ve alıcı acil telefon numarası.
- **Webhook:** JSON acil durum paketi almak için özel HTTP/HTTPS uç noktası (Home Assistant, n8n, Slack vb.).

---

## 🔬 Özel `imdat.onnx` Eğitimi ve Benchmark Yeniden Çalıştırma

Kendi ses kayıtlarınızı veya ek Türkçe cümleleri ekleyerek `models/imdat.onnx` modelini yeniden eğitmek ve performans tablolarını güncellemek için:

```powershell
# 1. Özel speaker-independent models/imdat.onnx ve data/eval_dataset.npz üretimi
.\files\venv\Scripts\python.exe scripts/train_imdat_onnx.py

# 2. FAR / FRR, SNR, CPU gecikmesi ve SER testlerini çalıştırıp benchmarks/results.json üretme
.\files\venv\Scripts\python.exe scripts/benchmark_imdat.py
```

---

## 📁 Proje Dosya Yapısı

```text
imdat-sesli-asistan/
├── main.py                      # Otomatik venv yönlendirmeli ana başlatıcı
├── intents.json                 # Türkçe/İngilizce niyet kalıpları ve yanıtlar
├── requirements.txt             # Python bağımlılıkları
├── baslat.bat                   # Windows tek tıkla başlatma betiği
├── .gitignore                   # venv, veri önbelleği, Vosk ve yerel sırlar
├── imdat_model.keras            # Eğitilmiş Keras niyet sınıflandırma modeli
├── imdat_model_words.pkl        # Niyet kelime sözlüğü
├── imdat_model_intents.pkl      # Niyet etiketleri
├── models/
│   ├── imdat.onnx               # Özel eğitilmiş openWakeWord uyumlu 'İmdat' modeli (801 KB)
│   └── vosk-model-small-tr-0.3/ # Çevrimdışı Türkçe Vosk STT modeli (kurulumla indirilir)
├── imdat_assistant/
│   ├── __init__.py
│   ├── config.py                # Yol, eşik, SER ve SOS yapılandırma yönetimi
│   ├── audio_engine.py          # PyAudio + Silero VAD + Ring Buffer + imdat.onnx + Ses İzi
│   ├── stt_engine.py            # Çevrimdışı Vosk Türkçe STT + Google yedeği
│   ├── panic_detector.py        # 6 öznitelikli akustik SER panik tanıma modülü
│   ├── alert_service.py         # Konum + Telegram / Twilio SMS / Webhook acil bildirim
│   ├── intent_engine.py         # Türkçe hibrit NLP + SOS/Sistem/Not becerileri
│   ├── avatar.py                # Ses şiddeti ve duyguya duyarlı canlı İnsan Avatarı
│   ├── tts_engine.py            # Windows Tolga Türkçe TTS motoru
│   └── ui.py                    # Tkinter v3.0 arayüzü ve SOS yapılandırma penceresi
├── scripts/
│   ├── train_imdat_onnx.py      # Çoklu konuşmacı + 0-20dB SNR imdat.onnx eğitim betiği
│   └── benchmark_imdat.py       # FAR/FRR, SNR, CPU gecikme ve SER ölçüm betiği
├── benchmarks/
│   └── results.json             # Son benchmark ölçüm çıktıları
├── tests/
│   └── test_assistant.py        # Otomatik birim ve yaşam döngüsü testleri
├── assets/
│   ├── banner.png               # Proje banner görseli
│   ├── ui_preview.png           # v3.0 canlı uygulama arayüzü
│   ├── avatar_states.png        # 4 durumlu canlı insan avatarı
│   ├── architecture.png         # 7 aşamalı v3.0 sistem mimarisi
│   └── benchmark_chart.png      # FAR/FRR, SNR ve CPU gecikme grafiği
└── files/                       # Yedek dosyalar ve yerel sanal ortam (venv)
```

---

## 🧪 Testleri Çalıştırma

Tüm modüllerin (Türkçe normalizasyon, hibrit niyet skorlama, SOS kara kutu kaydı, ses izi eşleme, `imdat.onnx` yükleme, SER panik skorlaması, `LocalTurkishSTT`, `EmergencyAlertService`, avatar durumları ve UI yaşam döngüsü) doğrulanması için:

```powershell
.\files\venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 📄 Lisans

Bu proje **MIT Lisansı** altında lisanslanmıştır — ayrıntılar için [LICENSE](LICENSE) dosyasına bakabilirsiniz.  
**Copyright (c) 2026 Ahmet Gün**
