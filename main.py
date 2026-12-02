"""
İmdat v2.0 - Silero VAD, openWakeWord (ONNX) ve Türkçe Hibrit Yapay Zeka
Destekli Sesli Acil Yardım & Destek Asistanı (Giriş Noktası)
"""

import os
import subprocess
import sys

# Otomatik sanal ortam (venv) yönlendirmesi:
# Global "python main.py" ile açıldığında kütüphanelerin yüklü olduğu venv'e geçer.
_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
_VENV_CANDIDATES = [
    os.path.join(_ROOT_DIR, "files", "venv", "Scripts", "python.exe"),
    os.path.join(_ROOT_DIR, "venv", "Scripts", "python.exe"),
    os.path.join(os.path.dirname(_ROOT_DIR), "files", "venv", "Scripts", "python.exe"),
]

for _venv_py in _VENV_CANDIDATES:
    if os.path.exists(_venv_py) and os.path.abspath(sys.executable).lower() != os.path.abspath(_venv_py).lower():
        try:
            import openwakeword  # noqa: F401
            import neuralintents  # noqa: F401
        except ImportError:
            sys.exit(subprocess.call([_venv_py] + sys.argv))

from imdat_assistant import AssistantApp

if __name__ == "__main__":
    AssistantApp()
