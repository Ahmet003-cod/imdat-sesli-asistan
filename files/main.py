"""
İmdat v2.0 - files/ alt klasörü uyumlu başlatma noktası.
"""

import os
import subprocess
import sys

_FILES_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_FILES_DIR)

_VENV_CANDIDATES = [
    os.path.join(_FILES_DIR, "venv", "Scripts", "python.exe"),
    os.path.join(_ROOT_DIR, "venv", "Scripts", "python.exe"),
]

for _venv_py in _VENV_CANDIDATES:
    if os.path.exists(_venv_py) and os.path.abspath(sys.executable).lower() != os.path.abspath(_venv_py).lower():
        try:
            import openwakeword  # noqa: F401
            import neuralintents  # noqa: F401
        except ImportError:
            sys.exit(subprocess.call([_venv_py] + sys.argv))

if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from imdat_assistant import AssistantApp

if __name__ == "__main__":
    AssistantApp()
