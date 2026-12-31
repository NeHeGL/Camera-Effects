#!/bin/sh
# build_linux.sh - builds Camera Effects as a single program on Linux: dist/CameraEffects
# Needs Python 3.11+ with venv (Debian/Ubuntu: sudo apt install python3-venv).
# Tested on Ubuntu only; the Windows build is build_windows.bat.
set -e
cd "$(dirname "$0")"
# missing system packages are installed with apt (Ubuntu, Debian, Mint); sudo asks for your password
if command -v apt-get >/dev/null 2>&1; then
    need=""
    "${PYTHON:-python3}" -c "import ensurepip" 2>/dev/null || need="$need python3-venv"
    command -v objdump >/dev/null 2>&1 || need="$need binutils"
    for p in fonts-noto-color-emoji libxcb-cursor0; do
        dpkg -s "$p" >/dev/null 2>&1 || need="$need $p"
    done
    if [ -n "$need" ]; then
        echo "Installing:$need"
        sudo apt-get install -y $need || echo "Could not install. Run: sudo apt update && sudo apt install$need"
    fi
fi
PY=.venv-unix/bin/python
# a half-made environment (no pip) is rebuilt
"$PY" -m pip --version >/dev/null 2>&1 || { rm -rf .venv-unix; "${PYTHON:-python3}" -m venv .venv-unix; }
"$PY" -m pip install --quiet --upgrade pip
"$PY" -m pip install --quiet -r requirements.txt pyinstaller
if [ ! -f selfie_segmenter.tflite ]; then
    echo "Downloading the selfie segmenter model..."
    "$PY" -c 'import urllib.request as u; u.urlretrieve("https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite", "selfie_segmenter.tflite")'
fi
"$PY" -m PyInstaller --noconfirm --clean camera_effects.spec
echo "Built: dist/CameraEffects"
