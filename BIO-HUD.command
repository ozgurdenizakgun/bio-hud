#!/bin/bash
# Çift tıkla: BIO-HUD'u açar. İlk seferde gerekli paketleri kurar.
cd "$(dirname "$0")" || exit 1
PY=.venv/bin/python

fail() {
    echo
    echo "$1"
    read -r -p "Kapatmak için Enter'a bas. "
    exit 1
}

if ! "$PY" -c "import mediapipe, PyQt6, scipy, requests" >/dev/null 2>&1; then
    echo "İlk kurulum yapılıyor. İnternet hızına göre birkaç dakika sürebilir..."
    UV=$(command -v uv || ls /opt/homebrew/bin/uv "$HOME/.local/bin/uv" 2>/dev/null | head -1)
    if [ -n "$UV" ]; then
        "$UV" venv --clear --python 3.12 .venv &&
            "$UV" pip install --python "$PY" -r requirements.txt || fail "Kurulum tamamlanamadı."
    else
        for name in python3.12 python3.11 python3.10 python3.9 python3; do
            FOUND=$(command -v "$name" || ls "/opt/homebrew/bin/$name" "/usr/local/bin/$name" 2>/dev/null | head -1)
            if [ -n "$FOUND" ] && "$FOUND" -c 'import sys; sys.exit(not (3, 9) <= sys.version_info < (3, 13))' 2>/dev/null; then
                break
            fi
            FOUND=""
        done
        [ -n "$FOUND" ] || fail "Python 3.12 gerekli. python.org/downloads adresinden kurup tekrar dene."
        "$FOUND" -m venv --clear .venv &&
            "$PY" -m pip install --upgrade pip &&
            "$PY" -m pip install -r requirements.txt || fail "Kurulum tamamlanamadı."
    fi
fi

echo "BIO-HUD açılıyor. Bu pencere açık kalsın; kapatmak için menü çubuğundaki nabız simgesinden Çık'ı seç."
"$PY" -m bio_hud.main --dashboard "$@" || fail "BIO-HUD beklenmedik şekilde kapandı."
