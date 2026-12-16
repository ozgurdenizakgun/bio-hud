#!/bin/bash
# Builds a standalone BIO-HUD.app. Usage: ./make_app.sh [target folder, default ~/Desktop]
# The app holds the code; its Python packages live in ~/Library/Application Support/BIO-HUD.
set -euo pipefail
cd "$(dirname "$0")"
TARGET="${1:-$HOME/Desktop}"
APP="$TARGET/BIO-HUD.app"
SUPPORT="$HOME/Library/Application Support/BIO-HUD"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

if [ -e "$APP" ] && [ "$(plutil -extract CFBundleIdentifier raw "$APP/Contents/Info.plist" 2>/dev/null)" != "local.biohud.app" ]; then
    echo "$APP exists and is not BIO-HUD; nothing was changed." >&2
    exit 1
fi

mkdir -p "$SUPPORT"
PY="$SUPPORT/venv/bin/python"
[ -x "$PY" ] || uv venv -q --python 3.12 "$SUPPORT/venv"
uv pip install -q --python "$PY" -r requirements.txt

BUNDLE="$WORK/BIO-HUD.app/Contents"
mkdir -p "$BUNDLE/MacOS" "$BUNDLE/Resources"
cp -R bio_hud "$BUNDLE/Resources/"
find "$BUNDLE/Resources" -name __pycache__ -prune -exec rm -r {} +

cat > "$BUNDLE/Info.plist" <<'P'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>local.biohud.app</string>
<key>CFBundleName</key><string>BIO-HUD</string>
<key>CFBundleExecutable</key><string>BIO-HUD</string>
<key>CFBundleIconFile</key><string>BIO-HUD</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>1.0.0</string>
<key>CFBundleVersion</key><string>1</string>
<key>LSUIElement</key><true/>
<key>NSHighResolutionCapable</key><true/>
<key>NSCameraUsageDescription</key><string>Nabzını, gözlerini ve duruşunu ölçmek için. Görüntün gönderilmez; günlük yüz kaydını açmadıkça saklanmaz.</string>
<key>NSAppleEventsUsageDescription</key><string>Hangi uygulamada çalıştığını görüp uygun öneri vermek için.</string>
</dict></plist>
P

# A child process, not exec: macOS then attributes the camera request to this app.
cat > "$WORK/launcher.c" <<'C'
#include <fcntl.h>
#include <libgen.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;
static volatile sig_atomic_t child = 0;
static void forward(int sig) { if (child > 0) kill((pid_t)child, sig); }

static void alert(void) {
    char *args[] = {"osascript", "-e",
        "display alert \"BIO-HUD açılamadı\" message \"Ayrıntılar: "
        "Kitaplık > Logs > BIO-HUD.log\"", NULL};
    pid_t pid;
    if (posix_spawn(&pid, "/usr/bin/osascript", NULL, NULL, args, environ) == 0)
        waitpid(pid, NULL, 0);
}

int main(int argc, char **argv) {
    char raw[PATH_MAX], self[PATH_MAX], resources[PATH_MAX], python[PATH_MAX], logfile[PATH_MAX];
    uint32_t size = sizeof raw;
    const char *home = getenv("HOME");
    if (!home || _NSGetExecutablePath(raw, &size) != 0 || !realpath(raw, self)) return 1;
    snprintf(resources, sizeof resources, "%s/../Resources", dirname(self));
    snprintf(python, sizeof python, "%s/Library/Application Support/BIO-HUD/venv/bin/python", home);
    snprintf(logfile, sizeof logfile, "%s/Library/Logs/BIO-HUD.log", home);
    setenv("PYTHONPATH", resources, 1);
    setenv("PYTHONDONTWRITEBYTECODE", "1", 1);  /* writing here would break the signature */

    char **args = calloc((size_t)argc + 5, sizeof *args);
    int n = 0;
    args[n++] = python; args[n++] = "-m"; args[n++] = "bio_hud.main";
    if (argc < 2) args[n++] = "--dashboard";
    for (int i = 1; i < argc; i++) args[n++] = argv[i];

    posix_spawn_file_actions_t files;
    posix_spawn_file_actions_init(&files);
    posix_spawn_file_actions_addopen(&files, 1, logfile, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    posix_spawn_file_actions_adddup2(&files, 1, 2);
    signal(SIGTERM, forward);
    signal(SIGINT, forward);
    pid_t pid;
    if (posix_spawn(&pid, python, &files, NULL, args, environ) != 0) { alert(); return 1; }
    child = pid;
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {}
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) { alert(); return 1; }
    return 0;
}
C
clang -O2 -Wall -o "$BUNDLE/MacOS/BIO-HUD" "$WORK/launcher.c"

QT_QPA_PLATFORM=offscreen "$PY" - "$WORK" <<'I'
import sys, pathlib
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPen, QPolygonF
app = QGuiApplication([])
out = pathlib.Path(sys.argv[1]) / "icon.iconset"; out.mkdir()
def draw(px):
    image = QImage(px, px, QImage.Format.Format_ARGB32_Premultiplied); image.fill(0)
    p = QPainter(image); p.setRenderHint(QPainter.RenderHint.Antialiasing); p.scale(px / 1024, px / 1024)
    p.setPen(QPen(QColor("#1F4A5A"), 10)); p.setBrush(QColor("#071822"))
    p.drawRoundedRect(QRectF(105, 105, 814, 814), 182, 182)
    points = QPolygonF([QPointF(*q) for q in ((200, 530), (350, 530), (430, 320), (560, 730), (650, 530), (824, 530))])
    for width, alpha in ((110, 0.14), (48, 1.0)):
        c = QColor("#3DFFA2"); c.setAlphaF(alpha)
        p.setPen(QPen(c, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)); p.drawPolyline(points)
    p.end(); return image
for s in (16, 32, 128, 256, 512):
    draw(s).save(str(out / f"icon_{s}x{s}.png")); draw(2 * s).save(str(out / f"icon_{s}x{s}@2x.png"))
I
iconutil -c icns -o "$BUNDLE/Resources/BIO-HUD.icns" "$WORK/icon.iconset"

codesign --force --sign - "$WORK/BIO-HUD.app"
rm -rf "$APP"
ditto "$WORK/BIO-HUD.app" "$APP"
echo "Hazır: $APP"
