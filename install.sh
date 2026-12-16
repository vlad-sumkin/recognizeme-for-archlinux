#!/usr/bin/env bash
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
    echo "Please run as root: sudo $0" >&2
    exit 1
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TARGET_USER="${SUDO_USER:-$(logname 2>/dev/null || whoami)}"
TARGET_HOME="$(getent passwd "$TARGET_USER" | cut -d: -f6)"
VENV_BIN="$SCRIPT_DIR/.venv/bin/recognizeme"
SYS_MODELS="/var/lib/recognizeme/models"
SYS_VAULT="/var/lib/recognizeme/vault"
USER_MODELS="$TARGET_HOME/.local/share/recognizeme/models"

if [[ ! -x "$VENV_BIN" ]]; then
    UV_BIN="$(command -v uv || true)"
    if [[ -z "$UV_BIN" && -x "$TARGET_HOME/.local/bin/uv" ]]; then
        UV_BIN="$TARGET_HOME/.local/bin/uv"
    fi
    if [[ -z "$UV_BIN" ]]; then
        echo "Missing virtualenv at $VENV_BIN and 'uv' was not found." >&2
        echo "Install uv (e.g. 'sudo pacman -S uv') and re-run." >&2
        exit 1
    fi
    echo "Setting up Python environment with uv for $TARGET_USER..."
    runuser -u "$TARGET_USER" -- env PATH="$(dirname "$UV_BIN"):$PATH" uv sync --project "$SCRIPT_DIR"
fi

install -d -m 0755 /etc/recognizeme /var/lib/recognizeme "$SYS_MODELS" /etc/systemd/system/fprintd.service.d
install -d -m 0700 "$SYS_VAULT"

REQUIRED_MODELS=(
    "det_10g.onnx"
    "w600k_r50.onnx"
    "2.7_80x80_MiniFASNetV2.onnx"
    "4_0_0_80x80_MiniFASNetV1SE.onnx"
)

for m in "${REQUIRED_MODELS[@]}"; do
    if [[ ! -s "$SYS_MODELS/$m" && -s "$USER_MODELS/$m" ]]; then
        install -m 0644 "$USER_MODELS/$m" "$SYS_MODELS/$m"
    fi
done

missing_any=0
for m in "${REQUIRED_MODELS[@]}"; do
    if [[ ! -s "$SYS_MODELS/$m" ]]; then
        missing_any=1
    fi
done

if [[ $missing_any -eq 1 ]]; then
    echo "Downloading missing ONNX models into $SYS_MODELS..."
    RECOGNIZEME_CONFIG="$SCRIPT_DIR/config.example.toml" "$VENV_BIN" download-models
    chmod 0644 "$SYS_MODELS"/*.onnx
fi

if [[ ! -f /etc/recognizeme/config.toml ]]; then
    install -m 0644 "$SCRIPT_DIR/config.example.toml" /etc/recognizeme/config.toml
    sed -i "s/^target_user = .*/target_user = \"$TARGET_USER\"/" /etc/recognizeme/config.toml
else
    sed -i \
        -e 's|^device = "/dev/video1"$|device = "auto"|' \
        -e 's/^open_retries = 15$/open_retries = 25/' \
        -e 's/^open_retries = 20$/open_retries = 25/' \
        -e 's/^open_retry_delay_sec = 0\.2$/open_retry_delay_sec = 0.15/' \
        -e 's/^open_retry_delay_sec = 0\.25$/open_retry_delay_sec = 0.15/' \
        -e 's/^warmup_frames = 3$/warmup_frames = 1/' \
        -e 's/^det_input_size = 640$/det_input_size = 320/' \
        -e 's/^num_threads = 4$/num_threads = 2/' \
        -e 's/^idle_timeout_sec = 45\.0$/idle_timeout_sec = 20.0/' \
        -e 's/^post_lock_cooldown_sec = 2\.5$/post_lock_cooldown_sec = 1.5/' \
        /etc/recognizeme/config.toml
fi

sed "s|@VENV_BIN@|$VENV_BIN|g" "$SCRIPT_DIR/systemd/recognizeme.service" > /etc/systemd/system/recognizeme.service
chmod 0644 /etc/systemd/system/recognizeme.service
install -m 0644 "$SCRIPT_DIR/systemd/recognizeme.path" /etc/systemd/system/recognizeme.path
install -m 0644 "$SCRIPT_DIR/systemd/recognizeme-wake.service" /etc/systemd/system/recognizeme-wake.service
rm -f /etc/systemd/system/fprintd.service.d/99-recognizeme.conf
install -m 0644 "$SCRIPT_DIR/systemd/zz-recognizeme.conf" /etc/systemd/system/fprintd.service.d/zz-recognizeme.conf
ln -sf "$VENV_BIN" /usr/local/bin/recognizeme

pkill -f "fprintd-enroll -f left-little-finger" 2>/dev/null || true
systemctl disable --now recognizeme.service 2>/dev/null || true
systemctl daemon-reload
systemctl reset-failed recognizeme.service recognizeme.path recognizeme-wake.service 2>/dev/null || true
systemctl enable recognizeme.path recognizeme-wake.service
systemctl restart recognizeme.path
systemctl restart fprintd.service

if ! fprintd-list "$TARGET_USER" 2>/dev/null | grep -q "left-little-finger"; then
    echo "Binding virtual face print ('left-little-finger') in fprintd for $TARGET_USER..."
    echo "(do NOT touch the Touch ID sensor during this step)"
    sleep 1
    if ! timeout 20 /usr/local/bin/recognizeme bind-fprint; then
        echo "WARNING: binding failed; Face ID will not unlock until it succeeds." >&2
        echo "Daemon log:" >&2
        journalctl -u recognizeme.service -n 15 --no-pager >&2 || true
        journalctl -u fprintd.service -n 10 --no-pager >&2 || true
    fi
fi

NOCTALIA_CFG="$TARGET_HOME/.config/noctalia/noctalia-config.toml"
if [[ -f "$NOCTALIA_CFG" ]]; then
    cp -n "$NOCTALIA_CFG" "$NOCTALIA_CFG.bak" || true
    python3 - "$NOCTALIA_CFG" <<'PY'
import pathlib, re, sys
p = pathlib.Path(sys.argv[1])
text = p.read_text(encoding="utf-8")
m = re.search(r"(?ms)^\[lockscreen\]\n(.*?)(?=^\[|\Z)", text)
if m:
    sec = m.group(1)
    if re.search(r"(?m)^fingerprint\s*=", sec):
        new_sec = re.sub(r"(?m)^fingerprint\s*=.*$", "fingerprint = true", sec, count=1)
    else:
        new_sec = "fingerprint = true\n" + sec
    text = text[:m.start(1)] + new_sec + text[m.end(1):]
    p.write_text(text, encoding="utf-8")
PY
    chown "$TARGET_USER:$TARGET_USER" "$NOCTALIA_CFG" "$NOCTALIA_CFG.bak" 2>/dev/null || true
    UID_NUM="$(id -u "$TARGET_USER")"
    for sock in "/run/user/$UID_NUM"/noctalia-wayland-*.sock; do
        [[ -S "$sock" ]] || continue
        WD="${sock##*/noctalia-}"
        WD="${WD%.sock}"
        runuser -u "$TARGET_USER" -- env XDG_RUNTIME_DIR="/run/user/$UID_NUM" WAYLAND_DISPLAY="$WD" noctalia msg config-reload || true
        break
    done
fi

echo
echo "=== fprintd prints for $TARGET_USER ==="
fprintd-list "$TARGET_USER" 2>&1 || true
echo "=== recognizeme status ==="
/usr/local/bin/recognizeme status 2>&1 || true
echo
echo "RecognizeMe-Linux installed successfully!"
echo "If enrolled_slots above is empty, enroll your face with: sudo recognizeme enroll"
