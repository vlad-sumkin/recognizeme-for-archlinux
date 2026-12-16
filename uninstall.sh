#!/usr/bin/env bash
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
    echo "Please run as root: sudo $0 [--purge-data]" >&2
    exit 1
fi

PURGE_DATA="${1:-}"

rm -f /etc/systemd/system/fprintd.service.d/zz-recognizeme.conf
rm -f /etc/systemd/system/fprintd.service.d/99-recognizeme.conf
rmdir --ignore-fail-on-non-empty /etc/systemd/system/fprintd.service.d 2>/dev/null || true

systemctl disable --now recognizeme.path 2>/dev/null || true
systemctl disable --now recognizeme-wake.service 2>/dev/null || true
systemctl disable --now recognizeme.service 2>/dev/null || true
rm -f /etc/systemd/system/recognizeme.path /etc/systemd/system/recognizeme.service /etc/systemd/system/recognizeme-wake.service
rm -f /run/recognizeme/last-wake /run/recognizeme/.last-wake.tmp /usr/local/bin/recognizeme

systemctl daemon-reload
systemctl restart fprintd.service 2>/dev/null || true

if [[ "$PURGE_DATA" == "--purge-data" ]]; then
    rm -rf /var/lib/recognizeme /etc/recognizeme
fi

echo "RecognizeMe-Linux uninstalled. Pure t2-touchid fprintd integration restored."
