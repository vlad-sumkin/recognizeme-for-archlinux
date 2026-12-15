"""CLI parser tests."""

from __future__ import annotations

import json
import subprocess
import sys

from recognizeme.cli import build_parser


def test_cli_config_accepted_before_and_after_subcommand() -> None:
    parser = build_parser()
    before = parser.parse_args(["--config", "/tmp/c.toml", "daemon"])
    after = parser.parse_args(["daemon", "--config", "/tmp/c.toml"])
    neither = parser.parse_args(["daemon"])
    vo = parser.parse_args(["verify-once", "--recent-wake"])

    assert before.command == "daemon" and before.config == "/tmp/c.toml"
    assert after.command == "daemon" and after.config == "/tmp/c.toml"
    assert neither.command == "daemon" and neither.config is None
    assert vo.command == "verify-once" and vo.recent_wake is True


def test_cli_and_mux_avoid_heavy_imports() -> None:
    code = (
        "import json, pathlib, sys; "
        "import recognizeme.cli, recognizeme.mux; "
        "heavy = [m for m in ('onnxruntime', 'cv2', 'numpy', 'cryptography') if m in sys.modules]; "
        "rss_line = next(l for l in pathlib.Path('/proc/self/status').read_text().splitlines() if l.startswith('VmRSS:')); "
        "rss_mb = int(rss_line.split()[1]) / 1024.0; "
        "print(json.dumps({'heavy': heavy, 'rss_mb': rss_mb}))"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)
    assert data["heavy"] == []
    assert data["rss_mb"] < 40.0
