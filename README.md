# RecognizeMe for Arch Linux

Local 2D RGB face recognition with neural anti-spoofing and on-demand `fprintd` integration for Arch Linux lock screens (built for Wayland + [Noctalia](https://noctalia.dev), with full [t2-touchid](https://github.com/t2linux) Touch ID coexistence on Apple T2 Macs), inspired by [RyoShiori/RecognizeMe](https://github.com/RyoShiori/RecognizeMe).

## Features

- **Modern ONNX Pipeline (CPU)**:
  - **SCRFD 10G (`det_10g.onnx`)**: 5-landmark face detection & 112x112 alignment.
  - **Dual-Scale MiniFASNet (`2.7_80x80_MiniFASNetV2.onnx` + `4_0_0_80x80_MiniFASNetV1SE.onnx`)**: presentation-attack detection plus sharpness, face-size, brightness, and frozen-frame replay checks.
  - **ArcFace ResNet50 (`w600k_r50.onnx`)**: 512-D embeddings stored in an **AES-256-GCM encrypted vault** (`/var/lib/recognizeme/vault`), with bounded gradual anti-drift evolution (raw images are never written to disk).
- **Zero-Idle Resource Usage (`systemd.path`)**:
  - Activated on demand via kernel `inotify` (`recognizeme.path`) only when `fprintd` opens its virtual storage socket, and exits automatically 5 seconds after completion (`--idle-exit 5`).
  - Recognition runs in a short-lived `verify-once` worker (`nice +5`) with two-stage lazy model loading and adaptive no-face frame pacing, immediately freeing all camera and ML memory upon unlock or cancellation.
- **Hands-Free Lock-Screen & Coexistence**:
  - Races Face ID alongside `t2-touchid` (`libfprint` `virtual_device_storage` multiplexer) — whichever authenticates first unlocks immediately and cancels the other. Works standalone via `fprintd` on non-T2 Arch systems too.
  - **Display-Power & Wake-Speed Aware**: Checks DRM DPMS/backlight (ignoring Apple Touch Bar `t2bdrm` nodes) so idle auto-lock on a blanked screen will not turn on the webcam or wake the display until you actually wake the screen. On resume (`recognizeme-wake.service`), bypasses the post-lock cooldown, overlaps parallel ONNX preloading with camera startup, and pre-starts verification while the screen is already locked.
  - **V4L2 Auto-Discovery**: Uses `VIDIOC_QUERYCAP` (`device = "auto"`) to find the real video-capture node across reboots and suspend/resume cycles.

## Requirements

- Arch Linux (or derivative) with `fprintd`, `systemd`, `uv`, and a V4L2 webcam.
- A lock screen / PAM flow that supports `fprintd` (for Noctalia, the installer enables `[lockscreen] fingerprint = true` automatically; works with `sudo`/PAM if `scope = "all"`).

## Quick Start

```bash
git clone https://github.com/vlad-sumkin/recognizeme-for-archlinux.git
cd recognizeme-for-archlinux
sudo ./install.sh
sudo recognizeme enroll
```

What `install.sh` does:
1. Sets up the `.venv` via `uv sync` and downloads the 4 ONNX models into `/var/lib/recognizeme/models` (or copies cached models from `~/.local/share/recognizeme/models`).
2. Installs `/etc/recognizeme/config.toml`, `recognizeme.path`, `recognizeme.service`, `recognizeme-wake.service`, and the `fprintd` drop-in `zz-recognizeme.conf`.
3. Binds the virtual print slot (`left-little-finger`) in `fprintd` without touching existing fingerprints, and enables `fingerprint = true` in Noctalia if present.

## CLI Reference

```bash
recognizeme status                         # Show camera, models, vault, display & lock state
sudo recognizeme enroll                    # Enroll primary face (optional: --slot alternate)
sudo recognizeme test --duration 5         # Live camera diagnostic without unlocking
sudo recognizeme reset-lockout             # Clear failed-attempt lockout
sudo recognizeme restore-original          # Revert evolved template back to original
sudo recognizeme remove-face --slot alternate
```

## Configuration & Uninstall

Edit `/etc/recognizeme/config.toml` (template: [config.example.toml](config.example.toml)).
- Set `scope = "all"` under `[mux]` to also enable Face ID for `sudo` / `polkit` prompts (default `"lockscreen"` limits Face ID to the lock screen).
- Uninstall cleanly and restore standalone `fprintd` / `t2-touchid`:

```bash
sudo ./uninstall.sh           # add --purge-data to also delete /var/lib/recognizeme and /etc/recognizeme
```

## Security & Licenses

- A standard 2D RGB camera lacks depth/IR sensors; high-resolution screen replays or 3D masks remain a physical limitation. Treat this as convenience biometrics alongside your password/Touch ID.
- Original source code in this repository is licensed under the [MIT License](LICENSE).
- Pretrained ONNX model weights downloaded at install time from InsightFace (`buffalo_l`) and `Silent-Face-Anti-Spoofing-onnx` retain their respective upstream non-commercial / research licenses.
