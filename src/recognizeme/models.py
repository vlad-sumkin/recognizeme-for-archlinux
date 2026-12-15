"""Model download, extraction, and ONNX tensor inspection utilities."""

from __future__ import annotations

import os
import shutil
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import onnxruntime as ort

BUFFALO_L_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
MINIFAS_V2_URL = (
    "https://raw.githubusercontent.com/QingHeYang/Silent-Face-Anti-Spoofing-onnx"
    "/main/onnx/2.7_80x80_MiniFASNetV2.onnx"
)
MINIFAS_V1SE_URL = (
    "https://raw.githubusercontent.com/QingHeYang/Silent-Face-Anti-Spoofing-onnx"
    "/main/onnx/4_0_0_80x80_MiniFASNetV1SE.onnx"
)

REQUIRED_MODELS = (
    "det_10g.onnx",
    "w600k_r50.onnx",
    "2.7_80x80_MiniFASNetV2.onnx",
    "4_0_0_80x80_MiniFASNetV1SE.onnx",
)

BUFFALO_L_MEMBERS = ("det_10g.onnx", "w600k_r50.onnx")


@dataclass(frozen=True)
class ModelPaths:
    detector: Path
    embedder: Path
    antispoof_v2: Path
    antispoof_v1se: Path


def get_model_paths(models_dir: str | Path) -> ModelPaths:
    root = Path(models_dir)
    return ModelPaths(
        detector=root / "det_10g.onnx",
        embedder=root / "w600k_r50.onnx",
        antispoof_v2=root / "2.7_80x80_MiniFASNetV2.onnx",
        antispoof_v1se=root / "4_0_0_80x80_MiniFASNetV1SE.onnx",
    )


def missing_models(models_dir: str | Path) -> list[str]:
    root = Path(models_dir)
    missing: list[str] = []
    for name in REQUIRED_MODELS:
        p = root / name
        if not p.is_file() or p.stat().st_size == 0:
            missing.append(name)
    return missing


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "RecognizeMe-Linux/0.1"})
    fd, tmp_name = tempfile.mkstemp(prefix=".dl-", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, open(fd, "wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 256)
        if tmp_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded empty file from {url}")
        os.chmod(tmp_path, 0o644)
        tmp_path.replace(dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _extract_buffalo_models(zip_path: Path, models_dir: Path) -> None:
    want = set(BUFFALO_L_MEMBERS)
    with zipfile.ZipFile(zip_path, "r") as zf:
        by_basename = {Path(info.filename).name: info for info in zf.infolist() if not info.is_dir()}
        for member in want:
            info = by_basename.get(member)
            if info is None:
                raise RuntimeError(f"{member} not found in {zip_path}")
            target = models_dir / member
            fd, tmp_name = tempfile.mkstemp(prefix=".extract-", dir=str(models_dir))
            tmp_path = Path(tmp_name)
            try:
                with zf.open(info, "r") as src, open(fd, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 256)
                if tmp_path.stat().st_size == 0:
                    raise RuntimeError(f"Extracted empty file for {member}")
                os.chmod(tmp_path, 0o644)
                tmp_path.replace(target)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise


def download_models(models_dir: str | Path, force: bool = False, log=print) -> ModelPaths:
    root = Path(models_dir)
    root.mkdir(parents=True, exist_ok=True)
    paths = get_model_paths(root)

    need_buffalo = force or any(
        not (root / m).is_file() or (root / m).stat().st_size == 0 for m in BUFFALO_L_MEMBERS
    )
    if need_buffalo:
        log(f"Downloading buffalo_l.zip to {root}...")
        with tempfile.TemporaryDirectory(dir=str(root)) as tmpdir:
            zip_path = Path(tmpdir) / "buffalo_l.zip"
            _download_file(BUFFALO_L_URL, zip_path)
            _extract_buffalo_models(zip_path, root)
        log("Extracted det_10g.onnx and w600k_r50.onnx")

    direct_downloads = (
        ("2.7_80x80_MiniFASNetV2.onnx", MINIFAS_V2_URL, paths.antispoof_v2),
        ("4_0_0_80x80_MiniFASNetV1SE.onnx", MINIFAS_V1SE_URL, paths.antispoof_v1se),
    )
    for name, url, target in direct_downloads:
        if force or not target.is_file() or target.stat().st_size == 0:
            log(f"Downloading {name}...")
            _download_file(url, target)

    still_missing = missing_models(root)
    if still_missing:
        raise RuntimeError(f"Missing models after download: {still_missing}")
    return paths


def create_cpu_session(model_path: str | Path, num_threads: int = 2) -> ort.InferenceSession:
    """Create a quiet, low-RSS CPUExecutionProvider ONNX Runtime session."""
    ort.set_default_logger_severity(3)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, num_threads)
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    return ort.InferenceSession(
        str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def inspect_models(models_dir: str | Path) -> dict[str, dict[str, list[dict[str, object]]]]:
    root = Path(models_dir)
    summary: dict[str, dict[str, list[dict[str, object]]]] = {}
    for name in REQUIRED_MODELS:
        sess = create_cpu_session(root / name, num_threads=1)
        summary[name] = {
            "inputs": [{"name": i.name, "shape": i.shape, "type": i.type} for i in sess.get_inputs()],
            "outputs": [{"name": o.name, "shape": o.shape, "type": o.type} for o in sess.get_outputs()],
        }
    return summary
