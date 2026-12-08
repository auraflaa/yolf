# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for the full license text.

"""
YOLF Model Weights Management & Download Facility
=================================================
Manages weight checkpoint directories, local resolution, and automatic
download of official YOLO and Ultralytics models (YOLOv5, v8, v9, v10, 11,
YOLO-World, and RT-DETR) into the designated weights directory.

Weight Lookup Priority:
  1. Instantiated model objects (BaseDetectionModel, PyTorch nn.Module, YOLO instance).
  2. Absolute or relative paths to existing checkpoints or exported model directories.
  3. Designated weights directory (`YOLF_WEIGHTS_DIR` or project `./weights`).
  4. User persistent cache (`~/.cache/yolf/weights`).
  5. Current working directory.
  6. Automatic download from official Ultralytics release assets into weights directory.
"""

import hashlib
import logging
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

logger = logging.getLogger("yolf.weights")

# Official GitHub release URLs for Ultralytics model assets
ASSET_URL_TEMPLATES = [
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/{filename}",
    "https://github.com/ultralytics/assets/releases/download/v8.2.0/{filename}",
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/{filename}",
]

# Known Ultralytics / YOLO model checkpoint prefixes
KNOWN_YOLO_PREFIXES = (
    "yolov8", "yolo11", "yolo12", "yolo26", "yolov9", "yolov10", "yolov5",
    "rtdetr", "yolo_world", "yolov8x-world", "yolov8s-world",
    "yolov8m-world", "yolov8l-world"
)

# Known official release asset SHA-256 checksums
KNOWN_CHECKPOINT_SHA256: Dict[str, str] = {
    "yolov8x.pt": "3df4ada6b4dad6d657868f2fdf7faecfb34dcfccf3a25c4b82079064718524c8",
    "yolo26s.pt": "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b",
}


def compute_file_sha256(path: Union[str, Path], chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest for a file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint file not found for checksum computation: {p}")
    hasher = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def verify_checkpoint_checksum(
    path: Union[str, Path],
    expected_sha256: Optional[str] = None,
    raise_on_mismatch: bool = True,
    *,
    manifest_name: Optional[str] = None,
) -> bool:
    """
    Verify the SHA-256 checksum of a checkpoint file against expected or known manifest hash.

    If expected_sha256 is not provided and the filename is in KNOWN_CHECKPOINT_SHA256,
    the known manifest hash is used. If no hash is known or provided, returns True.
    """
    p = Path(path)
    filename = manifest_name or p.name
    expected = (expected_sha256 or KNOWN_CHECKPOINT_SHA256.get(filename, "")).lower().strip()
    if not expected:
        return True

    actual = compute_file_sha256(p)
    if actual != expected:
        msg = f"Checksum mismatch for '{filename}': expected {expected}, got {actual}"
        logger.error(msg)
        if raise_on_mismatch:
            raise ValueError(msg)
        return False
    return True


_CHECKSUM_CACHE: Dict[Tuple[str, int, int, int], str] = {}


def _cached_sha256(path: Path) -> str:
    """Hash a checkpoint once per (path, size, mtime) in this process."""
    stat = path.stat()
    key = (
        str(path.resolve()),
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
    )
    cached = _CHECKSUM_CACHE.get(key)
    if cached is not None:
        return cached
    digest = compute_file_sha256(path)
    _CHECKSUM_CACHE[key] = digest
    return digest


def _checkpoint_is_valid(
    path: Path,
    expected_sha256: Optional[str] = None,
    *,
    verify: bool = True,
) -> bool:
    """Return whether a local checkpoint matches its known/expected hash."""
    if not verify:
        return True
    expected = (
        expected_sha256 or KNOWN_CHECKPOINT_SHA256.get(path.name, "")
    ).lower().strip()
    if not expected:
        return True
    try:
        actual = _cached_sha256(path)
    except OSError:
        return False
    if actual != expected:
        logger.error(
            "Checksum mismatch for cached checkpoint '%s': expected %s, got %s",
            path,
            expected,
            actual,
        )
        return False
    return True


def _looks_like_hf_identifier(value: str) -> bool:
    """Return whether a string is an ``org/repo`` Hugging Face identifier."""
    text = str(value).strip()
    if not text:
        return False
    if text.startswith("hf:"):
        return True
    if (
        text.startswith(("/", "./", "../", "~", "\\"))
        or "/" not in text
        or "\\" in text
        or re.match(r"^[A-Za-z]:", text)
        or os.path.isabs(text)
        or os.path.exists(text)
    ):
        return False
    parts = text.split("/")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return False
    suffix = Path(text).suffix.lower()
    return suffix not in {
        ".pt",
        ".pth",
        ".onnx",
        ".ort",
        ".engine",
        ".plan",
        ".rknn",
        ".xml",
        ".tflite",
        ".mlpackage",
        ".pb",
        ".yaml",
        ".yml",
        ".json",
    }


def get_weights_dir(custom_dir: Optional[Union[str, Path]] = None) -> Path:
    """
    Determine and initialize the proper model weights directory.

    Priority:
      1. Explicit `custom_dir` parameter.
      2. `YOLF_WEIGHTS_DIR` or `WEIGHTS_DIR` environment variable.
      3. Project-local `./weights` directory (if it exists).
      4. Persistent user cache: `~/.cache/yolf/weights`.

    Returns:
        Path object pointing to the initialized weights directory.
    """
    if custom_dir:
        p = Path(custom_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p.resolve()

    env_dir = os.environ.get("YOLF_WEIGHTS_DIR", os.environ.get("WEIGHTS_DIR"))
    if env_dir:
        p = Path(env_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p.resolve()

    # Check local weights directory in project or working directory
    local_weights = Path("weights")
    if local_weights.is_dir():
        return local_weights.resolve()

    # Default to user cache directory
    cache_dir = Path.home() / ".cache" / "yolf" / "weights"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir.resolve()
    except Exception:
        # Fallback to local ./weights
        local_weights.mkdir(parents=True, exist_ok=True)
        return local_weights.resolve()


def is_yolo_model_name(name: str) -> bool:
    """Check if the name matches a standard YOLO or Ultralytics checkpoint."""
    lower = name.lower()
    return lower.endswith(".pt") or any(lower.startswith(p) for p in KNOWN_YOLO_PREFIXES)


def download_model_weights(
    model_name: str,
    dest_dir: Optional[Union[str, Path]] = None,
    timeout: int = 60,
    expected_sha256: Optional[str] = None,
    verify_checksum: bool = True,
) -> Path:
    """
    Download official model weights into the designated weights directory.

    Args:
        model_name: Name of the checkpoint (e.g. 'yolov8n.pt', 'yolo11x.pt').
        dest_dir: Target directory (defaults to `get_weights_dir()`).
        timeout: Network timeout in seconds.
        expected_sha256: Optional expected SHA-256 hash. If omitted, KNOWN_CHECKPOINT_SHA256
            is checked when available.
        verify_checksum: If True, validates SHA-256 before finalizing the download.

    Returns:
        Path to the downloaded checkpoint file.
    """
    filename = os.path.basename(model_name)
    if "." not in filename:
        filename = f"{filename}.pt"

    target_dir = get_weights_dir(dest_dir)
    target_path = target_dir / filename

    if target_path.is_file() and target_path.stat().st_size > 0:
        if _checkpoint_is_valid(
            target_path, expected_sha256, verify=verify_checksum
        ):
            logger.info(f"Model weights already present: {target_path}")
            return target_path
        logger.warning(
            "Cached checkpoint %s failed checksum validation; re-downloading.",
            target_path,
        )
        try:
            target_path.unlink()
        except OSError:
            pass

    # First attempt: Ultralytics native asset downloader if available
    try:
        from ultralytics.utils.downloads import attempt_download_asset
        logger.info(f"Downloading {filename} via Ultralytics asset manager...")
        res = attempt_download_asset(filename)
        res_path = Path(res)
        if res_path.is_file() and res_path.stat().st_size > 0:
            if verify_checksum:
                verify_checkpoint_checksum(
                    res_path,
                    expected_sha256=expected_sha256,
                    raise_on_mismatch=True,
                )
            # If downloaded into a different location, copy atomically into
            # target_dir so an interrupted copy cannot leave a usable-looking
            # partial checkpoint behind.
            if res_path.resolve() != target_path.resolve():
                import shutil

                temp_target = target_path.with_suffix(
                    target_path.suffix + ".copy.tmp"
                )
                try:
                    shutil.copy2(res_path, temp_target)
                    if verify_checksum:
                        verify_checkpoint_checksum(
                            temp_target,
                            expected_sha256=expected_sha256,
                            raise_on_mismatch=True,
                            manifest_name=filename,
                        )
                    os.replace(temp_target, target_path)
                finally:
                    if temp_target.exists():
                        try:
                            temp_target.unlink()
                        except OSError:
                            pass
                try:
                    if res_path.resolve() == (Path.cwd() / filename).resolve():
                        res_path.unlink()
                except Exception:
                    pass
            logger.info(f"Saved weights to proper folder: {target_path}")
            return target_path
    except Exception as e:
        logger.debug(f"Ultralytics asset download fallback: {e}")

    # Second attempt: Direct HTTPS download from official GitHub release assets
    headers = {"User-Agent": "Mozilla/5.0 (YOLF-Model-Downloader)"}
    download_success = False
    last_error = None

    for url_tmpl in ASSET_URL_TEMPLATES:
        url = url_tmpl.format(filename=filename)
        logger.info(f"Attempting download from: {url}")
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as response:
                try:
                    total_size = int(response.headers.get("Content-Length", 0))
                except (TypeError, ValueError):
                    total_size = 0
                chunk_size = 1024 * 1024  # 1 MB chunks
                bytes_downloaded = 0

                temp_path = target_path.with_suffix(".tmp")
                with open(temp_path, "wb") as f:
                    while True:
                        chunk = response.read(chunk_size)
                        if not chunk:
                            break
                        f.write(chunk)
                        bytes_downloaded += len(chunk)
                        if total_size > 0:
                            percent = (bytes_downloaded / total_size) * 100.0
                            if int(percent) % 25 == 0:
                                logger.debug(f"Downloading {filename}: {percent:.0f}% ({bytes_downloaded / 1e6:.1f}MB)")

                # Move temp file to final destination after checksum validation
                if temp_path.stat().st_size > 0:
                    if verify_checksum:
                        verify_checkpoint_checksum(
                            temp_path,
                            expected_sha256=expected_sha256,
                            raise_on_mismatch=True,
                            manifest_name=filename,
                        )
                    os.replace(temp_path, target_path)
                    download_success = True
                    logger.info(f"Successfully downloaded {filename} to {target_path} ({bytes_downloaded / 1e6:.1f}MB)")
                    break
        except Exception as err:
            last_error = err
            if target_path.with_suffix(".tmp").exists():
                try:
                    target_path.with_suffix(".tmp").unlink()
                except Exception:
                    pass

    if download_success and target_path.is_file() and target_path.stat().st_size > 0:
        return target_path

    raise FileNotFoundError(
        f"Failed to download model weights for '{filename}' from official sources ({last_error}). "
        f"Please manually place '{filename}' in the weights directory: {target_dir}"
    )


def resolve_model_weights(
    model: Any,
    weights_dir: Optional[Union[str, Path]] = None,
    auto_download: bool = True,
    expected_sha256: Optional[str] = None,
) -> Any:
    """
    Resolve model weights checking existing paths and instances first, then
    checking the proper weights folder, and downloading if missing.

    Resolution Steps:
      1. Check if an instantiated object was passed (BaseDetectionModel, PyTorch module, YOLO instance).
      2. Check if model is a Hugging Face hub identifier ('hf:...' or 'org/repo').
      3. Check if model is already an existing absolute or relative path on disk
         (a checkpoint file or an exported model directory).
      4. Check if model filename exists in designated weights directory (`YOLF_WEIGHTS_DIR` or `./weights`).
      5. Check if model filename exists in user cache (`~/.cache/yolf/weights`).
      6. Check if model filename exists in current working directory.
      7. If not found locally and `auto_download=True`, download into weights directory.

    Args:
        model: Model instance, file path, or checkpoint name.
        weights_dir: Optional custom weights directory override.
        auto_download: Whether to download recognized YOLO checkpoints if missing locally.

    Returns:
        Resolved model instance or path string.
    """
    # 1. Check if weights/model was already passed as an instantiated object
    # Any object that is not a path string/Path object (or is callable / has model attributes)
    if not isinstance(model, (str, bytes, Path)) or hasattr(model, "predict_batch") or hasattr(model, "forward"):
        logger.debug("Model was passed as an existing object/instance; using directly.")
        return model

    str_model = str(model).strip()


    # 2. Check for Hugging Face identifiers (e.g. facebook/detr-resnet-50)
    if _looks_like_hf_identifier(str_model):
        return str_model

    # 3. Check if already an existing file path directly
    if os.path.isabs(str_model) and os.path.isfile(str_model):
        logger.debug(f"Model path is an existing absolute path: {str_model}")
        return str_model

    if os.path.isfile(str_model):
        logger.debug(f"Model path exists locally: {str_model}")
        return os.path.abspath(str_model)

    # OpenVINO, TensorRT, and some other exported formats are directories.
    # Treat them as resolved paths instead of appending ``.pt`` and trying
    # to download a checkpoint with the directory name.
    if os.path.isdir(str_model):
        logger.debug(f"Model directory exists locally: {str_model}")
        return os.path.abspath(str_model)

    # Explicit filesystem paths (containing directory separators or drive letters)
    # that do not exist must not fall back to ./weights/<basename> or auto-download.
    if (
        "/" in str_model
        or "\\" in str_model
        or re.match(r"^[A-Za-z]:", str_model)
        or os.path.isabs(str_model)
    ):
        return str_model

    # 4. Check in proper weights directory
    target_weights_dir = get_weights_dir(weights_dir)
    filename = os.path.basename(str_model)
    if not filename.endswith(".pt") and "." not in filename:
        filename = f"{filename}.pt"

    def _valid_candidate(candidate: Path) -> bool:
        return (
            candidate.is_file()
            and candidate.stat().st_size > 0
            and _checkpoint_is_valid(candidate, expected_sha256)
        )

    candidate_target = target_weights_dir / filename
    if _valid_candidate(candidate_target):
        logger.info(f"Resolved model weights from weights folder: {candidate_target}")
        return str(candidate_target.resolve())

    # 5. Check in local ./weights directory if different from target_weights_dir
    local_candidate = Path("weights") / filename
    if _valid_candidate(local_candidate):
        logger.info(f"Resolved model weights from local ./weights: {local_candidate}")
        return str(local_candidate.resolve())

    # 6. Check in user cache directory (~/.cache/yolf/weights)
    cache_candidate = Path.home() / ".cache" / "yolf" / "weights" / filename
    if _valid_candidate(cache_candidate):
        logger.info(f"Resolved model weights from user cache: {cache_candidate}")
        return str(cache_candidate.resolve())

    # 7. Check in current working directory
    cwd_candidate = Path(filename)
    if _valid_candidate(cwd_candidate):
        logger.info(f"Resolved model weights from working directory: {cwd_candidate}")
        return str(cwd_candidate.resolve())

    # 8. Not found locally: Auto-download from official repository if recognized YOLO model
    if auto_download and is_yolo_model_name(filename):
        try:
            if expected_sha256 is not None:
                downloaded = download_model_weights(filename, dest_dir=target_weights_dir, expected_sha256=expected_sha256)
            else:
                downloaded = download_model_weights(filename, dest_dir=target_weights_dir)
            return str(downloaded.resolve())
        except Exception as e:
            logger.warning(f"Could not auto-download model weights for '{filename}': {e}")

    # Fallback to returning original string identifier
    return str_model


WEIGHTS_DIR = str(get_weights_dir())


def download_weight_file(model_path_or_name: str, target_dir: Optional[str] = None) -> str:
    """
    Backward-compatible weight resolution and download wrapper.
    Resolves checkpoint path using proper weights directory precedence.
    """
    return str(resolve_model_weights(model_path_or_name, weights_dir=target_dir))


def get_openvino_export_path(model_path: str, *, static: bool = False) -> str:
    """
    Resolve structured OpenVINO model directory under weights/openvino/.

    Intel NPU requires static input shapes and uses a separate ``*_static_model``
    directory so it does not collide with dynamic CPU/GPU exports.
    """
    abs_model = os.path.abspath(model_path)
    base_dir = os.path.dirname(abs_model)
    stem = Path(abs_model).stem

    try:
        if Path(base_dir).resolve() == get_weights_dir().resolve():
            weights_dir = base_dir
        else:
            weights_dir = str(get_weights_dir())
    except OSError:
        weights_dir = str(get_weights_dir())

    ov_dir = os.path.join(weights_dir, "openvino", "npu") if static else os.path.join(weights_dir, "openvino")
    os.makedirs(ov_dir, exist_ok=True)
    return os.path.join(ov_dir, f"{stem}_openvino_model")

