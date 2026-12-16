# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for the full license text.

import base64
import http.client
import io
import ipaddress
import os
import socket
import ssl
import urllib.parse
from typing import Iterable, Mapping, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageFile

from yolf.errors import InvalidImageError

# Some real-world aerial tiles are slightly truncated; let Pillow decode them.
ImageFile.LOAD_TRUNCATED_IMAGES = True

DEFAULT_MAX_BYTES = 50 * 1024 * 1024  # 50 MB
MAX_URL_LENGTH = 4096
_BLOCKED_HOST_SUFFIXES = (
    ".internal",
    ".local",
    ".localhost",
    ".corp",
    ".lan",
    ".home",
    ".home.arpa",
    ".invalid",
    ".test",
)


def fetch_remote_image(
    url: str,
    *,
    allowed_hosts: Optional[Iterable[str]] = None,
    timeout: float = 30.0,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_pixels: Optional[int] = None,
    _redirect_depth: int = 0,
) -> Tuple[np.ndarray, int, int]:
    """Fetch, stream-cap, and decode a remote image with DNS-pinned SSRF protection.

    Performs a single DNS resolution, validates that all resolved IP addresses are
    strictly non-private/non-loopback, and pins the HTTP/HTTPS connection to that
    specific IP to prevent DNS rebinding (TOCTOU). Enforces a hard byte limit during
    streaming to prevent memory exhaustion DoS.
    """
    if _redirect_depth > 3:
        raise InvalidImageError(
            "Too many HTTP redirects while fetching image URL.",
            code="URL_FETCH_FAILED",
            details={"url": url},
        )

    max_bytes = int(max_bytes)
    if max_bytes <= 0:
        max_bytes = DEFAULT_MAX_BYTES

    try:
        parsed = urllib.parse.urlsplit(url)
    except Exception as exc:
        raise InvalidImageError(
            f"Invalid image URL {url!r}.",
            code="INVALID_URL",
            details={"url": url, "error": str(exc)},
        ) from exc

    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise InvalidImageError(
            f"Image URL scheme {scheme!r} is not allowed.",
            code="URL_SCHEME_NOT_ALLOWED",
            details={"scheme": scheme, "url": url},
            remediation="Use http:// or https:// image URLs only.",
        )

    if len(url) > MAX_URL_LENGTH:
        raise InvalidImageError(
            f"Image URL exceeds the {MAX_URL_LENGTH} character limit.",
            code="URL_TOO_LONG",
            details={"length": len(url)},
        )

    if parsed.username or parsed.password:
        raise InvalidImageError(
            "Image URLs may not contain embedded credentials.",
            code="URL_CREDENTIALS_NOT_ALLOWED",
            details={"host": parsed.hostname},
            remediation="Remove the user:password section from the URL.",
            status_code=403,
        )

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise InvalidImageError(
            "Image URL has no hostname.",
            code="INVALID_URL",
            details={"url": url},
        )

    allowlist = {str(h).strip().lower().rstrip(".") for h in (allowed_hosts or ())}
    if allowlist and host not in allowlist:
        raise InvalidImageError(
            f"Image URL host {host!r} is not in allowed hosts.",
            code="URL_HOST_NOT_ALLOWED",
            details={"host": host},
            remediation="Add the host to allowed hosts or upload image bytes.",
        )

    if any(host.endswith(suffix) for suffix in _BLOCKED_HOST_SUFFIXES):
        raise InvalidImageError(
            f"Image URL host {host!r} resolves to a private/internal name.",
            code="URL_HOST_NOT_ALLOWED",
            details={"host": host},
            remediation="Use a public host or upload image bytes.",
        )

    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise InvalidImageError(
            f"Image URL contains an invalid port: {url!r}.",
            code="INVALID_URL",
            details={"url": url, "error": str(exc)},
        ) from exc
    try:
        literal_ip = ipaddress.ip_address(host)
        addresses = [literal_ip]
    except ValueError:
        try:
            infos = socket.getaddrinfo(
                host, port, family=socket.AF_UNSPEC, type=socket.SOCK_STREAM
            )
        except socket.gaierror as exc:
            raise InvalidImageError(
                f"Could not resolve image URL host {host!r}.",
                code="URL_HOST_UNRESOLVED",
                details={"host": host, "error": str(exc)},
            ) from exc
        addresses = []
        for info in infos:
            try:
                addresses.append(ipaddress.ip_address(info[4][0]))
            except ValueError:
                continue

    if not addresses:
        raise InvalidImageError(
            f"Could not resolve any IP address for host {host!r}.",
            code="URL_HOST_UNRESOLVED",
            details={"host": host},
        )

    for address in addresses:
        effective = (
            getattr(address, "ipv4_mapped", None)
            or getattr(address, "sixtofour", None)
            or (address.teredo[1] if getattr(address, "teredo", None) else None)
            or address
        )
        if (
            not effective.is_global
            or effective.is_private
            or effective.is_loopback
            or effective.is_link_local
            or effective.is_reserved
            or effective.is_multicast
            or effective.is_unspecified
        ):
            raise InvalidImageError(
                "Image URL resolves to a private, loopback, or otherwise non-public address.",
                code="URL_HOST_NOT_ALLOWED",
                details={"host": host, "address": str(address)},
                remediation="Use a public host or upload image bytes.",
            )

    target_ip = str(addresses[0])

    sock = None
    conn = None
    try:
        sock = socket.create_connection((target_ip, port), timeout=timeout)
        sock.settimeout(timeout)
        if scheme == "https":
            ctx = ssl.create_default_context()
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            tls_sock = ctx.wrap_socket(sock, server_hostname=host)
            conn = http.client.HTTPSConnection(host, port=port, timeout=timeout)
            conn.sock = tls_sock
        else:
            conn = http.client.HTTPConnection(host, port=port, timeout=timeout)
            conn.sock = sock

        host_header = f"[{host}]" if ":" in host else host
        path = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
        req_headers = {
            "Host": host_header if not parsed.port else f"{host_header}:{parsed.port}",
            "User-Agent": "Mozilla/5.0 (YOLF-Image-Loader/1.0)",
            "Accept": "image/*",
        }
        conn.request("GET", path, headers=req_headers)
        resp = conn.getresponse()

        if resp.status in (301, 302, 303, 307, 308):
            redirect_target = resp.getheader("Location")
            conn.close()
            if not redirect_target:
                raise InvalidImageError(
                    "Remote server returned redirect with no Location header.",
                    code="URL_FETCH_FAILED",
                )
            new_url = urllib.parse.urljoin(url, redirect_target)
            if scheme == "https" and new_url.lower().startswith("http://"):
                raise InvalidImageError(
                    "Refusing to downgrade an HTTPS image redirect to HTTP.",
                    code="URL_SCHEME_NOT_ALLOWED",
                    details={"url": url, "redirect": new_url},
                )
            return fetch_remote_image(
                new_url,
                allowed_hosts=allowed_hosts,
                timeout=timeout,
                max_bytes=max_bytes,
                max_pixels=max_pixels,
                _redirect_depth=_redirect_depth + 1,
            )

        if resp.status != 200:
            status_val = resp.status
            reason_val = resp.reason
            conn.close()
            raise InvalidImageError(
                f"Remote image request failed with HTTP {status_val} {reason_val}.",
                code="URL_FETCH_FAILED",
                details={"status": status_val, "url": url},
            )

        content_len = resp.getheader("Content-Length")
        if content_len:
            try:
                declared_bytes = int(content_len)
            except (TypeError, ValueError):
                declared_bytes = None
            if declared_bytes is not None and declared_bytes > max_bytes:
                conn.close()
                raise InvalidImageError(
                    f"Remote image Content-Length ({content_len} bytes) exceeds limit ({max_bytes} bytes).",
                    code="IMAGE_TOO_LARGE",
                    details={
                        "content_length": declared_bytes,
                        "max_bytes": max_bytes,
                    },
                )

        chunks = []
        total_bytes = 0
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                raise InvalidImageError(
                    f"Remote image exceeded maximum allowed size ({max_bytes} bytes).",
                    code="IMAGE_TOO_LARGE",
                    details={"max_bytes": max_bytes, "bytes_read": total_bytes},
                )
            chunks.append(chunk)
    except InvalidImageError:
        raise
    except Exception as exc:
        raise InvalidImageError(
            f"Failed to fetch image from URL: {url} ({exc})",
            code="URL_FETCH_FAILED",
            details={"url": url, "error": str(exc)},
            remediation="Verify network connection and URL accessibility.",
        ) from exc
    finally:
        if conn is not None:
            conn.close()
        elif sock is not None:
            sock.close()

    raw_bytes = b"".join(chunks)
    if not raw_bytes:
        raise InvalidImageError(
            "Remote image payload is empty.", code="IMAGE_ARRAY_EMPTY"
        )

    if max_pixels and max_pixels > 0:
        import io

        from PIL import Image

        prev_max = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = max_pixels
        try:
            with Image.open(io.BytesIO(raw_bytes)) as probe:
                pw, ph = probe.size
            if (pw * ph) > max_pixels:
                raise InvalidImageError(
                    f"Image is too large: {pw}x{ph} exceeds the {max_pixels} pixel server limit.",
                    code="IMAGE_TOO_LARGE",
                    details={"width": pw, "height": ph, "max_pixels": max_pixels},
                    status_code=413,
                )
        except InvalidImageError:
            raise
        except Image.DecompressionBombError as exc:
            raise InvalidImageError(
                f"Image exceeds the {max_pixels} pixel server limit.",
                code="IMAGE_TOO_LARGE",
                details={"max_pixels": max_pixels},
                status_code=413,
            ) from exc
        except Exception:
            pass
        finally:
            Image.MAX_IMAGE_PIXELS = prev_max

    img_array = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr_img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if bgr_img is None:
        raise InvalidImageError(
            f"Could not decode image from URL: {url}",
            code="URL_IMAGE_DECODE_FAILED",
            details={"url": url},
        )
    h, w = bgr_img.shape[:2]
    if max_pixels and (h * w) > max_pixels:
        raise InvalidImageError(
            f"Image is too large: {w}x{h} exceeds the {max_pixels} pixel server limit.",
            code="IMAGE_TOO_LARGE",
            details={"width": w, "height": h, "max_pixels": max_pixels},
        )
    return bgr_img, w, h


def load_image_from_mapping(
    mapping: Mapping[str, object],
    default_identifier: str = "memory_image.jpg",
) -> Tuple[np.ndarray, str]:
    """Load the image fields used by the pipeline payloads.

    This is the single implementation shared by the base, A, and S pipelines.
    It preserves the historical field precedence (in-memory array, path, base64,
    URL) while routing every string source through :func:`load_image`, so remote
    URLs get the same SSRF and size protections as the public API and server.
    """
    image = mapping.get("image")
    if isinstance(image, np.ndarray):
        return image, str(mapping.get("image_path") or default_identifier)

    path_value = mapping.get("image_path")
    if path_value:
        path = os.fspath(path_value)
        img, _, _ = load_image(path)
        return img, path

    for key in ("image_base64", "image"):
        value = mapping.get(key)
        if isinstance(value, str) and value.strip():
            img, _, _ = load_image(value)
            return img, "base64_upload"

    url_value = mapping.get("image_url")
    if url_value:
        url = str(url_value)
        img, _, _ = load_image(url)
        return img, url

    raise InvalidImageError(
        "No valid image input found. Provide 'image_path', "
        "'image_base64' / 'image', or 'image_url'.",
        code="NO_IMAGE_INPUT",
        remediation="Pass a local path, a base64 payload, or an image URL.",
    )


def load_image(image_input):
    """Load image from file path, URL, base64 string, PIL Image, or OpenCV numpy array.

    Returns:
        tuple: (bgr_numpy_array, original_width, original_height)

    Raises:
        InvalidImageError: If the image cannot be read, decoded, or input is invalid.
    """
    if image_input is None:
        raise InvalidImageError(
            "Image input cannot be None.",
            code="IMAGE_NONE_ERROR",
            remediation="Provide a valid file path, NumPy BGR array, PIL Image, or base64 string.",
        )

    # 1. PIL Image
    if isinstance(image_input, Image.Image):
        rgb_img = np.array(image_input.convert("RGB"))
        bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
        h, w = bgr_img.shape[:2]
        if h <= 0 or w <= 0:
            raise InvalidImageError(
                f"PIL Image has invalid dimensions: ({w}x{h}).",
                code="IMAGE_INVALID_DIMENSIONS",
                details={"width": w, "height": h},
            )
        return bgr_img, w, h

    # 2. Numpy array (OpenCV image)
    if isinstance(image_input, np.ndarray):
        if image_input.size == 0:
            raise InvalidImageError(
                "Numpy array image is empty (size 0).",
                code="IMAGE_ARRAY_EMPTY",
                remediation="Ensure input array contains valid image pixel data.",
            )
        if image_input.dtype not in (np.uint8, np.uint16, np.float32):
            raise InvalidImageError(
                f"Unsupported numpy image dtype: {image_input.dtype}. Expected uint8, uint16, or float32.",
                code="IMAGE_UNSUPPORTED_DTYPE",
                details={"dtype": str(image_input.dtype)},
                remediation="Convert the image array to uint8 (0-255), uint16, or float32 before running inference.",
            )
        if np.issubdtype(image_input.dtype, np.floating) and not np.isfinite(image_input).all():
            raise InvalidImageError(
                "Input numpy image array contains NaN or Inf values.",
                code="IMAGE_ARRAY_NON_FINITE",
                remediation="Replace or remove NaN/Inf values before running inference.",
            )
        try:
            if len(image_input.shape) == 2:  # Grayscale
                bgr_img = cv2.cvtColor(image_input, cv2.COLOR_GRAY2BGR)
            elif len(image_input.shape) == 3 and image_input.shape[2] == 4:  # RGBA
                bgr_img = cv2.cvtColor(image_input, cv2.COLOR_RGBA2BGR)
            elif len(image_input.shape) == 3 and image_input.shape[2] == 3:
                bgr_img = image_input
            else:
                raise InvalidImageError(
                    f"Unsupported numpy image array shape: {image_input.shape}. Expected 2D (grayscale) or 3D (BGR/RGBA).",
                    code="IMAGE_ARRAY_INVALID_SHAPE",
                    details={"shape": list(image_input.shape)},
                )
        except cv2.error as err:
            raise InvalidImageError(
                f"Failed to convert numpy image array: {err}",
                code="IMAGE_DECODE_FAILED",
                details={"dtype": str(image_input.dtype), "shape": list(image_input.shape)},
                remediation="Provide a valid 2D or 3D uint8/uint16/float32 image array.",
            ) from err
        h, w = bgr_img.shape[:2]
        return bgr_img, w, h

    def _load_local_image_path(path_str: str) -> Tuple[np.ndarray, int, int]:
        bgr_img = cv2.imread(path_str)
        if bgr_img is None and os.path.isfile(path_str):
            # Windows cv2.imread uses narrow-char paths and fails on Unicode filenames.
            try:
                buf = np.fromfile(path_str, dtype=np.uint8)
                if buf.size > 0:
                    bgr_img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            except Exception:
                bgr_img = None
        if bgr_img is None:
            raise InvalidImageError(
                f"Failed to load image from path: {path_str}. File may be corrupted or unsupported.",
                code="IMAGE_DECODE_FAILED",
                details={"path": path_str},
                remediation="Ensure the file is a readable JPEG, PNG, BMP, or TIFF image.",
            )
        h, w = bgr_img.shape[:2]
        return bgr_img, w, h

    # 3. PathLike (pathlib.Path, etc.) — always resolve as a local file path.
    if isinstance(image_input, os.PathLike):
        path_str = os.fsdecode(os.fspath(image_input))
        if os.path.exists(path_str):
            return _load_local_image_path(path_str)
        raise InvalidImageError(
            f"Image file not found: {path_str}",
            code="IMAGE_FILE_NOT_FOUND",
            details={"path": path_str},
            remediation=f"Ensure '{path_str}' exists and is accessible.",
        )

    # 4. String path, URL, or Base64
    if isinstance(image_input, str):
        trimmed = image_input.strip()

        def _decode_base64(data: str) -> Tuple[np.ndarray, int, int]:
            # Data URLs may carry a MIME header; plain base64 may contain
            # RFC 4648 line breaks but no other stray characters.
            if "base64," in data:
                data = data.split("base64,", 1)[1]
            data = "".join(data.split())
            if len(data) > (DEFAULT_MAX_BYTES * 4 // 3) + 4:
                raise InvalidImageError(
                    "Base64 image payload exceeds the maximum allowed size.",
                    code="IMAGE_TOO_LARGE",
                    details={"max_bytes": DEFAULT_MAX_BYTES},
                )
            img_bytes = base64.b64decode(data, validate=True)
            pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            bgr_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            h, w = bgr_img.shape[:2]
            return bgr_img, w, h

        # A data URL or a long bare payload is base64.  Check URLs and real
        # files first so a long path or URL is not misclassified as base64.
        if trimmed.startswith("data:image"):
            try:
                return _decode_base64(trimmed)
            except InvalidImageError:
                raise
            except Exception as err:
                raise InvalidImageError(
                    f"Failed to decode base64 image data: {err}",
                    code="BASE64_DECODE_FAILED",
                    details={"error": str(err)},
                    remediation="Verify base64 payload encoding and MIME prefix.",
                ) from err

        # URL
        if trimmed.startswith("http://") or trimmed.startswith("https://"):
            try:
                return fetch_remote_image(trimmed, timeout=30.0)
            except InvalidImageError:
                raise
            except Exception as err:
                raise InvalidImageError(
                    f"Failed to fetch image from URL: {trimmed} ({err})",
                    code="URL_FETCH_FAILED",
                    details={"url": trimmed, "error": str(err)},
                    remediation="Verify network connection and URL accessibility.",
                ) from err

        # Local File Path
        if os.path.exists(trimmed):
            return _load_local_image_path(trimmed)

        # Bare base64 payload (no data: prefix) is only plausible when long.
        if len(trimmed) > 512:
            try:
                return _decode_base64(trimmed)
            except InvalidImageError:
                raise
            except Exception as err:
                raise InvalidImageError(
                    f"Failed to decode base64 image data: {err}",
                    code="BASE64_DECODE_FAILED",
                    details={"error": str(err)},
                    remediation="Verify base64 payload encoding and MIME prefix.",
                ) from err

        raise InvalidImageError(
            f"Image file not found: {trimmed}",
            code="IMAGE_FILE_NOT_FOUND",
            details={"path": trimmed},
            remediation=f"Ensure '{trimmed}' exists and is accessible.",
        )

    raise InvalidImageError(
        f"Unsupported image input type: {type(image_input).__name__}",
        code="UNSUPPORTED_IMAGE_TYPE",
        details={"type": str(type(image_input))},
        remediation="Pass a valid filepath (str or pathlib.Path), NumPy array, or PIL Image.",
    )

