# Copyright 2026 Anonymous Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import base64
import http.client
import io
import ipaddress
import os
import socket
import ssl
import urllib.parse
from typing import Iterable, Optional, Tuple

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
        if (
            address.is_private
            or address.is_loopback
            or address.is_link_local
            or address.is_reserved
            or address.is_multicast
            or address.is_unspecified
        ):
            raise InvalidImageError(
                "Image URL resolves to a private, loopback, or otherwise non-public address.",
                code="URL_HOST_NOT_ALLOWED",
                details={"host": host, "address": str(address)},
                remediation="Use a public host or upload image bytes.",
            )

    target_ip = str(addresses[0])

    try:
        sock = socket.create_connection((target_ip, port), timeout=timeout)
        sock.settimeout(timeout)
        if scheme == "https":
            ctx = ssl.create_default_context()
            tls_sock = ctx.wrap_socket(sock, server_hostname=host)
            conn = http.client.HTTPSConnection(host, port=port, timeout=timeout)
            conn.sock = tls_sock
        else:
            conn = http.client.HTTPConnection(host, port=port, timeout=timeout)
            conn.sock = sock

        path = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
        req_headers = {
            "Host": host if not parsed.port else f"{host}:{parsed.port}",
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
        try:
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
        finally:
            conn.close()

    except InvalidImageError:
        raise
    except Exception as exc:
        raise InvalidImageError(
            f"Failed to fetch image from URL: {url} ({exc})",
            code="URL_FETCH_FAILED",
            details={"url": url, "error": str(exc)},
            remediation="Verify network connection and URL accessibility.",
        ) from exc

    raw_bytes = b"".join(chunks)
    if not raw_bytes:
        raise InvalidImageError(
            "Remote image payload is empty.", code="IMAGE_ARRAY_EMPTY"
        )

    img_array = np.asarray(bytearray(raw_bytes), dtype=np.uint8)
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
        h, w = bgr_img.shape[:2]
        return bgr_img, w, h

    # 3. String path, URL, or Base64
    if isinstance(image_input, str):
        trimmed = image_input.strip()

        # Base64 string
        if trimmed.startswith("data:image") or len(trimmed) > 512:
            try:
                base64_data = trimmed
                if "base64," in trimmed:
                    base64_data = trimmed.split("base64,")[1]
                img_bytes = base64.b64decode(base64_data)
                pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                bgr_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                h, w = bgr_img.shape[:2]
                return bgr_img, w, h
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
            bgr_img = cv2.imread(trimmed)
            if bgr_img is None:
                raise InvalidImageError(
                    f"Failed to load image from path: {trimmed}. File may be corrupted or unsupported.",
                    code="IMAGE_DECODE_FAILED",
                    details={"path": trimmed},
                    remediation="Ensure the file is a readable JPEG, PNG, BMP, or TIFF image.",
                )
            h, w = bgr_img.shape[:2]
            return bgr_img, w, h
        else:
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
        remediation="Pass a valid filepath string, NumPy array, or PIL Image.",
    )

