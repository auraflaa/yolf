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
import io
import os
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageFile

from yolf.errors import InvalidImageError

# Some real-world aerial tiles are slightly truncated; let Pillow decode them.
ImageFile.LOAD_TRUNCATED_IMAGES = True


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
                req = urllib.request.urlopen(trimmed, timeout=30)
                img_array = np.asarray(bytearray(req.read()), dtype=np.uint8)
                bgr_img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                if bgr_img is None:
                    raise InvalidImageError(
                        f"Could not decode image from URL: {trimmed}",
                        code="URL_IMAGE_DECODE_FAILED",
                        details={"url": trimmed},
                    )
                h, w = bgr_img.shape[:2]
                return bgr_img, w, h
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

