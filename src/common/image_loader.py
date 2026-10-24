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

import os
import io
import base64
import urllib.request
import numpy as np
import cv2
from PIL import Image


def load_image(image_input):
    """Load image from file path, URL, base64 string, PIL Image, or OpenCV numpy array.

    Returns:
        tuple: (bgr_numpy_array, original_width, original_height)
    """
    if image_input is None:
        raise ValueError("Image input cannot be None.")

    # 1. PIL Image
    if isinstance(image_input, Image.Image):
        rgb_img = np.array(image_input.convert("RGB"))
        bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
        h, w = bgr_img.shape[:2]
        return bgr_img, w, h

    # 2. Numpy array (OpenCV image)
    if isinstance(image_input, np.ndarray):
        if len(image_input.shape) == 2:  # Grayscale
            bgr_img = cv2.cvtColor(image_input, cv2.COLOR_GRAY2BGR)
        elif image_input.shape[2] == 4:  # RGBA
            bgr_img = cv2.cvtColor(image_input, cv2.COLOR_RGBA2BGR)
        else:
            bgr_img = image_input
        h, w = bgr_img.shape[:2]
        return bgr_img, w, h

    # 3. String path, URL, or Base64
    if isinstance(image_input, str):
        # Base64 string
        if image_input.startswith("data:image") or len(image_input) > 512:
            try:
                base64_data = image_input
                if "base64," in image_input:
                    base64_data = image_input.split("base64,")[1]
                img_bytes = base64.b64decode(base64_data)
                pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                bgr_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                h, w = bgr_img.shape[:2]
                return bgr_img, w, h
            except Exception:
                pass

        # URL
        if image_input.startswith("http://") or image_input.startswith("https://"):
            req = urllib.request.urlopen(image_input)
            img_array = np.asarray(bytearray(req.read()), dtype=np.uint8)
            bgr_img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            if bgr_img is None:
                raise ValueError(f"Could not decode image from URL: {image_input}")
            h, w = bgr_img.shape[:2]
            return bgr_img, w, h

        # Local File Path
        if os.path.exists(image_input):
            bgr_img = cv2.imread(image_input)
            if bgr_img is None:
                raise ValueError(f"Failed to load image from path: {image_input}")
            h, w = bgr_img.shape[:2]
            return bgr_img, w, h

    raise ValueError(f"Unsupported image input type: {type(image_input)}")
