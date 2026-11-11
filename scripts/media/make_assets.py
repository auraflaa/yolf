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

"""Generate the documentation banner and demo GIF from one image.

The script runs YOLF-S once, then uses the actual pipeline diagnostics for the
visualisation:

* ``diagnostics.tiles`` gives the coverage tiles that were evaluated.
* ``diagnostics.dynamic_crops`` gives the refinement crops that were evaluated.
* ``diagnostics.candidates`` gives every raw detection and its source window.
* ``diagnostics.fusion`` gives the real IoU/GNMS thresholds and keep/suppress
  outcome for each candidate.
* the final detections are the fused YOLF output.

The banner automatically selects the horizontal strip with the highest
detection coverage.  The GIF walks through the real YOLF-S stages; it does not
invent focus windows or a synthetic grid, and it colours the actual NMS/GNMS
losers during the fusion stage.

Examples:
    # Capture detections + intermediate fusion diagnostics once
    python scripts/media/make_assets.py capture --image scene.jpg \
        --output scene-capture.json

    # Rebuild media without re-running inference
    python scripts/media/make_assets.py gif --image scene.jpg \
        --detections scene-capture.json

    # One command: banner and GIF in docs-src/assets/
    python scripts/media/make_assets.py both --image scene.jpg

    # Individual outputs
    python scripts/media/make_assets.py banner --image scene.jpg
    python scripts/media/make_assets.py gif --image scene.jpg

If ``--detections`` is supplied, the file may also contain a ``diagnostics``
object from YOLF.  Without diagnostics, the GIF falls back to a labelled
overview but the banner still uses the supplied boxes.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BANNER = ROOT / "docs-src" / "assets" / "yolf-banner.jpg"
DEFAULT_GIF = ROOT / "docs-src" / "assets" / "yolf-demo.gif"
DEFAULT_BOTH_DIR = ROOT / "docs-src" / "assets"

Box = Tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: Box


@dataclass(frozen=True)
class Candidate:
    index: int
    label: str
    score: float
    box: Box
    centrality: float
    stage: str
    source_id: str
    source_window: Box | None
    kept: bool
    final: bool
    rank: float | None
    suppressed_by: int | None
    iou_with_winner: float | None


def _candidate_box(item: dict[str, Any]) -> Box | None:
    for key in ("bbox", "box"):
        value = item.get(key)
        if isinstance(value, (list, tuple)) and len(value) == 4:
            box = tuple(float(part) for part in value)
            x1, y1, x2, y2 = box
            if all(math.isfinite(part) for part in box) and x2 > x1 and y2 > y1:
                return box  # type: ignore[return-value]
    return None


def candidates_from_diagnostics(
    diagnostics: dict[str, Any],
) -> List[Candidate]:
    """Read the real YOLF candidate/fusion trace from diagnostics."""
    raw = diagnostics.get("candidates")
    if not isinstance(raw, list):
        return []
    candidates: List[Candidate] = []
    for fallback_index, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        box = _candidate_box(item)
        if box is None:
            continue
        source_window = item.get("source_window")
        if not (
            isinstance(source_window, (list, tuple)) and len(source_window) == 4
        ):
            source_window = None
        try:
            index = int(item.get("index", fallback_index))
            score = float(item.get("score", 0.0))
            centrality = float(item.get("centrality", 0.0))
        except (TypeError, ValueError):
            continue
        rank = item.get("rank")
        iou = item.get("iou_with_winner")
        suppressed_by = item.get("suppressed_by")
        candidates.append(
            Candidate(
                index=index,
                label=str(item.get("label", "object")),
                score=score,
                box=box,
                centrality=centrality,
                stage=str(item.get("stage", "")),
                source_id=str(item.get("source_id", "")),
                source_window=(
                    tuple(float(value) for value in source_window)
                    if source_window is not None
                    else None
                ),  # type: ignore[arg-type]
                kept=bool(item.get("kept", True)),
                final=bool(item.get("final", item.get("kept", True))),
                rank=float(rank) if rank is not None else None,
                suppressed_by=(
                    int(suppressed_by) if suppressed_by is not None else None
                ),
                iou_with_winner=float(iou) if iou is not None else None,
            )
        )
    return candidates


def parse_labels(value: str) -> set[str]:
    return {part.strip().lower() for part in value.split(",") if part.strip()}


def parse_color(value: str) -> Tuple[int, int, int]:
    text = value.strip().lstrip("#")
    if len(text) == 3:
        text = "".join(char * 2 for char in text)
    if len(text) != 6:
        raise SystemExit(f"invalid colour {value!r}; expected #RRGGBB")
    try:
        return tuple(int(text[index : index + 2], 16) for index in (0, 2, 4))  # type: ignore[return-value]
    except ValueError as exc:
        raise SystemExit(f"invalid colour {value!r}; expected #RRGGBB") from exc


AUTO_COLORS = (
    (11, 15, 20),     # near black
    (17, 24, 39),     # charcoal
    (30, 58, 138),    # navy
    (20, 83, 45),     # forest
    (76, 29, 149),    # deep violet
    (127, 29, 29),    # deep red
)
BOX_HALO = (245, 247, 250)


def _luminance(color: Tuple[int, int, int]) -> float:
    return 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]


def _distance(left: Tuple[int, int, int], right: Tuple[int, int, int]) -> float:
    return math.sqrt(
        (left[0] - right[0]) ** 2
        + (left[1] - right[1]) ** 2
        + (left[2] - right[2]) ** 2
    )


def _auto_box_color(image: Image.Image) -> Tuple[int, int, int]:
    """Pick the palette colour with the strongest contrast to the image."""
    thumbnail = image.resize((128, max(1, round(128 * image.height / image.width))))
    pixels = [
        thumbnail.getpixel((x, y))
        for y in range(thumbnail.height)
        for x in range(thumbnail.width)
    ]
    mean = (
        int(statistics.mean(pixel[0] for pixel in pixels)),
        int(statistics.mean(pixel[1] for pixel in pixels)),
        int(statistics.mean(pixel[2] for pixel in pixels)),
    )
    median = (
        int(statistics.median(pixel[0] for pixel in pixels)),
        int(statistics.median(pixel[1] for pixel in pixels)),
        int(statistics.median(pixel[2] for pixel in pixels)),
    )
    background_luma = _luminance(median)

    def score(color: Tuple[int, int, int]) -> float:
        distance = min(_distance(color, mean), _distance(color, median))
        luma_delta = abs(_luminance(color) - background_luma)
        saturation = max(color) - min(color)
        return distance + 0.35 * luma_delta + 0.45 * saturation

    return max(AUTO_COLORS, key=score)


def _box_color(value: str, image: Image.Image) -> Tuple[int, int, int]:
    if str(value).strip().lower() == "auto":
        return _auto_box_color(image)
    return parse_color(value)


def _hex(color: Tuple[int, int, int]) -> str:
    return "#" + "".join(f"{channel:02X}" for channel in color)


def _draw_detection_box(
    draw: ImageDraw.ImageDraw,
    box: Box,
    *,
    color: Tuple[int, int, int],
    width: int,
) -> None:
    """Draw a detection box, adding a light halo only for dark colours."""
    if _luminance(color) < 96:
        draw.rectangle(box, outline=BOX_HALO, width=width + 2)
    draw.rectangle(box, outline=color, width=width)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path(r"C:\Windows\Fonts\segoeuib.ttf") if bold else Path(r"C:\Windows\Fonts\segoeui.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
        if bold
        else Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")
        if bold
        else Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def _image(path: Path) -> Image.Image:
    try:
        return Image.open(path).convert("RGB")
    except OSError as exc:
        raise SystemExit(f"cannot read image {path}: {exc}") from exc


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot read detection file {path}: {exc}") from exc


def _raw_detections(payload: Any) -> Sequence[dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        raise SystemExit("detections must be a list or a JSON object")
    for key in ("detections", "dets", "bounding_boxes", "boxes"):
        value = payload.get(key)
        if isinstance(value, list):
            return value
    raise SystemExit(
        "detections JSON needs one of: detections, dets, bounding_boxes, boxes"
    )


def _coerce_box(item: dict[str, Any]) -> Box | None:
    if isinstance(item.get("box"), (list, tuple)) and len(item["box"]) == 4:
        x1, y1, x2, y2 = (float(value) for value in item["box"])
        return x1, y1, x2, y2
    if isinstance(item.get("bbox"), (list, tuple)) and len(item["bbox"]) == 4:
        x, y, width, height = (float(value) for value in item["bbox"])
        return x, y, x + width, y + height
    return None


def _detections_from_payload(
    payload: Any,
    *,
    labels: set[str],
    min_score: float,
) -> List[Detection]:
    detections: List[Detection] = []
    for item in _raw_detections(payload):
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", item.get("class_name", ""))).strip()
        if labels and label.lower() not in labels:
            continue
        try:
            score = float(item.get("score", item.get("confidence", 1.0)))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(score) or score < min_score:
            continue
        box = _coerce_box(item)
        if box is None:
            continue
        x1, y1, x2, y2 = box
        if not all(math.isfinite(value) for value in box) or x2 <= x1 or y2 <= y1:
            continue
        detections.append(Detection(label=label or "object", score=score, box=box))
    return detections


def load_media(
    path: Path,
    *,
    labels: set[str],
    min_score: float,
) -> Tuple[List[Detection], dict[str, Any]]:
    payload = _json(path)
    diagnostics = (
        payload.get("diagnostics")
        if isinstance(payload, dict) and isinstance(payload.get("diagnostics"), dict)
        else {}
    )
    return (
        _detections_from_payload(payload, labels=labels, min_score=min_score),
        diagnostics,
    )


def detect_with_yolf(
    image: Path,
    *,
    model: str,
    variant: str,
    device: str | None,
    confidence: float,
    labels: set[str],
    min_score: float,
) -> Tuple[List[Detection], dict[str, Any]]:
    try:
        from yolf import YOLF
    except ImportError as exc:
        raise SystemExit(
            'YOLF is not installed. Run `pip install -e ".[detect]"` or pass '
            "--detections with a YOLF JSON file."
        ) from exc

    result = YOLF(
        model=model,
        variant=variant,
        device=device,
        confidence=confidence,
        diagnostics=True,
    ).predict(str(image))
    detections = _detections_from_payload(
        result.to_dict(),
        labels=labels,
        min_score=min_score,
    )
    diagnostics = result.metadata.get("diagnostics") or {}
    return detections, diagnostics


def _media_data(args: argparse.Namespace) -> Tuple[List[Detection], dict[str, Any]]:
    labels = parse_labels(args.labels)
    if args.detections:
        detections, diagnostics = load_media(
            args.detections,
            labels=labels,
            min_score=args.min_score,
        )
        if args.diagnostics:
            diagnostics = _json(args.diagnostics)
    else:
        detections, diagnostics = detect_with_yolf(
            args.image,
            model=args.model,
            variant=args.variant,
            device=args.device,
            confidence=args.confidence,
            labels=labels,
            min_score=args.min_score,
        )
    detections = dedupe(detections)
    if not detections:
        raise SystemExit("no detections matched the requested labels/score")
    return detections, diagnostics


def _iou(left: Box, right: Box) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def dedupe(detections: Iterable[Detection], threshold: float = 0.7) -> List[Detection]:
    """Keep one box per overlapping object, regardless of detector class."""
    kept: List[Detection] = []
    for detection in sorted(detections, key=lambda item: item.score, reverse=True):
        if all(_iou(detection.box, other.box) < threshold for other in kept):
            kept.append(detection)
    return kept


def _fit(source: Image.Image, size: Tuple[int, int]) -> Tuple[Image.Image, float, float, float]:
    """Center-cover an image and return the scale and crop offsets."""
    width, height = size
    scale = max(width / source.width, height / source.height)
    resized = source.resize(
        (max(1, round(source.width * scale)), max(1, round(source.height * scale))),
        Image.Resampling.LANCZOS,
    )
    left = (resized.width - width) // 2
    top = (resized.height - height) // 2
    return resized.crop((left, top, left + width, top + height)), scale, left, top


def _map_box(
    box: Box,
    *,
    scale: float,
    left: float,
    top: float,
    offset_y: int,
    size: Tuple[int, int],
) -> Box | None:
    x1, y1, x2, y2 = box
    mapped = (
        x1 * scale - left,
        (y1 - offset_y) * scale - top,
        x2 * scale - left,
        (y2 - offset_y) * scale - top,
    )
    width, height = size
    clamped = (
        max(0.0, min(width - 1, mapped[0])),
        max(0.0, min(height - 1, mapped[1])),
        max(0.0, min(width - 1, mapped[2])),
        max(0.0, min(height - 1, mapped[3])),
    )
    if clamped[2] <= clamped[0] or clamped[3] <= clamped[1]:
        return None
    return clamped


def _best_banner_crop(
    source: Image.Image,
    detections: Sequence[Detection],
    *,
    width: int,
    height: int,
) -> Tuple[Image.Image, int]:
    """Pick the horizontal strip with the most detection coverage."""
    target_height = min(
        source.height,
        max(1, round(source.width * height / width)),
    )
    if target_height >= source.height:
        return source, 0
    if not detections:
        top = (source.height - target_height) // 2
        return source.crop((0, top, source.width, top + target_height)), top

    best_top = 0
    best_score = -1.0
    for detection in detections:
        centre = (detection.box[1] + detection.box[3]) / 2.0
        top = int(round(centre - target_height / 2.0))
        top = max(0, min(source.height - target_height, top))
        score = sum(
            item.score
            for item in detections
            if top <= (item.box[1] + item.box[3]) / 2.0 <= top + target_height
        )
        if score > best_score:
            best_score = score
            best_top = top
    return (
        source.crop((0, best_top, source.width, best_top + target_height)),
        best_top,
    )


def _draw_boxes(
    draw: ImageDraw.ImageDraw,
    detections: Sequence[Detection],
    *,
    scale: float,
    left: float,
    top: float,
    offset_y: int,
    size: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int,
) -> int:
    count = 0
    for detection in detections:
        box = _map_box(
            detection.box,
            scale=scale,
            left=left,
            top=top,
            offset_y=offset_y,
            size=size,
        )
        if box is not None:
            _draw_detection_box(draw, box, color=color, width=thickness)
            count += 1
    return count


def build_banner_data(
    args: argparse.Namespace,
    detections: Sequence[Detection],
    diagnostics: dict[str, Any],
) -> None:
    del diagnostics
    source = _image(args.image)
    if args.crop_y is not None or args.crop_height is not None:
        y0 = max(0, int(args.crop_y or 0))
        crop_height = int(args.crop_height or source.height)
        if y0 >= source.height:
            raise SystemExit("--crop-y is outside the image")
        crop = source.crop((0, y0, source.width, min(source.height, y0 + crop_height)))
    else:
        crop, y0 = _best_banner_crop(
            source,
            detections,
            width=args.width,
            height=args.height,
        )

    size = (args.width, args.height)
    fitted, scale, left, top = _fit(crop, size)
    box_color = _box_color(args.box_color, source)
    draw = ImageDraw.Draw(fitted)
    count = _draw_boxes(
        draw,
        detections,
        scale=scale,
        left=left,
        top=top,
        offset_y=y0,
        size=size,
        color=box_color,
        thickness=args.thickness,
    )
    if count:
        _corner_badge(
            draw,
            f"YOLF · {count} objects",
            size=size,
            font=_font(max(14, round(args.width / 105)), bold=True),
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() in (".jpg", ".jpeg"):
        fitted.save(args.output, quality=args.quality, optimize=True)
    else:
        fitted.save(args.output, optimize=True)
    print(
        f"wrote {args.output} ({count} boxes, {size[0]}x{size[1]}, "
        f"crop-y={y0}, box={_hex(box_color)})"
    )


def _corner_badge(
    draw: ImageDraw.ImageDraw,
    text: str,
    *,
    size: Tuple[int, int],
    font: ImageFont.ImageFont,
) -> None:
    """Draw a compact count badge in the bottom-right corner."""
    bounds = draw.textbbox((0, 0), text, font=font)
    text_width = bounds[2] - bounds[0]
    text_height = bounds[3] - bounds[1]
    padding_x, padding_y = 12, 8
    right, bottom = size[0] - 18, size[1] - 18
    left = right - text_width - 2 * padding_x
    top = bottom - text_height - 2 * padding_y
    draw.rounded_rectangle(
        [left, top, right, bottom], radius=8, fill=(11, 15, 20)
    )
    draw.text(
        (left + padding_x, top + padding_y - bounds[1]),
        text,
        font=font,
        fill=(245, 247, 250),
    )


def _disclaimer(
    draw: ImageDraw.ImageDraw,
    *,
    size: Tuple[int, int],
    font: ImageFont.ImageFont,
) -> None:
    """Draw a persistent note that the demo is illustrative, not literal."""
    text = "Illustration only — not a literal inference replay"
    bounds = draw.textbbox((0, 0), text, font=font)
    text_width = bounds[2] - bounds[0]
    text_height = bounds[3] - bounds[1]
    left, bottom = 16, size[1] - 12
    right = left + text_width + 16
    top = bottom - text_height - 10
    draw.rounded_rectangle(
        [left, top, right, bottom], radius=6, fill=(11, 15, 20)
    )
    draw.text(
        (left + 8, top + 5 - bounds[1]),
        text,
        font=font,
        fill=(190, 198, 210),
    )


def _badge(
    draw: ImageDraw.ImageDraw,
    *,
    accent: Tuple[int, int, int],
    title: str,
    subtitle: str,
    title_font: ImageFont.ImageFont,
    subtitle_font: ImageFont.ImageFont,
) -> None:
    width = max(
        draw.textlength(title, font=title_font),
        draw.textlength(subtitle, font=subtitle_font),
    )
    left, top = 14, 14
    right = left + int(width) + 42
    bottom = top + 62
    draw.rounded_rectangle([left, top, right, bottom], radius=9, fill=(11, 15, 20))
    draw.rectangle([left + 12, top + 15, left + 18, top + 21], fill=accent)
    draw.text((left + 28, top + 8), title, font=title_font, fill=(245, 247, 250))
    draw.text((left + 28, top + 33), subtitle, font=subtitle_font, fill=(170, 180, 194))


def _windows_from_diagnostics(
    diagnostics: dict[str, Any],
) -> Tuple[List[Box], List[Box]]:
    """Return (coverage tiles, dynamic crops) from YOLF diagnostics."""
    grid: List[Box] = []
    dynamic: List[Box] = []

    def add_windows(raw: Any, target: List[Box]) -> None:
        if not isinstance(raw, list):
            return
        for item in raw:
            if isinstance(item, dict):
                window = item.get("window") or item.get("bbox")
            else:
                window = item
            if isinstance(window, (list, tuple)) and len(window) == 4:
                target.append(tuple(float(value) for value in window))  # type: ignore[arg-type]

    add_windows(diagnostics.get("tiles"), grid)
    if not grid:
        add_windows(diagnostics.get("grid_tiles"), grid)
    add_windows(diagnostics.get("dynamic_crops"), dynamic)
    if not dynamic:
        add_windows(diagnostics.get("dynamic_windows"), dynamic)
    return grid, dynamic


def _mapped_windows(
    windows: Sequence[Box],
    *,
    scale: float,
    left: float,
    top: float,
    size: Tuple[int, int],
) -> List[Box]:
    mapped = []
    for window in windows:
        box = _map_box(window, scale=scale, left=left, top=top, offset_y=0, size=size)
        if box is not None:
            mapped.append(box)
    return mapped


def _contains(window: Box, box: Box) -> bool:
    centre_x = (box[0] + box[2]) / 2.0
    centre_y = (box[1] + box[3]) / 2.0
    return window[0] <= centre_x <= window[2] and window[1] <= centre_y <= window[3]


def _draw_window(
    draw: ImageDraw.ImageDraw,
    window: Box,
    *,
    color: Tuple[int, int, int],
    width: int,
    fill: Tuple[int, int, int, int] | None = None,
) -> None:
    if fill is not None:
        draw.rectangle(window, fill=fill)
    draw.rectangle(window, outline=color, width=width)


def _smoothstep(value: float) -> float:
    """Ease-in/out curve for window motion."""
    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


def _lerp_box(start: Box, end: Box, t: float) -> Box:
    """Interpolate a window rectangle between two positions."""
    return tuple(
        start[index] + (end[index] - start[index]) * t for index in range(4)
    )  # type: ignore[return-value]


def build_gif_data(
    args: argparse.Namespace,
    detections: Sequence[Detection],
    diagnostics: dict[str, Any],
) -> None:
    source = _image(args.image)
    size = (args.width, args.height)
    base, scale, left, top = _fit(source, size)
    labels_filter = parse_labels(args.labels)

    def map_candidate_box(box: Box) -> Box | None:
        return _map_box(
            box, scale=scale, left=left, top=top, offset_y=0, size=size
        )

    trace = candidates_from_diagnostics(diagnostics)
    entries: List[Tuple[Box, Candidate]] = []
    for candidate in trace:
        if labels_filter and candidate.label.lower() not in labels_filter:
            continue
        if candidate.score < args.min_score:
            continue
        box = map_candidate_box(candidate.box)
        if box is not None:
            entries.append((box, candidate))
    using_trace = bool(entries)

    if not entries:
        # Older/detections-only inputs still get a clean final-box overview.
        for index, detection in enumerate(detections):
            box = map_candidate_box(detection.box)
            if box is None:
                continue
            entries.append(
                (
                    box,
                    Candidate(
                        index=index,
                        label=detection.label,
                        score=detection.score,
                        box=detection.box,
                        centrality=0.0,
                        stage="final",
                        source_id="",
                        source_window=None,
                        kept=True,
                        final=True,
                        rank=None,
                        suppressed_by=None,
                        iou_with_winner=None,
                    ),
                )
            )
    if not entries:
        raise SystemExit("no detections fall inside the output frame")

    grid_raw, dynamic_raw = _windows_from_diagnostics(diagnostics)
    grid_windows = _mapped_windows(
        grid_raw, scale=scale, left=left, top=top, size=size
    )
    dynamic_windows = _mapped_windows(
        dynamic_raw, scale=scale, left=left, top=top, size=size
    )
    if not grid_windows and not dynamic_windows:
        print(
            "warning: no YOLF diagnostics found; building a labelled overview "
            "without real tile geometry",
            flush=True,
        )
        dynamic_windows = [
            _fallback_window(box, size=size) for box, _ in entries[: args.dynamic_count]
        ]
        dynamic_raw = list(dynamic_windows)

    by_window: dict[Box, List[Tuple[Box, Candidate]]] = {}
    entry_by_index: dict[int, Tuple[Box, Candidate]] = {}
    for box, candidate in entries:
        entry_by_index[candidate.index] = (box, candidate)
        if candidate.source_window is not None:
            by_window.setdefault(tuple(candidate.source_window), []).append(
                (box, candidate)
            )

    def entries_for_window(
        raw_window: Box | None, mapped_window: Box
    ) -> List[Tuple[Box, Candidate]]:
        if using_trace and raw_window is not None:
            match = by_window.get(tuple(raw_window))
            if match is not None:
                return match
        return [
            (box, candidate)
            for box, candidate in entries
            if _contains(mapped_window, box)
        ]

    box_color = _box_color(args.box_color, source)
    dynamic_accent = parse_color(getattr(args, "dynamic_color", "#E5E7EB"))
    static_accent = parse_color(args.static_color)
    boundary = (190, 198, 210)
    suppressed_color = (235, 115, 70)
    title_font = _font(max(12, round(args.width / 56)), bold=True)
    subtitle_font = _font(max(10, round(args.width / 69)))
    disclaimer_font = _font(max(10, round(args.width / 85)))
    box_width = max(2, args.thickness)
    fps = max(1, args.fps)
    duration = max(10, 1000 // fps)
    intro_hold = 14
    dynamic_reveal = 4
    dynamic_hold = 4
    static_reveal = 3
    static_hold = 3
    slide_frames = max(0, int(getattr(args, "slide_frames", 5)))
    stage_hold = 10
    fusion_intro = 10
    fusion_hold = 24
    final_hold = 30

    frames: List[Image.Image] = []

    def badge(
        draw: ImageDraw.ImageDraw,
        accent: Tuple[int, int, int],
        title: str,
        subtitle: str,
    ) -> None:
        _badge(
            draw,
            accent=accent,
            title=title,
            subtitle=subtitle,
            title_font=title_font,
            subtitle_font=subtitle_font,
        )
        _disclaimer(draw, size=size, font=disclaimer_font)

    for _ in range(intro_hold):
        frame = base.copy()
        draw = ImageDraw.Draw(frame)
        badge(draw, dynamic_accent, "FULL FRAME", "a downscaled snapshot")
        frames.append(frame)

    shown: set[int] = set()

    def stage(
        raw_windows: Sequence[Box],
        windows: Sequence[Box],
        *,
        accent: Tuple[int, int, int],
        title: str,
        subtitle: str,
        reveal_color: Tuple[int, int, int],
        reveal_frames: int,
        hold_frames: int,
    ) -> None:
        if not windows:
            return

        def draw_window_state(
            draw: ImageDraw.ImageDraw,
            active: Box | None,
            visible: set[int],
        ) -> None:
            # Only the active window and its own detections are drawn.
            if active is not None:
                _draw_window(draw, active, color=accent, width=2)
            for index in visible:
                box, _ = entry_by_index[index]
                _draw_detection_box(
                    draw, box, color=reveal_color, width=box_width
                )

        previous: Box | None = None
        last_visible: set[int] = set()
        for raw_window, window in zip(raw_windows, windows):
            if previous is not None and slide_frames:
                # Slide the active window from the previous tile to this one.
                # Its detections appear only after the window settles.
                for step in range(1, slide_frames + 1):
                    t = _smoothstep(step / slide_frames)
                    moving = _lerp_box(previous, window, t)
                    frame = base.copy()
                    draw = ImageDraw.Draw(frame)
                    draw_window_state(draw, moving, set())
                    badge(draw, accent, title, subtitle)
                    frames.append(frame)
            previous = window

            window_entries = entries_for_window(raw_window, window)
            if not using_trace:
                window_entries = [
                    (box, candidate)
                    for box, candidate in window_entries
                    if candidate.index not in shown
                ]
            shown.update(candidate.index for _, candidate in window_entries)

            # One new detection per beat; cap the beats so dense scenes stay
            # readable without turning the loop into a minute-long clip.
            beats = max(reveal_frames, min(8, len(window_entries)))
            batches: List[List[Tuple[Box, Candidate]]] = [
                [] for _ in range(beats)
            ]
            if window_entries:
                for position, entry in enumerate(window_entries[:beats]):
                    batches[position].append(entry)
                for entry in window_entries[beats:]:
                    batches[-1].append(entry)

            visible: set[int] = set()
            for batch in batches:
                visible.update(candidate.index for _, candidate in batch)
                frame = base.copy()
                draw = ImageDraw.Draw(frame)
                draw_window_state(draw, window, visible)
                for box, _ in batch:
                    _draw_detection_box(
                        draw, box, color=reveal_color, width=box_width + 1
                    )
                badge(draw, accent, title, subtitle)
                frames.append(frame)

            for _ in range(hold_frames):
                frame = base.copy()
                draw = ImageDraw.Draw(frame)
                draw_window_state(draw, window, visible)
                badge(draw, accent, title, subtitle)
                frames.append(frame)
            last_visible = set(visible)

        for _ in range(stage_hold):
            frame = base.copy()
            draw = ImageDraw.Draw(frame)
            draw_window_state(
                draw,
                windows[-1] if windows else None,
                last_visible,
            )
            badge(draw, accent, title, subtitle)
            frames.append(frame)

    # Keep the demo readable: refine first, then show the coverage grid.
    stage(
        dynamic_raw,
        dynamic_windows,
        accent=dynamic_accent,
        title="DYNAMIC CROPS",
        subtitle="YOLF refinement windows",
        reveal_color=box_color,
        reveal_frames=dynamic_reveal,
        hold_frames=dynamic_hold,
    )
    stage(
        grid_raw,
        grid_windows,
        accent=static_accent,
        title="STATIC COVERAGE",
        subtitle="YOLF coverage tiles",
        reveal_color=box_color,
        reveal_frames=static_reveal,
        hold_frames=static_hold,
    )

    final_entries = [
        (box, candidate) for box, candidate in entries if candidate.final
    ]
    if not final_entries:
        final_entries = list(entries)

    if using_trace:
        fusion = diagnostics.get("fusion") or {}
        iou_threshold = float(fusion.get("iou_threshold", 0.0) or 0.0)
        centrality_weight = float(fusion.get("centrality_weight", 0.0) or 0.0)
        nms_kept = sum(1 for _, candidate in entries if candidate.kept)
        suppressed = len(entries) - nms_kept

        # Show the raw candidate set that entered fusion, duplicates included.
        for _ in range(fusion_intro):
            frame = base.copy()
            draw = ImageDraw.Draw(frame)
            badge(
                draw,
                dynamic_accent,
                "FUSION INPUT",
                f"{len(entries)} candidates from all windows",
            )
            for box, _ in entries:
                _draw_detection_box(
                    draw, box, color=boundary, width=box_width
                )
            frames.append(frame)

        # Colour the actual NMS/GNMS losers and report the real thresholds.
        for _ in range(fusion_hold):
            frame = base.copy()
            draw = ImageDraw.Draw(frame)
            badge(
                draw,
                dynamic_accent,
                "NMS + GNMS",
                f"IoU {iou_threshold:.2f} · w {centrality_weight:.2f} · "
                f"{suppressed} suppressed",
            )
            # Draw kept boxes first, then the actual losers on top so every
            # suppressed duplicate remains visible.
            for box, candidate in entries:
                if candidate.kept:
                    _draw_detection_box(
                        draw, box, color=box_color, width=box_width
                    )
            for box, candidate in entries:
                if not candidate.kept:
                    _draw_detection_box(
                        draw, box, color=suppressed_color, width=box_width + 1
                    )
            frames.append(frame)

        # Final fused set, exactly the candidates YOLF kept.
        for _ in range(final_hold):
            frame = base.copy()
            draw = ImageDraw.Draw(frame)
            badge(
                draw,
                dynamic_accent,
                "FINAL",
                f"{len(final_entries)} detections after fusion",
            )
            for box, _ in final_entries:
                _draw_detection_box(draw, box, color=box_color, width=box_width)
            frames.append(frame)
    else:
        for _ in range(fusion_intro + fusion_hold + final_hold):
            frame = base.copy()
            draw = ImageDraw.Draw(frame)
            badge(draw, dynamic_accent, "FUSION", "a clean detection set")
            for box, _ in final_entries:
                _draw_detection_box(draw, box, color=box_color, width=box_width)
            frames.append(frame)

    palette = frames[-1].quantize(colors=192, method=Image.Quantize.MEDIANCUT)
    quantized = [
        frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    quantized[0].save(
        args.output,
        save_all=True,
        append_images=quantized[1:],
        duration=duration,
        loop=0,
        optimize=True,
    )
    print(
        f"wrote {args.output} ({len(frames)} frames, "
        f"{len(grid_windows)} coverage tiles, {len(dynamic_windows)} dynamic crops, "
        f"{len(entries)} candidates, {len(final_entries)} final, "
        f"{size[0]}x{size[1]}, box={_hex(box_color)})"
    )


def _fallback_window(box: Box, *, size: Tuple[int, int]) -> Box:
    width = max(90, int(size[0] * 0.17))
    height = max(65, int(size[1] * 0.22))
    centre_x = (box[0] + box[2]) / 2.0
    centre_y = (box[1] + box[3]) / 2.0
    left = max(4, min(size[0] - width - 4, int(centre_x - width / 2)))
    top = max(4, min(size[1] - height - 4, int(centre_y - height / 2)))
    return left, top, left + width, top + height


def build_banner(args: argparse.Namespace) -> None:
    detections, diagnostics = _media_data(args)
    build_banner_data(args, detections, diagnostics)


def build_gif(args: argparse.Namespace) -> None:
    detections, diagnostics = _media_data(args)
    build_gif_data(args, detections, diagnostics)


def capture_run(args: argparse.Namespace) -> None:
    """Run YOLF once and persist the detections plus fusion diagnostics."""
    try:
        from yolf import YOLF
    except ImportError as exc:
        raise SystemExit(
            'YOLF is not installed. Run `pip install -e ".[detect]"`.'
        ) from exc

    result = YOLF(
        model=args.model,
        variant=args.variant,
        device=args.device,
        confidence=args.confidence,
        diagnostics=True,
    ).predict(str(args.image))
    payload = {
        "predicted": str(args.image),
        "detections": result.to_dict(),
        "diagnostics": result.metadata.get("diagnostics") or {},
        "timings": result.timings,
        "stats": result.stats,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print(
        f"wrote {args.output} "
        f"({len(payload['detections'])} detections, "
        f"{len(payload['diagnostics'].get('candidates', []))} candidates)"
    )


def build_both(args: argparse.Namespace) -> None:
    detections, diagnostics = _media_data(args)
    outdir = args.output
    banner_args = argparse.Namespace(**vars(args))
    banner_args.output = outdir / "yolf-banner.jpg"
    banner_args.width = 3000
    banner_args.height = 771
    banner_args.crop_y = None
    banner_args.crop_height = None
    banner_args.quality = 94
    banner_args.box_color = "auto"
    build_banner_data(banner_args, detections, diagnostics)

    gif_args = argparse.Namespace(**vars(args))
    gif_args.output = outdir / "yolf-demo.gif"
    gif_args.width = 900
    gif_args.height = 506
    gif_args.fps = 20
    gif_args.dynamic_count = 6
    gif_args.box_color = "auto"
    gif_args.dynamic_color = "#E5E7EB"
    gif_args.static_color = "#E5E7EB"
    gif_args.slide_frames = 5
    build_gif_data(gif_args, detections, diagnostics)


def _common(parser: argparse.ArgumentParser, *, default_output: Path, output_help: str) -> None:
    parser.add_argument("--image", type=Path, required=True, help="Source image")
    parser.add_argument("--detections", type=Path, default=None, help="Detection JSON")
    parser.add_argument("--diagnostics", type=Path, default=None, help="YOLF diagnostics JSON")
    parser.add_argument("--output", type=Path, default=default_output, help=output_help)
    parser.add_argument("--labels", default="", help="Comma-separated labels; empty = all")
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument(
        "--box-color",
        default="auto",
        help="Detection-box colour: 'auto' or #RRGGBB (default: auto)",
    )
    parser.add_argument("--thickness", type=int, default=3)
    parser.add_argument(
        "--model",
        default="yolo26s.pt",
        help="Model used when --detections is absent (default: yolo26s.pt)",
    )
    parser.add_argument("--variant", choices=["base", "a", "s"], default="s")
    parser.add_argument("--device", default=None, help="Device used when --detections is absent")
    parser.add_argument("--confidence", type=float, default=0.25)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python scripts/media/make_assets.py",
        description="Generate the YOLF banner and demo GIF from one image.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    banner = subparsers.add_parser("banner", help="Build the wide documentation banner")
    _common(
        banner,
        default_output=DEFAULT_BANNER,
        output_help="Banner output path",
    )
    banner.add_argument("--width", type=int, default=3000)
    banner.add_argument("--height", type=int, default=771)
    banner.add_argument("--crop-y", type=int, default=None)
    banner.add_argument("--crop-height", type=int, default=None)
    banner.add_argument("--quality", type=int, default=94)
    banner.set_defaults(handler=build_banner)

    gif = subparsers.add_parser("gif", help="Build the animated pipeline demo")
    _common(
        gif,
        default_output=DEFAULT_GIF,
        output_help="GIF output path",
    )
    gif.add_argument("--width", type=int, default=900)
    gif.add_argument("--height", type=int, default=506)
    gif.add_argument("--fps", type=int, default=20)
    gif.add_argument("--dynamic-count", type=int, default=6)
    gif.add_argument("--dynamic-color", default="#E5E7EB")
    gif.add_argument("--static-color", default="#E5E7EB")
    gif.add_argument(
        "--slide-frames",
        type=int,
        default=5,
        help="Frames used to slide the active window between tiles",
    )
    gif.set_defaults(handler=build_gif)

    capture = subparsers.add_parser(
        "capture",
        help="Run YOLF once and save detections plus fusion diagnostics",
    )
    _common(
        capture,
        default_output=DEFAULT_BOTH_DIR / "media-capture.json",
        output_help="Capture JSON output path",
    )
    capture.set_defaults(handler=capture_run)

    both = subparsers.add_parser(
        "both",
        help="Build both banner and demo from one YOLF run",
    )
    _common(
        both,
        default_output=DEFAULT_BOTH_DIR,
        output_help="Output directory for yolf-banner.jpg and yolf-demo.gif",
    )
    both.set_defaults(handler=build_both)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "both":
        args.output.mkdir(parents=True, exist_ok=True)
    args.handler(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
