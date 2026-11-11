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

"""Regenerate the YOLF banner and demo GIF from an image plus detections.

The media is generated from the same detection schema the rest of the
repository uses.  Pass a YOLF ``--json`` envelope, a ``dets`` list, or a plain
list of detections.  If no detections file is supplied, the script runs YOLF on
the image with ``yolov8x.pt`` and uses that result.

Examples:
    # Banner from an existing detection file
    python scripts/media/make_assets.py banner \
        --image banner-source.jpg \
        --detections predictions.json \
        --labels person \
        --output docs/assets/yolf-banner.jpg

    # Demo GIF, letting YOLF detect the vehicles first
    python scripts/media/make_assets.py gif \
        --image parking-lot.jpg \
        --labels car,truck,bus \
        --output docs/assets/yolf-demo.gif

The banner defaults to 3000x771 and the GIF to 900x506.  Both use a
center-cover crop, so the source image is never stretched.  Use
``--crop-y``/``--crop-height`` for the banner when a specific strip is needed.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BANNER = ROOT / "docs" / "assets" / "yolf-banner.jpg"
DEFAULT_GIF = ROOT / "docs" / "assets" / "yolf-demo.gif"

Point = Tuple[float, float]
Box = Tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: Box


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


def _image_path(path: Path) -> Image.Image:
    try:
        return Image.open(path).convert("RGB")
    except OSError as exc:
        raise SystemExit(f"cannot read image {path}: {exc}") from exc


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot read detections {path}: {exc}") from exc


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


def load_detections(
    path: Path,
    *,
    labels: set[str],
    min_score: float,
) -> List[Detection]:
    payload = _load_json(path)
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


def detect_with_yolf(
    image_path: Path,
    *,
    model: str,
    device: str | None,
    confidence: float,
    labels: set[str],
    min_score: float,
) -> List[Detection]:
    try:
        from yolf import YOLF
    except ImportError as exc:
        raise SystemExit(
            'YOLF is not installed. Run `pip install -e ".[detect]"` or pass '
            "--detections with a precomputed JSON file."
        ) from exc

    result = YOLF(
        model=model,
        device=device,
        confidence=confidence,
    ).predict(str(image_path))
    detections: List[Detection] = []
    for item in result.to_dict():
        label = str(item.get("label", ""))
        if labels and label.lower() not in labels:
            continue
        score = float(item.get("score", 0.0))
        if score < min_score:
            continue
        box = _coerce_box(item)
        if box is None:
            continue
        x1, y1, x2, y2 = box
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append(Detection(label=label, score=score, box=box))
    return detections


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
    """Keep the highest-scoring box for each overlapping object.

    Media overlays should show one box per object.  Detector class labels can
    disagree on the same vehicle (``car`` vs ``truck``), so deduplication is
    deliberately class-agnostic here even though the evaluator is not.
    """
    kept: List[Detection] = []
    for detection in sorted(detections, key=lambda item: item.score, reverse=True):
        if all(_iou(detection.box, other.box) < threshold for other in kept):
            kept.append(detection)
    return kept


def _fit(
    source: Image.Image,
    size: Tuple[int, int],
) -> Tuple[Image.Image, float, float, float]:
    """Center-cover the source and return scale plus crop offsets."""
    width, height = size
    scale = max(width / source.width, height / source.height)
    resized = source.resize(
        (max(1, round(source.width * scale)), max(1, round(source.height * scale))),
        Image.Resampling.LANCZOS,
    )
    left = (resized.width - width) // 2
    top = (resized.height - height) // 2
    return resized.crop((left, top, left + width, top + height)), scale, left, top


def _crop_for_banner(
    source: Image.Image,
    crop_y: int | None,
    crop_height: int | None,
) -> Tuple[Image.Image, int]:
    if crop_y is None and crop_height is None:
        return source, 0
    y0 = max(0, int(crop_y or 0))
    height = int(crop_height or source.height)
    if y0 >= source.height:
        raise SystemExit("--crop-y is outside the image")
    return source.crop((0, y0, source.width, min(source.height, y0 + height))), y0


def _map_box(
    box: Box,
    *,
    scale: float,
    left: float,
    top: float,
    offset_y: int = 0,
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
        if box is None:
            continue
        draw.rectangle(box, outline=color, width=thickness)
        count += 1
    return count


def build_banner(args: argparse.Namespace) -> None:
    source = _image_path(args.image)
    if args.detections:
        detections = load_detections(
            args.detections,
            labels=parse_labels(args.labels),
            min_score=args.min_score,
        )
    else:
        detections = detect_with_yolf(
            args.image,
            model=args.model,
            device=args.device,
            confidence=args.confidence,
            labels=parse_labels(args.labels),
            min_score=args.min_score,
        )
    detections = dedupe(detections)
    if not detections:
        raise SystemExit("no detections matched the requested labels/score")

    crop, offset_y = _crop_for_banner(source, args.crop_y, args.crop_height)
    size = (args.width, args.height)
    fitted, scale, left, top = _fit(crop, size)
    draw = ImageDraw.Draw(fitted)
    count = _draw_boxes(
        draw,
        detections,
        scale=scale,
        left=left,
        top=top,
        offset_y=offset_y,
        size=size,
        color=parse_color(args.box_color),
        thickness=args.thickness,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() in (".jpg", ".jpeg"):
        fitted.save(args.output, quality=args.quality, optimize=True)
    else:
        fitted.save(args.output, optimize=True)
    print(f"wrote {args.output} ({count} boxes, {size[0]}x{size[1]})")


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


def _smoothstep(value: float) -> float:
    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


def _focus_window(
    box: Box,
    *,
    size: Tuple[int, int],
    window: Tuple[int, int],
) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    centre_x = (x1 + x2) / 2.0
    centre_y = (y1 + y2) / 2.0
    width, height = window
    left = max(4, min(size[0] - width - 4, int(centre_x - width / 2)))
    top = max(4, min(size[1] - height - 4, int(centre_y - height / 2)))
    return left, top, left + width, top + height


def build_gif(args: argparse.Namespace) -> None:
    source = _image_path(args.image)
    if args.detections:
        detections = load_detections(
            args.detections,
            labels=parse_labels(args.labels),
            min_score=args.min_score,
        )
    else:
        detections = detect_with_yolf(
            args.image,
            model=args.model,
            device=args.device,
            confidence=args.confidence,
            labels=parse_labels(args.labels),
            min_score=args.min_score,
        )
    detections = dedupe(detections)
    if not detections:
        raise SystemExit("no detections matched the requested labels/score")

    size = (args.width, args.height)
    base, scale, left, top = _fit(source, size)
    mapped: List[Tuple[Box, Detection]] = []
    for detection in detections:
        box = _map_box(
            detection.box,
            scale=scale,
            left=left,
            top=top,
            size=size,
        )
        if box is not None:
            mapped.append((box, detection))
    if not mapped:
        raise SystemExit("no detections fall inside the output frame")

    mapped.sort(key=lambda item: item[1].score, reverse=True)
    dynamic = mapped[: max(0, args.dynamic_count)]
    static = mapped[len(dynamic) :]
    dynamic_boxes = [box for box, _ in dynamic]
    static_boxes = [box for box, _ in static]

    blue = parse_color(args.box_color)
    green = parse_color(args.static_color)
    light_blue = tuple(min(255, value + 70) for value in blue)
    title_font = _font(max(12, round(args.width / 56)), bold=True)
    subtitle_font = _font(max(10, round(args.width / 69)))
    box_width = max(2, args.thickness)
    focus_width = max(90, int(args.width * 0.17))
    focus_height = max(65, int(args.height * 0.22))
    fps = max(1, args.fps)
    duration = max(10, 1000 // fps)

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

    for _ in range(10):
        frame = base.copy()
        draw = ImageDraw.Draw(frame)
        badge(draw, blue, "FULL FRAME", "a downscaled snapshot")
        frames.append(frame)

    revealed: set[int] = set()
    previous_window = _focus_window(
        (args.width / 2, args.height / 2, args.width / 2, args.height / 2),
        size=size,
        window=(focus_width, focus_height),
    )
    for index, box in enumerate(dynamic_boxes):
        target = _focus_window(box, size=size, window=(focus_width, focus_height))
        for step in range(5):
            amount = _smoothstep((step + 1) / 5.0)
            frame = base.copy()
            draw = ImageDraw.Draw(frame)
            badge(draw, blue, "DYNAMIC FOCUS", "zoom around high-confidence priors")
            for revealed_index in revealed:
                draw.rectangle(dynamic_boxes[revealed_index], outline=blue, width=box_width)
            window = tuple(
                int(round(previous_window[pos] + (target[pos] - previous_window[pos]) * amount))
                for pos in range(4)
            )
            draw.rectangle(window, outline=light_blue, width=2)
            frames.append(frame)
        revealed.add(index)
        previous_window = target
        for _ in range(3):
            frame = base.copy()
            draw = ImageDraw.Draw(frame)
            badge(draw, blue, "DYNAMIC FOCUS", "zoom around high-confidence priors")
            for revealed_index in revealed:
                draw.rectangle(dynamic_boxes[revealed_index], outline=blue, width=box_width)
            draw.rectangle(previous_window, outline=light_blue, width=2)
            frames.append(frame)

    for _ in range(8):
        frame = base.copy()
        draw = ImageDraw.Draw(frame)
        badge(draw, blue, "DYNAMIC FOCUS", "primary detections resolved")
        for box in dynamic_boxes:
            draw.rectangle(box, outline=blue, width=box_width)
        frames.append(frame)

    cols, rows = 5, 3
    cell_width, cell_height = args.width / cols, args.height / rows
    cells = []
    for row in range(rows):
        order = range(cols) if row % 2 == 0 else range(cols - 1, -1, -1)
        for col in order:
            cells.append((col, row))

    revealed_static: set[int] = set()
    for col, row in cells:
        x1, y1 = col * cell_width, row * cell_height
        x2, y2 = x1 + cell_width, y1 + cell_height
        new_here = []
        for index, box in enumerate(static_boxes):
            centre_x = (box[0] + box[2]) / 2.0
            centre_y = (box[1] + box[3]) / 2.0
            if x1 <= centre_x <= x2 and y1 <= centre_y <= y2:
                new_here.append(index)
        for _ in range(3):
            frame = base.copy()
            overlay = Image.new("RGBA", size, (0, 0, 0, 0))
            overlay_draw = ImageDraw.Draw(overlay)
            for index in range(1, cols):
                overlay_draw.line(
                    [(index * cell_width, 0), (index * cell_width, args.height)],
                    fill=(255, 255, 255, 28),
                    width=1,
                )
            for index in range(1, rows):
                overlay_draw.line(
                    [(0, index * cell_height), (args.width, index * cell_height)],
                    fill=(255, 255, 255, 28),
                    width=1,
                )
            overlay_draw.rectangle(
                [x1, y1, x2, y2],
                fill=(34, 197, 94, 22),
                outline=(255, 255, 255, 120),
                width=2,
            )
            frame = Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")
            draw = ImageDraw.Draw(frame)
            badge(draw, green, "STATIC COVERAGE", "native-resolution grid sweep")
            for box in dynamic_boxes:
                draw.rectangle(box, outline=blue, width=box_width)
            for index in revealed_static:
                draw.rectangle(static_boxes[index], outline=green, width=box_width)
            for index in new_here:
                draw.rectangle(static_boxes[index], outline=green, width=box_width + 1)
            frames.append(frame)
        revealed_static.update(new_here)

    for _ in range(8):
        frame = base.copy()
        draw = ImageDraw.Draw(frame)
        badge(draw, green, "STATIC COVERAGE", "remaining detections resolved")
        for box in dynamic_boxes:
            draw.rectangle(box, outline=blue, width=box_width)
        for box in static_boxes:
            draw.rectangle(box, outline=green, width=box_width)
        frames.append(frame)

    for _ in range(22):
        frame = base.copy()
        draw = ImageDraw.Draw(frame)
        badge(draw, blue, "FUSION", "a clean detection set")
        for box in dynamic_boxes + static_boxes:
            draw.rectangle(box, outline=blue, width=box_width)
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
        f"wrote {args.output} ({len(frames)} frames, {len(dynamic_boxes)} dynamic, "
        f"{len(static_boxes)} static, {size[0]}x{size[1]})"
    )


def _common(parser: argparse.ArgumentParser, *, default_output: Path) -> None:
    parser.add_argument("--image", type=Path, required=True, help="Source image")
    parser.add_argument("--detections", type=Path, default=None, help="Detection JSON")
    parser.add_argument("--output", type=Path, default=default_output, help="Output path")
    parser.add_argument("--labels", default="", help="Comma-separated labels; empty = all")
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--box-color", default="#2563EB")
    parser.add_argument("--thickness", type=int, default=3)
    parser.add_argument("--model", default="yolov8x.pt", help="Model used when --detections is absent")
    parser.add_argument("--device", default=None, help="Device used when --detections is absent")
    parser.add_argument("--confidence", type=float, default=0.25)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python scripts/media/make_assets.py",
        description="Regenerate the YOLF banner or demo GIF.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    banner = subparsers.add_parser("banner", help="Build the wide documentation banner")
    _common(banner, default_output=DEFAULT_BANNER)
    banner.add_argument("--width", type=int, default=3000)
    banner.add_argument("--height", type=int, default=771)
    banner.add_argument("--crop-y", type=int, default=None)
    banner.add_argument("--crop-height", type=int, default=None)
    banner.add_argument("--quality", type=int, default=94)
    banner.set_defaults(handler=build_banner, box_color="#2CC6D9")

    gif = subparsers.add_parser("gif", help="Build the animated pipeline demo")
    _common(gif, default_output=DEFAULT_GIF)
    gif.add_argument("--width", type=int, default=900)
    gif.add_argument("--height", type=int, default=506)
    gif.add_argument("--fps", type=int, default=20)
    gif.add_argument("--dynamic-count", type=int, default=6)
    gif.add_argument("--static-color", default="#22C55E")
    gif.set_defaults(handler=build_gif)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.handler(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
