# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""Generate the documentation banner and faithful pipeline GIF from a real YOLF run.

Supports both Base YOLF (``--variant base``, default) and YOLF-S (``--variant s``):

* Base YOLF captures the literal ``run_pipeline(..., collect_raw_candidates=True)``
  execution trace: Global Discovery pass candidates, static coverage grid tiles,
  dynamic targeted zoom crops, and exact Centrality-NMS keep/suppress outcomes.
* YOLF-S captures ``diagnostics`` (coverage tiles, dynamic crops, raw candidates,
  and fusion keep/suppress outcomes).

Visual convention:
* Temporary global-pass and window candidates are drawn in **blue** (``#38BDF8``).
* Suppressed / removed duplicate candidates are shown in **dashed red** (``#F87171``)
  during geometry-aware fusion before disappearing.
* Final converged detections are drawn in **green** (``#22C55E``).

Examples:
    # Capture detections + full Base YOLF trace once
    python scripts/media/make_assets.py capture --image scene.jpg \\
        --model yolo26x.pt --variant base --confidence 0.35 --output capture.json

    # Rebuild banner and GIF without re-running inference
    python scripts/media/make_assets.py banner --image scene.jpg --detections capture.json
    python scripts/media/make_assets.py gif --image scene.jpg --detections capture.json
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
DEFAULT_BANNER = ROOT / "docs-src" / "assets" / "yolf-banner.jpg"
DEFAULT_GIF = ROOT / "docs-src" / "assets" / "yolf-demo.gif"
DEFAULT_BOTH_DIR = ROOT / "docs-src" / "assets"

Box = Tuple[float, float, float, float]
RGB = Tuple[int, int, int]
RGBA = Tuple[int, int, int, int]

# Industry-standard semantic colors
COLOR_TEMP_BLUE: RGB = (56, 189, 248)     # #38BDF8 — Global pass & temporary candidates
COLOR_FINAL_GREEN: RGB = (34, 197, 94)    # #22C55E — Final converged detections
COLOR_SUPPRESSED_RED: RGB = (239, 68, 68) # #EF4444 — Removed / suppressed boxes
COLOR_ZOOM_AMBER: RGB = (245, 158, 11)    # #F59E0B — Dynamic targeted zoom window
COLOR_GRID_SLATE: RGB = (226, 232, 240)   # #E2E8F0 — Static coverage grid window
COLOR_DARK_HALO: RGB = (11, 18, 32)       # #0B1220 — Crisp 1px contrast stroke
HUD_BG: RGBA = (15, 23, 42, 224)          # Semi-transparent slate-900 glass
HUD_BORDER: RGBA = (71, 85, 105, 220)     # Slate-600 hairline
TEXT_PRIMARY: RGB = (248, 250, 252)       # Slate-50
TEXT_MUTED: RGB = (148, 163, 184)         # Slate-400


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
    stage: str              # "discovery" | "grid" | "targeted" | "final"
    source_window: Box | None
    kept: bool
    final: bool


def parse_labels(value: str) -> set[str]:
    return {part.strip().lower() for part in value.split(",") if part.strip()}


def parse_color(value: str) -> RGB:
    text = value.strip().lstrip("#")
    if len(text) == 3:
        text = "".join(char * 2 for char in text)
    if len(text) != 6:
        raise SystemExit(f"invalid colour {value!r}; expected #RRGGBB")
    try:
        return tuple(int(text[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
    except ValueError as exc:
        raise SystemExit(f"invalid colour {value!r}; expected #RRGGBB") from exc


def _hex(color: RGB) -> str:
    return "#" + "".join(f"{c:02X}" for c in color)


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


def _iou(left: Box, right: Box) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    la = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    ra = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = la + ra - inter
    return inter / union if union > 0.0 else 0.0


def _coerce_box(item: dict[str, Any]) -> Box | None:
    if isinstance(item.get("box"), (list, tuple)) and len(item["box"]) == 4:
        x1, y1, x2, y2 = (float(v) for v in item["box"])
        return x1, y1, x2, y2
    if isinstance(item.get("bbox"), (list, tuple)) and len(item["bbox"]) == 4:
        x, y, w, h = (float(v) for v in item["bbox"])
        return x, y, x + w, y + h
    return None


def _detections_from_payload(
    payload: Any, *, labels: set[str], min_score: float
) -> List[Detection]:
    raw_list: Sequence[Any]
    if isinstance(payload, list):
        raw_list = payload
    elif isinstance(payload, dict):
        raw_list = (
            payload.get("detections")
            or payload.get("bounding_boxes")
            or payload.get("dets")
            or payload.get("boxes")
            or []
        )
    else:
        raise SystemExit("detections must be a list or a JSON object")

    detections: List[Detection] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", item.get("class_name", "object"))).strip()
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
        if not all(math.isfinite(v) for v in box) or x2 <= x1 or y2 <= y1:
            continue
        detections.append(Detection(label=label or "object", score=score, box=box))
    return detections


def _candidates_from_diagnostics(diagnostics: dict[str, Any]) -> List[Candidate]:
    raw = diagnostics.get("candidates")
    if not isinstance(raw, list):
        return []
    candidates: List[Candidate] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        box_raw = item.get("box") or item.get("bbox")
        if not (isinstance(box_raw, (list, tuple)) and len(box_raw) == 4):
            continue
        box = tuple(float(v) for v in box_raw)  # type: ignore[assignment]
        if not all(math.isfinite(v) for v in box) or box[2] <= box[0] or box[3] <= box[1]:
            continue
        sw = item.get("source_window")
        source_window = (
            tuple(float(v) for v in sw)  # type: ignore[assignment]
            if isinstance(sw, (list, tuple)) and len(sw) == 4
            else None
        )
        candidates.append(
            Candidate(
                index=int(item.get("index", idx)),
                label=str(item.get("label", "object")),
                score=float(item.get("score", 0.0)),
                box=box,
                stage=str(item.get("stage", "grid")),
                source_window=source_window,
                kept=bool(item.get("kept", False)),
                final=bool(item.get("final", False)),
            )
        )
    return candidates


def _serpentine_tiles(tiles: Sequence[Box]) -> List[Box]:
    """Order 2D grid tiles in a smooth serpentine (zig-zag) scan path."""
    if len(tiles) <= 2:
        return list(tiles)
    rows: dict[int, List[Box]] = {}
    for tile in tiles:
        row_key = round(tile[1] / 60.0)
        rows.setdefault(row_key, []).append(tile)
    ordered: List[Box] = []
    for row_idx, key in enumerate(sorted(rows)):
        row = sorted(rows[key], key=lambda b: b[0])
        if row_idx % 2 == 1:
            row.reverse()
        ordered.extend(row)
    return ordered


def _capture_base_yolf(
    image: Path,
    *,
    model: str,
    device: str | None,
    confidence: float,
    global_nms_threshold: float,
    fragment_contain: float,
    grid_edge_drop: bool,
) -> Tuple[List[Detection], dict[str, Any]]:
    """Run Base YOLF and collect the exact literal stage trace."""
    from yolf import YOLF
    from yolf.common.spatial import grid_windows
    from yolf.pipeline import run_pipeline

    detector = YOLF(
        model=model,
        variant="base",
        device=device or "auto",
        confidence=confidence,
        global_nms_threshold=global_nms_threshold,
        fragment_contain=fragment_contain,
        grid_edge_drop=grid_edge_drop,
        zoom_filter=True,
    )
    # Warm up the bridge/model via the public API once
    detector.predict(str(image))
    raw_out = run_pipeline(
        {
            "image_path": str(image),
            "confidence": confidence,
            "global_nms_threshold": global_nms_threshold,
            "fragment_contain": fragment_contain,
            "grid_edge_drop": grid_edge_drop,
            "zoom_filter": True,
            "collect_raw_candidates": True,
        },
        dataset="default",
        dataset_instance=detector._dataset_bridge,
    )

    src_im = _image(image)
    w, h = src_im.size
    metrics = raw_out.get("stage_metrics") or {}
    overlap = float(metrics.get("grid_overlap", 0.2))
    grid_size = (max(1, math.ceil(w / 640)), max(1, math.ceil(h / 640)))
    all_grid = [
        [float(v) for v in win]
        for win in grid_windows(w, h, grid_size, 640, 640, overlap)
    ]

    finals: List[Detection] = []
    for item in raw_out.get("bounding_boxes", []):
        x, y, bw, bh = (float(v) for v in item["bbox"])
        finals.append(
            Detection(
                label=str(item.get("label", "object")),
                score=float(item.get("score", 0.0)),
                box=(x, y, x + bw, y + bh),
            )
        )

    raw_cands = raw_out.get("raw_candidates", [])
    dynamic_set: List[List[float]] = []
    seen_dyn: set[Tuple[int, int, int, int]] = set()
    for c in raw_cands:
        if c.get("source_type") == "targeted":
            key = (int(c["wx1"]), int(c["wy1"]), int(c["wx2"]), int(c["wy2"]))
            if key not in seen_dyn:
                seen_dyn.add(key)
                dynamic_set.append([float(v) for v in key])

    # Match each final detection to the single winning raw candidate (exact match first)
    matched_cand_indices: set[int] = set()
    for det in finals:
        best_idx = -1
        best_score = -1.0
        for idx, c in enumerate(raw_cands):
            if idx in matched_cand_indices:
                continue
            if str(c.get("label", "")) != det.label:
                continue
            cbox = (float(c["x1"]), float(c["y1"]), float(c["x2"]), float(c["y2"]))
            ov = _iou(det.box, cbox)
            # Prefer exact score + exact box match
            score_diff = abs(float(c["score"]) - det.score)
            rank = ov - 0.1 * score_diff
            if ov >= 0.92 and rank > best_score:
                best_score = rank
                best_idx = idx
        if best_idx >= 0:
            matched_cand_indices.add(best_idx)

    candidates_json: List[dict[str, Any]] = []
    for idx, c in enumerate(raw_cands):
        stage = str(c.get("source_type", "grid"))
        is_final = idx in matched_cand_indices
        candidates_json.append(
            {
                "index": idx,
                "label": str(c.get("label", "object")),
                "score": float(c.get("score", 0.0)),
                "box": [float(c["x1"]), float(c["y1"]), float(c["x2"]), float(c["y2"])],
                "stage": stage,
                "source_window": [
                    float(c["wx1"]),
                    float(c["wy1"]),
                    float(c["wx2"]),
                    float(c["wy2"]),
                ],
                "kept": is_final,
                "final": is_final,
            }
        )

    # Count how many final objects were NOT present in the global discovery pass
    disc_boxes = [
        (float(c["x1"]), float(c["y1"]), float(c["x2"]), float(c["y2"]))
        for c in raw_cands
        if c.get("source_type") == "discovery"
    ]
    rescued = sum(
        1
        for det in finals
        if max((_iou(det.box, db) for db in disc_boxes), default=0.0) < 0.30
    )

    diagnostics = {
        "variant": "base",
        "model": Path(model).stem,
        "image_size": [w, h],
        "tiles": all_grid,
        "dynamic_crops": dynamic_set,
        "candidates": candidates_json,
        "rescued_after_global": rescued,
        "fusion": {
            "mode": metrics.get("fusion", "centrality_nms"),
            "iou_threshold": global_nms_threshold,
            "total_candidates": len(candidates_json),
            "suppressed": len(candidates_json) - len(finals),
            "final": len(finals),
        },
    }
    return finals, diagnostics


def detect_with_yolf(
    image: Path,
    *,
    model: str,
    variant: str,
    device: str | None,
    confidence: float,
    global_nms_threshold: float,
    fragment_contain: float,
    grid_edge_drop: bool,
    labels: set[str],
    min_score: float,
) -> Tuple[List[Detection], dict[str, Any]]:
    if variant == "base":
        finals, diagnostics = _capture_base_yolf(
            image,
            model=model,
            device=device,
            confidence=confidence,
            global_nms_threshold=global_nms_threshold,
            fragment_contain=fragment_contain,
            grid_edge_drop=grid_edge_drop,
        )
        if labels:
            finals = [d for d in finals if d.label.lower() in labels]
        finals = [d for d in finals if d.score >= min_score]
        return finals, diagnostics

    from yolf import YOLF

    result = YOLF(
        model=model,
        variant=variant,
        device=device,
        confidence=confidence,
        diagnostics=True,
    ).predict(str(image))
    detections = _detections_from_payload(
        result.to_dict(), labels=labels, min_score=min_score
    )
    diagnostics = result.metadata.get("diagnostics") or {}
    diagnostics.setdefault("model", Path(model).stem)
    diagnostics.setdefault("variant", variant)
    return detections, diagnostics


def _media_data(args: argparse.Namespace) -> Tuple[List[Detection], dict[str, Any]]:
    labels = parse_labels(args.labels)
    if args.detections:
        payload = _json(args.detections)
        detections = _detections_from_payload(
            payload, labels=labels, min_score=args.min_score
        )
        diagnostics = (
            payload.get("diagnostics")
            if isinstance(payload, dict) and isinstance(payload.get("diagnostics"), dict)
            else {}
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
            global_nms_threshold=args.global_nms_threshold,
            fragment_contain=args.fragment_contain,
            grid_edge_drop=args.grid_edge_drop,
            labels=labels,
            min_score=args.min_score,
        )
    if not detections:
        raise SystemExit("no detections matched the requested labels/score")
    return detections, diagnostics


def _fit(source: Image.Image, size: Tuple[int, int]) -> Tuple[Image.Image, float, float, float]:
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
    min_visible_frac: float = 0.0,
) -> Box | None:
    x1, y1, x2, y2 = box
    raw = (
        x1 * scale - left,
        (y1 - offset_y) * scale - top,
        x2 * scale - left,
        (y2 - offset_y) * scale - top,
    )
    w, h = size
    clamped = (
        max(0.0, min(w - 1.0, raw[0])),
        max(0.0, min(h - 1.0, raw[1])),
        max(0.0, min(w - 1.0, raw[2])),
        max(0.0, min(h - 1.0, raw[3])),
    )
    if clamped[2] <= clamped[0] or clamped[3] <= clamped[1]:
        return None
    if min_visible_frac > 0.0:
        full_area = max(1.0, (raw[2] - raw[0]) * (raw[3] - raw[1]))
        vis_area = (clamped[2] - clamped[0]) * (clamped[3] - clamped[1])
        if vis_area / full_area < min_visible_frac:
            return None
    return clamped


def _draw_crisp_box(
    draw: ImageDraw.ImageDraw,
    box: Box,
    *,
    color: RGB | RGBA,
    width: int,
    halo: bool = True,
    alpha: int = 255,
) -> None:
    x1, y1, x2, y2 = box
    c_rgba = (color[0], color[1], color[2], alpha) if len(color) == 3 else color
    if halo:
        h_rgba = (COLOR_DARK_HALO[0], COLOR_DARK_HALO[1], COLOR_DARK_HALO[2], min(220, alpha))
        draw.rectangle([x1 - 1, y1 - 1, x2 + 1, y2 + 1], outline=h_rgba, width=width + 2)
    draw.rectangle([x1, y1, x2, y2], outline=c_rgba, width=width)


def _draw_dashed_box(
    draw: ImageDraw.ImageDraw,
    box: Box,
    *,
    color: RGB,
    width: int,
    dash: int = 7,
    gap: int = 5,
    alpha: int = 235,
) -> None:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    c = (color[0], color[1], color[2], alpha)
    h = (COLOR_DARK_HALO[0], COLOR_DARK_HALO[1], COLOR_DARK_HALO[2], min(190, alpha))

    def seg_h(y: int) -> None:
        x = x1
        while x < x2:
            nx = min(x + dash, x2)
            draw.line([(x, y), (nx, y)], fill=h, width=width + 2)
            draw.line([(x, y), (nx, y)], fill=c, width=width)
            x += dash + gap

    def seg_v(x: int) -> None:
        y = y1
        while y < y2:
            ny = min(y + dash, y2)
            draw.line([(x, y), (x, ny)], fill=h, width=width + 2)
            draw.line([(x, y), (x, ny)], fill=c, width=width)
            y += dash + gap

    seg_h(y1)
    seg_h(y2)
    seg_v(x1)
    seg_v(x2)


def _draw_focus_window(
    overlay: ImageDraw.ImageDraw,
    window: Box,
    *,
    border_color: RGB,
    bracket_color: RGB,
    fill_rgba: RGBA,
    tag: str | None = None,
    tag_font: ImageFont.ImageFont | None = None,
) -> None:
    x1, y1, x2, y2 = window
    overlay.rectangle([x1, y1, x2, y2], fill=fill_rgba)
    overlay.rectangle(
        [x1, y1, x2, y2],
        outline=(border_color[0], border_color[1], border_color[2], 210),
        width=2,
    )
    # Crisp corner brackets
    blen = max(12, min(26, int(min(x2 - x1, y2 - y1) * 0.14)))
    bc = (bracket_color[0], bracket_color[1], bracket_color[2], 255)
    bw = 3
    # Top-left
    overlay.line([(x1, y1), (x1 + blen, y1)], fill=bc, width=bw)
    overlay.line([(x1, y1), (x1, y1 + blen)], fill=bc, width=bw)
    # Top-right
    overlay.line([(x2 - blen, y1), (x2, y1)], fill=bc, width=bw)
    overlay.line([(x2, y1), (x2, y1 + blen)], fill=bc, width=bw)
    # Bottom-left
    overlay.line([(x1, y2), (x1 + blen, y2)], fill=bc, width=bw)
    overlay.line([(x1, y2 - blen), (x1, y2)], fill=bc, width=bw)
    # Bottom-right
    overlay.line([(x2 - blen, y2), (x2, y2)], fill=bc, width=bw)
    overlay.line([(x2, y2 - blen), (x2, y2)], fill=bc, width=bw)

    if tag and tag_font is not None:
        tb = overlay.textbbox((0, 0), tag, font=tag_font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        tx = min(max(x1 + 6, 4), max(4, x2 - tw - 16))
        ty = y1 + 6 if y1 + th + 14 < y2 else max(4, y1 - th - 12)
        overlay.rounded_rectangle(
            [tx, ty, tx + tw + 12, ty + th + 8],
            radius=5,
            fill=(15, 23, 42, 225),
            outline=bc,
            width=1,
        )
        overlay.text((tx + 6, ty + 4 - tb[1]), tag, font=tag_font, fill=bc)


def _draw_hud(
    overlay: ImageDraw.ImageDraw,
    *,
    size: Tuple[int, int],
    step: int,          # 0..5 (0 = input, 1..5 = pipeline stages)
    accent: RGB,
    title: str,
    subtitle: str,
    title_font: ImageFont.ImageFont,
    sub_font: ImageFont.ImageFont,
    legend_font: ImageFont.ImageFont,
    show_removed_legend: bool,
) -> None:
    """Draw a sleek glass HUD pill (top-right) and compact color legend (bottom-right)."""
    # Top-right HUD (sits cleanly over empty building facade without covering objects)
    t_len = overlay.textlength(title, font=title_font)
    s_len = overlay.textlength(subtitle, font=sub_font)
    pill_w = max(int(max(t_len, s_len)) + 44, 286)
    pill_h = 66
    right = size[0] - 16
    left = right - pill_w
    top = 14
    overlay.rounded_rectangle(
        [left, top, right, top + pill_h],
        radius=10,
        fill=HUD_BG,
        outline=HUD_BORDER,
        width=1,
    )
    # Status dot
    overlay.ellipse(
        [left + 13, top + 14, left + 23, top + 24],
        fill=(accent[0], accent[1], accent[2], 255),
    )
    overlay.text((left + 31, top + 9), title, font=title_font, fill=TEXT_PRIMARY)
    overlay.text((left + 31, top + 31), subtitle, font=sub_font, fill=TEXT_MUTED)

    # Minimal 5-segment progress track inside bottom of HUD pill
    seg_y = top + pill_h - 10
    seg_x0 = left + 13
    seg_total_w = pill_w - 26
    gap = 5
    seg_w = (seg_total_w - 4 * gap) / 5.0
    for idx in range(1, 6):
        sx = seg_x0 + (idx - 1) * (seg_w + gap)
        if step >= idx:
            seg_col = (accent[0], accent[1], accent[2], 255) if idx == step else (148, 163, 184, 200)
        else:
            seg_col = (51, 65, 85, 180)
        overlay.rounded_rectangle([sx, seg_y, sx + seg_w, seg_y + 3], radius=2, fill=seg_col)

    # Bottom-right compact legend chip (clear road corner)
    items: List[Tuple[RGB, str]] = [
        (COLOR_TEMP_BLUE, "Global / Temp"),
    ]
    if show_removed_legend:
        items.append((COLOR_SUPPRESSED_RED, "Removed"))
    items.append((COLOR_FINAL_GREEN, "Final"))

    pad_x, pad_y = 12, 7
    item_gap = 14
    dot_r = 4
    total_w = pad_x * 2
    heights = []
    widths = []
    for _, lbl in items:
        bb = overlay.textbbox((0, 0), lbl, font=legend_font)
        lw, lh = bb[2] - bb[0], bb[3] - bb[1]
        widths.append((lw, bb[1]))
        heights.append(lh)
        total_w += (dot_r * 2 + 6 + lw)
    total_w += item_gap * (len(items) - 1)
    pill_lh = max(heights) + pad_y * 2
    lx = size[0] - total_w - 16
    ly = size[1] - pill_lh - 14
    overlay.rounded_rectangle(
        [lx, ly, lx + total_w, ly + pill_lh],
        radius=8,
        fill=HUD_BG,
        outline=HUD_BORDER,
        width=1,
    )
    cx = lx + pad_x
    cy_mid = ly + pill_lh / 2.0
    for (col, lbl), (lw, y_off) in zip(items, widths):
        overlay.ellipse(
            [cx, cy_mid - dot_r, cx + dot_r * 2, cy_mid + dot_r],
            fill=(col[0], col[1], col[2], 255),
        )
        cx += dot_r * 2 + 6
        overlay.text(
            (cx, ly + pad_y - y_off),
            lbl,
            font=legend_font,
            fill=TEXT_PRIMARY,
        )
        cx += lw + item_gap


def _best_banner_crop(
    source: Image.Image, detections: Sequence[Detection], *, width: int, height: int
) -> Tuple[Image.Image, int]:
    target_h = min(source.height, max(1, round(source.width * height / width)))
    if target_h >= source.height:
        return source, 0
    if not detections:
        top = (source.height - target_h) // 2
        return source.crop((0, top, source.width, top + target_h)), top

    best_top = 0
    best_score = -1.0
    for det in detections:
        centre = (det.box[1] + det.box[3]) / 2.0
        top = max(0, min(source.height - target_h, int(round(centre - target_h / 2.0))))
        score = sum(
            item.score
            for item in detections
            if top <= (item.box[1] + item.box[3]) / 2.0 <= top + target_h
        )
        if score > best_score:
            best_score = score
            best_top = top
    return source.crop((0, best_top, source.width, best_top + target_h)), best_top


def build_banner_data(
    args: argparse.Namespace,
    detections: Sequence[Detection],
    diagnostics: dict[str, Any],
) -> None:
    del diagnostics
    source = _image(args.image)
    if args.crop_y is not None or args.crop_height is not None:
        y0 = max(0, int(args.crop_y or 0))
        crop_h = int(args.crop_height or round(source.width * args.height / args.width))
        if y0 >= source.height:
            raise SystemExit("--crop-y is outside the image")
        crop = source.crop((0, y0, source.width, min(source.height, y0 + crop_h)))
    else:
        crop, y0 = _best_banner_crop(
            source, detections, width=args.width, height=args.height
        )

    size = (args.width, args.height)
    fitted, scale, left, top = _fit(crop, size)
    rgba = fitted.convert("RGBA")
    overlay = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    box_color = (
        COLOR_FINAL_GREEN
        if str(args.box_color).strip().lower() == "auto"
        else parse_color(args.box_color)
    )
    thickness = max(3, int(args.thickness))
    count = 0
    for det in detections:
        mapped = _map_box(
            det.box,
            scale=scale,
            left=left,
            top=top,
            offset_y=y0,
            size=size,
            min_visible_frac=0.35,
        )
        if mapped is not None:
            _draw_crisp_box(draw, mapped, color=box_color, width=thickness, halo=True)
            count += 1

    if count:
        font = _font(max(18, round(args.width / 100)), bold=True)
        text = f"YOLF · {count} objects"
        bb = draw.textbbox((0, 0), text, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        pad_x, pad_y = 18, 11
        dot_d = 11
        right, bottom = size[0] - 26, size[1] - 24
        left_b = right - tw - pad_x * 2 - dot_d - 10
        top_b = bottom - th - pad_y * 2
        draw.rounded_rectangle(
            [left_b, top_b, right, bottom],
            radius=12,
            fill=HUD_BG,
            outline=HUD_BORDER,
            width=2,
        )
        cy_mid = (top_b + bottom) / 2.0
        draw.ellipse(
            [left_b + pad_x, cy_mid - dot_d / 2, left_b + pad_x + dot_d, cy_mid + dot_d / 2],
            fill=(box_color[0], box_color[1], box_color[2], 255),
        )
        draw.text(
            (left_b + pad_x + dot_d + 10, top_b + pad_y - bb[1]),
            text,
            font=font,
            fill=TEXT_PRIMARY,
        )

    out_im = Image.alpha_composite(rgba, overlay).convert("RGB")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() in (".jpg", ".jpeg"):
        out_im.save(args.output, quality=args.quality, optimize=True)
    else:
        out_im.save(args.output, optimize=True)
    print(
        f"wrote {args.output} ({count} boxes, {size[0]}x{size[1]}, "
        f"crop-y={y0}, box={_hex(box_color)})"
    )


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _lerp_box(a: Box, b: Box, t: float) -> Box:
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(4))  # type: ignore[return-value]


def _window_key(win: Box) -> Tuple[int, int, int, int]:
    return tuple(int(round(v)) for v in win)  # type: ignore[return-value]


def build_gif_data(
    args: argparse.Namespace,
    detections: Sequence[Detection],
    diagnostics: dict[str, Any],
) -> None:
    source = _image(args.image)
    size = (args.width, args.height)
    base_rgb, scale, left, top = _fit(source, size)
    base_rgba = base_rgb.convert("RGBA")
    labels_filter = parse_labels(args.labels)

    def map_box(box: Box) -> Box | None:
        return _map_box(box, scale=scale, left=left, top=top, offset_y=0, size=size)

    trace = _candidates_from_diagnostics(diagnostics)
    entries: List[Tuple[Box, Candidate]] = []
    for c in trace:
        if labels_filter and c.label.lower() not in labels_filter:
            continue
        if c.score < args.min_score:
            continue
        mb = map_box(c.box)
        if mb is not None:
            entries.append((mb, c))

    final_boxes: List[Box] = []
    for det in detections:
        mb = map_box(det.box)
        if mb is not None:
            final_boxes.append(mb)

    # Extract stage windows
    raw_tiles: List[Box] = [
        tuple(float(v) for v in w)  # type: ignore[misc]
        for w in (diagnostics.get("tiles") or [])
        if isinstance(w, (list, tuple)) and len(w) == 4
    ]
    raw_tiles = _serpentine_tiles(raw_tiles)
    raw_dynamic: List[Box] = [
        tuple(float(v) for v in w)  # type: ignore[misc]
        for w in (diagnostics.get("dynamic_crops") or [])
        if isinstance(w, (list, tuple)) and len(w) == 4
    ]

    disc_entries = [(b, c) for b, c in entries if c.stage == "discovery"]
    grid_by_win: dict[Tuple[int, int, int, int], List[Tuple[Box, Candidate]]] = {}
    dyn_by_win: dict[Tuple[int, int, int, int], List[Tuple[Box, Candidate]]] = {}
    for b, c in entries:
        if c.source_window is None:
            continue
        wk = _window_key(c.source_window)
        if c.stage == "grid":
            grid_by_win.setdefault(wk, []).append((b, c))
        elif c.stage == "targeted":
            dyn_by_win.setdefault(wk, []).append((b, c))

    kept_entries = [(b, c) for b, c in entries if c.final]
    suppressed_entries = [(b, c) for b, c in entries if not c.final]
    n_rescued = int(diagnostics.get("rescued_after_global", 0))
    raw_model = str(diagnostics.get("model", "yolo26s"))
    model_name = (
        raw_model.upper()
        .replace("YOLO26S", "YOLO26s")
        .replace("YOLO26M", "YOLO26m")
        .replace("YOLO26L", "YOLO26l")
        .replace("YOLO26X", "YOLO26x")
    )

    title_font = _font(max(13, round(args.width / 66)), bold=True)
    sub_font = _font(max(11, round(args.width / 82)))
    legend_font = _font(max(11, round(args.width / 84)), bold=False)
    tag_font = _font(max(10, round(args.width / 92)), bold=True)
    box_w = max(2, int(args.thickness))
    fps = max(1, int(args.fps))
    duration = max(10, 1000 // fps)
    slide_frames = max(3, int(args.slide_frames))

    frames: List[Image.Image] = []

    def compose(draw_fn) -> Image.Image:
        ov = Image.new("RGBA", size, (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        draw_fn(d)
        return Image.alpha_composite(base_rgba, ov).convert("RGB")

    # ── STAGE 0: INPUT FRAME ────────────────────────────────────────────────
    for _ in range(14):
        def _f0(d: ImageDraw.ImageDraw) -> None:
            _draw_hud(
                d,
                size=size,
                step=0,
                accent=COLOR_GRID_SLATE,
                title="INPUT FRAME",
                subtitle=f"{source.width} × {source.height} · Base YOLF ({model_name})",
                title_font=title_font,
                sub_font=sub_font,
                legend_font=legend_font,
                show_removed_legend=False,
            )
        frames.append(compose(_f0))

    # ── STAGE 1: GLOBAL DISCOVERY PASS (BLUE temporary detections) ──────────
    scan_frames = 10
    for s in range(scan_frames):
        prog = _smoothstep((s + 1) / scan_frames)
        scan_x = int(round(prog * size[0]))
        def _f1_scan(d: ImageDraw.ImageDraw, sx: int = scan_x) -> None:
            # Subtle full-frame blue scan tint + sweep line
            d.rectangle([0, 0, sx, size[1]], fill=(56, 189, 248, 16))
            d.line([(sx, 0), (sx, size[1])], fill=(56, 189, 248, 220), width=2)
            d.rectangle([2, 2, size[0] - 3, size[1] - 3], outline=(56, 189, 248, 190), width=2)
            for box, _ in disc_entries:
                if (box[0] + box[2]) * 0.5 <= sx:
                    _draw_crisp_box(d, box, color=COLOR_TEMP_BLUE, width=box_w, halo=True)
            _draw_hud(
                d,
                size=size,
                step=1,
                accent=COLOR_TEMP_BLUE,
                title="1 · GLOBAL DISCOVERY",
                subtitle=f"{len(disc_entries)} temporary detections (full-frame pass)",
                title_font=title_font,
                sub_font=sub_font,
                legend_font=legend_font,
                show_removed_legend=False,
            )
        frames.append(compose(_f1_scan))

    for _ in range(16):
        def _f1_hold(d: ImageDraw.ImageDraw) -> None:
            d.rectangle([2, 2, size[0] - 3, size[1] - 3], outline=(56, 189, 248, 140), width=2)
            for box, _ in disc_entries:
                _draw_crisp_box(d, box, color=COLOR_TEMP_BLUE, width=box_w, halo=True)
            _draw_hud(
                d,
                size=size,
                step=1,
                accent=COLOR_TEMP_BLUE,
                title="1 · GLOBAL DISCOVERY",
                subtitle=f"{len(disc_entries)} temporary detections (full-frame pass)",
                title_font=title_font,
                sub_font=sub_font,
                legend_font=legend_font,
                show_removed_legend=False,
            )
        frames.append(compose(_f1_hold))

    # ── STAGE 2: STATIC COVERAGE GRID (sliding active window) ───────────────
    mapped_tiles = [m for w in raw_tiles if (m := map_box(w)) is not None]
    prev_win: Box | None = None
    for idx, (rw, mw) in enumerate(zip(raw_tiles, mapped_tiles), start=1):
        tile_entries = grid_by_win.get(_window_key(rw), [])
        if prev_win is not None:
            for step in range(1, slide_frames + 1):
                t = _smoothstep(step / slide_frames)
                moving = _lerp_box(prev_win, mw, t)
                def _f2_slide(d: ImageDraw.ImageDraw, win: Box = moving, k: int = idx) -> None:
                    # Subtle ghost of global pass detections
                    for box, _ in disc_entries:
                        _draw_crisp_box(d, box, color=COLOR_TEMP_BLUE, width=1, halo=False, alpha=95)
                    _draw_focus_window(
                        d,
                        win,
                        border_color=COLOR_GRID_SLATE,
                        bracket_color=COLOR_TEMP_BLUE,
                        fill_rgba=(56, 189, 248, 22),
                        tag=f"TILE {k}/{len(mapped_tiles)}",
                        tag_font=tag_font,
                    )
                    _draw_hud(
                        d,
                        size=size,
                        step=2,
                        accent=COLOR_TEMP_BLUE,
                        title="2 · STATIC COVERAGE GRID",
                        subtitle=f"Tile {k}/{len(mapped_tiles)} · sliding coverage scan",
                        title_font=title_font,
                        sub_font=sub_font,
                        legend_font=legend_font,
                        show_removed_legend=False,
                    )
                frames.append(compose(_f2_slide))
        prev_win = mw

        for _ in range(5):
            def _f2_hold(
                d: ImageDraw.ImageDraw,
                win: Box = mw,
                t_ents: Sequence[Tuple[Box, Candidate]] = tile_entries,
                k: int = idx,
            ) -> None:
                for box, _ in disc_entries:
                    _draw_crisp_box(d, box, color=COLOR_TEMP_BLUE, width=1, halo=False, alpha=85)
                _draw_focus_window(
                    d,
                    win,
                    border_color=COLOR_GRID_SLATE,
                    bracket_color=COLOR_TEMP_BLUE,
                    fill_rgba=(56, 189, 248, 24),
                    tag=f"TILE {k}/{len(mapped_tiles)}",
                    tag_font=tag_font,
                )
                for box, _ in t_ents:
                    _draw_crisp_box(d, box, color=COLOR_TEMP_BLUE, width=box_w, halo=True)
                _draw_hud(
                    d,
                    size=size,
                    step=2,
                    accent=COLOR_TEMP_BLUE,
                    title="2 · STATIC COVERAGE GRID",
                    subtitle=f"Tile {k}/{len(mapped_tiles)} · {len(t_ents)} tile candidates",
                    title_font=title_font,
                    sub_font=sub_font,
                    legend_font=legend_font,
                    show_removed_legend=False,
                )
            frames.append(compose(_f2_hold))

    # ── STAGE 3: DYNAMIC TARGETED ZOOM (sliding zoom window) ────────────────
    mapped_dyn = [m for w in raw_dynamic if (m := map_box(w)) is not None]
    for idx, (rw, mw) in enumerate(zip(raw_dynamic, mapped_dyn), start=1):
        dyn_entries = dyn_by_win.get(_window_key(rw), [])
        if prev_win is not None:
            for step in range(1, slide_frames + 2):
                t = _smoothstep(step / (slide_frames + 1))
                moving = _lerp_box(prev_win, mw, t)
                def _f3_slide(d: ImageDraw.ImageDraw, win: Box = moving, k: int = idx) -> None:
                    for box, _ in disc_entries:
                        _draw_crisp_box(d, box, color=COLOR_TEMP_BLUE, width=1, halo=False, alpha=85)
                    _draw_focus_window(
                        d,
                        win,
                        border_color=COLOR_ZOOM_AMBER,
                        bracket_color=COLOR_ZOOM_AMBER,
                        fill_rgba=(245, 158, 11, 28),
                        tag=f"ZOOM {k}/{len(mapped_dyn)}",
                        tag_font=tag_font,
                    )
                    _draw_hud(
                        d,
                        size=size,
                        step=3,
                        accent=COLOR_ZOOM_AMBER,
                        title="3 · DYNAMIC TARGETED ZOOM",
                        subtitle=f"Zoom {k}/{len(mapped_dyn)} · focusing on small targets",
                        title_font=title_font,
                        sub_font=sub_font,
                        legend_font=legend_font,
                        show_removed_legend=False,
                    )
                frames.append(compose(_f3_slide))
        prev_win = mw

        sub_zoom = (
            f"Zoom {idx}/{len(mapped_dyn)} · {n_rescued} small targets rescued"
            if n_rescued > 0
            else f"Zoom {idx}/{len(mapped_dyn)} · high-resolution refinement"
        )
        for _ in range(11):
            def _f3_hold(
                d: ImageDraw.ImageDraw,
                win: Box = mw,
                z_ents: Sequence[Tuple[Box, Candidate]] = dyn_entries,
                k: int = idx,
                sub: str = sub_zoom,
            ) -> None:
                for box, _ in disc_entries:
                    _draw_crisp_box(d, box, color=COLOR_TEMP_BLUE, width=1, halo=False, alpha=85)
                _draw_focus_window(
                    d,
                    win,
                    border_color=COLOR_ZOOM_AMBER,
                    bracket_color=COLOR_ZOOM_AMBER,
                    fill_rgba=(245, 158, 11, 32),
                    tag=f"ZOOM {k}/{len(mapped_dyn)}",
                    tag_font=tag_font,
                )
                for box, _ in z_ents:
                    _draw_crisp_box(d, box, color=COLOR_TEMP_BLUE, width=box_w, halo=True)
                _draw_hud(
                    d,
                    size=size,
                    step=3,
                    accent=COLOR_ZOOM_AMBER,
                    title="3 · DYNAMIC TARGETED ZOOM",
                    subtitle=sub,
                    title_font=title_font,
                    sub_font=sub_font,
                    legend_font=legend_font,
                    show_removed_legend=False,
                )
            frames.append(compose(_f3_hold))

    # ── STAGE 4: GEOMETRY-AWARE FUSION & SUPPRESSION ────────────────────────
    # 4A: Full candidate pool (all blue) entering Centrality-NMS
    for _ in range(12):
        def _f4a(d: ImageDraw.ImageDraw) -> None:
            for box, _ in entries:
                _draw_crisp_box(d, box, color=COLOR_TEMP_BLUE, width=box_w, halo=True, alpha=215)
            _draw_hud(
                d,
                size=size,
                step=4,
                accent=COLOR_TEMP_BLUE,
                title="4 · GEOMETRY-AWARE FUSION",
                subtitle=f"{len(entries)} temporary candidates entering Centrality-NMS",
                title_font=title_font,
                sub_font=sub_font,
                legend_font=legend_font,
                show_removed_legend=False,
            )
        frames.append(compose(_f4a))

    # 4B: Highlight suppressed duplicates/temporary boxes in dashed red, winners in green,
    # then smoothly fade out the removed boxes!
    fusion_peak_idx = len(frames)
    suppress_total = 24
    for step in range(suppress_total):
        if step < 14:
            rem_alpha = 255
        else:
            fade = 1.0 - (step - 13) / float(suppress_total - 13)
            rem_alpha = max(0, int(round(255 * fade)))

        def _f4b(d: ImageDraw.ImageDraw, ra: int = rem_alpha) -> None:
            # Draw surviving final boxes in GREEN first
            draw_finals = final_boxes if final_boxes else [b for b, _ in kept_entries]
            for box in draw_finals:
                _draw_crisp_box(d, box, color=COLOR_FINAL_GREEN, width=box_w, halo=True)
            # Draw suppressed temporary & duplicate boxes in dashed RED fading away
            if ra > 15:
                for box, _ in suppressed_entries:
                    _draw_dashed_box(
                        d, box, color=COLOR_SUPPRESSED_RED, width=2, dash=7, gap=4, alpha=ra
                    )
            _draw_hud(
                d,
                size=size,
                step=4,
                accent=COLOR_SUPPRESSED_RED,
                title="4 · GEOMETRY-AWARE FUSION",
                subtitle=f"{len(suppressed_entries)} temporary & duplicate boxes removed",
                title_font=title_font,
                sub_font=sub_font,
                legend_font=legend_font,
                show_removed_legend=True,
            )
        frames.append(compose(_f4b))

    # ── STAGE 5: FINAL CONVERGED DETECTIONS (GREEN ONLY) ────────────────────
    draw_finals = final_boxes if final_boxes else [b for b, _ in kept_entries]
    for _ in range(36):
        def _f5(d: ImageDraw.ImageDraw) -> None:
            for box in draw_finals:
                _draw_crisp_box(d, box, color=COLOR_FINAL_GREEN, width=box_w, halo=True)
            _draw_hud(
                d,
                size=size,
                step=5,
                accent=COLOR_FINAL_GREEN,
                title="5 · FINAL DETECTIONS",
                subtitle=f"{len(draw_finals)} converged objects · 0 duplicates",
                title_font=title_font,
                sub_font=sub_font,
                legend_font=legend_font,
                show_removed_legend=False,
            )
        frames.append(compose(_f5))

    # Build a rich shared 256-color palette including base scene + vivid UI accent swatches
    # Use a 64px swatch bar so Pillow MEDIANCUT allocates exact vivid bins for blue, green,
    # red, amber, and glass HUD colors without desaturating them.
    swatch_h = 64
    palette_src = Image.new("RGB", (size[0], size[1] + swatch_h), (15, 23, 42))
    palette_src.paste(frames[min(fusion_peak_idx, len(frames) - 1)], (0, 0))
    sw_draw = ImageDraw.Draw(palette_src)
    accents = [
        COLOR_TEMP_BLUE,
        COLOR_FINAL_GREEN,
        COLOR_SUPPRESSED_RED,
        COLOR_ZOOM_AMBER,
        COLOR_GRID_SLATE,
        COLOR_DARK_HALO,
        (15, 23, 42),
        (71, 85, 105),
        TEXT_PRIMARY,
        TEXT_MUTED,
        (200, 72, 72),
        (252, 165, 165),
    ]
    sw_w = max(1, size[0] // len(accents))
    for i, col in enumerate(accents):
        sw_draw.rectangle([i * sw_w, size[1], (i + 1) * sw_w, size[1] + swatch_h], fill=col)

    palette = palette_src.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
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
        f"wrote {args.output} ({len(frames)} frames, {len(disc_entries)} global, "
        f"{len(mapped_tiles)} tiles, {len(mapped_dyn)} zooms, "
        f"{len(entries)} candidates -> {len(suppressed_entries)} removed -> "
        f"{len(draw_finals)} final, {size[0]}x{size[1]})"
    )


def build_banner(args: argparse.Namespace) -> None:
    detections, diagnostics = _media_data(args)
    build_banner_data(args, detections, diagnostics)


def build_gif(args: argparse.Namespace) -> None:
    detections, diagnostics = _media_data(args)
    build_gif_data(args, detections, diagnostics)


def capture_run(args: argparse.Namespace) -> None:
    detections, diagnostics = detect_with_yolf(
        args.image,
        model=args.model,
        variant=args.variant,
        device=args.device,
        confidence=args.confidence,
        global_nms_threshold=args.global_nms_threshold,
        fragment_contain=args.fragment_contain,
        grid_edge_drop=args.grid_edge_drop,
        labels=parse_labels(args.labels),
        min_score=args.min_score,
    )
    payload = {
        "predicted": str(args.image),
        "detections": [
            {"label": d.label, "score": d.score, "box": list(d.box)}
            for d in detections
        ],
        "diagnostics": diagnostics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print(
        f"wrote {args.output} ({len(detections)} final detections, "
        f"{len(diagnostics.get('candidates', []))} raw candidates)"
    )


def build_both(args: argparse.Namespace) -> None:
    detections, diagnostics = _media_data(args)
    outdir = args.output
    banner_args = argparse.Namespace(**vars(args))
    banner_args.output = outdir / "yolf-banner.jpg"
    banner_args.width = 3000
    banner_args.height = 771
    banner_args.crop_y = args.crop_y
    banner_args.crop_height = args.crop_height
    banner_args.quality = 94
    banner_args.thickness = 4
    build_banner_data(banner_args, detections, diagnostics)

    gif_args = argparse.Namespace(**vars(args))
    gif_args.output = outdir / "yolf-demo.gif"
    gif_args.width = 960
    gif_args.height = 540
    gif_args.fps = 20
    gif_args.slide_frames = 5
    gif_args.thickness = 2
    build_gif_data(gif_args, detections, diagnostics)


def _common(
    parser: argparse.ArgumentParser, *, default_output: Path, output_help: str
) -> None:
    parser.add_argument("--image", type=Path, required=True, help="Source image")
    parser.add_argument("--detections", type=Path, default=None, help="Captured JSON")
    parser.add_argument("--diagnostics", type=Path, default=None, help="Diagnostics JSON")
    parser.add_argument("--output", type=Path, default=default_output, help=output_help)
    parser.add_argument("--labels", default="", help="Comma-separated labels; empty = all")
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--box-color", default="auto", help="Final box colour or 'auto'")
    parser.add_argument("--thickness", type=int, default=3)
    parser.add_argument("--model", default="yolo26s.pt", help="Detector checkpoint")
    parser.add_argument("--variant", choices=["base", "a", "s"], default="base")
    parser.add_argument("--device", default=None)
    parser.add_argument("--confidence", type=float, default=0.26)
    parser.add_argument("--global-nms-threshold", type=float, default=0.38)
    parser.add_argument("--fragment-contain", type=float, default=0.75)
    parser.add_argument("--grid-edge-drop", action="store_true", default=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python scripts/media/make_assets.py",
        description="Generate the YOLF banner and faithful pipeline demo GIF.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    banner = subparsers.add_parser("banner", help="Build the wide documentation banner")
    _common(banner, default_output=DEFAULT_BANNER, output_help="Banner output path")
    banner.add_argument("--width", type=int, default=3000)
    banner.add_argument("--height", type=int, default=771)
    banner.add_argument("--crop-y", type=int, default=None)
    banner.add_argument("--crop-height", type=int, default=None)
    banner.add_argument("--quality", type=int, default=94)
    banner.set_defaults(handler=build_banner)

    gif = subparsers.add_parser("gif", help="Build the animated pipeline demo")
    _common(gif, default_output=DEFAULT_GIF, output_help="GIF output path")
    gif.add_argument("--width", type=int, default=960)
    gif.add_argument("--height", type=int, default=540)
    gif.add_argument("--fps", type=int, default=20)
    gif.add_argument("--slide-frames", type=int, default=5)
    gif.set_defaults(handler=build_gif)

    capture = subparsers.add_parser(
        "capture", help="Run YOLF once and persist detections plus full stage trace"
    )
    _common(
        capture,
        default_output=DEFAULT_BOTH_DIR / "media-capture.json",
        output_help="Capture JSON output path",
    )
    capture.set_defaults(handler=capture_run)

    both = subparsers.add_parser(
        "both", help="Build both banner and demo GIF from one YOLF run"
    )
    _common(both, default_output=DEFAULT_BOTH_DIR, output_help="Output directory")
    both.add_argument("--crop-y", type=int, default=None)
    both.add_argument("--crop-height", type=int, default=None)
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
