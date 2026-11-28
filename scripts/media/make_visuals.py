# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""Render the repository social preview card and theme-aware GNMS kernel visuals.

Outputs (in ``docs-src/assets/``):
  * ``social-card.png``       -- 1200x630 Open Graph / social card using ``yolf-banner.jpg``
  * ``yolf-kernels.png``      -- Light-theme 6-kernel GNMS 2D fields + 1D decay curves
  * ``yolf-kernels-dark.png`` -- Dark-theme 6-kernel GNMS 2D fields + 1D decay curves

The GNMS kernel curves and 2D spatial weight fields are evaluated directly from
``yolf.utils.calculate_centrality_many`` with zero re-derived formulas.
"""

from __future__ import annotations

import argparse
import base64
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from yolf.utils import calculate_centrality_many  # noqa: E402

ASSETS_DIR = ROOT / "docs-src" / "assets"

BROWSER_CANDIDATES = (
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path("/usr/bin/chromium"),
    Path("/usr/bin/google-chrome"),
)

KERNELS = [
    ("centrality", "Centrality"),
    ("projection", "Projection"),
    ("corridor", "Corridor"),
    ("gaussian", "Gaussian Mass"),
    ("inner_edge_cdf", "Inner-Edge CDF"),
    ("super_gaussian", "Super-Gaussian*"),
]

SOCIAL_CARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
  width: 1200px;
  height: 630px;
  overflow: hidden;
  background: #0B0F17;
  color: #F8FAFC;
  font-family: "Segoe UI", "Inter", system-ui, -apple-system, sans-serif;
  -webkit-font-smoothing: antialiased;
  text-rendering: geometricPrecision;
}
.card {
  width: 1200px;
  height: 630px;
  display: flex;
  flex-direction: column;
}
.hero-wrap {
  position: relative;
  width: 1200px;
  height: 308px;
  overflow: hidden;
  background: #0B0F17;
  border-bottom: 1px solid rgba(148, 163, 184, 0.22);
}
.hero-img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  object-position: center center;
  display: block;
}
.body {
  flex: 1;
  padding: 26px 56px 30px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  background: linear-gradient(180deg, #0D121D 0%, #090C13 100%);
}
.brand {
  margin-left: -34px;
  height: 82px;
  display: flex;
  align-items: center;
}
.brand svg {
  height: 82px;
  width: auto;
  display: block;
}
.copy {
  margin-top: 2px;
}
.headline {
  font-size: 35px;
  font-weight: 700;
  letter-spacing: -0.02em;
  line-height: 1.15;
  color: #F8FAFC;
}
.sub {
  margin-top: 10px;
  font-size: 21px;
  font-weight: 400;
  color: #94A3B8;
  letter-spacing: -0.005em;
}
.footer {
  display: flex;
  align-items: center;
  gap: 24px;
  margin-top: 14px;
}
.pill {
  display: inline-flex;
  align-items: center;
  padding: 9px 18px;
  border-radius: 7px;
  border: 1.5px solid #3B5BCC;
  background: rgba(66, 94, 194, 0.14);
  color: #F8FAFC;
  font-family: "Cascadia Mono", "JetBrains Mono", "Consolas", monospace;
  font-size: 19px;
  font-weight: 600;
  letter-spacing: 0.01em;
}
.url {
  font-family: "Cascadia Mono", "JetBrains Mono", "Consolas", monospace;
  font-size: 19px;
  font-weight: 500;
  color: #94A3B8;
}
</style>
</head>
<body>
<div class="card">
  <div class="hero-wrap">
    <img class="hero-img" src="data:image/jpeg;base64,__BANNER_B64__" alt="YOLF detections">
  </div>
  <div class="body">
    <div class="brand">__LOGO_SVG__</div>
    <div class="copy">
      <h1 class="headline">Training-free adaptive small-object detection</h1>
      <p class="sub">for high-resolution aerial, satellite, maritime, and surveillance imagery</p>
    </div>
    <div class="footer">
      <span class="pill">pip install yolf</span>
      <span class="url">auraflaa.github.io/yolf</span>
    </div>
  </div>
</div>
</body>
</html>
"""


def _find_browser() -> Path:
    for cand in BROWSER_CANDIDATES:
        if cand.is_file():
            return cand
    raise RuntimeError("No Chromium/Edge executable found for headless social-card rendering.")


def render_social_card(out_path: Path, banner_path: Path, logo_svg_path: Path) -> None:
    browser = _find_browser()
    banner_b64 = base64.b64encode(banner_path.read_bytes()).decode("ascii")
    logo_svg = logo_svg_path.read_text(encoding="utf-8")
    html = (
        SOCIAL_CARD_HTML
        .replace("__BANNER_B64__", banner_b64)
        .replace("__LOGO_SVG__", logo_svg)
    )
    with tempfile.TemporaryDirectory() as td:
        html_path = Path(td) / "social_card.html"
        html_path.write_text(html, encoding="utf-8")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=1",
            "--window-size=1200,630",
            f"--screenshot={out_path}",
            html_path.as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _eval_field(mode: str, box_size: float, tile_size: float, cfg: dict, grid_n: int = 81) -> np.ndarray:
    xs = np.linspace(0.0, tile_size, grid_n)
    ys = np.linspace(0.0, tile_size, grid_n)
    xx, yy = np.meshgrid(xs, ys)
    half = box_size / 2.0
    boxes = np.stack([xx - half, yy - half, xx + half, yy + half], axis=-1).reshape(-1, 4)
    scores = np.ones(len(boxes), dtype=np.float64)
    win = [0.0, 0.0, float(tile_size), float(tile_size)]
    return calculate_centrality_many(boxes, win, scores, mode, cfg).reshape(grid_n, grid_n)


def _eval_1d(mode: str, box_size: float, tile_size: float, cfg: dict, n_pts: int = 240):
    ds = np.linspace(0.0, tile_size / 2.0 - 0.1, n_pts)
    cys = np.full_like(ds, tile_size / 2.0)
    half = box_size / 2.0
    boxes = np.stack([ds - half, cys - half, ds + half, cys + half], axis=-1)
    scores = np.ones(len(boxes), dtype=np.float64)
    win = [0.0, 0.0, float(tile_size), float(tile_size)]
    return ds, calculate_centrality_many(boxes, win, scores, mode, cfg)


def render_kernels_visual(out_path: Path, theme: str = "light") -> None:
    is_dark = theme == "dark"
    bg = "#0b0b0d" if is_dark else "#faf9f6"
    panel_win_bg = "#131826" if is_dark else "#eef2fb"
    fg = "#f4f3ef" if is_dark else "#111827"
    muted = "#9ca3af" if is_dark else "#4b5563"
    rule = "#323542" if is_dark else "#cbd5e1"
    accent = "#7f98e0" if is_dark else "#3b5bcc"
    # Paper-aligned restrained palette: YOLF cobalt (16x16), paper rust (160x160),
    # muted crimson clip zone, neutral slate NMS baseline.
    c_small = "#7f98e0" if is_dark else "#1e3a8a"
    c_large = "#e07a47" if is_dark else "#c2410c"
    c_clip = "#b45353" if is_dark else "#991b1b"
    c_nms = "#6b7280" if is_dark else "#64748b"

    if is_dark:
        kernel_cmap = LinearSegmentedColormap.from_list(
            "yolf_kernel_dark",
            ["#0e1118", "#182136", "#2b4280", "#5a78cc", "#a5bbf0", "#eef3ff"],
        )
        contour_color = "#0b0f18"
        contour_alpha = 0.55
    else:
        kernel_cmap = LinearSegmentedColormap.from_list(
            "yolf_kernel_light",
            ["#f4f6fb", "#d4def3", "#8ea7e0", "#425ec2", "#223470", "#111827"],
        )
        contour_color = "#ffffff"
        contour_alpha = 0.68

    tile_size = 640.0
    cfg = {
        "sigma_scale": 0.25,
        "tau_scale": 0.3333,
        "tau_sg": 0.85,
        "beta": 0.5,
        "s_min": 0.05,
        "lambda_pe": 1.0,
    }
    fields = {m: _eval_field(m, 96.0, tile_size, cfg) for m, _ in KERNELS}
    ds, _ = _eval_1d("super_gaussian", 16.0, tile_size, cfg)
    curves_16 = {m: _eval_1d(m, 16.0, tile_size, cfg)[1] for m, _ in KERNELS}
    curves_160 = {m: _eval_1d(m, 160.0, tile_size, cfg)[1] for m, _ in KERNELS}

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "text.color": fg,
        "axes.edgecolor": rule,
        "axes.labelcolor": muted,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.linewidth": 0.9,
    })

    fig = plt.figure(figsize=(11.6, 5.2), dpi=240, facecolor=bg)
    outer = GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.05, 1.0],
        hspace=0.40,
        left=0.068, right=0.928, top=0.795, bottom=0.172,
    )
    row1 = outer[0, 0].subgridspec(1, 6, wspace=0.14)
    row2 = outer[1, 0].subgridspec(1, 6, wspace=0.14)

    fig.text(
        0.068, 0.955,
        "YOLF Geometric Reliability (GNMS) Kernels",
        fontsize=15.5, fontweight="bold", color=fg, va="top",
    )
    fig.text(
        0.068, 0.896,
        "Top: 2D spatial weight field over a 640×640 tile (96×96 box)  ·  Bottom: 1D border-to-center decay (0 → 320 px)  ·  *Paper-selected kernel",
        fontsize=9.2, color=muted, va="top",
    )

    im_shared = None
    ax_h0 = None
    for col, (mode, title) in enumerate(KERNELS):
        is_win = mode == "super_gaussian"
        ax_h = fig.add_subplot(row1[0, col], facecolor=bg)
        if col == 0:
            ax_h0 = ax_h
        field = fields[mode]
        fmax = float(np.max(field))
        if mode == "gaussian":
            ax_h.imshow(field, extent=[0, tile_size, 0, tile_size], origin="lower", cmap=kernel_cmap, vmin=0.0, vmax=max(fmax, 1e-6))
            levels = [0.25 * fmax, 0.50 * fmax, 0.75 * fmax]
        else:
            im_shared = ax_h.imshow(field, extent=[0, tile_size, 0, tile_size], origin="lower", cmap=kernel_cmap, vmin=0.0, vmax=1.0)
            levels = [0.25, 0.50, 0.75]
        ax_h.contour(
            np.linspace(0, tile_size, field.shape[1]),
            np.linspace(0, tile_size, field.shape[0]),
            field,
            levels=levels,
            colors=contour_color,
            linewidths=0.65,
            alpha=contour_alpha,
        )
        ax_h.set_title(
            title,
            fontsize=9.6,
            fontweight="bold" if is_win else "semibold",
            color=accent if is_win else fg,
            pad=6,
        )
        ax_h.set_xticks([0, 320, 640])
        ax_h.set_yticks([0, 320, 640])
        ax_h.tick_params(axis="both", labelsize=7.5, pad=2)
        if col > 0:
            ax_h.set_yticklabels([])
        else:
            ax_h.set_ylabel("Tile y (px)", fontsize=8.5, color=muted, labelpad=4)
        for sp in ax_h.spines.values():
            sp.set_edgecolor(accent if is_win else rule)
            sp.set_linewidth(2.0 if is_win else 0.8)

        ax_c = fig.add_subplot(row2[0, col], facecolor=panel_win_bg if is_win else bg)
        ax_c.axvspan(0, 80, color=c_clip, alpha=0.10 if is_dark else 0.08)
        ax_c.axvline(80, color=c_clip, ls=":", lw=1.0, alpha=0.85)
        ax_c.axhline(1.0, color=c_nms, ls="--", lw=0.95, alpha=0.75)
        ax_c.plot(ds, curves_16[mode], color=c_small, lw=2.0, label="16×16 small box")
        ax_c.plot(ds, curves_160[mode], color=c_large, lw=1.8, ls="--", label="160×160 large box")
        ax_c.set_xlim(0, 320)
        ax_c.set_ylim(-0.05, 1.09)
        ax_c.set_xticks([0, 160, 320])
        ax_c.set_yticks([0.0, 0.5, 1.0])
        ax_c.tick_params(axis="both", labelsize=7.8, pad=2)
        ax_c.grid(axis="y", color=rule, lw=0.5, alpha=0.45)
        if col > 0:
            ax_c.set_yticklabels([])
        else:
            ax_c.set_ylabel("Weight q(b, W)", fontsize=8.5, color=muted, labelpad=4)
        ax_c.spines["top"].set_visible(False)
        ax_c.spines["right"].set_visible(False)
        for side in ("left", "bottom"):
            ax_c.spines[side].set_edgecolor(accent if is_win else rule)
            ax_c.spines[side].set_linewidth(1.5 if is_win else 0.9)

    pos_r1_0 = ax_h0.get_position(fig)
    pos_r1_5 = row1[0, 5].get_position(fig)
    cax = fig.add_axes([0.940, pos_r1_5.y0, 0.011, pos_r1_5.height])
    cbar = fig.colorbar(im_shared, cax=cax)
    cbar.outline.set_edgecolor(rule)
    cbar.ax.tick_params(labelsize=7.5, colors=muted, pad=2)
    cbar.set_label("Weight", fontsize=8.4, color=muted, labelpad=4)

    fig.text(0.498, pos_r1_0.y0 - 0.055, "Tile x (px)", ha="center", va="top", fontsize=8.5, color=muted)
    fig.text(0.498, 0.088, "Box Center Distance from Nearest Tile Border (px)", ha="center", va="bottom", fontsize=8.8, fontweight="medium", color=fg)

    handles = [
        plt.Line2D([0], [0], color=c_small, lw=2.0, label="16×16 small box"),
        plt.Line2D([0], [0], color=c_large, lw=1.8, ls="--", label="160×160 large box"),
        plt.Line2D([0], [0], color=c_nms, lw=1.0, ls="--", label="Unweighted NMS (ω = 0)"),
        plt.Line2D([0], [0], color=c_clip, lw=1.0, ls=":", label="80 px border clip zone"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=8.5,
        labelcolor=fg,
        bbox_to_anchor=(0.498, 0.015),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240, facecolor=bg)
    plt.close(fig)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ASSETS_DIR)
    parser.add_argument("--banner", type=Path, default=ASSETS_DIR / "yolf-banner.jpg")
    parser.add_argument("--logo-svg", type=Path, default=ASSETS_DIR / "logo-wordmark-dark.svg")
    args = parser.parse_args(argv)

    social_out = args.out_dir / "social-card.png"
    render_social_card(social_out, args.banner, args.logo_svg)
    print(f"Wrote {social_out}")

    for theme, name in (("light", "yolf-kernels.png"), ("dark", "yolf-kernels-dark.png")):
        out = args.out_dir / name
        render_kernels_visual(out, theme=theme)
        print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
