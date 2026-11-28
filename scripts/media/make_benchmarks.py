# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""Render light- and dark-theme non-overlapping benchmark visuals for README and docs.

Outputs (3x HiDPI PNGs in ``docs-src/assets/`` via headless Edge/Chrome):
  * ``yolf-benchmarks.png`` / ``yolf-benchmarks-dark.png``
      3x2 horizontal-bar layout covering multi-domain fixed-640 accuracy
      (VisDrone-val, MOT17Det, KITTI, FLIR Thermal) and VisDrone Seam FSR.
  * ``yolf-comparison.png`` / ``yolf-comparison-dark.png``
      Blue-framed comparison table covering completely distinct benchmarks
      (zero overlap with the bar chart): Cross-Architecture transfer
      (Faster R-CNN, RT-DETR-L, YOLO26x, RF-DETR-Large), Domain-Trained
      visdrone-yolov8m (val & test-dev), and COCO val2017 standard-scale control.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = ROOT / "docs-src" / "assets"

BROWSER_CANDIDATES = (
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path("/usr/bin/chromium"),
    Path("/usr/bin/google-chrome"),
)

# ── 1. Multi-Domain & Seam-FSR Bar Visual (3x2 grid — spacious, ultra-readable) ──
BENCHMARK_DATA = {
    "title": "YOLF Benchmarks",
    "subtitle": "Frozen 640 px YOLOv8x · fixed defaults · no retraining · AP@500 (%)",
    "panels": [
        {
            "title": "VisDrone-val",
            "better": "higher",
            "rows": [
                ["YOLF", 26.00, "26.00", 1],
                ["SCAHI", 22.95, "22.95"],
                ["SAHI-NMS", 21.64, "21.64"],
                ["SP-640", 16.08, "16.08"],
            ],
        },
        {
            "title": "MOT17Det",
            "better": "higher",
            "rows": [
                ["YOLF", 33.76, "33.76", 1],
                ["SP-640", 32.05, "32.05"],
                ["SCAHI", 31.82, "31.82"],
                ["SAHI-NMS", 22.10, "22.10"],
            ],
        },
        {
            "title": "KITTI",
            "better": "higher",
            "rows": [
                ["YOLF", 30.38, "30.38", 1],
                ["SCAHI", 29.17, "29.17"],
                ["SAHI-NMS", 27.93, "27.93"],
                ["SP-640", 27.76, "27.76"],
            ],
        },
        {
            "title": "FLIR Thermal",
            "better": "higher",
            "rows": [
                ["YOLF", 26.32, "26.32", 1],
                ["SCAHI", 25.25, "25.25"],
                ["SP-640", 25.10, "25.10"],
                ["SAHI-NMS", 24.66, "24.66"],
            ],
        },
        {
            "title": "VisDrone Seam FSR",
            "better": "lower",
            "rows": [
                ["YOLF Recon.", 9.3, "9.3%", 1],
                ["DAHI CMA-NMS", 12.2, "12.2%"],
                ["CAR", 19.1, "19.1%"],
                ["SAHI-NMS", 24.2, "24.2%"],
            ],
        },
    ],
    "hero": {
        "big": "5 of 5",
        "caption": "detector families",
        "sub": "Wins across YOLO, RT-DETR, RF-DETR & Faster R-CNN with zero retraining",
    },
    "legend": [
        ["hl", "YOLF (ours)"],
        ["", "Baselines & single-pass"],
    ],
    "footnote": "Fixed 640 px tiled protocol (FP32, conf = 0.01, overlap = 0.20, K <= 8). Seam FSR measured on identical frozen SAHI proposal pools. Full single-pass scaling & tables on docs.",
}

# ── 2. Cross-Architecture, Domain-Trained & COCO Table Visual (ZERO overlap with bars) ──
COMPARISON_DATA = {
    "title": "Cross-Architecture, Domain-Trained & COCO Control",
    "subtitle": "Distinct benchmarks from the bar summary · fixed defaults · grey tint marks narrow baseline wins",
    "headLabel": "Benchmark",
    "columns": [
        {"name": "YOLF", "tone": "blue", "featured": True},
        {"name": "SCAHI", "tone": "grey"},
        {"name": "SAHI-NMS", "tone": "grey"},
        {"name": "Single-Pass 640", "tone": "grey"},
    ],
    "groups": [
        {
            "name": "Cross-architecture\n(VisDrone-val)",
            "rows": [
                {"bench": "Faster R-CNN", "note": "Two-stage R-CNN", "values": ["16.13", "13.80", "13.40", "11.86"], "win": 0},
                {"bench": "RT-DETR-L", "note": "Real-time DETR", "values": ["24.04", "20.06", "20.60", "15.73"], "win": 0},
                {"bench": "YOLO26x", "note": "End-to-end CNN", "values": ["29.96", "26.90", "25.00", "19.14"], "win": 0},
                {"bench": "RF-DETR-Large", "note": "DINOv2 DETR", "values": ["32.06", "26.88", "26.93", "21.50"], "win": 0},
                {"bench": "YOLO26x · AP_L", "note": "Large objects", "values": ["65.60", "66.44", "57.68", "63.36"], "win": 1},
            ],
        },
        {
            "name": "Domain-trained\n(visdrone-yolov8m)",
            "rows": [
                {"bench": "VisDrone-val (10-class)", "note": "Official AP", "values": ["36.42", "33.89", "35.58", "22.19"], "win": 0},
                {"bench": "VisDrone-val · AP_S", "note": "Small targets", "values": ["27.41", "23.70", "27.45", "11.32"], "win": 2},
                {"bench": "VisDrone-testdev (10-class)", "note": "Official AP", "values": ["31.92", "30.78", "30.85", "19.42"], "win": 0},
                {"bench": "VisDrone-testdev · AP_L", "note": "Large objects", "values": ["49.87", "49.54", "41.35", "44.55"], "win": 0},
            ],
        },
        {
            "name": "Standard-scale\n(COCO val2017)",
            "rows": [
                {"bench": "COCO AP@500", "note": "5,000 images", "values": ["50.61", "—", "49.53", "50.30"], "win": 0},
                {"bench": "COCO · AP_S", "note": "Small targets", "values": ["29.01", "—", "25.41", "25.54"], "win": 0},
                {"bench": "COCO · AP_L", "note": "Large objects", "values": ["64.74", "—", "65.33", "66.42"], "win": 3},
            ],
        },
    ],
    "footnote": "FP32, 640 px nominal inputs, fixed defaults (conf = 0.01, overlap = 0.20, K <= 8). Includes close trade-off rows where a specialized baseline edges ahead (grey tint) while YOLF leads overall AP on every benchmark.",
}

BARS_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en" data-theme="__THEME__">
<head>
<meta charset="utf-8">
<style>
:root{
  --bg:#0b0b0d; --fg:#f5f4f0; --muted:#b2b5be; --rule:#2e3039;
  --accent:#7f98e0; --neutral:#75746e;
  --font:"Segoe UI","Inter",system-ui,-apple-system,sans-serif;
  --label-w:8.6rem; --value-w:3.8rem; --row-h:1.48rem; --row-gap:0.9rem;
}
:root[data-theme="light"]{
  --bg:#faf9f6; --fg:#141518; --muted:#494d56; --rule:#d2d0c9;
  --accent:#425ec2; --neutral:#aba9a0;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font-family:var(--font);padding:34px 42px;-webkit-font-smoothing:antialiased;text-rendering:geometricPrecision}
.bm{max-width:980px;margin:0 auto}
.bm__head{display:flex;justify-content:space-between;align-items:flex-end;gap:1.25rem}
.bm__title{font-size:2.35rem;font-weight:800;letter-spacing:-.025em;margin:0;line-height:1.08}
.bm__sub{color:var(--muted);margin:.42rem 0 0;font-size:1.02rem;font-weight:500}
.bm__grid{display:grid;grid-template-columns:repeat(3,1fr);gap:2.35rem 2.25rem;margin-top:2rem;align-items:start}
.panel__head{display:flex;justify-content:space-between;align-items:baseline;gap:.4rem;padding-bottom:.6rem;border-bottom:1.75px solid var(--rule)}
.panel__title{font-size:1.24rem;font-weight:700;letter-spacing:-.01em;margin:0}
.panel__hint{color:var(--muted);font-size:.86rem;font-weight:600;white-space:nowrap}
.panel__rows{list-style:none;margin:.95rem 0 0;padding:0;display:grid;gap:var(--row-gap)}
.row{display:grid;grid-template-columns:var(--label-w) 1fr var(--value-w);align-items:center;gap:.55rem;color:var(--muted);font-size:.98rem;font-weight:600}
.row__bar{height:var(--row-h);position:relative}
.row__fill{position:absolute;inset:0 auto 0 0;background:var(--neutral);border-radius:3.5px;width:var(--w)}
.row__val{text-align:right;font-variant-numeric:tabular-nums;font-weight:700;font-size:1.0rem}
.row.is-hl{color:var(--fg);font-weight:700}
.row.is-hl .row__val{font-weight:800}
.row.is-hl .row__fill{background:var(--accent)}
.hero{border-top:1.75px solid var(--rule);padding-top:.9rem;display:flex;flex-direction:column}
.hero__big{font-size:4.2rem;font-weight:800;line-height:.96;color:var(--accent);letter-spacing:-.03em;margin:0}
.hero__cap{font-size:1.38rem;font-weight:700;margin:.55rem 0 0;color:var(--fg);letter-spacing:-.01em}
.hero__sub{color:var(--muted);font-size:.95rem;font-weight:500;margin:.55rem 0 0;line-height:1.45}
.legend{list-style:none;margin:0;padding:0;display:flex;gap:1.35rem;color:var(--fg);font-size:.96rem;font-weight:600;white-space:nowrap;padding-bottom:.12rem}
.legend li{display:flex;align-items:center}
.legend i{display:inline-block;width:1.3rem;height:.78rem;border-radius:3px;margin-right:.5rem;background:var(--neutral)}
.legend i.hl{background:var(--accent)}
.bm__foot{margin:1.95rem 0 0;padding-top:.85rem;border-top:1px solid var(--rule);color:var(--muted);font-size:.86rem;font-weight:500;line-height:1.45}
sub{font-size:.72em;line-height:0;vertical-align:-.22em}
</style>
</head>
<body>
<main class="bm" id="app"></main>
<script>
const DATA = __DATA__;
const el=(t,c,h)=>{const n=document.createElement(t);if(c)n.className=c;if(h!=null)n.innerHTML=h;return n};
const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const fmt=s=>esc(s).replace(/AP_([A-Za-z0-9]+)/g,"AP<sub>$1</sub>");
function Row([label,val,text,hl],scale){
  const w=(val/scale)*100;
  const r=el("li","row"+(hl?" is-hl":""));
  r.innerHTML=`<span>${fmt(label)}</span><span class="row__bar"><span class="row__fill" style="--w:${w.toFixed(2)}%"></span></span><span class="row__val">${fmt(text??val)}</span>`;
  return r;
}
function Panel(p){
  const s=el("section","panel");
  s.append(el("div","panel__head",`<h2 class="panel__title">${fmt(p.title)}</h2><span class="panel__hint">${esc(p.better)} is better</span>`));
  const scale=Math.max(...p.rows.map(r=>r[1]));
  const ul=el("ul","panel__rows");
  p.rows.forEach(r=>ul.append(Row(r,scale)));
  s.append(ul);
  return s;
}
function Hero(h){
  const s=el("section","hero");
  s.append(el("p","hero__big",esc(h.big)),el("p","hero__cap",esc(h.caption)));
  if(h.sub)s.append(el("p","hero__sub",fmt(h.sub)));
  return s;
}
const root=document.getElementById("app");
const head=el("header","bm__head");
const htext=el("div");
htext.append(el("h1","bm__title",esc(DATA.title)),el("p","bm__sub",esc(DATA.subtitle)));
const leg=el("ul","legend",DATA.legend.map(([c,t])=>`<li><i class="${c}"></i>${fmt(t)}</li>`).join(""));
head.append(htext,leg);
root.append(head);
const g=el("div","bm__grid");
DATA.panels.forEach(p=>g.append(Panel(p)));
g.append(Hero(DATA.hero));
root.append(g);
if(DATA.footnote)root.append(el("p","bm__foot",fmt(DATA.footnote)));
</script>
</body>
</html>
"""

TABLE_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en" data-theme="__THEME__">
<head>
<meta charset="utf-8">
<style>
:root{
  --bg:#0b0b0d; --fg:#f5f4f0; --muted:#b0b3bd; --rule:#32343e; --rule-soft:#23252d;
  --tone-blue:#1f4f85; --tone-grey:#383b44; --frame:#5aa2f0;
  --font:"Segoe UI","Inter",system-ui,-apple-system,sans-serif;
}
:root[data-theme="light"]{
  --bg:#faf9f6; --fg:#141518; --muted:#4a4e57; --rule:#cfcdc6; --rule-soft:#e3e2dc;
  --tone-blue:#b3d6fb; --tone-grey:#e4e6eb; --frame:#267de0;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font-family:var(--font);padding:34px 42px;-webkit-font-smoothing:antialiased;text-rendering:geometricPrecision}
.wrap{max-width:1000px;margin:0 auto}
.hd__title{font-size:1.78rem;font-weight:800;letter-spacing:-.02em;margin:0;line-height:1.15}
.hd__sub{color:var(--muted);font-size:.96rem;font-weight:500;margin:.38rem 0 1.45rem}
table{width:100%;border-collapse:separate;border-spacing:0;font-size:.98rem}
th,td{padding:.72rem .75rem;text-align:center;border-top:1px solid var(--rule-soft)}
thead th{border-top:0;font-weight:600;padding-bottom:.82rem;border-bottom:1.5px solid var(--rule);font-size:1.0rem;color:var(--fg)}
th.is-label{text-align:left}
.group{width:10.6rem;text-align:left;vertical-align:top;color:var(--muted);font-weight:600;font-size:.92rem;line-height:1.35;white-space:pre-line;border-top:1.75px solid var(--rule)}
.bench{text-align:left;font-weight:700;font-size:1.0rem;color:var(--fg);white-space:nowrap}
.note{text-align:right;color:var(--muted);font-size:.88rem;font-weight:500;white-space:nowrap}
tr.is-first>*{border-top:1.75px solid var(--rule)}
.cell{font-size:1.08rem;font-weight:600;font-variant-numeric:tabular-nums;width:7.6rem}
.cell.is-win{font-weight:800}
.cell.tone-blue.is-win{background:var(--tone-blue)}
.cell.tone-grey.is-win{background:var(--tone-grey)}
.is-feat{border-left:2px solid var(--frame);border-right:2px solid var(--frame)}
thead .is-feat{border-top:2px solid var(--frame);font-weight:800}
tbody tr:last-child .is-feat{border-bottom:2px solid var(--frame)}
.foot{color:var(--muted);font-size:.85rem;font-weight:500;margin:1.15rem 0 0;line-height:1.45}
sub{font-size:.72em;line-height:0;vertical-align:-.22em}
</style>
</head>
<body>
<main class="wrap" id="app"></main>
<script>
const DATA = __DATA__;
const esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const fmt=s=>esc(s).replace(/AP_([A-Za-z0-9]+)/g,"AP<sub>$1</sub>");
const feat=DATA.columns.findIndex(c=>c.featured);
const fc=i=>i===feat?" is-feat":"";
let head=`<thead><tr><th></th><th class="is-label" colspan="2">${fmt(DATA.headLabel)}</th>`+
  DATA.columns.map((c,i)=>`<th class="${fc(i).trim()}">${fmt(c.name)}</th>`).join("")+`</tr></thead>`;
let body="";
DATA.groups.forEach(g=>{
  g.rows.forEach((r,ri)=>{
    const cells=r.values.map((v,i)=>{
      const win=r.win===i;
      return `<td class="cell tone-${DATA.columns[i].tone||"none"}${win?" is-win":""}${fc(i)}">${fmt(v)}</td>`;
    }).join("");
    body+=`<tr class="${ri===0?"is-first":""}">`+
      (ri===0?`<th class="group" rowspan="${g.rows.length}" scope="rowgroup">${fmt(g.name)}</th>`:"")+
      `<th class="bench" scope="row">${fmt(r.bench)}</th><td class="note">${fmt(r.note)}</td>${cells}</tr>`;
  });
});
document.getElementById("app").innerHTML=
  `<h1 class="hd__title">${fmt(DATA.title)}</h1><p class="hd__sub">${fmt(DATA.subtitle)}</p>`+
  `<table>${head}<tbody>${body}</tbody></table>`+
  (DATA.footnote?`<p class="foot">${fmt(DATA.footnote)}</p>`:"");
</script>
</body>
</html>
"""


def _find_browser() -> Path:
    for cand in BROWSER_CANDIDATES:
        if cand.is_file():
            return cand
    raise RuntimeError("No Chromium/Edge executable found for headless template rendering.")


def _autocrop_bottom(img_path: Path, pad_px: int = 96) -> None:
    """Trim uniform background below the rendered layout while keeping clean margins."""
    im = Image.open(img_path).convert("RGB")
    arr = np.asarray(im)
    bg = arr[0, 0]
    diff = np.abs(arr.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    rows = np.where(diff.max(axis=1) > 4)[0]
    if len(rows) == 0:
        return
    bottom = min(im.height, int(rows[-1]) + pad_px)
    im.crop((0, 0, im.width, bottom)).save(img_path, optimize=True)


def render_html(
    browser: Path,
    template: str,
    data: dict,
    theme: str,
    out_path: Path,
    *,
    window_size: str = "1064,1200",
    pad_px: int = 96,
) -> None:
    html = template.replace("__THEME__", theme).replace("__DATA__", json.dumps(data))
    with tempfile.TemporaryDirectory() as td:
        html_path = Path(td) / f"bench_{theme}.html"
        html_path.write_text(html, encoding="utf-8")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=3",
            f"--window-size={window_size}",
            f"--screenshot={out_path}",
            html_path.as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        _autocrop_bottom(out_path, pad_px=pad_px)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)
    browser = _find_browser()
    targets = [
        (BARS_HTML_TEMPLATE, BENCHMARK_DATA, "light", args.out_dir / "yolf-benchmarks.png", "1064,1000"),
        (BARS_HTML_TEMPLATE, BENCHMARK_DATA, "dark", args.out_dir / "yolf-benchmarks-dark.png", "1064,1000"),
        (TABLE_HTML_TEMPLATE, COMPARISON_DATA, "light", args.out_dir / "yolf-comparison.png", "1084,1200"),
        (TABLE_HTML_TEMPLATE, COMPARISON_DATA, "dark", args.out_dir / "yolf-comparison-dark.png", "1084,1200"),
    ]
    for tmpl, data, theme, out_path, win_size in targets:
        render_html(browser, tmpl, data, theme, out_path, window_size=win_size)
        im = Image.open(out_path)
        print(f"Wrote {out_path} ({im.size[0]}x{im.size[1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
