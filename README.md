<div align="center">

# YOLF  -  You Look Only Focused

**Training-free adaptive small-object detection for high-resolution imagery**

<p align="center">
  <a href="https://github.com/auraflaa/yolf/actions/workflows/tests.yml"><img src="https://github.com/auraflaa/yolf/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <a href="https://pypi.org/project/yolf/"><img src="https://img.shields.io/pypi/v/yolf?color=black" alt="PyPI"></a>
  <a href="https://pypi.org/project/yolf/"><img src="https://img.shields.io/badge/python-3.9+-blue.svg" alt="Python 3.9+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License"></a>
  <a href="https://github.com/auraflaa/yolf/stargazers"><img src="https://img.shields.io/github/stars/auraflaa/yolf?style=social" alt="GitHub stars"></a>
</p>

</div>

---

## What is YOLF?

Detectors trained on standard input resolutions ($640\times 640$) miss small and distant objects in high-resolution, multi-megapixel images. Brute-force sliding windows (like uniform grid tiling) waste immense computational budget running detectors over empty backgrounds and produce severe boundary fragmentation.

**YOLF** wraps frozen, off-the-shelf object detectors (such as YOLOv8) and introduces an **evidence-driven adaptive inference pipeline**:
1. **Global Discovery (Base Pass):** Inspects the full image once to establish scene context, detect large objects, and surface low-confidence small-object candidate priors.
2. **Coverage Grid (Layer 1):** Covers the image with native-resolution 640 px tiles.
3. **Uncertainty Windows (Layer 2):** Clusters small, low-confidence base detections and allocates high-resolution 320 px (2x zoom) windows only where the detector is unsure.
4. **Boundary & Fragment Filtering:** Rejects truncated detections cut by inner tile/window borders (`grid_edge_drop: true`, `zoom_filter: true`).
5. **Centrality NMS Fusion:** Merges multi-scale detections weighted by tile-local centrality, preserving large base detections (`base_trust_px: 160`) at fusion IoU 0.4.
6. **Fragment Containment:** Drops fused boxes lying $\ge 80\%$ inside trusted base boxes (`fragment_contain: 0.8`).

**Zero retraining required:** Plug-and-play with any standard PyTorch / Ultralytics weights.

---

## The Three YOLF Paradigms

| Framework | Architecture & Flow | Ideal Scenario |
|---|---|---|
| **Base YOLF (`yolf`)** | **Standard Balanced Approach**: Global base pass $\rightarrow$ 640 px coverage grid $\rightarrow$ 320 px uncertainty zoom $\rightarrow$ Centrality NMS + Containment. | General multi-scale scenes where small, medium, and large objects coexist. |
| **YOLF-A (`yolf_a`)** | **Aggressive Refinement Approach**: Refinement-first targeted allocation prioritizing high-uncertainty / high-density regions before allocating residual coverage. | Crowded, dense scenes where object clustering priors dominate over uniform tiling. |
| **YOLF-S (`yolf_s`)** | **Small-Object Variant (NOT a successor)**: Static-first adaptive inference that skips the initial base pass to prevent downsampling collapse on $< 16\text{ px}$ objects, routing via tile Effective Radius. | Pure small-object aerial, satellite, and maritime imagery. |

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/auraflaa/yolf.git
cd yolf
pip install -e .
```

### 2. Python API

```python
from src.yolf.pipeline import run_pipeline

# Run Base YOLF on an image
result = run_pipeline({
    "image_path": "path/to/image.jpg",
    "confidence": 0.25,
    "threshold": 0.45,
    "model": "yolov8x.pt",
})

# Access detections
boxes = result["bounding_boxes"]
metrics = result["stage_metrics"]
print(f"Detected {len(boxes)} objects across {metrics.get('total_tiles', 0)} tiles.")
```

### 3. Standalone REST Service

Serve YOLF over HTTP:

```bash
# Serve Base YOLF (port 8000)
python -m src.yolf.runner --port 8000 --model yolov8x.pt

# Serve YOLF-A Aggressive (port 8001)
python -m src.yolf_a.runner --port 8001 --model yolov8x.pt

# Serve YOLF-S Small-Object Variant (port 8033)
python -m src.yolf_s.runner --port 8033 --model yolov8x.pt
```

Query via `curl`:

```bash
curl -X POST http://localhost:8000/predict_yolt \
  -H "Content-Type: application/json" \
  -d '{"image_path": "path/to/image.jpg", "confidence": 0.25}'
```

---

## Benchmark Comparisons

YOLF has been benchmarked against major tiling frameworks:

- **SAHI ([obss/sahi](https://github.com/obss/sahi)):** Slicing Aided Hyper Inference uses rigid overlapping sliding windows and standard NMS. YOLF achieves higher accuracy with significantly fewer inference passes through adaptive uncertainty targeting.
- **YOLT ([cosmiq/yolt](https://github.com/cosmiq/yolt)):** You Only Look Twice pioneered satellite tiling with dense grid overlaps. YOLF replaces uniform tiling with adaptive multi-resolution zoom and centrality-weighted consensus fusion.
- **DAHI:** Density-Aided Hyper Inference clusters high-density regions. YOLF-A and YOLF-S expand on density heuristics with continuous geometric centrality kernels and calibrated Effective Radius routing.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/YOLF_VERSION_HISTORY.md](docs/YOLF_VERSION_HISTORY.md) for full performance analyses.

---

## Testing

Run the unit test suite:

```bash
python -m unittest discover -s tests -p "test_*.py"
```

---

## Documentation

- [Quickstart Guide](docs/QUICKSTART.md)
- [Architecture Specification](docs/ARCHITECTURE.md)
- [Version History & Parameter Accounting](docs/YOLF_VERSION_HISTORY.md)
- [YOLF-S Small-Object Specification](docs/YOLF_S_SPEC.md)
- [Terminology & Glossary](docs/GLOSSARY.md)
- [Developer Operations Manual (AGENT.md)](AGENT.md)

---

## Contributing

We welcome contributions! Please review our [Contributing Guidelines](CONTRIBUTING.md) and [Code of Conduct](CODE_OF_CONDUCT.md) before submitting pull requests.

---

## License

YOLF is open-source software licensed under the [Apache 2.0 License](LICENSE).
