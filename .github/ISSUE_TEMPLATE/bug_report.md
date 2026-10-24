---
name: Bug Report
about: Create a report to help us reproduce and resolve a bug in YOLF
title: "[BUG] <concise description of issue>"
labels: ["bug"]
assignees: []
---

## Bug Description

<!-- A clear and concise description of what the bug is. -->

---

## Environment Information

Run `yolf env` (or `python -m src.common.device`) and paste the output below:

```
<!-- Paste output of 'yolf env' here -->
```

- **OS / Platform**: [e.g. Ubuntu 22.04 LTS, Windows 11, macOS Sonoma 14.4]
- **Python Version**: [e.g. 3.10.12]
- **PyTorch Version**: [e.g. 2.3.0+cu121]
- **YOLF Version**: [e.g. 0.1.0 (from `yolf --version`)]
- **Active Device Target**: [e.g. CUDA, Apple Silicon MPS, Intel XPU, OpenVINO, CPU]

---

## Model & Execution Mode

- **Model Identifier**: [e.g. `yolov8x.pt`, `torchvision:fasterrcnn_resnet50_fpn`, `facebook/detr-resnet-50`, custom module]
- **Pipeline Variant**: [e.g. `base`, `a` (aggressive), `s` (small-object aerial)]
- **Execution Modality**: [e.g. Python API (`from yolf import YOLF`), CLI (`yolf predict`), HTTP REST Server (`yolf serve`)]

---

## Minimal Self-Contained Reproduction

<!-- Provide a minimal, complete, and reproducible code snippet or CLI command. -->

```python
from yolf import YOLF
import numpy as np

# Minimal code demonstrating the issue:
detector = YOLF(model="yolov8n.pt", variant="base")
dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
result = detector.predict(dummy_img)
```

**CLI Command (if applicable):**
```bash
yolf predict sample.jpg --model yolov8x.pt --variant base
```

---

## Expected vs. Actual Behavior

- **Expected**: [What you expected to happen]
- **Actual**: [What actually happened]

---

## Error Logs & Full Traceback

<!-- Paste full console output, traceback, and log messages. Run with --debug or YOLF_LOG_LEVEL=DEBUG for maximum detail. -->

```
<!-- Paste traceback here -->
```

---

## Additional Context & Possible Workaround

<!-- Any additional context, suspected root cause, or workarounds you have tested. -->
