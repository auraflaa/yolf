# Test Suite (`tests/`)

Unit and integration tests validating inference pipelines, evaluation metrics, geometric centrality functions, and baselines.

---

## Test Directory Structure

| Test File | Component Tested | Coverage |
| :--- | :--- | :--- |
| **`test_centrality_modes.py`** | Centrality & GNMS | Tests geometric centrality formulations, distance tie-breaking, and boundary penalties. |
| **`test_yolf_s.py`** | Static-First Adaptive Pipeline | Tests effective radius routing, static grid slicing, zoom crop filtering, and Centrality NMS. |
| **`test_evaluation.py`** | Metrics & mAP Benchmark | Validates COCO AP (AP50, AP50:95) computation and size-stratified evaluation. |
| **`test_frs.py`** | Focused Region Selection | Verifies cluster cropping, density scoring, and crop coordinates. |
| **`test_dahi.py`** | DAHI Framework | Validates density-adaptive clustering and CMA-NMS suppression. |
| **`test_gois.py`** | GOIS Framework | Validates object-centric inference scaling and saliency filtering. |
| **`test_iou.py`** | IoU Computation | Checks bounding box intersection, union, and GIoU/CIoU calculations. |
| **`test_matching.py`** | Ground Truth Matching | Tests Hungarian and greedy bipartite matching algorithms. |
| **`test_external_baselines.py`**| Literature Baselines | Validates pure-python algorithms for UC, CRENet, GLSAN, DMNet, and CZ. |
| **`test_yolo_server.py`** | YOLO Predictor | Tests Ultralytics YOLO loader, inference, and configuration defaults. |

---

## Running the Test Suite

```bash
# Run all unit tests
python -m unittest discover tests/

# Run a specific test module
python -m unittest tests/test_centrality_modes.py -v
python -m unittest tests/test_evaluation.py -v
```
