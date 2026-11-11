# Test Suite (`tests/`)

Unit and integration tests for the public API, pipelines, CLI, server, device
selection, evaluation metrics, and packaging.

## Test Modules

| Test file | Area | Coverage |
| :--- | :--- | :--- |
| `test_api.py` | Public API | Entry points, argument handling, and result shape. |
| `test_centrality_modes.py` | Centrality kernels | Gaussian, projection, centrality, and legacy alias behavior. |
| `test_spatial.py` | Window geometry | Boundary zoom shifts, grid-count coverage, and residual deduplication. |
| `test_fusion.py` | Legacy fusion | Final NMS honors `sort_by_centrality`. |
| `test_cli.py` | CLI | Commands, device flags, JSON envelope, quiet mode, and error remediation. |
| `test_config_overrides.py` | Configuration | Precedence between defaults, files, presets, and explicit parameters. |
| `test_core_package.py` | Core package | Lazy imports, version metadata, parameters, presets, and error hierarchy. |
| `test_device.py` | Device selection | Auto resolution, CPU fallback, OpenVINO GPU guards, and explicit devices. |
| `test_errors.py` | Error handling | Canonical exceptions, status codes, remediation fields, and serialization. |
| `test_evaluation.py` | Evaluation | COCO AP (AP50, AP50:95), matching, and size-stratified metrics. |
| `test_fragment_suppression.py` | Fragment filtering | Inner-edge touches, fragment origins, and duplicate suppression. |
| `test_iou.py` | IoU | Box intersection, union, IoU matrices, GIoU, and CIoU. |
| `test_matching.py` | Matching | Hungarian and greedy bipartite ground-truth matching. |
| `test_models.py` | Model adapters | Weight resolution, adapter loading, and export error wrapping. |
| `test_server.py` | HTTP server | Health, prediction, authentication, rate limiting, and error responses. |
| `test_weights.py` | Weight management | Download, cache reuse, path guards, and missing-weight errors. |
| `test_yolf_a.py` | Aggressive variant | Dense-scene routing and variant-A pipeline behavior. |
| `test_yolf_base.py` | Base pipeline | Base pass, zoom refinement, filtering, and fusion. |
| `test_yolf_s.py` | Small-object variant | Static grid, zoom crops, effective radius, and centrality NMS. |

## Running the Tests

```bash
# Full unit suite
python -m unittest discover -s tests -p "test_*.py"

# One module
python -m unittest tests.test_cli -v

# Benchmark harness tests
python -m unittest discover -s benchmarks/tests -p "test_*.py"
```

The CPU runtime lifecycle (weight download, library inference, CLI, OpenVINO
export, and server) is covered separately by
`scripts/ci_cpu_integration.py`.
