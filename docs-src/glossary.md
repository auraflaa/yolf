---
title: "Glossary"
description: "Definitions for YOLF concepts, configuration, deployment surfaces, fusion terms, diagnostics, and media tooling."
---

# Terminology & Glossary

This glossary defines the terms used across the YOLF documentation, API, CLI,
server, Docker images, and media tooling.

## Core concepts

| Term | Definition |
|---|---|
| **Adaptive inference** | Changing where and at what resolution a frozen detector runs instead of retraining it. |
| **Frozen detector** | A detector whose weights and architecture are not modified by YOLF. |
| **Discovery pass** | A whole-image pass used to find prominent objects and seed refinement candidates. |
| **Coverage grid** | Native-resolution tiles that guarantee the image is inspected without blind gaps. |
| **Coverage tile** | One tile in the coverage grid. |
| **Dynamic crop** | A targeted, higher-magnification window placed over a dense, uncertain, or small-object region. |
| **Target selection** | The policy that chooses where dynamic crops are placed. |
| **Uncertain prior** | A low-confidence or small discovery detection used as a refinement hint. |
| **Effective radius** | A tile-level or image-level radius used to decide how much context a tile needs. |
| **Routing** | Splitting tile detections into direct output, refinement, or unrouted candidates in YOLF-S. |
| **FRS** | Foveated Redundancy Suppression; avoids placing redundant refinement windows inside an already-focused zone. |
| **Centrality** | A geometric score describing how close a detection is to the reliable centre of its tile. |
| **Global GNMS** | The YOLF-wide fusion pass that reconciles candidates across tiles and crops using centrality-weighted suppression. |
| **Local tile suppression** | Detector-specific post-processing inside a crop, such as YOLO NMS, DETR query selection, or mask NMS. |
| **Fragment containment** | Dropping small sub-detections that lie mostly inside a larger trusted object. |
| **Boundary filtering** | Dropping detections cut by an internal tile or crop edge. |
| **Base trust** | A large discovery-pass object receives elevated trust so a tile fragment cannot replace it. |
| **Diagnostics** | Per-candidate and per-fusion trace data emitted for auditing and media generation. |

## Configuration and API

| Term | Definition |
|---|---|
| **Variant** | One of the operating profiles: `base`, `a`, or `s`. |
| **Preset** | A named set of configuration values, such as `campaign_v3` or `fast`. |
| **Canonical key** | The preferred parameter name used internally and in new code. |
| **Alias** | A historical or friendlier key name accepted by the configuration layer. |
| **Instance override** | A value passed to `YOLF(...)`, `YOLFA(...)`, or `YOLFS(...)`. |
| **Per-call override** | A value passed to `predict(...)` or a request payload. |
| **Extra** | An optional install group such as `[detect]`, `[server]`, `[docs]`, or `[dev]`. |
| **DetectionResult** | The Python object returned by `predict()`, containing detections, metadata, timings, and analytics. |

## Deployment surfaces

| Term | Definition |
|---|---|
| **Package** | The installable `yolf` Python distribution and its public API. |
| **CLI** | The `yolf` command with `predict`, `serve`, `env`, `docs`, `update`, and support commands. |
| **REST server** | The HTTP service started by `yolf serve`, with prediction, health, info, and metrics endpoints. |
| **Docker image** | The published CPU image on Docker Hub; the CUDA image is under review and testing, and CPU/CUDA/ROCm images can be built from `docker/`. |
| **Backend** | The inference runtime, such as Ultralytics, ONNX Runtime, TensorRT, OpenVINO, or RKNN. See [Backend validation](guide/backend-validation.md) for status. |
| **Provider** | An ONNX Runtime execution provider such as CPU, CUDA, TensorRT, OpenVINO, DirectML, CoreML, or QNN. |
| **Device** | The execution target: CPU, CUDA/ROCm, MPS, XPU, OpenVINO, or DirectML. Only CPU and OpenVINO CPU are verified today. |
| **Weights directory** | The local directory (`weights/` by default, or `YOLF_WEIGHTS_DIR`) used to resolve checkpoints. |

## Media and audit tooling

| Term | Definition |
|---|---|
| **Banner** | The wide documentation image generated from a source frame and detections. |
| **Demo GIF** | The staged animation of coverage, refinement, and fusion used in the documentation. |
| **Capture** | A stored JSON containing detections plus the candidate/fusion diagnostics used to rebuild media without re-running inference. |
| **Media attribution** | The file listing source images, licenses, and changes for published media. |

## See also

- [How YOLF works](architecture.md)
- [Adapting detectors](guide/adapting-detectors.md)
- [Python API](api.md)
- [CLI reference](cli.md)
- [Installation](installation.md)
- [Security policy](security.md)
