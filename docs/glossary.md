---
title: "Glossary"
description: "Definitions for YOLF terminology: discovery pass, coverage grid, zoom crop, Centrality NMS, FRS, fragment containment, and telemetry."
---

﻿# Terminology & Glossary

This glossary defines the common terms used across the YOLF documentation, API, and CLI.

| Term | Definition |
|---|---|
| **Base Pass** | An initial whole-image inspection evaluated at standard detector resolution to detect prominent foreground objects and identify regions containing small-object candidates. |
| **Coverage Grid** | A layout of native-resolution slices (default: 640 px) covering the image to resolve fine details without downscaling loss. |
| **Targeted Zoom** | Dynamic high-magnification windows (default: 320 px) placed over dense or low-confidence candidate regions for enhanced resolution. |
| **Spatial Weighting** | A confidence adjustment where detections located near the center of a tile are considered more reliable than those near the border. |
| **Global GNMS** | The model-agnostic fusion pass that reconciles detections across overlapping tiles and zoom windows using centrality-weighted suppression and IoU. |
| **Local Tile Suppression** | Detector-specific post-processing inside a crop (YOLO NMS, DETR query selection, mask NMS, etc.). It is adapted per detector; YOLF's global GNMS is separate. |
| **Border Filtering** | The automated rejection of partial detections truncated by the inner edges of slicing windows. |
| **Fragment Containment** | A post-merging filter that suppresses minor sub-boxes that fall almost entirely inside larger, verified objects of the same class. |
| **DetectionResult** | The Python object returned by `predict()`, containing bounding boxes, scores, class labels, and post-run numerical analytics. |
| **Modality** | One of the three deployment styles supported by YOLF: Python library, Docker container, or host service. |
