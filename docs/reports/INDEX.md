---
type: Documentation Index
title: Reports index
description: Dated measurement and experiment reports.
resource: docs/reports/INDEX.md
tags: [docs, index, reports]
timestamp: 2026-09-25T00:00:00Z
okf_version: 0.1
---

# Reports

Dated snapshots. Numbers are measurements on our own data; thresholds are starting points to re-fit.

| Report | Summary |
|--------|---------|
| [Open models as bird judges](open-model-bird-judges-2026-12-17.md) | LLMDet-large, MM-Grounding-DINO-large, Qwen3.5-9B and Qwen3-VL-8B on the local GPU: none passes. Qwen3-VL-8B found 119 of 125 birds and left 82 of 84 bird-free frames empty, but only 86% of its boxes were right |
| [Detector size and AI judges](detector-size-and-ai-judges-2026-12-16.md) | 960 px and a merged 640 + 960 pass on all three labelled samples: keep 640. A three-judge AI panel matched 64 of 68 birds with no false bird frames, but marked only 23 of 56 visible eyes |
| [Detector resolution replay](detector-resolution-2026-12-15.md) | At 960 px fewer small birds were missed, but lost matches exceeded the retention limit |
| [eye-model-benchmark-2026-11-03.md](eye-model-benchmark-2026-11-03.md) | Our YOLO eye models, the pipeline crop path and an external top-down model on CUB and 147 owner-labelled library frames: label statistics, 17 findings, detector calibration, pros and cons, ranked improvements. The fleet path already reaches 0.67 PCK@0.05; a light second-detector check cuts its false eyes with no measured loss |
| [teacher-pseudo-labels-v0-2026-09-25.md](teacher-pseudo-labels-v0-2026-09-25.md) | Upstream RTMDet-tiny as a teacher: 877 pseudo-labelled images (503 bird boxes, 419 hard negatives) for `bird_detect_v0`, policy calibrated on the #377 owner labels |
