---
type: Report
title: Field confirmation replay at 640 and 960 pixels
description: Detector resolution diagnostic with the existing crop pose model and a fixed eye floor.
resource: docs/reports/detector-resolution-2026-12-15.md
tags: [report, evaluation, detection]
timestamp: 2026-12-15T00:00:00Z
okf_version: 0.1
---

# Detector resolution on the confirmation sample

**Follow-up:** [16 December, all three labelled samples](detector-size-and-ai-judges-2026-12-16.md).

**Keep 640.** At 960 the detector missed four fewer small birds overall, but lost
two of the 29 birds matched at 640. That loss of 6.9% exceeds the 2% limit.
False eyes also increased on bird-free frames. This is a diagnostic on reused
historical data. No weights, thresholds, evaluator or production settings changed.

The comparison used 96 frames across 89 shooting days, including 43 birds and
33 visible eyes. The detector was bird_detect_v1 at confidence 0.25. Both arms
used eye_pose_v0 with a 640-pixel pose input, 25% padding and eye floor 0.8.
The crop benchmark used greedy one-to-one box matching at IoU 0.5 for this
comparison. Small means a human box below 4% of the image area. The intervals
use 2,000 paired shooting-day bootstrap draws with seed 42.

| Measurement | 640 | 960 | Difference in percentage points [95% interval] |
|---|---:|---:|---:|
| Matched birds | 29/43 | 33/43 | +9.3 [−2.0, +19.5] |
| Matched small birds | 21/34 | 25/34 | +11.8 [+3.0, +21.6] |
| Visible eyes within 5% of box diagonal | 19/33 | 21/33 | +6.1 [0.0, +15.6] |
| Bird-free frames with a false eye | 26/63 | 29/63 | +4.8 [−4.3, +14.5] |
| Hidden slots with a false eye | 3/31 | 2/31 | −3.2 [−9.7, 0.0] |

Small-bird misses fell from 13 to 9 (30.8%). The aggregate gain conceals
lost matches. A change to the default requires independent confirmation and
a better retention result. Keep the original 640 paths for rollback.

## Reproduction

Use a fresh private output directory for each invocation of
`python -m training.resolution_probe data/resolution_replay`. The script checks
rendition hashes and writes the run contract, raw predictions and report.
On the pilot workstation set PYTHONPATH to
`data/campaign_cuda;data/campaign_deps;src` for the isolated GPU packages.

The run used an RTX 4060 Laptop GPU, PyTorch 2.7.1+cu128 and Ultralytics 8.4.239.
Median/p95 inference time excluding decoding was 91.7/315.0 ms at 640 and
82.3/156.1 ms at 960. Peak PyTorch allocated memory was 79,340,032 and
91,889,664 bytes. The fixed run order and cold start make latency exploratory.

The separate baseline replay at the [November benchmark](eye-model-benchmark-2026-11-03.md)
IoU of 0.3 produced 31/43 matched birds and 19/33 eye hits. It counted 26/63
negative frames with false eyes versus 27/63 in the historical predictions.
The cause of that difference remains unresolved. Both December 640 runs
produced the same prediction SHA-256
`225d3f50296ee400f245bb56b26292c0a86d5403d81d1bab02f057a77aecb7b9`.

| Frozen input | SHA-256 |
|---|---|
| bird_detect_v1.pt | `6d09339fb3286c8d10395c29e3b0c14da92d86be5c9d4753c38d4a2ef2e447ba` |
| eye_pose_v0.pt | `ec9e4b80a93eb6e2b21633e2ff2df30c49faa1eb7919dd24345c7dc295b2d1be` |
| Confirmation manifest | `888d4f270b91f21fc65bd1ada1dce5d93fc6cfe0099c1ebbf1960f7a0b3b47b1` |
