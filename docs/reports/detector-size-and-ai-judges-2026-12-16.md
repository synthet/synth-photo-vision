---
type: Report
title: Detector size and AI judge measurements
description: 640, 960 and merged detector passes on all three labelled field samples, and a three-judge AI panel scored on the calibration sample.
resource: docs/reports/detector-size-and-ai-judges-2026-12-16.md
tags: [report, evaluation, detection, judges]
timestamp: 2026-12-16T00:00:00Z
okf_version: 0.1
---

# Detector size and AI judges, 2026-12-16

- **Keep 640.** At 960 the detector matches 19 more of 193 birds, but loses 4 of the
  136 matched at 640 (2.9%, limit 2%). Merging both sizes loses none, but matches no
  more birds than 960 alone and adds 62 boxes that match no bird.
- **The AI panel finds birds well and leaves most eyes unmarked.** It matched 64 of 68
  birds and put no bird on any of 78 bird-free frames. All 23 eyes it marked were
  right, out of 56 visible eyes.

Both parts are diagnostics on reused historical samples. Neither is a held-out test or
a promotion decision. No weights, thresholds, evaluator or production settings changed.

## How the frames were chosen

Most frames were kept because `bird_detect_v1` at its default 640 input or RTMDet-tiny
reported a bird. The rest are bird-free frames that the owner had already verified. This
affects every detector number below:

- **640 false eyes are inflated.** A frame where 640 fired by mistake was likelier to be kept.
- **640 recall is inflated too.** Frames whose birds both detectors missed never entered the samples.
- **Most label boxes started from detector boxes** (166 of 193; 27 were drawn by hand), so box
  agreement favours the detectors.

**Not every labelled frame is scored.** The three samples hold 381 labelled frames. 69 were
dropped because their only labelled subjects are not birds: 4 from the confirmation sample,
2 from the calibration sample and 63 of 147 from the November sample. The 640 detector had
a box on 61 of them when the samples were drawn. Leaving them out works the other way from
the first point above: it lowers the counts of boxes that match no bird, and the false-eye
rows say nothing about eyes placed on other animals. That was not measured here.

The samples share no source photo, but the scored frames do share shooting days (10 to 17
per pair). They are not independent of each other or of the
[15 December run](detector-resolution-2026-12-15.md).

## Detector size

The scored frames of all three labelled field samples were used: 312 frames, 253 shooting
days, 193 birds and 167 visible eyes. The detector was `bird_detect_v1` at confidence 0.25, followed by
`eye_pose_v0` on a 640 crop with 25% padding and eye floor 0.8. Boxes match at IoU 0.5.
Small means a labelled box below 4% of the image.

The merge rule was fixed before scoring: keep every 640 box, then add each 960 box whose
IoU with every 640 box is below 0.5, up to 10 boxes.

| Measurement | 640 | 960 | Merged |
|---|---:|---:|---:|
| Matched birds | 136/193 | 155/193 | 155/193 |
| Matched small birds | 69/113 | 86/113 | 84/113 |
| Birds matched at 640 but lost | – | 4 | 0 |
| Visible eyes within 5% of box diagonal | 103/167 | 110/167 | 109/167 |
| Hidden slots with a false eye | 7/150 | 10/150 | 9/150 |
| Bird-free frames with a false eye | 72/162 | 70/162 | 79/162 |
| Boxes that match no bird | 145 | 160 | 207 |

Differences from 640 in percentage points, with 95% intervals from 2,000 paired
shooting-day bootstrap draws (seed 42):

| Measurement | 960 | Merged |
|---|---:|---:|
| Matched birds | +9.8 [+4.7, +14.9] | +9.8 [+5.5, +14.5] |
| Matched small birds | +15.0 [+8.4, +22.2] | +13.3 [+6.6, +20.2] |
| Visible eyes within 5% | +4.2 [−1.2, +9.6] | +3.6 [+0.6, +7.4] |
| Hidden slots with a false eye | +2.0 [−0.7, +5.0] | +1.3 [0.0, +3.4] |
| Bird-free frames with a false eye | −1.2 [−7.4, +4.7] | +4.3 [+1.3, +7.6] |

### What the sample selection does to these numbers

"Fired" means that the detector reported a bird when the sample was drawn.

| Bird-free frames with a false eye | 640 | 960 | Merged |
|---|---:|---:|---:|
| Selected because a detector fired | 62/93 | 57/93 | 66/93 |
| Verified bird-free, a detector fired | 10/28 | 10/28 | 10/28 |
| Verified bird-free, neither fired | 0/41 | 3/41 | 3/41 |

| Matched birds | 640 | 960 | Merged |
|---|---:|---:|---:|
| Frames where both detectors fired | 121/156 | 132/156 | 131/156 |
| Frames where only RTMDet fired | 0/21 | 8/21 | 8/21 |
| Frames where only 640 fired | 15/16 | 15/16 | 16/16 |

- **There is no evidence that 960 reduces false eyes.** The small drop comes only from
  frames selected because a detector fired. On the verified frames 960 has three more, all
  where neither detector had fired.
- **The recall gain is not explained by 640 picking the frames.** The net gain of 19 birds
  is 11 where both detectors fired and 8 where only RTMDet did. RTMDet alone would have
  selected all of those frames.

### Reading

- **The four lost birds are real misses,** not looser boxes. Three get no overlapping 960
  box, and the fourth only its neighbour's. The count is the same at IoU 0.3. One of the
  four fills about 65% of its frame.
- **Against the [campaign targets](../planning/retraining-campaign.md),** 960 cuts
  small-bird misses by 39% (target 25%) but visible-eye misses by only 11% (target 20%).
- **Latency is exploratory.** With the sizes interleaved after a warm-up, the medians were
  79 ms at 640, 86 ms at 960 and 134 ms merged. In the earlier fixed-order runs 960 was
  the faster one on all three samples. The GPU was also shared. The merged pass is
  probably above the campaign's 1.5 times review line.

## AI judges

Three vision models judged the 134 frames of the calibration sample without seeing the
labels or each other's answers. The panel needs at least two judges that agree: the same
number of birds and box IoU of at least 0.7. It marks an eye only when the judges name
the same side and state and their points lie within 2% of the box diagonal.

Scoring excludes two frames whose only labelled subject is not a bird. That leaves 132
frames: 54 with birds and 78 without. Abstentions and failed calls count as misses.

| | No answer | Matched birds | Boxes that match no bird | Bird-free frames given a bird | Visible eyes within 5% | Other eye marks |
|---|---:|---:|---:|---:|---:|---:|
| Panel | 5 | 64/68 | 2 | 0/78 | 23/56 | 0 |
| Claude (claude-opus-5-5) | 7 | 63/68 | 1 | 0/78 | 34/56 | 1 |
| Codex (gpt-6.3-astra) | 6 | 63/68 | 3 | 0/78 | 40/56 | 1 |
| Antigravity (gemini-4-neon-high) | 5 | 60/68 | 2 | 0/78 | 39/56 | 3 |
| Detector at 640, for scale | 0 | 50/68 | 77 | 65/78 | 35/56 | 67 |

- **Panel abstentions:** two frames with birds and three without. The panel never called a
  frame with a bird empty.
- **Strict agreement costs eyes.** Each judge alone placed 11 to 17 more eyes than the
  panel, with one to three wrong marks.
- **The detector row is harsher than normal use,** because 53 of the 78 bird-free frames
  were chosen by a detector firing.

**Calls:** 402 of 402 approved calls were used and 395 returned a usable answer. Seven failed:

| Judge | Failures |
|---|---|
| Codex | 3 recorded as `harness_unavailable` |
| Antigravity | 1 timeout, 1 rejected answer, 1 cut off by a restart |
| Claude | 1 rejected answer |

The run's own record gives only that general code for Codex. Codex's session logs show the
cause: exactly three sessions, at that point in the run, ended with a usage-limit message.

Cut-off calls are never sent again. Claude reported a cost of $8.92. The other two judges
report none.

**Evaluation only.** This three-judge run must never become training data. Since 2026-12-16 only runs
judged by Claude and Codex alone can be exported for training. See the
[teacher rules](../guides/TEACHER_PSEUDO_LABELS.md#rules).

## Reproduction

- **Panel row:** `python -m training.benchmark_judges` on the calibration sample and the
  finished run, except the column for bird-free frames given a bird. That command does not
  report it, so it comes from the separate script below.
- **Judge and detector rows:** a separate script using the same `measure` function. It
  counts a closed eye as visible, as the panel does, and applies the 0.8 eye floor to the
  detector.
- **Detector size:** separate scripts built on `training.resolution_probe` and
  `training.campaign_compare`. A second merge, computed from the saved 640 and 960
  predictions, gave the same boxes on every frame.
- **Not in the repository:** those scripts, the predictions and the judge answers stay in
  the private data folder.

The run used an RTX 4060 Laptop GPU, PyTorch 2.7.1+cu128 and Ultralytics 8.4.239. Weights
are the ones hashed in the [15 December report](detector-resolution-2026-12-15.md#reproduction).
Its 640 predictions were reproduced exactly (SHA-256 `225d3f50…`).

| Frozen input | Manifest SHA-256 |
|---|---|
| Confirmation sample | `888d4f270b91f21fc65bd1ada1dce5d93fc6cfe0099c1ebbf1960f7a0b3b47b1` |
| Calibration sample | `b34aedf18dbdd6f2e5cdfe36a21fa969a00f366e24c9c689c15b94f42cda888a` |
| November test sample | `cd4e72e2bbad2f9fe4c7e23f3bb0a0eab0e307e627dcad3bc8dc7b6f21a5d87f` |
