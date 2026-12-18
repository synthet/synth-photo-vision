---
type: Report
title: Open models as bird judges
description: LLMDet-large, MM-Grounding-DINO-large, Qwen3.5-9B and Qwen3-VL-8B on the local GPU, tuned on the calibration sample and scored once on the confirmation and November samples.
resource: docs/reports/open-model-bird-judges-2026-12-17.md
tags: [report, evaluation, detection, judges]
timestamp: 2026-12-17T00:00:00Z
okf_version: 0.1
---

# Open models as bird judges, 2026-12-17

- **No model passes.** The pass mark is 90% of birds found, 95% of boxes right and no bird
  on 95% of bird-free frames, measured on the confirmation and November samples together.
- **Qwen3-VL-8B comes closest.** It found 119 of 125 birds and left 82 of 84 bird-free frames
  empty, but only 119 of its 139 boxes matched a bird (86%).
- **The two box-finding models are precise but miss birds.** LLMDet-large and
  MM-Grounding-DINO-large were right on 93% of their boxes and found 77% and 81% of birds.
- **Qwen3.5-9B reports a bird on almost every bird-free frame.** It put a box on 75 of 84
  and gave an unreadable answer on 4 more.

Every model finds more birds than the current detector. Qwen3.5-9B is worse than the
detector on boxes right and on bird-free frames; the other three beat it on every measure.
This is a diagnostic on reused
samples, not a promotion decision. No weights, thresholds or production settings changed,
and no photo left this PC.

## Method

`python -m training.benchmark_open_models <model> data/open_model_bench`, one model per
process, each under [`training/memory_guard.py`](../../training/memory_guard.py) (9 GB in
total for the process and its children, 6 GB for PyTorch, at least 13 GB of system memory
free before loading). The models ran one after another on the RTX 4060 Laptop (8 GB).

1. **Reference first.** The current fleet path (`bird_detect_v1` at 640 px, confidence 0.25)
   must reproduce the [16 December figure](detector-size-and-ai-judges-2026-12-16.md) of 136
   matched birds out of 193 over all three samples, or the script stops. It found 50 + 86 = 136
   of 68 + 125 = 193.
2. **Tune on calibration only.** Each model tried two prompts on the calibration sample
   (132 frames, 68 birds, 78 bird-free). The box-finding models also tried score thresholds
   0.10 to 0.90 in steps of 0.05. The setting with the best result on its weakest measure was
   written to `choice.json` before the other two samples were opened.
3. **Score once.** The confirmation (96 frames) and November (84 frames) samples were scored
   with the frozen setting: 180 frames, 125 birds, 84 bird-free frames. `contract.json`
   records the hashes of the weights, the sample files and the script.

A box is right when it overlaps a labelled bird at IoU 0.5 or more. A frame counts as bird-free
only when the model gave a readable answer with no box.

Prompts: LLMDet and MM-Grounding-DINO were given `bird` alone, or `bird` among mammal,
insect, person, plant and rock. Both Qwen models were asked for boxes in their own
`bbox_2d` format, once plainly and once with a reminder that many photos show no bird.
Photos went to Qwen at no more than 1536 px. The box-finding models ran at their normal
800 px input, with the attention layers computed a slice at a time to fit the GPU. In a probe
on 6 calibration photos at 480 px, the sliced and the original model gave exactly the same
output. At 800 px the original does not fit the GPU, so it could not be compared there.

## Results

Calibration figures are from tuning. Test figures are the one scoring of the frozen setting.

| Model | Setting chosen | Calibration: birds found | Test: birds found | Test: boxes right | Test: bird-free frames left empty | Small birds found (test) | Seconds per photo |
|---|---|---:|---:|---:|---:|---:|---:|
| Current detector | fixed, 0.25 | 50/68 | 86/125 (69%) | 86/154 (56%) | 37/84 (44%) | 42/74 | 0.04 |
| LLMDet-large | list of classes, 0.60 | 61/68 | 96/125 (77%) | 96/103 (93%) | 83/84 (99%) | 57/74 | 1.0 |
| MM-Grounding-DINO-large | list of classes, 0.50 | 65/68 | 101/125 (81%) | 101/109 (93%) | 78/84 (93%) | 61/74 | 1.0 |
| Qwen3.5-9B | plain prompt | 67/68 | 113/125 (90%) | 113/221 (51%) | 5/84 (6%) | 64/74 | 2.8 |
| Qwen3-VL-8B | reminder prompt | 68/68 | 119/125 (95%) | 119/139 (86%) | 82/84 (98%) | 70/74 | 2.6 |
| **Pass mark** | | | **90%** | **95%** | **95%** | | |

Small means a labelled box below 4% of the image. Qwen3.5-9B gave an unreadable answer on 6
test frames (4 of them bird-free); none of the others did.

By sample (birds found, bird-free frames left empty, boxes right):

| Model | Confirmation | November |
|---|---|---|
| Current detector | 29/43, 27/63, 39% | 57/82, 10/21, 71% |
| LLMDet-large | 33/43, 62/63, 89% | 63/82, 21/21, 95% |
| MM-Grounding-DINO-large | 35/43, 57/63, 83% | 66/82, 21/21, 99% |
| Qwen3.5-9B | 32/43, 4/63, 29% | 81/82, 1/21, 74% |
| Qwen3-VL-8B | 38/43, 62/63, 78% | 81/82, 20/21, 90% |

Qwen3-VL-8B passed all three measures on calibration but not on the test samples. With 68
birds in calibration, a setting can pass there by a few frames.

## Limits

- **The samples favour the current detector on birds found.** Most frames were kept because
  `bird_detect_v1` or RTMDet-tiny reported a bird, so birds both missed are rare in the samples.
  Most label boxes also started from detector boxes.
- **The bird-free frames are hard for the detector by design.** 40 of the 84 bird-free test
  frames were kept because the detector reported a bird there. Its 37 of 84 is therefore not
  its rate on ordinary bird-free photos. The open models were not part of that selection.
- **Frames whose only labelled subjects are not birds are left out**, as in the 16 December
  report. Boxes on other animals were not measured.
- Qwen ran as Q4_K_M quantised weights and the box-finding models in fp16. Full-precision
  weights may score differently.
- The test samples share shooting days with calibration, so they are not fully independent.

Outputs are in `data/open_model_bench` (git-ignored): `contract.json`, `choice.json`,
`report.json` and the predictions for each model.
