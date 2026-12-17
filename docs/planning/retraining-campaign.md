---
type: Plan
title: Field retraining campaign
description: Human review, evidence export and model comparison protocol for the field pilot.
resource: docs/planning/retraining-campaign.md
tags: [training, evaluation, field-labels]
timestamp: 2026-12-15T00:00:00Z
okf_version: 0.1
---

# Field retraining campaign

## Decision record

Keep bird_detect_v1 and eye_pose_v0 with 25% padded crops, detector threshold 0.25
and consumer eye floor 0.8. The [November benchmark](../reports/eye-model-benchmark-2026-11-03.md)
found a 0.03 advantage for 15-part pose with a paired interval spanning zero.
The engine's later spec 08 shadow result (#780) removed 12% of false-eye regions
and lost 2.6% of confirmed birds. Agreement remains a comparator. The engine's
#739 trained keeper ranker scored 37.1% top-1 against 40.7% for score_general.

The rejected D1 run used 48 field boxes and 96 negatives. Its saved confirmation
predictions lose 11 previously matched birds at legacy IoU 0.3. At IoU 0.5,
small-bird recall falls from 21/34 to 13/34 and false-eye frames fall from
27/63 to 8/63. Frame rates and fleet region rates have different denominators.
The report evaluated last.pt. The copied candidate matches best.pt, selected
on CUB. Keep both for diagnosis only.

On 2026-12-16 the owner allowed AI labels for training when Claude and Codex fully agree.
The [judge guide](../../training/AI_JUDGES.md#training-export) describes the export and its limits.
Human review below still supplies every evaluation label, a blind check of the agreed frames
and the frames where the judges disagree.

## Human review

Run from the checkout. The label server needs only Python. Use an available
loopback port and follow its printed URL.

```powershell
.venv/Scripts/python.exe -m training.label_eyes.serve data/pilot_v2b --port 0
```

The accepted draw folder is pilot_v2b. Exclude the earlier incomplete pilot_v2
from all input lists. These overlapping draws must never be combined.
The training-only NEF pilot includes 200 singles and 30 three-image sequences
from 167 dates. A two-second EXIF window suggests a burst, but a reviewer must
confirm the same subject. No detector or species filter was applied. D90
accounts for 159/290 frames. This pilot measures labeling feasibility.

- Draw every bird with B. Use J for each resolvable head. Use I to give the same
  subject a consistent ID within the burst. Enter anatomical left then right.
  Mark uncertain sides unknown. Never invent a second eye. C toggles closed
  on visible eyes. For different states between sides, toggle the first before
  marking the second. Check tiny subjects against originals using the private
  manifest source_path. X confirms no bird. E excludes an unjudgeable frame.
- Click thumbnails to compare burst frames. Give eye sharpness and keeper
  preference independent 1–5 ratings with 5 best. Equal scores tie. Use unknown
  for incomparable frames and unusable for unusable images. Enter saves.
- Run the same command with --second-review for an independent reviewer.
  Review 20 singles and three entire bursts. Reviewers save to separate files.
  For each disagreement write a private adjudication.jsonl row such as
  `{"image_id":"p0001","choice":"second","reason":"Original confirms bird"}`.
  Choose primary or second after inspecting both. Correct the chosen review
  in the UI first if neither is accurate. Repeat adjudication after corrections.

## Private commands

Use the project dev dependencies. On the pilot workstation the isolated packages
are under data/campaign_deps. Use a fresh output folder on every export.

```powershell
$env:PYTHONPATH = "data/campaign_deps;src"
$promotion = "../synth-photo-engine/.agent/scratch/bird_v1_promotion/validation/cohort.csv"
.venv/Scripts/python.exe -m training.audit_campaign data/pilot_v2b --promotion $promotion --require-reviewed
.venv/Scripts/python.exe -m training.campaign_evidence data/pilot_v2b data/pilot_evidence_v2 --promotion $promotion
.venv/Scripts/python.exe -m training.campaign_compare data/field_eye_confirm_v1 data/eye_benchmark/d1_confirm_base data/eye_benchmark/d1_confirm_cand
```

The evidence export emits train.jsonl, field.jsonl for the [field evaluator](../../training/FIELD_EVALUATION.md)
and focus.jsonl with separate ratings and noise-corrected eye/head ratios.
The pilot has no field evaluation rows. Missing focus measurements stay absent.
These human-box measurements are diagnostic. Replay with predicted crops before
claiming downstream utility. campaign_compare uses greedy crop-path matching
with 2,000 paired day resamples. Add --iou 0.3 for historical matching.
Its recall guard alone cannot qualify any model for deployment.

## Scale and run contract

After human QA inventory unused dates before freezing the larger collection.
Target 1,800 small, 1,200 medium/large, 1,000 difficult, 1,200 hard negatives,
800 random backgrounds and 600 rated bursts. Keep an independent random sample
and a separate challenge sample. Include shots missed by both detectors.
Assign connected dates, sessions, bursts and derivative families together
to 65/15/20 train/calibration/test. Keep all pilot dates training-only.
Record duplicate_family and group_id during curation. Audit supplied families
and exact hashes. Near-duplicate discovery and verifying complete boxes require
separate review. Keep historical samples and the promotion cohort protected.

For an adjudicated full campaign export, run
`python -m training.campaign_detector data/full_evidence data/a1 --promotion $promotion`.
A1 samples 1,000 CUB training images, 700 distinct field positives and 300
reviewed negatives, cycling through groups. Validation uses field calibration.
Never pass the pilot directly to the legacy detector builder.

| Track | Controlled changes | Advancement criteria |
|---|---|---|
| A | Frozen v1, then 640 px A1, harder positives A2, training-only mined negatives A3 | Reduce false-eye regions by a third, lose under 2% of matched birds, lose at most two points of small recall and PCK@5% |
| B | Compare human and detector crops, test 960 px, corrected six-point CUB, then reviewed field pose and crop jitter. Compare frozen 15-part pose | Reduce small-bird misses by 25% and visible-eye misses by 20%, eye precision at least 95%, no worse hidden or negative false eyes |
| C | Freeze localization. Compare current focus and score_general with relative focus, then a paired logistic model, then a learned head only if justified | Five points improvement separately in sharpness pair accuracy and keeper top-1 with positive paired lower confidence bounds |

Before partial pose training, verify the known mask through augmentation, assignment
and both losses. Keep [teacher proposals](../reports/eye-pose-t-series-pilot-audit-2026-09-28.md)
out of supervised data. Evaluate ranking offline in the engine with chance,
missing-data coverage, equal stack weights and held-out shoots.

Budget four detector runs, three pose runs and one focus pilot, two smoke epochs
then up to 30 epochs each, 24 GPU hours total, 50 GB and one mechanical retry.
Before launching, freeze the exact commands, thresholds, GPU memory ceiling,
input and evaluator hashes, seed and run-specific log paths. Record checkpoint
hashes and paired metrics. Stop on leakage or invalid labels. Use field IoU 0.5,
PCK at 2% and 5%, hidden errors, size slices, throughput, VRAM and median/p95
latency. Review cost above 1.5 times baseline. Lock one candidate per track
before testing. Leave inconclusive results unpromoted. Roll back by retaining
the original weight paths. No published weights or public output fields change.
