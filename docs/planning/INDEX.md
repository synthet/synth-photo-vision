---
type: Documentation Index
title: Planning index
description: Index of proposed model and evidence improvements.
resource: docs/planning/INDEX.md
tags: [docs, planning, index]
timestamp: 2026-09-25T18:00:00Z
okf_version: 0.1
---

# Planning index

Proposals in this folder describe candidate behavior and evaluation work. They are not committed backlog items.

| Document | Description |
|----------|-------------|
| [retraining-campaign.md](retraining-campaign.md) | Field pilot, independent human reviews, evidence export and training gates |
| [bird-eye-retraining-2026-09-27.md](bird-eye-retraining-2026-09-27.md) | Recall-first retraining for both v0 models: data audits, independent holdout, controlled experiments, and release gates |
| [bird-eye-next-actions-2026-10-05.md](bird-eye-next-actions-2026-10-05.md) | Current next actions after photo-path verification and the reviewed-negative manifest |
| [llm-cli-retraining-judges.md](llm-cli-retraining-judges.md) | Backend CLI vision judges for blind label audits, missed-bird/eye review, structured consensus, and candidate quality gates |
| [reference-workflow-improvement-candidates.md](reference-workflow-improvement-candidates.md) | Improvement candidates for evidence contracts, targeted detail inference, uncertainty, calibration, runtime conformance, and diagnostics |
| [eye-location-density.md](eye-location-density.md) | Eye as a 2D density: expected eye sharpness over the focus map, location uncertainty, representation options and the deciding experiment |
| [ssl-landmark-pretraining.md](ssl-landmark-pretraining.md) | Self-supervised (invariant + equivariant) pre-training on our bird crops, top-down eye/head keypoints fine-tuned on CUB + our labels, evaluation vs eye-pose-v0 |
