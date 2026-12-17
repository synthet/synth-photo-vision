# Unattended bird labeling

This is a separate, machine-only producer for the [field pilot](../docs/planning/retraining-campaign.md).
It needs no clicks, reference labels, or human tie-breaks. It writes AI evidence under a fresh
private directory and exits. An abstention ends that item's processing. Never merge panel
outputs into reviewed truth, the historical evaluation sets or an owner-label file.

**Training use.** Since 2026-12-16 the owner allows training on frames where Claude and Codex fully agree, and only
through the [training export](#training-export). Any run with another judge, including Antigravity, is evaluation
only. See the [teacher rules](../docs/guides/TEACHER_PSEUDO_LABELS.md#rules).

## Preview

Run from the vision checkout with Python, Pillow 10.1+, NumPy, Git, Node and a built
`synthet-agent-swarm/agent-orchestrator/dist`. The pilot workstation uses the following commands.

```powershell
$env:PYTHONPATH = "data/campaign_deps;src"
.venv/Scripts/python.exe -m training.ai_judges data/pilot_v2b --limit 290
.venv/Scripts/python.exe -m training.ai_judges data/pilot_v2b --judges claude:acp codex:acp --jev-home D:/Projects/jev-mcp
```

Default swarm root is `D:/Projects/synthet-agent-swarm`. Override with `--swarm`.
Preview uses a synthetic frame and CLI discovery. It skips HTTP providers and Jev.
A preview cannot verify login, quota, ACP image access or model quality. The current
pilot contains 290 training rows, so the default three judges can make 870 judgments.
Provider tool use and billing may vary. There is no dollar cap.

## Authorized batch

Only use the live switch with approval to export these photos and spend the selected
providers' quota. One bounded example for the first three frames follows.

```powershell
.venv/Scripts/python.exe -m training.ai_judges data/pilot_v2b --judges claude codex --start 0 --limit 3 --out data/panel_001 --authorized-export-and-cost
```

Use exactly these two judges for photos meant for training. Adding a third makes the run evaluation only.

- Use two or three distinct families. Claude Code and Codex support `:acp` in place
  of the CLI if the swarm has a matching adapter. Antigravity uses `agy`. The swarm
  enforces its own authentication and permissions. Missing transports produce no vote.
  The installed Claude runner requires API billing, including over ACP.
  Use `--quota-only --judges codex agy` to restrict dispatch to these CLIs and
  strip API-key environment variables. Verify the CLI accounts' billing settings
  independently. Cached credentials and provider billing are outside this switch.
- For direct HTTPS choose `openai` or `anthropic` with `--model openai=MODEL_ID`
  or `--model anthropic=MODEL_ID` and the corresponding OPENAI_API_KEY or
  ANTHROPIC_API_KEY environment variable. Use a vision model supporting strict JSON.
  Direct requests go only to the respective public API host. Never put keys in flags.
  CLI, ACP and API for one family cannot count as independent votes.
- Optional `--jev-home D:/Projects/jev-mcp` runs that checkout's Python environment
  and MCP launcher. A paid jev_noul request receives anonymous normalized reports and
  the proposed pixel label, without pixels or source paths. Support below 0.85,
  malformed replies or failure veto the candidate. Jev cannot supply a missing vote.
- Zero-based start and limit select manifest rows. Include complete burst groups for
  ratings. Partial groups send only the main frame. Each visual judge sees an isolated,
  metadata-free JPEG with a random six-digit header, main frame, and optional peer
  thumbnails. Coordinates exclude header and thumbnails. The printed code checks image
  access, not correct interpretation.

## Contract and failure handling

The swarm's zero-tool swarm_structured input has no image field. The bridge uses the
image-bearing swarmRunRequest in judge mode plus validatePortableSchema, providerSchema
and validateAgainst from the same swarm build. CLI/ACP replies must be plain JSON, alone or
in a single code block, and arrive within four minutes;
direct APIs also get a provider-native schema. Each reply must satisfy the original
schema, pass geometry checks and echo its own visual code. All calls are independent.

A strict majority of configured families must agree on bird count and match all boxes
left to right at pairwise IoU of at least 0.70. Ambiguous majorities abstain. Any
valid bird sighting vetoes an absence. Head boxes need IoU of 0.60. Eye disagreement
or spread over 2% of the bird diagonal yields unknown. Median coordinates map back
to rendition pixels. Burst ratings require all supporting judges within one grade.
A rating is a model preference and cannot establish the owner's keeper choice.

- contract.json records schema, prompt, requested models, batch and manifest digest.
- panel.jsonl records one result per completed frame, accepted votes and typed failures.
  A frame with no valid judge replies abstains. If one judge fails on three frames in a
  row, the run stops to avoid burning quota. After fixing the cause, use the identical
  invocation with `--resume`. The SQLite ledger replays saved successes and failures, so
  those failures stay and the batch continues after them. A call cut off by a
  crash or Ctrl+C is recorded as an `unconfirmed` failure. It still counts toward the
  call limit and is never sent again, because it may have been billed. Never resume a
  run that is still going.
- pseudo.jsonl is written on normal completion. It contains only machine consensus
  with reviewed=false. Positive rows include class-zero normalized yolo_boxes.
  Only the [training export](#training-export) may turn an agreed absence into an empty training label.

## Quotas and reproducibility

Set `--max-calls` to limit total provider attempts including Jev and retries.
The default covers the selected batch with zero retries. `--retries 1` or
`--retries 2` retries only explicit transient or rate-limit failures with backoff.
Every attempt is reserved before dispatch. The original contract and call limit
apply across resumes. A smaller cap can stop midway through a frame, and
a run that reaches its cap cannot be resumed with a larger one.
Use `--claude-cap` for a Claude CLI dollar limit per call. usage.json includes
reported USD and the count of unpriced calls. Raw API token counts are retained
where returned. There is no cross-provider spending guarantee.

## Historical validation

The `--benchmark` switch allows a separate run on field_eye_v1,
field_eye_confirm_v1 or field_eye_calib_v1 with its own explicit photo and quota
authorization. It suppresses pseudo.jsonl. The judges receive only images and
the task. Score a completed benchmark locally with
`python -m training.benchmark_judges data/field_eye_confirm_v1 data/benchmark_run`.
This uses the historical bird-only exclusions, IoU 0.5, and side-independent
eye matching within 5% of the bird diagonal. Abstentions remain in recall.

### Training export

`training/machine_training.py` packages a completed `--judges claude codex` run as detector and pose targets.
It refuses any other set of judges, and the `claude:acp codex:acp` pair from the preview example. Both must agree on
the birds and their boxes, so a disagreement there, a failed call or an "uncertain" reply leaves the frame out.
If they disagree only about an eye, the frame is exported with that eye masked as unknown.
Frames both judges call bird-free become negatives with an empty label file.
The export rechecks the manifest, protected dates, saved replies, vote geometry and consensus.
Before training on an export, have a person check a random sample of its frames without seeing the AI answer.
The fresh output contains detector labels and a separate six-point
partial_pose.jsonl with image-pixel targets and annotation_known masks.
Unknown and unresolved points are masked. Hidden points supervise absence.
Never pass these targets through a stock pose trainer that drops the mask.
Keep any machine packet out of human evaluation.

Test locally with `python -m pytest tests/test_ai_judges.py`. Tests use synthetic
frames and mocked provider replies. Integration tests require the adjacent built swarm.

Design reference from LLM Wiki, **candidate** Agentic Llm Judges Design, claim
`e938347e-0ef0-47e8-9f88-3c51a650a576`, source revision
`cd83245c-5e09-4938-b927-4491fc8f16c2`, evidence
`9c12b379-de69-43d1-ade7-c5e7cddad344`, line 4. See also the
[localization judge design](../docs/planning/llm-cli-retraining-judges.md).
