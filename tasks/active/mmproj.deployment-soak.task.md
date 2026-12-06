---
id: mmproj.deployment-soak
title: Run a deployment-shaped borrowing soak
status: active
priority: p1
domain: mmproj
slice: validation
depends_on: []
tags:
  - moe-cache
context_files:
  - IMPLEMENTATION-PLAN.md
  - EXPERIMENT.md
---

# Run a deployment-shaped borrowing soak

## Goal

The six-cycle mix restored all banks, but it does not establish hour-scale stability. This task supplies evidence for the unattended deployment decision; a measured no-go is a valid result.

## Acceptance criteria

- [ ] Before running, agree the bounded duration/resource window, representative prompt lengths, routing diversity, image frequency and largest admitted shapes, and acceptable stalls/errors. Use synthetic or approved sanitized inputs.
- [ ] Exercise the target Qwen server at N_PARALLEL=1 and 2, including text-heavy periods, multi-image bursts and disconnects. Compare with resident projection at the known-fitting 7168 MiB cache. Check for CPU/GPU contention before and during tests; stop and ask the user to clear interfering workloads rather than killing them or tuning around them.
- [ ] Record request counts/errors, lease restores, cycle-end VRAM and RSS trends, image latency and per-stream gap distributions against the agreed limits. Distinguish sampled peaks from hard bounds; report invalid samples, reproduction commands and a rollout recommendation.

## Context

Requested as a follow-up to the production-readiness review. The checks above are necessary evidence for this task, not authorization to execute or publish changes.
