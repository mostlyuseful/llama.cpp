---
id: mmproj.no-draft-spec
title: Allow no-draft speculative decoding with projector borrowing
status: active
priority: p2
domain: mmproj
slice: server
depends_on: []
tags:
  - moe-cache
context_files:
  - IMPLEMENTATION-PLAN.md
  - EXPERIMENT.md
---

# Allow no-draft speculative decoding with projector borrowing

## Goal

Replace the blanket speculation rejection only for methods verified to need no separate draft model or context.

## Acceptance Criteria

- [ ] Identify eligible methods from the implementation, not just CLI names. Exercise at least one actual no-draft n-gram method; confirm speculation is active rather than silently disabled.
- [ ] On the same sequence, run text, process an image through the lease, and resume text. Check deterministic output against the conventional projector with the same speculative method, sequence continuity and physical cache restoration. Continue rejecting draft-backed or unverified combinations.

## Context

Requested after reviewing the compatibility restrictions in `tools/server/server-context.cpp`. This follow-up does not block the original tested configuration.

## Out of Scope

GPU draft models, MTP and blanket enablement of speculative methods.

## Notes

Verify the real server path at N_PARALLEL=1 and 2, holding the other lease settings fixed. Stop environment-dependent tests on CPU/GPU contention and ask the user to clear it.
