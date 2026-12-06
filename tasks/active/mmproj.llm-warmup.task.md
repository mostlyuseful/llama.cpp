---
id: mmproj.llm-warmup
title: Allow LLM warmup while keeping the projector lazy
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

# Allow LLM warmup while keeping the projector lazy

## Goal

Let the target LLM run its normal startup warmup with borrowing enabled. Do not warm the idle host projector as a substitute for GPU warmup.

## Acceptance Criteria

- [ ] Start llama-server with borrowing and normal warmup (omit --no-warmup). Verify the LLM warmup ran, the full configured expert capacity is available at readiness, and no projector GPU weights or compute buffers remain allocated.
- [ ] Serve text, then an image, then text again. Verify the image uses a lease, capacity is restored, and the existing --no-warmup path still works.

## Context

Requested after reviewing the compatibility restrictions in `tools/server/server-context.cpp`. This follow-up does not block the original tested configuration.

## Out of Scope

A startup GPU vision warmup or any change to default warmup behavior without borrowing.

## Notes

Verify the real server path at N_PARALLEL=1 and 2, holding the other lease settings fixed. Stop environment-dependent tests on CPU/GPU contention and ask the user to clear it.
