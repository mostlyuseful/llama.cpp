---
id: mmproj.flash-attn-off
title: Support explicit Flash Attention off for projector borrowing
status: active
priority: p2
domain: mmproj
slice: mtmd
depends_on: []
tags:
  - moe-cache
context_files:
  - IMPLEMENTATION-PLAN.md
  - EXPERIMENT.md
---

# Support explicit Flash Attention off for projector borrowing

## Goal

Admit and execute the actual non-FA image graph, not an FA-sized approximation. The original q8_0 V cache requires FA independently of borrowing.

## Acceptance Criteria

- [ ] Use a compatible V-cache type for both borrowed and resident runs. With explicit --flash-attn off, compare image embeddings and deterministic outputs against the resident non-FA projector.
- [ ] Exercise a large image and an over-budget graph. Verify correct admission or a recoverable refusal, cache restoration, and subsequent text inference. Keep rejecting FA off with q8_0 V rather than silently changing the KV type.

## Context

Requested after reviewing the compatibility restrictions in `tools/server/server-context.cpp`. This follow-up does not block the original tested configuration.

## Out of Scope

FA auto resolution and enabling quantized V caches without FA.

## Notes

Verify the real server path at N_PARALLEL=1 and 2, holding the other lease settings fixed. Stop environment-dependent tests on CPU/GPU contention and ask the user to clear it.
