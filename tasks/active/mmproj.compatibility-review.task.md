---
id: mmproj.compatibility-review
title: Review deferred projector borrowing compatibility before implementation
status: active
priority: p2
domain: mmproj
slice: design
depends_on: []
tags:
  - moe-cache
  - review-only
context_files:
  - IMPLEMENTATION-PLAN.md
  - EXPERIMENT.md
---

# Review deferred projector borrowing compatibility before implementation

## Goal

Produce a decision record, not code. Assess each of the following independently before any implementation is proposed.

## Acceptance Criteria

- [ ] Cover fitting (persistent placement versus transient admission); nonzero CPU expert share (slot maps, zero slots and routing state); additional backends (capture invalidation, physical reclamation and parity); and multiple GPUs (device ownership, per-device budgets, synchronization and rollback across partial failure).
- [ ] For each topic record current guards, open design questions, smallest discriminating test, required hardware, and a recommendation: pursue, defer or reject. Mark untested claims explicitly. Return the review for user decision; create implementation work only for separately approved topics.

## Context

Requested after reviewing the compatibility restrictions in `tools/server/server-context.cpp`. This follow-up does not block the original tested configuration.

## Out of Scope

No guard removal, backend port, multi-GPU implementation, or hardware trial is authorized by this review task.

## Notes

The task is active for review only. The review does not itself approve implementation.
