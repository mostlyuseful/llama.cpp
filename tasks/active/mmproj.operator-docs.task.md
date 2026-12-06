---
id: mmproj.operator-docs
title: Document projector borrowing and rollback
status: active
priority: p2
domain: mmproj
slice: docs
depends_on: []
tags:
  - moe-cache
context_files:
  - IMPLEMENTATION-PLAN.md
  - EXPERIMENT.md
---

# Document projector borrowing and rollback

## Goal

Make the operating envelope discoverable from the server CLI and MoE cache documentation, not just the experiment log.

## Acceptance criteria

- [ ] Provide a copyable, tested opt-in invocation and list the supported CUDA/projector and placement settings. Explain the temporary text stall, non-preemptive cancellation and conservative headroom estimates (not a hard CUDA memory cap).
- [ ] Explain which errors affect one request, which require a process restart, and what readiness actually reports in the documented version. Link the readiness task if not yet shipped.
- [ ] Verify the rollback example removes --mmproj-moe-borrow AND sets --moe-cache-mib 7168 for this fixture; do not imply that disabling borrowing alone or using 7168 MiB on arbitrary hardware is sufficient. Link the measured trade-offs and clearly label remaining limits.

## Context

Requested as a follow-up to the production-readiness review. The checks above are necessary evidence for this task, not authorization to execute or publish changes.
