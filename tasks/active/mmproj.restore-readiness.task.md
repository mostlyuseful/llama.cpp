---
id: mmproj.restore-readiness
title: Fail server readiness after unrecoverable cache restoration
status: active
priority: p1
domain: mmproj
slice: server
depends_on: []
tags:
  - moe-cache
context_files:
  - IMPLEMENTATION-PLAN.md
  - EXPERIMENT.md
---

# Fail server readiness after unrecoverable cache restoration

## Goal

The lease already refuses subsequent inference after a failed physical restore. Surface that terminal state to the server's readiness middleware without accessing the inference context from the HTTP thread.

## Acceptance criteria

- [ ] Inject a restore-allocation failure on the real server path. Verify readiness returns HTTP 503 on both health routes and later inference fails promptly.
- [ ] Contrast with a rejected image or recoverable encode failure: readiness stays OK and a subsequent request succeeds.
- [ ] Verify a fresh supervised process serves requests again. Do not silently resize the configured cache or restart unrelated workloads.

## Context

Requested as a follow-up to the production-readiness review. The checks above are necessary evidence for this task, not authorization to execute or publish changes.
