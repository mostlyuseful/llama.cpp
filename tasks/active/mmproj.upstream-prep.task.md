---
id: mmproj.upstream-prep
title: Prepare the borrowing change for upstream review locally
status: active
priority: p2
domain: mmproj
slice: integration
depends_on: []
tags:
  - moe-cache
context_files:
  - IMPLEMENTATION-PLAN.md
  - EXPERIMENT.md
---

# Prepare the borrowing change for upstream review locally

## Goal

Determine whether the feature can be reviewed against upstream independently of this fork. Review the local changes beginning at 09e321290, not the entire divergent master branch.

## Acceptance criteria

- [ ] Identify the intended upstream base, applicable contribution guidelines, existing discussions or overlapping work, and prerequisites such as the expert cache and model support. Record any missing dependency before proposing a patch.
- [ ] Outline the smallest reviewable patch series and verify its diff excludes local task records, machine paths, benchmark artifacts and unrelated work. Assess public API/ABI changes and behavior with borrowing disabled and on unsupported backends.
- [ ] Prepare a private review checklist/evidence summary: build and test commands, failure/cancellation coverage, performance versus resident, limitations and any checks still blocked. Report ready or blocked with reasons; upstream acceptance is not a completion criterion.

## Out of scope

No push this session, no public issue/comment, and no MR/PR creation. Do not rebase or rewrite the user's working branch as part of recording this task.

## Context

Requested as a follow-up to the production-readiness review. The checks above are necessary evidence for this task, not authorization to execute or publish changes.
