# Experiment: Dynamic mmproj GPU Offloading via MoE Cache Borrowing

## Objective

Implement experimental on-demand GPU residency for the multimodal projector (`mmproj`) by temporarily borrowing VRAM from the MoE expert cache. Maximize expert cache capacity during text-only inference without permanently reserving VRAM for multimodal processing.

Target configuration:

```bash
--gpu-layers all --cpu-moe --moe-cache-mib 7800
--moe-cache-cpu-share 0 --load-mode none
--lazy-mode auto --fit off
```

## Implementation

Introduce an opt-in flag, provisionally named `--mmproj-moe-borrow`.

- Keep mmproj weights in host memory while idle.
- Upon receiving a multimodal request, determine the required GPU memory, including projector weights, input tensors, activations, compute buffers, embeddings and allocation overhead.
- Temporarily shrink the MoE cache by the required amount, accounting for already available VRAM. Release actual GPU allocations rather than merely invalidating cache entries.
- Evict experts according to the existing eviction policy wherever possible. Avoid copying evicted weights back to RAM if valid host copies already exist.
- Upload mmproj, perform multimodal encoding, and release its GPU allocations as soon as possible.
- Restore the original MoE cache capacity and repopulate evicted experts naturally through subsequent inference.
- Preserve LLM weights, KV caches, active sequences and existing inference state throughout.
- Ensure exception-safe restoration, including allocation failures, request cancellation and encoding errors.

For the initial implementation, prioritize correctness over concurrency: synchronize affected GPU work before modifying cache allocations. Determine whether text generation can safely continue using the reduced cache during image encoding. Avoid unnecessary global synchronization.

If the required allocation exceeds reclaimable MoE memory plus available VRAM, fail gracefully or use an explicitly configured CPU fallback. Never silently change inference placement or leave the cache in a partially resized state.

## Test cases

| Scenario | Expected behavior |
|---|---|
| Text-only inference | No mmproj GPU allocation or measurable regression |
| Single image request | Cache shrinks and subsequently returns to full capacity |
| Repeated image requests | No cumulative memory loss or allocation fragmentation |
| Multiple images / high resolution | Account for variable peak memory requirements |
| Parallel text streams during swapping | No corruption, crashes, lost sequences or deadlocks |
| Concurrent multimodal requests | Safe arbitration without overlapping incompatible allocations |
| Fully populated expert cache | Correct eviction and subsequent cache repopulation |
| Projector fits, but projector + image-processing buffers exceed available memory | Graceful fallback or recoverable error |
| Projector alone exceeds available pool | Graceful fallback or recoverable error |
| Cancellation during upload or encoding | Full cleanup and cache restoration |
| Forced allocation failure | Successful rollback; subsequent inference remains functional |
| Extended mixed workload | Stable memory usage and inference correctness |

Compare image embeddings and deterministic inference outputs against conventional GPU-resident mmproj execution, allowing for normal numerical tolerances.

## Measurements

Compare against permanently GPU-resident mmproj with a reduced MoE cache, CPU-only mmproj with a full cache, and text-only inference with a full cache.

Record:

- **VRAM:** allocated and peak memory per phase, reclaimed memory, fragmentation and restored cache capacity.
- **Swap latency:** synchronization, cache eviction/resizing, mmproj upload, encoding, release and cache restoration.
- **PCIe traffic:** host-to-device and device-to-host transfer volumes, including subsequent expert cache refills.
- **MoE cache behavior:** evictions, hit/miss rates, refill volume and time required to recover steady-state performance.
- **Inference performance:** prompt processing, time to first token, generation throughput and end-to-end multimodal latency.
- **Concurrency impact:** per-stream stalls, aggregate throughput, inter-token latency (p50/p95/p99) and request queueing.
- **Host memory:** RAM usage, pinned memory and transient allocation peaks.

Measure cold-cache, warm-cache and sustained mixed workloads separately.

## Acceptance criteria

- Full configured expert cache capacity is available whenever mmproj is idle.
- No persistent mmproj GPU allocations outside multimodal encoding, except embeddings still required for inference.
- No unnecessary KV cache or LLM weight transfers.
- No correctness regressions, memory leaks, deadlocks or unrecoverable OOM conditions.
- Negligible overhead when the feature is enabled but unused.
- Quantified trade-off between increased expert cache capacity, swapping overhead and concurrent inference disruption.

Inspect the existing cache allocator, scheduler and multimodal lifecycle before implementation. Prefer localized changes and reuse existing synchronization and eviction mechanisms. Document backend-specific limitations and whether the cache supports partial physical deallocation or requires reconstruction.

Deliver the implementation, reproducible benchmark commands, test results and a breakdown of swapping overhead.

## Cache-borrowing invariants

The following invariants must hold across all execution paths, including concurrent inference, cancellation, allocation failure and rollback.

### 1. Memory accounting

Define, per GPU:

- `C₀`: original physically allocated, reclaimable MoE cache capacity.
- `C(t)`: currently allocated reclaimable MoE cache capacity.
- `C_min`: minimum cache capacity required for correct inference.
- `H`: safely usable non-cache VRAM headroom, excluding reservations for other workloads and a safety margin.
- `M(t)`: total GPU memory charged to the mmproj lease, including weights, input tensors, activations, compute buffers, output embeddings and allocator overhead.
- `P`: estimated peak memory requirement of the multimodal operation.

At all times:

```text
C_min ≤ C(t) ≤ C₀
C(t) + M(t) ≤ C₀ + H
```

Admission requires:

```text
R_required = max(0, P - H)
R_available = C₀ - C_min

R_required ≤ R_available
```

Round reclamation upwards to the allocator's actual allocation granularity.

Only physically released, reusable GPU memory counts as reclaimed. Invalidating expert cache entries without releasing their backing allocations does not constitute reclamation.

Peak memory estimates are admission checks, not guarantees. Unexpected allocation requirements must trigger controlled additional reclamation or rollback.

### 2. Expert residency and integrity

- Every valid cache entry references an allocated, initialized GPU memory region containing the correct expert weights.
- No two incompatible cache entries may reference overlapping memory.
- An expert cannot be evicted while referenced by queued or executing GPU operations.
- Invalidate affected cache mappings before releasing their backing memory.
- Publish new mappings only after expert uploads have completed.
- Host-resident expert weights remain authoritative and unchanged.
- Unaffected cache entries should retain residency whenever supported by the allocator.

### 3. Borrowing ownership

- Every borrowed allocation belongs to an identifiable lease.
- The same memory cannot be committed to both the MoE cache and mmproj simultaneously.
- Initially, permit at most one active borrowing lease per GPU.
- Cache resizing and lease transitions must be serialized.
- Ordinary expert replacement may continue within the reduced cache, provided synchronization guarantees are maintained.
- Cache growth during an active lease is prohibited unless explicitly coordinated by the lease manager.

### 4. Concurrent inference

- Existing sequences, KV caches, model weights and sampler state must remain valid throughout borrowing.
- Text inference may continue only when its required experts and execution buffers can be safely accommodated.
- If insufficient cache capacity remains, affected streams must stall rather than access invalid memory or trigger uncontrolled allocations.
- Preserve `--moe-cache-cpu-share 0` semantics. Cache borrowing must not silently introduce CPU expert computation.
- `C_min = 0` is permissible only if a separately reserved GPU staging mechanism guarantees expert execution.
- Synchronization must account for asynchronous GPU operations, not merely host-side thread completion.
- No lock may be held while waiting for an operation that requires the same lock to complete.

### 5. Transactional lifecycle

Enforce the following state transitions:

```text
IDLE
  → RECLAIMING
  → BORROWED
  → ENCODING
  → RELEASING
  → RESTORING
  → IDLE
```

Any failure after reclamation begins must enter cleanup and restoration.

Each transition must establish its required postconditions before proceeding. No inference operation may observe partially updated cache mappings or allocator state.

Cleanup must be idempotent and safe under cancellation.

### 6. Restoration

A successful lease termination requires:

```text
C(t) = C₀
active_borrowing_leases = 0
mmproj_transient_gpu_allocations = 0
```

Output embeddings must either be consumed, transferred to host memory, or accommodated within independently reserved GPU memory before full cache restoration.

Restoration means restoring **physical cache capacity**, not necessarily its previous contents. Evicted experts may be repopulated lazily.

The configured cache size must remain unchanged throughout the operation.

If restoration fails, enter an explicit degraded/error state. Never report successful restoration or silently continue with inconsistent capacity accounting.

### 7. Oversized requests and failure isolation

If the projector or its complete encoding workload cannot fit within the reclaimable budget:

- Reject the request or invoke explicitly configured CPU mmproj fallback.
- Do not evict protected allocations, including LLM weights and KV caches.
- Do not exceed the established memory budget.
- Restore the original cache capacity before accepting another borrowing lease.

An unsuccessful multimodal request must not invalidate unrelated inference sessions.

### 8. Observability and verification

Assert invariants at every lease transition in debug builds. Log:

- Lease identifier and state.
- Configured, allocated, occupied, pinned and reclaimable cache capacity.
- Estimated versus actual peak mmproj allocation.
- Bytes requested, reclaimed, borrowed and restored.
- Number of evicted experts and subsequent refill bytes.
- Synchronization duration and per-stream stall duration.
- Restoration status and invariant violations.

Distinguish physical allocation size from logical cache capacity and occupancy in all measurements.

**Primary correctness principle:** VRAM ownership may change dynamically; tensor validity, inference correctness and memory accounting must never become ambiguous.
