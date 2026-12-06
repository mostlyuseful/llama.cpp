#pragma once

#include "ggml-backend.h"

#include <algorithm>
#include <climits>
#include <vector>

// A projection of one device's bank allocation, with no live tensor bindings.
// Each entry is either a fixed tensor or a contiguous bank with slots on its last axis.
struct llama_moe_cache_layout {
    struct bank {
        ggml_tensor tensor;
        int group;
        int axis;
    };
    std::vector<bank> banks;
    std::vector<int32_t> slots;

    size_t measure(ggml_backend_buffer_type_t buft, const std::vector<int32_t> & target) const {
        std::vector<ggml_tensor> copies;
        std::vector<ggml_tensor *> ptrs;
        copies.reserve(banks.size());
        ptrs.reserve(banks.size());
        for (const auto & b : banks) {
            auto & t = copies.emplace_back(b.tensor);
            t.data = nullptr;
            t.buffer = nullptr;
            t.extra = nullptr;
            GGML_ASSERT(!t.view_src && ggml_is_contiguous(&t));
            if (b.group >= 0) {
                // Keep the guard and zero slots after the usable slots.
                t.ne[b.axis] -= slots[b.group] - target[b.group];
                for (int i = b.axis + 1; i < GGML_MAX_DIMS; ++i) {
                    t.nb[i] = t.nb[i - 1]*t.ne[i - 1];
                }
            }
            ptrs.push_back(&t);
        }
        GGML_ASSERT(ptrs.size() <= INT_MAX);
        return ggml_backend_buft_get_alloc_size_n(buft, ptrs.data(), (int) ptrs.size());
    }

    // Find a realizable allocation at or below the physical byte limit. Inactive groups stay inactive.
    bool fit(ggml_backend_buffer_type_t buft, size_t allocated, size_t required, int32_t floor,
             std::vector<int32_t> & target, size_t & expected) const {
        if (slots.empty() || required > allocated || floor <= 0 || measure(buft, slots) != allocated) {
            return false;
        }
        if (!required) {
            expected = allocated;
            target = slots;
            return true;
        }
        auto trial = slots;
        auto bytes_after = [&](int32_t drop) {
            for (size_t i = 0; i < slots.size(); ++i) {
                trial[i] = std::min(slots[i], std::max(floor, slots[i] - drop));
            }
            return measure(buft, trial);
        };
        const size_t limit = allocated - required;
        int32_t lo = 0, hi = *std::max_element(slots.begin(), slots.end());
        if (bytes_after(hi) > limit) {
            return false;
        }
        while (lo < hi) {
            const int32_t mid = lo + (hi - lo)/2;
            if (bytes_after(mid) > limit) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        expected = bytes_after(lo);
        target = trial;
        return true;
    }
};
