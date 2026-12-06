#pragma once

#include "../ggml/src/ggml-backend-impl.h"

#include <cstdio>

// Used only in single-owner, model-backed probes. Intercept one buffer allocation
// on this device without creating VRAM pressure or adding production fault switches.
class moe_lease_fail_alloc {
    ggml_backend_buffer_type_t buft;
    decltype(buft->iface.alloc_buffer) original;
    size_t minimum;
    unsigned skip;
    inline static moe_lease_fail_alloc * active = nullptr;

    static ggml_backend_buffer_t allocate(ggml_backend_buffer_type_t buft, size_t bytes) {
        auto & f = *active;
        if (!f.failed && bytes >= f.minimum) {
            if (!f.skip) {
                f.failed = bytes;
                std::fprintf(stderr, "injected device buffer allocation failure: %zu bytes\n", bytes);
                return nullptr;
            }
            --f.skip;
        }
        return f.original(buft, bytes);
    }

public:
    size_t failed = 0;
    moe_lease_fail_alloc(ggml_backend_dev_t dev, size_t minimum, unsigned skip = 0) :
        buft(ggml_backend_dev_buffer_type(dev)), original(buft->iface.alloc_buffer), minimum(minimum), skip(skip) {
        GGML_ASSERT(!active);
        active = this;
        buft->iface.alloc_buffer = allocate;
    }
    ~moe_lease_fail_alloc() {
        buft->iface.alloc_buffer = original;
        active = nullptr;
    }
    moe_lease_fail_alloc(const moe_lease_fail_alloc &) = delete;
    moe_lease_fail_alloc & operator=(const moe_lease_fail_alloc &) = delete;
};
