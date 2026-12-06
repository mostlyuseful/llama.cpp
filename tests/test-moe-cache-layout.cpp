#include "../src/llama-moe-cache-layout.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

// Model the allocator inputs, not just expert payload bytes: views are free,
// quantized banks and per-slot scales have guard rows, and scalar scales stay fixed.
static size_t allocate(int32_t slots, llama_moe_cache_layout * layout) {
    ggml_context_ptr ctx(ggml_init({ 4*ggml_tensor_overhead(), nullptr, true }));
    auto * weights = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q8_0, 96, 7, slots + 1);
    auto * scales = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 7, slots + 1);
    auto * scalar = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
    ggml_view_3d(ctx.get(), weights, 96, 7, slots, weights->nb[1], weights->nb[2], 0);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
    GGML_ASSERT(buf);
    if (layout) {
        layout->banks = { { *weights, 0, 2 }, { *scales, 0, 1 }, { *scalar, -1, -1 } };
        layout->slots = { slots };
    }
    return ggml_backend_buffer_get_size(buf.get());
}

int main() {
    llama_moe_cache_layout layout;
    const size_t full = allocate(16, &layout);
    const size_t minimum = allocate(4, nullptr);
    const auto buft = ggml_backend_cpu_buffer_type();
    size_t expected = 0;
    std::vector<int32_t> target;
    GGML_ASSERT(layout.fit(buft, full, 0, 4, target, expected) && expected == full && target[0] == 16);
    GGML_ASSERT(layout.fit(buft, full, 1, 4, target, expected) && target[0] == 15);
    GGML_ASSERT(expected == allocate(target[0], nullptr));
    GGML_ASSERT(layout.fit(buft, full, full - minimum, 4, target, expected) && expected == minimum && target[0] == 4);
    GGML_ASSERT(!layout.fit(buft, full, full - minimum + 1, 4, target, expected));
    GGML_ASSERT(!layout.fit(buft, full, SIZE_MAX, 4, target, expected));
    GGML_ASSERT(!layout.fit(buft, full - 1, 0, 4, target, expected));
    return 0;
}
