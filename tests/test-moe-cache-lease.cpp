// Model-backed probe; invoked explicitly with a CUDA MoE model, not in default ctest.
#include "moe-lease-fail-alloc.h"
#include "arg.h"
#include "common.h"
#include "ggml-cpp.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <cstdio>
#include <cmath>

int main(int argc, char ** argv) {
    common_init();
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 2;
    }
    params.mmproj_moe_borrow = true;
    llama_backend_init();
    auto init = common_init_from_params(params);
    auto * ctx = init->context();
    GGML_ASSERT(ctx);
    auto * vocab = llama_model_get_vocab(init->model());
    const auto tokens = common_tokenize(vocab, "The capital of France is", true);
    GGML_ASSERT(tokens.size() >= 2);
    auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    GGML_ASSERT(dev);
    llama_token expected = LLAMA_TOKEN_NULL;
    std::vector<float> reference;
    for (int run = 0; run < 4; ++run) {
        llama_memory_clear(llama_get_memory(ctx), true);
        for (size_t i = 0; i < tokens.size(); ++i) {
            auto tok = tokens[i];
            GGML_ASSERT(llama_decode(ctx, llama_batch_get_one(&tok, 1)) == 0);
            if (run && i == tokens.size() - 2) {
                bool called = false;
                struct probe { bool * called; bool success; } data{ &called, run == 1 };
                auto cb = [](ggml_backend_dev_t dev, size_t reclaimed, void * opaque) {
                    auto & p = *static_cast<probe *>(opaque);
                    GGML_ASSERT(reclaimed >= (size_t(2) << 30));
                    ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), reclaimed));
                    GGML_ASSERT(buf);
                    ggml_backend_buffer_clear(buf.get(), 0x5a);
                    *p.called = true;
                    std::fprintf(stderr, "allocated %zu reclaimed bytes\n", reclaimed);
                    return p.success;
                };
                if (run == 3) {
                    moe_lease_fail_alloc fail(dev, 1);
                    GGML_ASSERT(!llama_with_moe_cache_lease(ctx, dev, size_t(2) << 30, cb, &data));
                    GGML_ASSERT(fail.failed && !called);
                } else {
                    bool result = llama_with_moe_cache_lease(ctx, dev, size_t(2) << 30, cb, &data);
                    GGML_ASSERT(called && result == data.success);
                }
            }
        }
        const float * logits = llama_get_logits_ith(ctx, -1);
        GGML_ASSERT(logits);
        auto next = llama_token(std::max_element(logits, logits + llama_vocab_n_tokens(vocab)) - logits);
        if (!run) {
            expected = next;
            reference.assign(logits, logits + llama_vocab_n_tokens(vocab));
        }
        float max_diff = 0;
        for (size_t j = 0; j < reference.size(); ++j) {
            GGML_ASSERT(std::isfinite(logits[j]));
            max_diff = std::max(max_diff, std::abs(logits[j] - reference[j]));
        }
        std::fprintf(stderr, "run=%d next=%d max_logit_diff=%g\n", run, next, max_diff);
        GGML_ASSERT(next == expected && max_diff < 1e-3f);
    }
    // Fail the first restored group allocation. Even after removing the
    // injected failure, a degraded context must refuse both decode and leases.
    bool called = false;
    auto mark = [](ggml_backend_dev_t, size_t, void * p) { *static_cast<bool *>(p) = true; return true; };
    {
        std::unique_ptr<moe_lease_fail_alloc> fault;
        auto arm = [](ggml_backend_dev_t dev, size_t, void * data) {
            static_cast<std::unique_ptr<moe_lease_fail_alloc> *>(data)->reset(new moe_lease_fail_alloc(dev, 1));
            return true;
        };
        GGML_ASSERT(!llama_with_moe_cache_lease(ctx, dev, size_t(2) << 30, arm, &fault));
        GGML_ASSERT(fault && fault->failed);
    }
    GGML_ASSERT(!llama_with_moe_cache_lease(ctx, dev, 0, mark, &called) && !called);
    auto tok = tokens.back();
    GGML_ASSERT(llama_decode(ctx, llama_batch_get_one(&tok, 1)) < 0);
    std::fprintf(stderr, "degraded context rejected subsequent decode and lease\n");
    return 0;
}
