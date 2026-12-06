// Real-model GPU parity probe. See scripts/mmproj-borrow-control.sh, MODE=image-lease.
#include "moe-lease-fail-alloc.h"
#include "arg.h"
#include "common.h"
#include "../src/llama-ext.h"
#include "mtmd-helper.h"

#include <cmath>
#include <cstdio>
#include <cstring>

int main(int argc, char ** argv) {
    common_init();
    common_params p;
    if (!common_params_parse(argc, argv, p, LLAMA_EXAMPLE_SERVER)) {
        return 2;
    }
    p.mmproj_moe_borrow = true;
    llama_backend_init();
    auto init = common_init_from_params(p);
    auto * ctx = init->context();
    auto * model = init->model();
    GGML_ASSERT(ctx && model);
    auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    GGML_ASSERT(dev);
    auto mp = mtmd_context_params_default();
    mp.use_gpu = false;
    mp.warmup = false;
    mp.n_threads = p.cpuparams.n_threads;
    mp.flash_attn_type = p.flash_attn_type;
    mp.image_min_tokens = p.image_min_tokens;
    mp.prepare_vision_lease = true;
    mtmd::context_ptr host(mtmd_init_from_file(p.mmproj.path.c_str(), model, mp));
    GGML_ASSERT(host);
    auto res = mtmd_helper_bitmap_init_from_file(host.get(), "tools/mtmd/test-1.jpeg", false, mtmd_helper_init_opt_default());
    mtmd::bitmap_ptr bmp(res.bitmap);
    GGML_ASSERT(bmp && !res.video_ctx);
    const mtmd_bitmap * images[] = {bmp.get()};
    const char * marker = mtmd_default_marker();
    mtmd_input_text text{ marker, std::strlen(marker), false, true };
    mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
    GGML_ASSERT(mtmd_tokenize(host.get(), chunks.get(), &text, images, 1) == 0);
    const mtmd_input_chunk * image = nullptr;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
        auto * c = mtmd_input_chunks_get(chunks.get(), i);
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            GGML_ASSERT(!image);
            image = c;
        }
    }
    GGML_ASSERT(image);
    mtmd::batch_ptr batch(mtmd_batch_init(host.get()));
    GGML_ASSERT(mtmd_batch_add_chunk(batch.get(), image) == 0);
    mp.prepare_vision_lease = false;
    mp.use_gpu = true;
    mp.device = dev;
    struct trial {
        const char * path;
        const llama_model * model;
        mtmd_context_params params;
        const mtmd_input_chunk * image;
        mtmd_batch * batch;
        size_t n;
        int phase;
        std::vector<float> reference;
    } t{p.mmproj.path.c_str(), model, mp, image, batch.get(),
        mtmd_input_chunk_get_n_tokens(image)*(size_t)llama_model_n_embd_inp(model), 0, {}};
    // Give the conventional encoder room with the same cache shrink. Its weights and graph are loaded normally.
    auto cb = [](ggml_backend_dev_t dev, size_t reclaimed, void * opaque) {
        auto & t = *static_cast<trial *>(opaque);
        if (t.phase == 0) {
            mtmd::context_ptr conventional(mtmd_init_from_file(t.path, t.model, t.params));
            GGML_ASSERT(conventional);
            mtmd::batch_ptr b(mtmd_batch_init(conventional.get()));
            GGML_ASSERT(mtmd_batch_add_chunk(b.get(), t.image) == 0 && mtmd_batch_encode(b.get()) == 0);
            auto * rows = mtmd_batch_get_output_embd(b.get(), t.image);
            GGML_ASSERT(rows);
            t.reference.assign(rows, rows + t.n);
            return true;
        }
        if (t.phase == 4 || t.phase == 5) {
            // The first large allocation is the weight buffer, the second is the scheduler graph.
            moe_lease_fail_alloc fail(dev, size_t(64) << 20, t.phase == 5 ? 1 : 0);
            const int rc = mtmd_batch_encode_transient(t.batch, dev, reclaimed);
            GGML_ASSERT(fail.failed && rc != 0);
            return false;
        }
        // On this fixture 1400 MiB fits the weights and backend margin but not the image graph.
        const size_t budget = t.phase == 2 ? size_t(1400) << 20 : reclaimed;
        return mtmd_batch_encode_transient(t.batch, dev, budget) == 0;
    };
    for (; t.phase < 7; ++t.phase) {
        const bool ok = llama_with_moe_cache_lease(ctx, dev, size_t(3) << 30, cb, &t);
        const bool injected = t.phase == 2 || t.phase == 4 || t.phase == 5;
        GGML_ASSERT(ok == !injected);
        if (t.phase == 0) {
            continue;
        }
        auto * rows = mtmd_batch_get_output_embd(batch.get(), image);
        if (injected) {
            GGML_ASSERT(!rows);
            continue;
        }
        GGML_ASSERT(rows && t.n && t.reference.size() == t.n);
        float max_diff = 0;
        for (size_t j = 0; j < t.n; ++j) {
            GGML_ASSERT(std::isfinite(rows[j]) && std::isfinite(t.reference[j]));
            max_diff = std::max(max_diff, std::abs(rows[j] - t.reference[j]));
        }
        std::fprintf(stderr, "phase=%d rows=%zu floats=%zu max_embedding_diff=%g\n", t.phase,
                mtmd_input_chunk_get_n_tokens(image), t.n, max_diff);
        GGML_ASSERT(max_diff <= 1e-4f);
    }
}
