// How fast do the engine's own attention kernels read blocks of 32 cells that lie anywhere in the past? Made-up data.
// Every key head becomes a chat of its own for ggml_flash_attn_ext_rows, so each has its own list of rows.
// Usage: rows_bench [cells...], one new token, 28 layers of Qwen2.5-1.5B (12 query heads on 2 key heads of 128).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

static const int64_t D = 128, H = 12, KV = 2, L = 28, N_DATA = 4, W = 32; // N_DATA different layers of keys and values, used in turns

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!gpu) { fprintf(stderr, "no graphics card\n"); return 1; }
    printf("%s, %s; ms for %d layers, median of 200 after 50, two rounds\n", ggml_backend_name(gpu), ggml_backend_dev_description(ggml_backend_get_device(gpu)), (int) L);
    std::vector<int64_t> sizes;
    for (int i = 1; i < argc; ++i) { sizes.push_back(atoll(argv[i])); }
    if (sizes.empty()) { sizes = { 6144, 30208, 60160, 119808 }; }
    std::mt19937 rng(1);
    for (const ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        for (const int64_t n : sizes) {
            ggml_init_params ip = { 64u << 20, nullptr, true };
            ggml_context * data = ggml_init(ip);
            std::vector<ggml_tensor *> k, v;
            for (int i = 0; i < N_DATA; ++i) { for (auto * x : { &k, &v }) { x->push_back(ggml_new_tensor_3d(data, type, D, KV, n)); } }
            ggml_tensor * q = ggml_new_tensor_3d(data, GGML_TYPE_F32, D, H, 1);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(data, gpu);
            if (!buf) { printf("%s %d: too large for this card\n", ggml_type_name(type), (int) n); ggml_free(data); continue; }
            {
                std::normal_distribution<float> g;
                std::vector<float> f(D*KV*n);
                for (auto & x : f) { x = g(rng); }
                std::vector<char> b(ggml_nbytes(k[0]));
                ggml_quantize_chunk(type, f.data(), b.data(), 0, KV*n, D, nullptr);
                for (int i = 0; i < N_DATA; ++i) { ggml_backend_tensor_set(k[i], b.data(), 0, b.size()); ggml_backend_tensor_set(v[i], b.data(), 0, b.size()); }
                ggml_backend_tensor_set(q, f.data(), 0, D*H*sizeof(float));
            }
            struct config { const char * name; double share; bool rows, report; }; // report: where the attention went, too
            const config configs[] = { { "normal", 1.0, false, false }, { "all as blocks", 1.0, true, false }, { "with report", 1.0, true, true }, { "1/2", 0.5, true, false }, { "1/4", 0.25, true, false }, { "with report", 0.25, true, true }, { "1/8", 0.125, true, false }, { "with report", 0.125, true, true } };
            for (int round = 0; round < 2; ++round) {
                printf("%-4s %6d", ggml_type_name(type), (int) n);
                for (const auto & c : configs) {
                    ggml_context * ctx = ggml_init(ip);
                    const int64_t nl = GGML_PAD((int64_t) (n*c.share), 256);
                    ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, nl, KV);
                    ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, nl, 1, 1, c.rows ? KV : 1);
                    ggml_tensor * shares = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nl/W, KV, L);
                    ggml_cgraph * gf = ggml_new_graph(ctx);
                    for (int i = 0; i < L; ++i) {
                        ggml_tensor * ki = k[i%N_DATA], * vi = v[i%N_DATA], * o;
                        if (c.rows) {
                            ggml_tensor * qs = ggml_reshape_4d(ctx, q, D, 1, H/KV, KV);
                            o = ggml_flash_attn_ext_rows(ctx, qs, ggml_reshape_2d(ctx, ki, D, KV*n), ggml_reshape_2d(ctx, vi, D, KV*n), mask, rows, 1.0f/std::sqrt((float) D), 0.0f, 0.0f);
                            if (c.report) { ggml_flash_attn_ext_set_shares(o, ggml_view_2d(ctx, shares, nl/W, KV, shares->nb[1], i*shares->nb[2])); }
                        } else {
                            o = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), ggml_permute(ctx, ki, 0, 2, 1, 3), ggml_permute(ctx, vi, 0, 2, 1, 3), mask, 1.0f/std::sqrt((float) D), 0.0f, 0.0f);
                        }
                        ggml_prec_set_acc(o, GGML_PREC_F32);
                        ggml_build_forward_expand(gf, o);
                    }
                    if (!ggml_backend_supports_op(gpu, ggml_graph_node(gf, -1))) { printf(" | %s: not supported", c.name); ggml_free(ctx); continue; }
                    ggml_backend_buffer_t cb = ggml_backend_alloc_ctx_tensors(ctx, gpu);
                    GGML_ASSERT(cb);
                    std::vector<ggml_fp16_t> m(ggml_nelements(mask), ggml_fp32_to_fp16(0.0f));
                    ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
                    if (c.rows) {
                        std::vector<int32_t> r(nl*KV), b(n/W);
                        for (int kv = 0; kv < KV; ++kv) {
                            std::iota(b.begin(), b.end(), 0);
                            if (nl < n) { std::shuffle(b.begin(), b.end(), rng); std::sort(b.begin(), b.begin() + nl/W); }
                            for (int64_t i = 0; i < nl; ++i) { r[kv*nl + i] = (b[i/W]*W + i%W)*KV + kv; }
                        }
                        ggml_backend_tensor_set(rows, r.data(), 0, ggml_nbytes(rows));
                    }
                    std::vector<double> t;
                    for (int i = 0; i < 250; ++i) {
                        const int64_t t0 = ggml_time_us();
                        GGML_ASSERT(ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS);
                        if (i >= 50) { t.push_back((ggml_time_us() - t0)/1000.0); }
                    }
                    std::sort(t.begin(), t.end());
                    printf(" | %s %.2f", c.name, t[t.size()/2]);
                    fflush(stdout);
                    ggml_backend_buffer_free(cb);
                    ggml_free(ctx);
                }
                printf("\n");
            }
            ggml_backend_buffer_free(buf);
            ggml_free(data);
        }
    }
    ggml_backend_free(gpu);
}
