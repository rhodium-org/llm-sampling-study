// llm-sampling-study REQ-0010. Does reading keys and values once for the 6 query heads that share them speed up exact attention
// on the CPU? One new token, all layers, 16-bit keys and values or Q8_0 in the engine's own layout [cell][kv head][128].
//   engine    ggml_flash_attn_ext of the llama.cpp build, unchanged
//   per-head  the kernel below, one head at a time: the control, same code without sharing
//   shared    the kernel below, 6 heads at a time
//   +scores   the same without reading values, so that the difference is the cost of the values
//   cut       shared scoring, then only values with a weight of 0.001 (smaller ones sampled)
// usage: bench dir f16|q8_0 n_cells rounds [tile]     dir: k.bin v.bin q.bin (dump.py); tile: repeat the cells this often
#include "ggml.h"
#include "ggml-cpu.h"
#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
typedef uint16_t f16; constexpr int D = 128, KV = 2, H = 12, L = 28, G = H/KV, T = 4, BL = 32;
static int N; typedef uint8_t u8; static u8 * K, * V; static f16 * MASK; static float * Q; static const float SC = 1/sqrtf(D);
static __m256 cv(const f16 * p) { return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) p)); }
// element formats: bytes of one head's row, and 8 values from place j as floats
struct F16 { static constexpr int R = 2*D; static __m256 get(const u8 * p, int j) { return cv((const f16 *) p + j); } };
struct Q8  { static constexpr int R = D/32*34; static __m256 get(const u8 * p, int j) { p += j/32*34; f16 d; memcpy(&d, p, 2);
    return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (p + 2 + j%32)))), _mm256_set1_ps(_cvtsh_ss(d))); } };
template<class C> static const u8 * at(const u8 * p, int l, int c, int g) { return p + ((size_t(l)*N + c)*KV + g)*C::R; }
static float hsum(__m256 a) { __m128 x = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1)); x = _mm_hadd_ps(x, x); return _mm_cvtss_f32(_mm_hadd_ps(x, x)); }
static __m256 vexp(__m256 x) {   // Cephes expf
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.f)); __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), 8);
    x = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x); x = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    for (float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.f, 1.f}) y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(c));
    return _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23)));
}
// scores of g heads for cells c0..c0+nb
template<class C, int g> static void score(const u8 * k, const float * q, int nb, float (*s)[BL]) {
    for (int c = 0; c < nb; c++, k += KV*C::R) {
        __m256 a[g][2]; for (auto & x : a) x[0] = x[1] = _mm256_setzero_ps();
        if (g == 1) {
            __m256 b[8]; for (auto & x : b) x = _mm256_setzero_ps();
            for (int j = 0; j < D; j += 64) for (int i = 0; i < 8; i++) b[i] = _mm256_fmadd_ps(C::get(k, j + 8*i), _mm256_loadu_ps(q + j + 8*i), b[i]);
            for (int i = 1; i < 8; i++) b[0] = _mm256_add_ps(b[0], b[i]);
            s[0][c] = hsum(b[0])*SC; continue;
        }
        for (int j = 0; j < D; j += 16) {
            __m256 x = C::get(k, j), y = C::get(k, j + 8);
            for (int h = 0; h < g; h++) { a[h][0] = _mm256_fmadd_ps(x, _mm256_loadu_ps(q + h*D + j), a[h][0]); a[h][1] = _mm256_fmadd_ps(y, _mm256_loadu_ps(q + h*D + j + 8), a[h][1]); }
        }
        for (int h = 0; h < g; h++) s[h][c] = hsum(_mm256_add_ps(a[h][0], a[h][1]))*SC;
    }
}
struct Part { float M, S; float o[D]; };
// one thread's cells, softmax with a running maximum
template<class C, int g, bool VAL> static void part(int l, int kv, const float * q, int c0, int c1, Part * p) {
    alignas(32) float s[g][BL], o[g][D] = {}; float M[g], S[g] = {}; for (float & m : M) m = -INFINITY;
    for (int c = c0; c < c1; c += BL) {
        int nb = std::min(BL, c1 - c); for (int h = 0; h < g; h++) for (int i = nb & ~7; i < BL; i++) s[h][i] = -INFINITY;
        score<C, g>(at<C>(K, l, c, kv), q, nb, s);
        alignas(32) float m[BL]; for (int i = 0; i < BL; i += 8) _mm256_store_ps(m + i, i + 8 <= nb ? cv(MASK + c + i) : _mm256_setzero_ps());
        for (int h = 0; h < g; h++) {
            float mx = -INFINITY; for (int i = 0; i < nb; i++) mx = std::max(mx, s[h][i] += m[i]);
            if (mx > M[h]) { float f = expf(M[h] - mx); for (float & x : o[h]) x *= f; S[h] *= f; M[h] = mx; }
            __m256 t = _mm256_setzero_ps(), mm = _mm256_set1_ps(M[h]);
            for (int i = 0; i < BL; i += 8) { __m256 x = _mm256_load_ps(s[h] + i), e = _mm256_and_ps(vexp(_mm256_sub_ps(x, mm)), _mm256_cmp_ps(x, _mm256_set1_ps(-INFINITY), _CMP_GT_OQ)); _mm256_store_ps(s[h] + i, e); t = _mm256_add_ps(t, e); }
            S[h] += hsum(t);
        }
        int i = VAL ? 0 : nb;
        for (; i + 4 <= nb; i += 4) { const u8 * v = at<C>(V, l, c + i, kv);
            for (int j = 0; j < D; j += 8) { __m256 a = C::get(v, j), b = C::get(v + KV*C::R, j), d = C::get(v + 2*KV*C::R, j), e = C::get(v + 3*KV*C::R, j);
                for (int h = 0; h < g; h++) { __m256 x = _mm256_load_ps(o[h] + j);
                    x = _mm256_fmadd_ps(a, _mm256_broadcast_ss(s[h] + i), x); x = _mm256_fmadd_ps(b, _mm256_broadcast_ss(s[h] + i + 1), x);
                    x = _mm256_fmadd_ps(d, _mm256_broadcast_ss(s[h] + i + 2), x); x = _mm256_fmadd_ps(e, _mm256_broadcast_ss(s[h] + i + 3), x); _mm256_store_ps(o[h] + j, x); } } }
        for (; i < nb; i++) { const u8 * v = at<C>(V, l, c + i, kv);
            for (int j = 0; j < D; j += 8) for (int h = 0; h < g; h++) _mm256_store_ps(o[h] + j, _mm256_fmadd_ps(C::get(v, j), _mm256_broadcast_ss(s[h] + i), _mm256_load_ps(o[h] + j))); }
    }
    for (int h = 0; h < g; h++) { p[h].M = M[h]; p[h].S = S[h]; memcpy(p[h].o, o[h], sizeof(o[h])); }
}
static void merge(Part (*p)[H], int h, float * out) {
    float M = -INFINITY, S = 0; for (int t = 0; t < T; t++) M = std::max(M, p[t][h].M);
    memset(out, 0, D*4); for (int t = 0; t < T; t++) { float f = expf(p[t][h].M - M); S += f*p[t][h].S; for (int j = 0; j < D; j++) out[j] += f*p[t][h].o[j]; }
    for (int j = 0; j < D; j++) out[j] /= S;
}
template<class C, int g, bool VAL = true> static void exact(float * out) {
    static Part p[T][H];
    #pragma omp parallel num_threads(T)
    { int t = omp_get_thread_num(), n = (N + T - 1)/T, c0 = std::min(N, t*n), c1 = std::min(N, c0 + n);
      for (int l = 0; l < L; l++) {
        for (int h = 0; h < H; h += g) part<C, g, VAL>(l, h/G, Q + (l*H + h)*D, c0, c1, p[t] + h);
        #pragma omp barrier
        for (int h = t; h < H; h += T) merge(p, h, out + (l*H + h)*D);
        #pragma omp barrier
      } }
}
template<class C> static void cut(float * out) {
    const float CUT = 0.001f; static Part p[T][H]; static std::vector<float> S; S.resize(size_t(H)*(N + BL));
    #pragma omp parallel num_threads(T)
    { int t = omp_get_thread_num(), n = ((N + T - 1)/T + BL - 1)/BL*BL, c0 = std::min(N, t*n), c1 = std::min(N, c0 + n); uint32_t r = 2463534242u + t*7919;
      for (int l = 0; l < L; l++) {
        for (int h = 0; h < H; h++) p[t][h].M = -INFINITY;
        for (int kv = 0; kv < KV; kv++) for (int c = c0; c < c1; c += BL) { alignas(32) float s[G][BL]; int nb = std::min(BL, c1 - c); score<C, G>(at<C>(K, l, c, kv), Q + (l*H + kv*G)*D, nb, s);
            alignas(32) float m[BL] = {}; for (int i = 0; i + 8 <= nb; i += 8) _mm256_store_ps(m + i, cv(MASK + c + i));
            for (int h = 0; h < G; h++) for (int i = 0; i < nb; i++) { float x = s[h][i] + m[i]; S[size_t(kv*G + h)*(N + BL) + c + i] = x; p[t][kv*G + h].M = std::max(p[t][kv*G + h].M, x); } }
        #pragma omp barrier
        float M[H]; for (int h = 0; h < H; h++) { M[h] = -INFINITY; for (int u = 0; u < T; u++) M[h] = std::max(M[h], p[u][h].M); }
        for (int h = 0; h < H; h++) { float * s = &S[size_t(h)*(N + BL)]; __m256 a = _mm256_setzero_ps(), mm = _mm256_set1_ps(M[h]); float q = 0; int c = c0;
            for (; c + 8 <= c1; c += 8) { __m256 e = vexp(_mm256_sub_ps(_mm256_loadu_ps(s + c), mm)); _mm256_storeu_ps(s + c, e); a = _mm256_add_ps(a, e); }
            for (; c < c1; c++) q += s[c] = expf(s[c] - M[h]);
            p[t][h].S = q + hsum(a); }
        #pragma omp barrier
        for (int h = 0; h < H; h++) { float * s = &S[size_t(h)*(N + BL)], Z = 0; for (int u = 0; u < T; u++) Z += p[u][h].S;
            float * o = p[t][h].o, lim = CUT*Z; memset(o, 0, D*4);
            for (int c = c0; c < c1; c++) { float w = s[c]; if (w < lim) { r ^= r << 13; r ^= r >> 17; r ^= r << 5; if (w <= lim*(r*2.3283064e-10f)) continue; w = lim; }
                const u8 * v = at<C>(V, l, c, h/G); __m256 ww = _mm256_set1_ps(w/Z); for (int j = 0; j < D; j += 8) _mm256_storeu_ps(o + j, _mm256_fmadd_ps(C::get(v, j), ww, _mm256_loadu_ps(o + j))); } }
        #pragma omp barrier
        for (int h = t; h < H; h += T) { float * o = out + (l*H + h)*D; memset(o, 0, D*4); for (int u = 0; u < T; u++) for (int j = 0; j < D; j++) o[j] += p[u][h].o[j]; }
        #pragma omp barrier
      } }
}
static void row(const float (&x)[D/8][8], double * o) { for (int j = 0; j < D; j++) o[j] = x[j/8][j%8]; }
template<class C> static void reference(float * out) {
    #pragma omp parallel for collapse(2) num_threads(T)
    for (int l = 0; l < L; l++) for (int h = 0; h < H; h++) { std::vector<double> s(N); double M = -1e300, S = 0, o[D] = {}, y[D]; float f[D/8][8];
        for (int c = 0; c < N; c++) { const u8 * k = at<C>(K, l, c, h/G); for (int j = 0; j < D; j += 8) _mm256_storeu_ps(f[j/8], C::get(k, j)); row(f, y); double x = 0; for (int j = 0; j < D; j++) x += y[j]*Q[(l*H + h)*D + j]; s[c] = x/sqrt(double(D)); M = std::max(M, s[c]); }
        for (int c = 0; c < N; c++) { double w = exp(s[c] - M); S += w; const u8 * v = at<C>(V, l, c, h/G); for (int j = 0; j < D; j += 8) _mm256_storeu_ps(f[j/8], C::get(v, j)); row(f, y); for (int j = 0; j < D; j++) o[j] += w*y[j]; }
        for (int j = 0; j < D; j++) out[(l*H + h)*D + j] = o[j]/S; }
}
template<class C> static u8 * load(const char * dir, const char * f, int cells, int tile) {
    char p[4096]; snprintf(p, sizeof p, "%s/%s", dir, f); FILE * fp = fopen(p, "rb"); if (!fp) { perror(p); exit(1); }
    size_t vals = size_t(cells)*KV*D, row = size_t(cells)*KV*C::R; u8 * d = (u8 *) aligned_alloc(64, (row*tile*L + 63)/64*64); std::vector<f16> t(vals); std::vector<float> x(vals);
    fseek(fp, 0, SEEK_END); size_t have = ftell(fp)/L/(KV*D*2); if ((size_t) cells > have) { fprintf(stderr, "only %zu cells\n", have); exit(1); }
    for (int l = 0; l < L; l++) { fseek(fp, long(l)*have*KV*D*2, SEEK_SET); u8 * o = d + l*row*tile; if (fread(t.data(), 2, vals, fp) != vals) exit(1);
        if (C::R == 2*D) memcpy(o, t.data(), row); else { ggml_fp16_to_fp32_row(t.data(), x.data(), vals); ggml_quantize_chunk(GGML_TYPE_Q8_0, x.data(), o, 0, size_t(cells)*KV, D, nullptr); }
        for (int i = 1; i < tile; i++) memcpy(o + i*row, o, row); }
    fclose(fp); return d;
}
template<class C> static int run(int argc, char ** argv, ggml_type TY) {
    int cells = atoi(argv[3]), rounds = atoi(argv[4]), tile = argc > 5 ? atoi(argv[5]) : 1; N = cells*tile;
    K = load<C>(argv[1], "k.bin", cells, tile); V = load<C>(argv[1], "v.bin", cells, tile); MASK = (f16 *) calloc(N + 64, 2);
    Q = new float[L*H*D]; { char p[4096]; snprintf(p, sizeof p, "%s/q.bin", argv[1]); FILE * f = fopen(p, "rb"); if (!f || fread(Q, 4, L*H*D, f) != L*H*D) return 1; fclose(f); }
    ggml_init_params ip = { 16u << 20, nullptr, true }; ggml_context * ctx = ggml_init(ip); ggml_cgraph * gf = ggml_new_graph(ctx); std::vector<float> eo(L*H*D), ref(L*H*D), out(L*H*D);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, N, 1); mask->data = MASK;
    for (int l = 0; l < L; l++) {
        ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, H), * k = ggml_new_tensor_3d(ctx, TY, D, KV, N), * v = ggml_new_tensor_3d(ctx, TY, D, KV, N);
        q->data = Q + l*H*D; k->data = (void *) at<C>(K, l, 0, 0); v->data = (void *) at<C>(V, l, 0, 0);
        ggml_tensor * kp = ggml_permute(ctx, k, 0, 2, 1, 3), * vp = ggml_permute(ctx, v, 0, 2, 1, 3); kp->data = k->data; vp->data = v->data;
        ggml_tensor * r = ggml_flash_attn_ext(ctx, q, kp, vp, mask, SC, 0, 0); r->data = eo.data() + l*H*D; ggml_build_forward_expand(gf, r);
    }
    ggml_cplan pl = ggml_graph_plan(gf, T, nullptr); std::vector<uint8_t> work(pl.work_size + 64); pl.work_data = work.data();
    reference<C>(ref.data());
    // the engine rounds the query to 8 bits as well when the keys are Q8_0: check it against a reference that does the same
    std::vector<float> eref = ref, exactq(Q, Q + L*H*D); double qloss = 0;
    if (TY == GGML_TYPE_Q8_0) { std::vector<u8> t(L*H*Q8::R); ggml_quantize_chunk(TY, Q, t.data(), 0, L*H, D, nullptr);
        for (int h = 0; h < L*H; h++) for (int j = 0; j < D; j += 8) _mm256_storeu_ps(Q + h*D + j, Q8::get(&t[h*Q8::R], j));
        reference<C>(eref.data()); memcpy(Q, exactq.data(), L*H*D*4); }
    auto worst = [](const float * o, const float * f) { double e = 0; for (int h = 0; h < L*H; h++) { double a = 0, b = 0; for (int j = 0; j < D; j++) { double d = o[h*D + j] - f[h*D + j]; a += d*d; b += double(f[h*D + j])*f[h*D + j]; } e = std::max(e, sqrt(a/b)); } return e; };
    struct Var { const char * name; void (*f)(float *); double tol; std::vector<double> ms; double err; } var[] = { {"engine", nullptr, 5e-3, {}, 0}, {"per-head", exact<C, 1>, 1e-4, {}, 0}, {"ph+scores", exact<C, 1, false>, 9, {}, 0},
        {"shared", exact<C, G>, 1e-4, {}, 0}, {"sh+scores", exact<C, G, false>, 9, {}, 0}, {"cut", cut<C>, 1, {}, 0} }; const int NV = 6;
    for (int r = -1; r < rounds; r++) for (int i = 0; i < NV; i++) { Var & x = var[(i + r + NV) % NV]; float * o = x.f ? out.data() : eo.data();
        auto t0 = std::chrono::steady_clock::now(); if (x.f) x.f(o); else ggml_graph_compute(gf, &pl);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); if (r >= 0) { x.ms.push_back(ms); continue; }
        x.err = worst(o, x.f ? ref.data() : eref.data()); if (!x.f) qloss = worst(o, ref.data()); }
    bool ok = true; for (auto & x : var) { std::sort(x.ms.begin(), x.ms.end()); size_t n = x.ms.size(); bool good = x.err < x.tol; ok &= good;
        if (n) printf("%s %d %-9s ms %.1f (%.1f-%.1f) worst error %.1e %s\n", argv[2], N, x.name, x.ms[n/2], x.ms[n/4], x.ms[3*n/4], x.err, good ? "ok" : "WRONG"); else printf("%s %d %-9s worst error %.1e %s\n", argv[2], N, x.name, x.err, good ? "ok" : "WRONG"); }
    if (TY == GGML_TYPE_Q8_0) printf("the engine rounds the query to 8 bits: worst head off by %.1e because of it\n", qloss);
    return !ok;
}
int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: bench dir f16|q8_0 n_cells rounds [tile]\n"); return 1; }
    ggml_cpu_init();
    return !strcmp(argv[2], "f16") ? run<F16>(argc, argv, GGML_TYPE_F16) : !strcmp(argv[2], "q8_0") ? run<Q8>(argc, argv, GGML_TYPE_Q8_0) : 1;
}
