// What reading in blocks is worth on this CPU: attention scores of 6 heads that share keys, F16 keys of 28 layers x 2 sets, one new token.
// g++ -O3 -march=native -fopenmp read.cpp -o read && ./read [tokens]
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
#include <omp.h>
using V = std::vector<float>; static const int D = 128, R = 6, SETS = 56;
static float hsum(__m256 a) { __m128 x = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1)); x = _mm_hadd_ps(x, x); return _mm_cvtss_f32(_mm_hadd_ps(x, x)); }
static float one(const uint16_t * k, const float * q) {
    __m256 s[4]; for (auto & x : s) { x = _mm256_setzero_ps(); }
    for (int i = 0; i < D; i += 32) { for (int j = 0; j < 4; ++j) { s[j] = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (k + i + 8*j))), _mm256_loadu_ps(q + i + 8*j), s[j]); } }
    return hsum(_mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3])));
}
static void six(const uint16_t * k, const float * q, float * o, size_t stride) {          // one key, six heads
    __m256 s[R]; for (auto & x : s) { x = _mm256_setzero_ps(); }
    for (int i = 0; i < D; i += 8) { const __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (k + i))); for (int h = 0; h < R; ++h) { s[h] = _mm256_fmadd_ps(v, _mm256_loadu_ps(q + h*D + i), s[h]); } }
    for (int h = 0; h < R; ++h) { o[h*stride] = hsum(s[h]); }
}
int main(int argc, char ** argv) {
    const size_t n = argc > 1 ? atoi(argv[1]) : 6400; std::mt19937 rng(1); std::vector<uint16_t> K(n*D*SETS); V q(R*D), O(n*R*SETS), ref;
    std::normal_distribution<float> g; for (auto & x : q) { x = g(rng); }
    #pragma omp parallel for
    for (int s = 0; s < SETS; ++s) { std::mt19937 r(s); for (size_t i = 0; i < n*D; ++i) { K[s*n*D + i] = _cvtss_sh((float) (r() % 2001)/1000 - 1, 0); } }
    auto bench = [&](const char * name, double share, auto f) {
        std::vector<double> t; for (int rep = 0; rep < 41; ++rep) {
            const auto a = std::chrono::steady_clock::now();
            #pragma omp parallel for schedule(static)
            for (int s = 0; s < SETS; ++s) { f(&K[s*n*D], &O[s*n*R], s); }
            t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
        }
        std::sort(t.begin(), t.end()); printf("%-44s %5.1f%% of the keys  median %7.2f ms  p10 %7.2f  p90 %7.2f\n", name, share*100, t[20], t[4], t[36]);
    };
    printf("%zu tokens, %.0f MB of keys, %d threads\n", n, K.size()*2/1e6, omp_get_max_threads());
    for (int rnd = 0; rnd < 2; ++rnd) {
        bench("exact, head by head (as the engine)", 1, [&](const uint16_t * k, float * o, int) { for (int h = 0; h < R; ++h) { for (size_t i = 0; i < n; ++i) { o[h*n + i] = one(k + i*D, &q[h*D]); } } });
        if (!rnd) { ref = O; }
        bench("exact, shared", 1, [&](const uint16_t * k, float * o, int) { for (size_t i = 0; i < n; ++i) { six(k + i*D, q.data(), o + i, n); } });
        if (!rnd) { float e = 0; for (size_t i = 0; i < O.size(); ++i) { e = std::max(e, std::abs(O[i] - ref[i])); } printf("  largest difference between the two: %g\n", e); }
        for (double share : {.5, .25, .125}) for (size_t W : {1, 16, 64}) {
            std::vector<std::vector<int>> pick(SETS); for (auto & p : pick) { p.resize(n/W); std::iota(p.begin(), p.end(), 0); std::shuffle(p.begin(), p.end(), rng); p.resize(n/W*share); std::sort(p.begin(), p.end()); }
            char name[64]; snprintf(name, 64, "shared, random blocks of %zu", W);
            bench(name, share, [&](const uint16_t * k, float * o, int s) { for (int b : pick[s]) { for (size_t i = b*W; i < (b + 1)*W; ++i) { six(k + i*D, q.data(), o + i, n); } } });
        }
    }
}
