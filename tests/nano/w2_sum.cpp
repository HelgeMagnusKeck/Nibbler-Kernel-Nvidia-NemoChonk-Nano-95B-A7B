// w2_sum.cpp - nano5_w2_sum: the second product of a prompt chunk's routed experts with its outputs added up in the L2
// (moe_sum.h) on 512 made-up experts, no model. Checks: what the first product says of its h (MoeGroup::used, hsize)
// against h itself; the sums against the products computed here in double; that a row has the same words wherever it
// stands, in one chunk or cut into several; and the combine of the sums. The choice of experts is skewed: some have more
// pairs than a tile, some a single one. Among the rows are one that is all zero, one with a single heavy weight and one
// with very large values. GPU.
//   nano5_w2_sum [--rows 1000] [--speed 0]
// --speed N: then the first product and the sums on a chunk of N rows of evenly spread experts, the median of 15 calls.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "kern/prod/prod.h"
#include "nano/dims.h"
#include "nano/expert.h"
#include "nano/kernels.h"
#include "nano/moe_decode.h"
#include "nano/moe_prompt.h"
#include "nano/moe_sparse.h"
#include "nano/moe_sum.h"

namespace {

using namespace fp4;
using namespace fp4::nano;

struct Rng {
    uint64_t s;
    uint64_t next() {
        s ^= s << 13, s ^= s >> 7, s ^= s << 17;
        return s;
    }
    double uni() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    int below(int n) { return static_cast<int>(next() % static_cast<uint64_t>(n)); }
};

#define CK(x)                                                                                        \
    do {                                                                                             \
        const cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess) return std::printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_)), 1;   \
    } while (0)

double e2m1(uint32_t c) {
    constexpr double v[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    return c & 8 ? -v[c & 7] : v[c & 7];
}
double e4m3(int v) { return v >= 8 ? std::ldexp(8 + (v & 7), (v >> 3) - 10) : std::ldexp(v & 7, -9); }
double bf(uint16_t v) {
    const uint32_t u = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// A row of h (moe_prompt.h: 64 code bytes for each 64 values, then the scales): hidden unit u's code of a term
uint32_t code(const uint8_t* q, int u, int term) {
    const uint8_t* b = q + (u & ~63) + 16 * ((u & 31) >> 3) + 4 * ((u >> 5) & 1) + 8 * term;
    return (b[(u & 7) >> 1] >> (4 * (u & 1))) & 15u;
}
int scale(const uint8_t* q, int block, int term) { return q[kExpertHidden + 8 * (block >> 2) + 4 * term + (block & 3)]; }

template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> v(n);
    if (cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) v.clear();
    return v;
}

int run(int argc, char** argv) {
    int N = 1000, timed = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--rows") N = std::max(200, std::atoi(argv[i + 1]));
        else if (a == "--speed") timed = std::max(0, std::atoi(argv[i + 1]));
        else return std::printf("FAIL unknown argument %s\n", a.c_str()), 1;
    }
    const int M = std::max(N, timed);   // rows that fit the buffers
    const size_t PM = static_cast<size_t>(M) * kExpertsPerToken;
    bool ok = true;
    auto check = [&](bool good, const std::string& what) {
        std::printf("%s %s\n", good ? "ok  " : "FAIL", what.c_str());
        ok = ok && good;
    };

    // ---- the experts: random codes, power-of-two scales
    uint8_t *codes = nullptr, *s2 = nullptr, *esc = nullptr, *mx = nullptr, *scratch = nullptr;
    float *scale2 = nullptr, *len = nullptr;
    unsigned long long* cnt = nullptr;
    CK(cudaMalloc(&codes, kExperts * kExpertCodes));
    CK(cudaMalloc(&s2, kExperts * kExpertS2));
    CK(cudaMalloc(&esc, kS2EscMax * kS2EscBytes));
    CK(cudaMalloc(&mx, kExperts * 2 * kExpertMatMx));
    CK(cudaMalloc(&scale2, kExperts * 2 * sizeof(float)));
    CK(cudaMalloc(&len, kExperts * sizeof(float)));
    CK(cudaMalloc(&cnt, 32 * sizeof(unsigned long long)));
    CK(cudaMemset(cnt, 0, 32 * sizeof(unsigned long long)));
    CK(cudaMalloc(&scratch, 64 * (kExpertMatCodes + kExpertMatScales)));
    Rng rng{0x9E3779B97F4A7C15ull};
    {
        std::vector<uint8_t> c(kExpertCodes), m(2 * kExpertMatMx);
        for (int e = 0; e < kExperts; ++e) {
            for (size_t i = 0; i < c.size(); i += 8) {
                const uint64_t r = rng.next();
                std::memcpy(&c[i], &r, 8);
            }
            const int top = 118 + rng.below(4);
            for (auto& v : m) v = static_cast<uint8_t>(top + rng.below(2));
            for (int i = 0; i < 40; ++i) m[kExpertMatMx + static_cast<size_t>(rng.below(static_cast<int>(kExpertMatMx)))] = static_cast<uint8_t>(top - 9);   // escape entries
            CK(cudaMemcpy(codes + e * kExpertCodes, c.data(), c.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(mx + e * 2 * kExpertMatMx, m.data(), m.size(), cudaMemcpyHostToDevice));
        }
    }
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CK(experts_to_s2(codes, mx, s2, scale2, esc, reinterpret_cast<unsigned*>(cnt + 8), kExperts, cnt, s));
    CK(k::experts_w2_to_units(codes, nullptr, kExperts, scratch, 64, s));
    k::ExpertSet es{codes, s2, scale2, 1, 8, true, esc};
    CK(k::experts_w2_lengths(es, kExperts, len, s));
    es.w2len = len;

    // ---- the rows, their experts and weights
    std::vector<float> x(static_cast<size_t>(M) * kLatent), w(PM);
    std::vector<int32_t> ids(PM);
    for (auto& v : x) v = static_cast<float>(rng.uni() * 4 - 2);
    for (int r = 0; r < M; ++r) {
        const size_t p = static_cast<size_t>(r) * kExpertsPerToken;
        float sum = 0;
        for (int i = 0; i < kExpertsPerToken;) {
            const int e = r < N ? static_cast<int>(kExperts * std::pow(rng.uni(), 6.0)) : rng.below(kExperts);
            if (std::find(&ids[p], &ids[p] + i, e) != &ids[p] + i) continue;
            sum += w[p + static_cast<size_t>(i)] = 0.05f + static_cast<float>(rng.uni());
            ids[p + static_cast<size_t>(i++)] = e;
        }
        for (int i = 0; i < kExpertsPerToken; ++i) w[p + static_cast<size_t>(i)] *= 3.16f / sum;
    }
    const int kZero = 3, kHeavy = 5, kLarge = 7;
    std::fill_n(&x[static_cast<size_t>(kZero) * kLatent], kLatent, 0.f);
    for (int i = 0; i < kExpertsPerToken; ++i) w[static_cast<size_t>(kHeavy * kExpertsPerToken + i)] = i == 4 ? 3.16f : 1e-6f;
    for (int i = 0; i < kLatent; ++i) x[static_cast<size_t>(kLarge) * kLatent + i] *= 1000.f;

    float *dx = nullptr, *dw = nullptr, *xu = nullptr, *xs[2] = {nullptr, nullptr};
    int32_t* di = nullptr;
    uint8_t *xq = nullptr, *hq = nullptr, *gm = nullptr, *sm = nullptr;
    uint16_t *ln = nullptr, *out = nullptr;
    int8_t* q8[2] = {nullptr, nullptr};
    CK(cudaMalloc(&dx, x.size() * 4));
    CK(cudaMalloc(&dw, PM * 4));
    CK(cudaMalloc(&di, PM * 4));
    CK(cudaMalloc(&xu, static_cast<size_t>(M) * 4));
    CK(cudaMalloc(&xq, static_cast<size_t>(M) * k::kA4X));
    CK(cudaMalloc(&hq, PM * k::kA4H));
    CK(cudaMalloc(&gm, k::moe_group_bytes(static_cast<int>(PM))));
    CK(cudaMalloc(&sm, k::moe_sum_bytes(M)));
    CK(cudaMalloc(&ln, kLatent * 2));
    CK(cudaMalloc(&out, static_cast<size_t>(M) * kLatent * 2));
    for (int i = 0; i < 2; ++i) {
        CK(cudaMalloc(&q8[i], static_cast<size_t>(M) * kLatent));
        CK(cudaMalloc(&xs[i], static_cast<size_t>(M) * (kLatent / 32) * 4));
    }
    std::vector<uint16_t> hln(kLatent);
    for (auto& v : hln) v = static_cast<uint16_t>(0x3f00 + rng.below(0x100));   // 0.5 .. 2
    CK(cudaMemcpy(ln, hln.data(), hln.size() * 2, cudaMemcpyHostToDevice));

    // One chunk: rows [n] of the lists above, in the order given
    k::MoeGroup g{};
    k::MoeSum sums{};
    auto chunk = [&](const std::vector<int>& rows) -> cudaError_t {
        const int n = static_cast<int>(rows.size()), P = n * kExpertsPerToken;
        std::vector<float> cx(static_cast<size_t>(n) * kLatent), cw(static_cast<size_t>(P));
        std::vector<int32_t> ci(static_cast<size_t>(P));
        for (int i = 0; i < n; ++i) {
            const size_t r = static_cast<size_t>(rows[static_cast<size_t>(i)]), o = static_cast<size_t>(i);
            std::copy_n(&x[r * kLatent], kLatent, &cx[o * kLatent]);
            std::copy_n(&w[r * kExpertsPerToken], kExpertsPerToken, &cw[o * kExpertsPerToken]);
            std::copy_n(&ids[r * kExpertsPerToken], kExpertsPerToken, &ci[o * kExpertsPerToken]);
        }
        g = k::moe_group(gm, P), sums = k::moe_sum(sm, n);
        cudaError_t r = cudaSuccess;
        auto then = [&](cudaError_t v) { r = r == cudaSuccess ? v : r; };
        then(cudaMemcpy(dx, cx.data(), cx.size() * 4, cudaMemcpyHostToDevice));
        then(cudaMemcpy(dw, cw.data(), cw.size() * 4, cudaMemcpyHostToDevice));
        then(cudaMemcpy(di, ci.data(), ci.size() * 4, cudaMemcpyHostToDevice));
        then(k::experts_a4_x(dx, n, xq, xu, s));
        then(k::moe_group_build(di, P, g, s));
        then(k::experts_w1_grouped_a4q(es, g, xq, xu, hq, s));
        then(k::experts_w2_sum(es, g, dw, n, hq, sums, s));
        then(cudaStreamSynchronize(s));
        return r;
    };
    std::vector<int> all(static_cast<size_t>(N));
    for (int r = 0; r < N; ++r) all[static_cast<size_t>(r)] = r;
    const int P = N * kExpertsPerToken;
    CK(chunk(all));
    const auto h = host(hq, static_cast<size_t>(P) * k::kA4H);
    const auto slab = host(sums.slab, static_cast<size_t>(N) * kLatent);
    const auto step = host(sums.step, static_cast<size_t>(N));
    const auto sexp = host(g.sexp, static_cast<size_t>(P)), spair = host(g.spair, static_cast<size_t>(P));
    if (h.empty() || slab.empty() || step.empty() || sexp.empty() || spair.empty()) return std::printf("FAIL copy to the host\n"), 1;
    CK(k::moe_combine_sums(sums, N, ln, out, q8[0], xs[0], s));
    CK(kern::prod8g_quantize(kern::XFmt::x16, out, kLatent, kLatent, q8[1], kLatent, xs[1], N, nullptr, s));
    CK(cudaStreamSynchronize(s));

    {   // ---- what w1 says of h
        const auto used = host(g.used, static_cast<size_t>(kExperts) * k::kUsedWords), size = host(g.hsize, static_cast<size_t>(P));
        std::vector<uint32_t> u(used.size(), 0u);
        std::vector<int> pairs(kExperts, 0);
        size_t bad = 0;
        for (int i = 0; i < P; ++i) {
            const uint8_t* q = &h[static_cast<size_t>(i) * k::kA4H];
            const size_t e = static_cast<size_t>(sexp[static_cast<size_t>(i)]);
            ++pairs[e];
            for (int j = 0; j < kExpertHidden; ++j)
                if ((code(q, j, 0) | code(q, j, 1)) & 7) u[e * k::kUsedWords + static_cast<size_t>(j >> 5)] |= 1u << (j & 31);
            uint64_t t = 0;
            for (int b = 0; b < kExpertHidden / 16; ++b) t += static_cast<uint64_t>(std::ceil(std::pow(e4m3(scale(q, b, 0)), 2) * 64));
            bad += t != size[static_cast<size_t>(i)];
        }
        size_t bits = 0, of = 0;
        for (size_t e = 0; e < kExperts; ++e) {
            if (!pairs[e]) continue;
            of += kExpertHidden;
            for (int v = 0; v < k::kUsedWords; ++v) bits += static_cast<size_t>(std::popcount(u[e * k::kUsedWords + static_cast<size_t>(v)]));
        }
        std::sort(pairs.begin(), pairs.end());
        std::printf("%d rows; %td experts in use, with %d pairs at most; %.0f %% of their hidden units in use\n", N,
                    pairs.end() - std::upper_bound(pairs.begin(), pairs.end(), 0), pairs.back(), 100.0 * static_cast<double>(bits) / static_cast<double>(of));
        check(u == used, "the hidden units in use");
        check(bad == 0, "the sizes of h");
    }
    {   // ---- the sums: whole numbers of the row's steps, each product rounded once
        const auto hc = host(codes, kExperts * kExpertCodes);
        const auto hs = host(s2, kExperts * kExpertS2);
        const auto he = host(esc, kS2EscMax * kS2EscBytes);
        const auto h2 = host(scale2, kExperts * 2);
        const auto o16 = host(out, static_cast<size_t>(N) * kLatent);
        if (hc.empty() || hs.empty() || he.empty() || h2.empty() || o16.empty()) return std::printf("FAIL copy to the host\n"), 1;
        std::vector<int> slot(static_cast<size_t>(P));
        for (int i = 0; i < P; ++i) slot[static_cast<size_t>(spair[static_cast<size_t>(i)])] = i;
        double worst = 0, norm = 0, rel = 0;
        for (int r = 0; r < N; r = r < 12 ? r + 1 : r + N / 12) {
            std::vector<double> y(kLatent, 0.0), a(kLatent, 0.0);
            for (int k2 = 0; k2 < kExpertsPerToken; ++k2) {
                const size_t p = static_cast<size_t>(r) * kExpertsPerToken + static_cast<size_t>(k2), e = static_cast<size_t>(ids[p]);
                const uint8_t* q = &h[static_cast<size_t>(slot[p]) * k::kA4H];
                std::vector<double> hv(kExpertHidden);
                for (int j = 0; j < kExpertHidden; ++j)
                    hv[static_cast<size_t>(j)] = (e2m1(code(q, j, 0)) * e4m3(scale(q, j >> 4, 0)) + e2m1(code(q, j, 1)) * e4m3(scale(q, j >> 4, 1))) * k::kA4UnitH;
                const uint8_t* wc = &hc[e * kExpertCodes + kExpertMatCodes];
                for (int o = 0; o < kLatent; ++o) {
                    double sum = 0;
                    for (int b = 0; b < kExpertHidden / 32; ++b) {
                        double t = 0;
                        for (int j = 32 * b; j < 32 * b + 32; ++j)
                            t += e2m1(static_cast<uint32_t>(wc[static_cast<size_t>(j) * (kLatent / 2) + static_cast<size_t>(o >> 1)] >> (4 * (o & 1))) & 15u) * hv[static_cast<size_t>(j)];
                        sum += std::ldexp(t, s2_w2_rel(&hs[e * kExpertS2 + kS2W1], he.data(), o, b));
                    }
                    y[static_cast<size_t>(o)] += sum * h2[2 * e + 1] * w[p];
                    a[static_cast<size_t>(o)] += std::fabs(sum * h2[2 * e + 1] * w[p]);
                }
            }
            const k::SumStep st = step[static_cast<size_t>(r)];
            double sq = 0, d2 = 0, y2 = 0;
            for (size_t o = 0; o < kLatent; ++o) {
                const double v = (static_cast<double>(slab[static_cast<size_t>(r) * kLatent + o]) - st.zero) * st.step;
                // half a step for each of the ten, and what the products' f32 sums lose
                worst = std::max(worst, std::fabs(v - y[o]) / (0.5 * kExpertsPerToken * st.step + 1e-5 * a[o]));
                sq += v * v, d2 += (v - y[o]) * (v - y[o]), y2 += y[o] * y[o];
            }
            if (y2 > 0) rel = std::max(rel, std::sqrt(d2 / y2));
            const double inv = 1 / std::sqrt(sq / kLatent + 1e-5);
            for (size_t o = 0; o < kLatent; ++o) {
                const double v = (static_cast<double>(slab[static_cast<size_t>(r) * kLatent + o]) - st.zero) * st.step * inv * bf(hln[o]);
                norm = std::max(norm, std::fabs(bf(o16[static_cast<size_t>(r) * kLatent + o]) - v) / std::max(std::fabs(v), 1e-6));
            }
        }
        std::printf("the sums' distance from the products: at most %.3f of a row's length, %.2f of the bound of half a step each\n", rel, worst);
        check(worst <= 1 && rel < 0.02, "the sums against the products in double");
        check(norm < 0.02, "the combine's rows");   // three roundings to bf16
        check(host(q8[0], static_cast<size_t>(N) * kLatent) == host(q8[1], static_cast<size_t>(N) * kLatent) &&
                  host(xs[0], static_cast<size_t>(N) * (kLatent / 32)) == host(xs[1], static_cast<size_t>(N) * (kLatent / 32)),
              "the combine's 8-bit rows are the quantizer's");
    }
    {   // ---- the same rows in another order, and in pieces
        size_t bad = 0;
        auto compare = [&](const std::vector<int>& rows) -> cudaError_t {
            if (const cudaError_t r = chunk(rows); r != cudaSuccess) return r;
            const auto a = host(sums.slab, rows.size() * kLatent);
            const auto b = host(sums.step, rows.size());
            for (size_t i = 0; i < rows.size(); ++i) {
                const size_t r = static_cast<size_t>(rows[i]);
                bad += a.empty() || b.empty() || std::memcmp(&a[i * kLatent], &slab[r * kLatent], kLatent * 2) != 0 || std::memcmp(&b[i], &step[r], sizeof b[i]) != 0;
            }
            return cudaSuccess;
        };
        std::vector<int> back(all.rbegin(), all.rend());
        CK(compare(back));
        check(bad == 0, "the rows in the opposite order have the same words");
        bad = 0;
        const int cuts[] = {0, 1, 2, 9, 140, N};
        for (int i = 0; i + 1 < static_cast<int>(std::size(cuts)); ++i) CK(compare({all.begin() + cuts[i], all.begin() + cuts[i + 1]}));
        check(bad == 0, "the rows in chunks of 1, 1, 7, 131 and the rest have the same words");
    }
    if (timed) {
        std::vector<int> rows(static_cast<size_t>(timed));
        for (int r = 0; r < timed; ++r) rows[static_cast<size_t>(r)] = M - 1 - r;
        CK(chunk(rows));
        cudaEvent_t ev[3];
        for (auto& e : ev) CK(cudaEventCreate(&e));
        std::vector<float> t[2];
        for (int i = 0; i < 15; ++i) {
            CK(k::moe_group_build(di, timed * kExpertsPerToken, g, s));
            CK(cudaEventRecord(ev[0], s));
            CK(k::experts_w1_grouped_a4q(es, g, xq, xu, hq, s));
            CK(cudaEventRecord(ev[1], s));
            CK(k::experts_w2_sum(es, g, dw, timed, hq, sums, s));
            CK(cudaEventRecord(ev[2], s));
            CK(cudaEventSynchronize(ev[2]));
            for (int j = 0; j < 2; ++j) {
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, ev[j], ev[j + 1]));
                t[j].push_back(ms);
            }
        }
        for (auto& v : t) std::sort(v.begin(), v.end());
        std::printf("%d rows, ms: the first product %.3f, the sums %.3f\n", timed, t[0][7], t[1][7]);
    }
    std::printf("%s nano5_w2_sum\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
