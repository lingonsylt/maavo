// Standalone HIP regression for the M7.20 expert union. The build and run
// commands are in docs/reports/task_m7.20_report.md. No model is needed.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#include "window_common.h"

struct Case {
    int ntok, ids[32], count, map[32], uid[32];
    unsigned masks[32];
};
__global__ void check_union(Case* data) {
    auto& c = data[blockIdx.x];
    PGlobalW g{};
    g.ids = (int PK_AS*)c.ids;
    build_union_ballot(&g, c.ntok, nullptr);
    int l = threadIdx.x;
    if (l == 0)
        c.count = s_U;
    if (l < 8 * c.ntok)
        c.map[l] = s_umap[l];
    if (l < s_U) {
        c.masks[l] = s_umask[l];
        c.uid[l] = s_uid[l];
    }
}
#define CHECK(expr)                                                                                                    \
    do {                                                                                                               \
        hipError_t err = (expr);                                                                                       \
        if (err != hipSuccess) {                                                                                       \
            std::fprintf(stderr, "unavailable: %s: %s\n", #expr, hipGetErrorString(err));                              \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)
int main() {
    std::mt19937 rng(720);
    std::vector<Case> tests;
    std::array<int, 256> pool;
    std::iota(pool.begin(), pool.end(), 0);
    for (int n = 2; n <= 4; ++n) {
        for (int size = 8; size <= 8 * n; ++size)
            for (int sample = 0; sample < 256; ++sample) {
                Case c{};
                c.ntok = n;
                std::shuffle(pool.begin(), pool.end(), rng);
                // Cycle through a shuffled pool to force every union size, then permute
                // both token order and expert ranks. A given expert may serve several tokens.
                std::array<int, 4> order{0, 1, 2, 3};
                std::shuffle(order.begin(), order.begin() + n, rng);
                for (int t = 0; t < n; ++t) {
                    for (int j = 0; j < 8; ++j)
                        c.ids[t * 8 + j] = pool[(8 * order[t] + j) % size];
                    std::shuffle(c.ids + 8 * t, c.ids + 8 * (t + 1), rng);
                }
                tests.push_back(c);
            }
    }
    Case* device = nullptr;
    size_t bytes = tests.size() * sizeof(Case);
    CHECK(hipMalloc(&device, bytes));
    CHECK(hipMemcpy(device, tests.data(), bytes, hipMemcpyHostToDevice));
    check_union<<<tests.size(), 256>>>(device);
    CHECK(hipGetLastError());
    CHECK(hipMemcpy(tests.data(), device, bytes, hipMemcpyDeviceToHost));
    CHECK(hipFree(device));
    for (const auto& c : tests) {
        int count = 0, index[256];
        unsigned masks[32]{};
        std::fill_n(index, 256, -1);
        for (int j = 0; j < 8 * c.ntok; ++j) {
            int& u = index[c.ids[j]];
            if (u == -1)
                u = count++;
            if (c.map[j] != u || c.uid[u] != c.ids[j]) {
                std::puts("union index mismatch");
                return 1;
            }
            masks[u] |= 1u << (j / 8);
        }
        if (count != c.count || !std::equal(masks, masks + count, c.masks)) {
            std::puts("union size or token mask mismatch");
            return 1;
        }
    }
    std::printf("matched %zu expert unions\n", tests.size());
}
