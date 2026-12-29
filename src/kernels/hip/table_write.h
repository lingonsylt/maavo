// Table changes of the expert cache (ExpertCache::Updates): list[4 i .. 4 i + 3] = {address of the table entry, gate, up, down}, pinned host memory. Thread id of a grid of `stride` threads.
#pragma once
__device__ __forceinline__ void write_table(const unsigned long long* list, int n, int id, int stride) {
    for (int i = id; i < n; i += stride) {
        const unsigned long long* c = list + 4 * (size_t)i;
        unsigned long long* e = reinterpret_cast<unsigned long long*>(c[0]);
        const unsigned long long v[3] = {c[1], c[2], c[3]};
        for (int k = 0; k < 3; ++k) e[k] = v[k];
    }
}
