// Lookup tables of the IQ policies, filled into LDS by a workgroup of 256 threads (t: the thread). For the .hip files that use them.
#pragma once
#include "gemv_common.h"
#include "iq_tables_dev.h"

namespace maavo_dev {

// Byte mask of the set bits of s
__device__ __forceinline__ unsigned long long sign_mask(unsigned s) {
    unsigned long long m = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        if ((s >> j) & 1u) m |= 0xFFull << (8 * j);
    return m;
}
template <int N, class E, class T>
__device__ __forceinline__ void fill_table(char* lds, const T* from, int t) {
#pragma unroll
    for (int i = 0; i < N; i += 256) if (i + t < N) reinterpret_cast<E*>(lds)[i + t] = from[i + t];
}
__device__ __forceinline__ void fill_sign_masks(char* lds, int t) {
    if (t < 128) reinterpret_cast<unsigned long long*>(lds)[t] = sign_mask(ksigns_iq2xs_dev[t]);
}

__device__ __forceinline__ void PolIQ3_XXS::init_lds(char* lds, int t) {
    fill_table<256, unsigned>(lds, iq3xxs_grid_dev, t);
    fill_sign_masks(lds + 1024, t);
}
__device__ __forceinline__ void PolIQ3_S::init_lds(char* lds, int t) {
    fill_table<512, unsigned>(lds, iq3s_grid_dev, t);
    reinterpret_cast<unsigned long long*>(lds + 2048)[t] = sign_mask((unsigned)t);   // the sign byte is a plain bit mask (no ksigns table)
}
__device__ __forceinline__ void PolIQ2_XXS::init_lds(char* lds, int t) {
    fill_table<256, unsigned long long>(lds, iq2xxs_grid_dev, t);
    fill_sign_masks(lds + 2048, t);
}
__device__ __forceinline__ void PolIQ2_XS::init_lds(char* lds, int t) {
    fill_table<512, unsigned long long>(lds, iq2xs_grid_dev, t);
    fill_sign_masks(lds + 4096, t);
}
__device__ __forceinline__ void PolIQ2_S::init_lds(char* lds, int t) { fill_table<1024, unsigned long long>(lds, iq2s_grid_dev, t); }

} // namespace maavo_dev
