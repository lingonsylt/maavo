// LDS table fill for the IQ3_XXS / IQ2_XXS policies (included by the .hip files that use them).
#pragma once
#include "gemv_common.h"
#include "iq_tables_dev.h"

namespace maavo_dev {

__device__ __forceinline__ void fill_sign_masks(unsigned long long* smask) {
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        const unsigned s = ksigns_iq2xs_dev[i];
        unsigned long long m = 0;
        for (int j = 0; j < 8; ++j)
            if ((s >> j) & 1u) m |= 0xFFull << (8 * j);
        smask[i] = m;
    }
}

__device__ void PolIQ3_XXS::init_lds(char* lds) {
    unsigned* grid = reinterpret_cast<unsigned*>(lds);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) grid[i] = iq3xxs_grid_dev[i];
    fill_sign_masks(reinterpret_cast<unsigned long long*>(lds + 1024));
}

__device__ void PolIQ3_S::init_lds(char* lds) {
    unsigned* grid = reinterpret_cast<unsigned*>(lds);
    for (int i = threadIdx.x; i < 512; i += blockDim.x) grid[i] = iq3s_grid_dev[i];
    unsigned long long* smask = reinterpret_cast<unsigned long long*>(lds + 2048);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {   // the sign byte is a plain bit mask (no ksigns table)
        unsigned long long m = 0;
        for (int j = 0; j < 8; ++j)
            if ((i >> j) & 1) m |= 0xFFull << (8 * j);
        smask[i] = m;
    }
}

__device__ void PolIQ2_XXS::init_lds(char* lds) {
    unsigned long long* grid = reinterpret_cast<unsigned long long*>(lds);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) grid[i] = iq2xxs_grid_dev[i];
    fill_sign_masks(reinterpret_cast<unsigned long long*>(lds + 2048));
}

__device__ void PolIQ2_XS::init_lds(char* lds) {
    unsigned long long* grid = reinterpret_cast<unsigned long long*>(lds);
    for (int i = threadIdx.x; i < 512; i += blockDim.x) grid[i] = iq2xs_grid_dev[i];
    fill_sign_masks(reinterpret_cast<unsigned long long*>(lds + 4096));
}

__device__ void PolIQ2_S::init_lds(char* lds) {
    unsigned long long* grid = reinterpret_cast<unsigned long long*>(lds);
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) grid[i] = iq2s_grid_dev[i];
}

} // namespace maavo_dev
