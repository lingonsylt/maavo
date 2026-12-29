// A window pass: 1..4 tokens through the 40 blocks of the trunk and the output head, in one cooperative launch. One code object per number of tokens and, with MULTI = 1, for tokens of several
// sequences (cmake/maavo_gpu.cmake).
#ifndef TOKENS
#define TOKENS 1
#endif
#include "decode_shell.h"

#if MULTI
extern "C" __global__ __launch_bounds__(256) void decode_window_ms(const PGlobalW* G, PTokenW tk, PTokMs ms) {
    if (threadIdx.x == 0) s_ms = ms;
    decode_kernel(G, tk);
}
#else
extern "C" __global__ __launch_bounds__(256) void decode_window(const PGlobalW* G, PTokenW tk) { decode_kernel(G, tk); }
#endif
