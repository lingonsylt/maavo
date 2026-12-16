// M7.17 (M7.14 design D1): the window kernels of the speculative verify windows (N = 2..4), in a code object of their own.
// Same source as decode_window.hip; M717_CONVREG = 1: the GDN qkvz conv epilogue keeps the three-tap history in registers across the window's tokens
// (EpConvN::store_all; bit-identical to the per-token store). Plain decode (N = 1) keeps the kernels of decode_window.co, which are unchanged. The engine
// loads the N >= 2 kernels from here unless MAAVO_NO_SPEC_KERNELS=1 (A/B switch).
#ifndef M717_CONVREG
#define M717_CONVREG 1
#endif
#define M717_SPEC_ONLY 1
#include "decode_window.hip"
