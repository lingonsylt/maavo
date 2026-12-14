// M7.6: thread-index access of the window kernel. M76_TID is a bit mask: with a bit set, every use in that region goes through an opaque copy
// (empty volatile asm), so the compiler cannot hoist the index arithmetic (t * 4, t | 0x400, t & 15, ...) out of the layer loop of the persistent
// kernel and keep the results live across all phases (they were spilled to scratch once and reloaded in the hot loops instead of being
// recomputed with one ALU instruction).
//   1: the phases of window_common.h / decode_window.hip outside the MoE and the GEMV tiles   (M76_T)
//   2: the GEMV tiles, quantization and table init (gemv_v2.h, gemv_common.h, pk_quant.h, iq_lds_init.h)   (M76_TG)
//   4: the MoE gate/up, down and union code of window_common.h   (M76_TM)
//   8: decode_window.hip re-derives t / w / lane at the top of every phase (instead of one value live across the kernel)
#pragma once
#ifndef M76_TID
#define M76_TID 0
#endif
#if M76_TID
__device__ __forceinline__ int m76_tid() { int t = threadIdx.x; asm volatile("" : "+v"(t)); return t; }
#endif
#if M76_TID & 1
#define M76_T m76_tid()
#else
#define M76_T threadIdx.x
#endif
#if M76_TID & 2
#define M76_TG m76_tid()
#else
#define M76_TG threadIdx.x
#endif
#if M76_TID & 4
#define M76_TM m76_tid()
#else
#define M76_TM threadIdx.x
#endif
