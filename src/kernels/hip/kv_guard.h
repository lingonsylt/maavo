// M7.11: KV overrun guard, device side. The KV / indexer virtual ranges alias the top slot rows of the expert cache arena (M7.4c), so a kernel that reads or writes a KV position
// at or beyond the addressable range (kv_pos) no longer faults: a write silently corrupts expert slots. In a code object built with -DMAAVO_KV_GUARD=1 (configure with
// -DMAAVO_HIP_DEFS="-DMAAVO_KV_GUARD=1") every KV write and every attention / indexer read position is compared with the limit the host keeps in g_kvg[0]; the first violation is
// recorded in g_kvg[2..5] and counted in g_kvg[1], and the host throws after the pass (Engine, "KV overrun guard"). Without the macro every KVG(...) is an empty statement: the default
// code objects are byte-identical to the ones built without this header (checked by sha256, docs/reports/task_m7.11_report.md).
#pragma once
#ifndef MAAVO_KV_GUARD
#define MAAVO_KV_GUARD 0
#endif
#if MAAVO_KV_GUARD
// [0] addressable positions (host), [1] violation count, [2] kind of the first, [3] value, [4] limit at that time, [5] block index of the first
__device__ int g_kvg[8];
__device__ __forceinline__ void kvg_check(int kind, long long v) {
    const int lim = __atomic_load_n(&g_kvg[0], __ATOMIC_RELAXED);
    if (v < 0 || v >= lim) {
        if (atomicAdd(&g_kvg[1], 1) == 0) { g_kvg[2] = kind; g_kvg[3] = (int)v; g_kvg[4] = lim; g_kvg[5] = (int)blockIdx.x; }
    }
}
// kinds: 1 K/V write, 2 raw indexer key write, 3 pooled key write (last position of the block), 4 K/V read of an attended cell, 5 pooled key read (last position of the block),
//        6 raw indexer key read for pooling
#define KVG(kind, v) kvg_check((kind), (long long)(v))
#else
#define KVG(kind, v) ((void)0)
#endif
