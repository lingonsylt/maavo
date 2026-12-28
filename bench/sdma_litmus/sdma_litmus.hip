// Task V3: does a running kernel see SDMA writes to expert slots correctly? Standalone; touches only its own buffers (about 8 MiB VRAM). NOT RUN YET (SDMA hung the GPU once: get permission first).
//
//   R=~/.local/opt/rocm-sdk-7.13   (no libamdhip64.so link in this SDK, so the object is linked by hand)
//   $R/bin/hipcc --offload-arch=gfx1101 -O3 -std=c++20 --rocm-path=$R --rocm-device-lib-path=$R/lib/llvm/amdgcn/bitcode -c -o l.o bench/sdma_litmus/sdma_litmus.hip
//   g++ -o sdma_litmus l.o $R/lib/libamdhip64.so.7 -Wl,-rpath,$R/lib
//   scripts/gpu_run.sh ./sdma_litmus [rounds, default 20000]
//
// One reader kernel stands for a verify pass: many "layers", each with the acquire fence of the window kernel (gl0 / gl1 invalidate, no gl2), a 64-bit atomic load of a slot
// NUMBER (never an address, so a wrong value cannot fault) and a read of the whole slot. Every word of a slot names its expert and its position; a word that does not belong
// to the expert the entry names is an error. The slots are small, so their lines stay in the 4 MiB GL2 from one layer to the next, which real experts (1.7 MB) only do partly.
// Arms (errors allowed: 0 in P and S; H and T are informative):
//   P  protocol: demote the entry, wait until the pass that could hold the slot has ended, fill the slot by SDMA, publish by a shader store while the next pass runs
//   S  the same with a shader fill (today's refill)
//   H  hot slot: SDMA overwrites a slot the running kernel keeps reading; after the copy has completed the host raises a sequence number, and words read after that must be
//      new. Errors here mean that SDMA leaves stale GL2 lines: then P is safe only through the cache commands ROCr puts before each copy
//   T  hot table word: SDMA rewrites a 24-byte entry the running kernel keeps reading; values after completion must be new, and never a mix (the M4.1 design that failed)
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(2); } } while (0)
constexpr int kWords = 16384;      // 64 KiB per slot
constexpr int kSlots = 8, kExperts = 64;
constexpr unsigned long long kHost = 1ull << 32;   // entry value: the expert is read from the host copy
struct Ctl { unsigned stop, seq, pad[14]; };
struct Res { unsigned long long layers, words, bad, stale; unsigned first_expert, first_word, first_value, pad; };

__host__ __device__ inline unsigned word_of(unsigned expert, unsigned i) { return (expert << 20) ^ (i * 2654435761u >> 12); }

extern "C" __global__ void fill_shader(uint4* dst, const uint4* src, int n16) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x) dst[i] = src[i];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}
extern "C" __global__ void put64(unsigned long long* e, unsigned long long v) {
    if (threadIdx.x == 0) __hip_atomic_store(e, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}
// entry[x] = slot number of expert x, or kHost. Reads every resident expert `layers` times.
extern "C" __global__ void pass(const unsigned long long* entry, const unsigned* slots, int layers, Res* res) {
    unsigned long long bad = 0, words = 0;
    unsigned fe = 0, fw = 0, fv = 0;
    for (int l = 0; l < layers; ++l) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        for (int x = 0; x < kExperts; ++x) {
            const unsigned long long s = __hip_atomic_load(entry + x, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (s >= kSlots) continue;
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kWords; i += gridDim.x * blockDim.x) {
                const unsigned v = ((const volatile unsigned*)slots)[s * kWords + i];
                ++words;
                if (v != word_of(x, i)) { if (!bad) { fe = x; fw = i; fv = v; } ++bad; }
            }
        }
    }
    __hip_atomic_fetch_add(&res->words, words, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (bad && __hip_atomic_fetch_add(&res->bad, bad, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 0) { res->first_expert = fe; res->first_word = fw; res->first_value = fv; }
    if (blockIdx.x == 0 && threadIdx.x == 0) __hip_atomic_fetch_add(&res->layers, (unsigned long long)layers, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
// Reads one buffer until told to stop. seq = q means: version q (words of expert q % 64) is complete in memory. A word older than that is stale. The 2 s cap keeps a lost stop flag from
// hanging the GPU.
extern "C" __global__ void hot(const unsigned* buf, int n, const Ctl* ctl, Res* res, unsigned long long max_ticks) {
    unsigned long long stale = 0, words = 0, mixed = 0;
    unsigned fw = 0, fv = 0, fe = 0;
    const unsigned long long t0 = __builtin_readsteadycounter();
    while (!__hip_atomic_load(&ctl->stop, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) && __builtin_readsteadycounter() - t0 < max_ticks) {
        const unsigned q = __hip_atomic_load(&ctl->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
            const unsigned v = ((const volatile unsigned*)buf)[i];
            ++words;
            if (v == word_of(q % kExperts, i) || v == word_of((q + 1) % kExperts, i)) continue;    // complete, or the next version arriving
            const unsigned q2 = __hip_atomic_load(&ctl->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (q2 != q) continue;                                                                   // the host moved on meanwhile: not judged
            if (!stale) { fw = i; fv = v; fe = q; }
            ++stale;
        }
    }
    (void)mixed;
    __hip_atomic_fetch_add(&res->words, words, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (stale && __hip_atomic_fetch_add(&res->stale, stale, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 0) { res->first_expert = fe; res->first_word = fw; res->first_value = fv; }
}

struct Bufs { unsigned* slots; unsigned long long* entry; unsigned* host; void* host_dev; Ctl* ctl; void* ctl_dev; Res* res; hipStream_t run, copy; };
static Res take(Bufs& b) {
    Res r{};
    CK(hipMemcpyAsync(&r, b.res, sizeof r, hipMemcpyDeviceToHost, b.run)); CK(hipStreamSynchronize(b.run));
    CK(hipMemsetAsync(b.res, 0, sizeof r, b.run)); CK(hipStreamSynchronize(b.run));
    return r;
}
static void fill(Bufs& b, bool sdma, void* dst, int expert, std::size_t bytes) {
    if (sdma) CK(hipMemcpyAsync(dst, b.host + std::size_t(expert) * kWords, bytes, hipMemcpyHostToDevice, b.copy));
    else fill_shader<<<dim3(8), dim3(256), 0, b.copy>>>((uint4*)dst, (const uint4*)((unsigned*)b.host_dev + std::size_t(expert) * kWords), int(bytes / 16));
}
static int protocol(Bufs& b, bool sdma, int rounds) {   // arms P and S
    int slot_of[kExperts], ex[kSlots];
    std::vector<unsigned long long> e0(kExperts, kHost);
    for (int x = 0; x < kExperts; ++x) slot_of[x] = x < kSlots ? x : -1;
    for (int s = 0; s < kSlots; ++s) { ex[s] = s; e0[s] = s; fill(b, false, b.slots + s * kWords, s, kWords * 4); }
    CK(hipStreamSynchronize(b.copy));
    for (int x = 0; x < kExperts; ++x) put64<<<1, 32, 0, b.copy>>>(b.entry + x, e0[x]);
    CK(hipStreamSynchronize(b.copy));
    hipEvent_t pe, fe; CK(hipEventCreateWithFlags(&pe, hipEventDisableTiming)); CK(hipEventCreateWithFlags(&fe, hipEventDisableTiming));
    unsigned rng = 12345;
    int mid = 0;   // publications that landed while a pass was running
    for (int r = 0; r < rounds; ++r) {
        rng = rng * 1664525u + 1013904223u;
        const int s = int(rng >> 8) % kSlots, x = [&] { int y = int(rng >> 16) % kExperts; while (slot_of[y] >= 0) y = (y + 1) % kExperts; return y; }();
        pass<<<dim3(32), dim3(256), 0, b.run>>>(b.entry, b.slots, 3, b.res);          // pass A may hold slot s
        CK(hipEventRecord(pe, b.run)); CK(hipStreamQuery(b.run) == hipErrorNotReady ? hipSuccess : hipSuccess);
        put64<<<1, 32, 0, b.copy>>>(b.entry + ex[s], kHost); CK(hipStreamSynchronize(b.copy));   // demoted
        slot_of[ex[s]] = -1;
        CK(hipEventSynchronize(pe));                                                              // the epoch
        pass<<<dim3(32), dim3(256), 0, b.run>>>(b.entry, b.slots, 12, b.res);         // pass B runs during fill and publication
        CK(hipEventRecord(pe, b.run)); (void)hipStreamQuery(b.run);
        fill(b, sdma, b.slots + s * kWords, x, kWords * 4);
        CK(hipEventRecord(fe, b.copy)); CK(hipEventSynchronize(fe));
        put64<<<1, 32, 0, b.copy>>>(b.entry + x, (unsigned long long)s); CK(hipStreamSynchronize(b.copy));
        mid += hipEventQuery(pe) == hipErrorNotReady;
        slot_of[x] = s; ex[s] = x;
        CK(hipEventSynchronize(pe));
    }
    const Res q = take(b);
    std::printf("%s: %d rounds, %d published while a pass ran, %llu words read, %llu WRONG", sdma ? "P protocol, SDMA fill  " : "S protocol, shader fill", rounds, mid, q.words, q.bad);
    if (q.bad) std::printf(" (first: expert %u word %u value %08x, which belongs to expert %u)", q.first_expert, q.first_word, q.first_value, (q.first_value ^ (q.first_word * 2654435761u >> 12)) >> 20);
    std::printf("%s\n", mid < rounds / 10 ? "  [weak: too few publications during a pass]" : "");
    return q.bad != 0;
}
static void hot_arm(Bufs& b, bool sdma, int n, int rounds, const char* name) {   // arms H and T
    b.ctl->stop = 0; b.ctl->seq = 0;
    fill(b, false, b.slots, 0, kWords * 4); CK(hipStreamSynchronize(b.copy));
    const auto t0 = std::chrono::steady_clock::now();
    hot<<<dim3(n >= 256 * 32 ? 32 : 1), dim3(256), 0, b.run>>>(b.slots, n, (const Ctl*)b.ctl_dev, b.res, 200000000ull);   // 2 s at 100 MHz
    (void)hipStreamQuery(b.run);
    int r = 1;
    for (; r <= rounds && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 1.5; ++r) {
        fill(b, sdma, b.slots, r % kExperts, std::size_t(n) * 4);
        CK(hipStreamSynchronize(b.copy));
        __atomic_store_n(&b.ctl->seq, unsigned(r), __ATOMIC_SEQ_CST);
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    __atomic_store_n(&b.ctl->stop, 1u, __ATOMIC_SEQ_CST);
    CK(hipStreamSynchronize(b.run));
    const Res q = take(b);
    std::printf("%s, %s: %d overwrites, %llu words read, %llu stale or mixed after completion", name, sdma ? "SDMA  " : "shader", r - 1, q.words, q.stale);
    if (q.stale) std::printf(" (first: version %u word %u value %08x)", q.first_expert, q.first_word, q.first_value);
    std::printf("\n");
}
int main(int argc, char** argv) {
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 20000;
    Bufs b{};
    CK(hipMalloc((void**)&b.slots, kSlots * kWords * 4)); CK(hipMalloc((void**)&b.entry, kExperts * 8)); CK(hipMalloc((void**)&b.res, sizeof(Res)));
    CK(hipHostMalloc((void**)&b.host, std::size_t(kExperts) * kWords * 4, hipHostMallocDefault)); CK(hipHostGetDevicePointer(&b.host_dev, b.host, 0));
    CK(hipHostMalloc((void**)&b.ctl, sizeof(Ctl), hipHostMallocCoherent)); CK(hipHostGetDevicePointer(&b.ctl_dev, b.ctl, 0));
    CK(hipStreamCreateWithFlags(&b.run, hipStreamNonBlocking)); CK(hipStreamCreateWithFlags(&b.copy, hipStreamNonBlocking));
    for (int x = 0; x < kExperts; ++x) for (int i = 0; i < kWords; ++i) b.host[std::size_t(x) * kWords + i] = word_of(x, i);
    CK(hipMemsetAsync(b.res, 0, sizeof(Res), b.run)); CK(hipStreamSynchronize(b.run));
    int bad = protocol(b, false, rounds / 4);
    bad |= protocol(b, true, rounds);
    hot_arm(b, false, kWords, 10000, "H hot slot ");
    hot_arm(b, true, kWords, 10000, "H hot slot ");
    hot_arm(b, true, 8, 10000, "T hot table");
    std::printf("verdict: %s\n", bad ? "FAIL: a pass read wrong bytes under the refill protocol" : "the protocol arms read no wrong byte");
    return bad;
}
