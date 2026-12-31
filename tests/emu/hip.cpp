// The part of the HIP runtime that the engine and its tests use, for the emulated device. Everything is finished when a call returns, so streams and events only keep order and time.
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif
#include <hip/hip_runtime_api.h>

#include "emu.h"

namespace {

constexpr std::size_t kPage = 4096, kGranule = std::size_t(2) << 20;
std::size_t round_up(std::size_t n, std::size_t to) { return (n + to - 1) / to * to; }

std::size_t vram() {
    static const std::size_t n = [] { const char* e = std::getenv("MAAVO_EMU_VRAM_MIB"); return (e && *e ? static_cast<std::size_t>(std::atoll(e)) : std::size_t(16368)) << 20; }();
    return n;
}
std::atomic<std::size_t> g_used{0};
std::mutex g_mutex;

// Allocations: whole pages behind which nothing is mapped. What the caller did not ask for is filled, so that a kernel which reads memory nobody wrote gets no zeros.
struct Block { std::size_t mapped = 0; bool device = false; };
std::map<void*, Block>& blocks() { static auto* m = new std::map<void*, Block>; return *m; }

hipError_t allocate(void** out, std::size_t n, bool device) {
    if (!out) return hipErrorInvalidValue;
    *out = nullptr;
    if (n == 0) return hipSuccess;
    const std::size_t bytes = round_up(n, kPage);
    if (device && g_used + bytes > vram()) return hipErrorOutOfMemory;
    void* const m = mmap(nullptr, bytes + kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m == MAP_FAILED) return hipErrorOutOfMemory;
    mprotect(static_cast<char*>(m) + bytes, kPage, PROT_NONE);
    if (n <= (std::size_t(64) << 20)) std::memset(m, 0xcd, bytes);
    const std::lock_guard lock(g_mutex);
    blocks()[m] = {bytes, device};
    if (device) g_used += bytes;
    emu::ranges().add(m, n);
    *out = m;
    return hipSuccess;
}
hipError_t release(void* p) {
    if (!p) return hipSuccess;
    const std::lock_guard lock(g_mutex);
    const auto b = blocks().find(p);
    if (b == blocks().end()) return hipErrorInvalidValue;
    emu::ranges().drop(p);
    munmap(p, b->second.mapped + kPage);
    if (b->second.device) g_used -= b->second.mapped;
    blocks().erase(b);
    return hipSuccess;
}

// Memory that is mapped into reserved addresses: neighbours count as one range for kernels
struct Reserved { std::size_t bytes = 0; void* raw = nullptr; std::size_t raw_bytes = 0; std::map<std::size_t, std::size_t> mapped; std::vector<void*> runs; };
std::map<char*, Reserved>& reserved() { static auto* m = new std::map<char*, Reserved>; return *m; }
struct Physical { int fd = -1; std::size_t bytes = 0; };

std::pair<char* const, Reserved>* reserved_at(void* p) {
    auto it = reserved().upper_bound(static_cast<char*>(p));
    if (it == reserved().begin()) return nullptr;
    --it;
    return static_cast<char*>(p) < it->first + it->second.bytes ? &*it : nullptr;
}
void publish(std::pair<char* const, Reserved>& r) {
    for (void* p : r.second.runs) emu::ranges().drop(p);
    r.second.runs.clear();
    for (auto m = r.second.mapped.begin(); m != r.second.mapped.end();) {
        const std::size_t from = m->first;
        std::size_t to = from;
        while (m != r.second.mapped.end() && m->first == to) { to += m->second; ++m; }
        emu::ranges().add(r.first + from, to - from);
        r.second.runs.push_back(r.first + from);
    }
}

// Copies and fills must stay in the memory of the device as kernels do
bool fits(const void* p, std::size_t n) {
    const auto a = reinterpret_cast<emu::u64>(p);
    if (n == 0 || !emu::ranges().has(a, a + 1) || emu::ranges().has(a, a + n)) return true;
    std::fprintf(stderr, "emulated device: a copy of %zu bytes at %p leaves its memory\n", n, p);
    return false;
}
hipError_t copy(void* to, const void* from, std::size_t n) {
    if (!fits(to, n) || !fits(from, n)) return hipErrorInvalidValue;
    std::memmove(to, from, n);
    return hipSuccess;
}
hipError_t fill(void* to, int value, std::size_t n) {
    if (!fits(to, n)) return hipErrorInvalidValue;
    std::memset(to, value, n);
    return hipSuccess;
}

struct Event { std::chrono::steady_clock::time_point at{}; bool recorded = false; };
struct Stream { int unused = 0; };

template <class To, class From> To as(From p) { return reinterpret_cast<To>(p); }

} // namespace

extern "C" {

// ---- device
hipError_t hipGetDeviceCount(int* n) { *n = 1; return hipSuccess; }
hipError_t hipGetDevice(int* d) { *d = 0; return hipSuccess; }
hipError_t hipSetDevice(int d) { return d == 0 ? hipSuccess : hipErrorInvalidDevice; }
static std::atomic<unsigned> g_flags{0};
hipError_t hipSetDeviceFlags(unsigned f) { g_flags = f; return hipSuccess; }
hipError_t hipGetDeviceFlags(unsigned* f) { *f = g_flags; return hipSuccess; }
hipError_t hipDeviceSynchronize() { return hipSuccess; }
hipError_t hipDeviceGetStreamPriorityRange(int* least, int* greatest) { *least = 1; *greatest = -1; return hipSuccess; }
hipError_t hipDeviceGetAttribute(int* v, hipDeviceAttribute_t a, int) {
    if (a == hipDeviceAttributeCooperativeLaunch) *v = 1;
    else if (a == hipDeviceAttributeWallClockRate) *v = 100000;
    else return hipErrorInvalidValue;
    return hipSuccess;
}
hipError_t hipGetDevicePropertiesR0600(hipDeviceProp_tR0600* p, int) {
    std::memset(p, 0, sizeof *p);
    std::snprintf(p->name, sizeof p->name, "emulated gfx1101");
    std::snprintf(p->gcnArchName, sizeof p->gcnArchName, "gfx1101");
    p->totalGlobalMem = vram();
    p->multiProcessorCount = 60;
    p->warpSize = 32;
    p->clockRate = 2430000;
    p->l2CacheSize = 4 << 20;
    p->sharedMemPerBlock = 65536;
    p->maxThreadsPerBlock = 1024;
    return hipSuccess;
}
hipError_t hipMemGetInfo(std::size_t* free, std::size_t* total) { *total = vram(); *free = vram() - g_used; return hipSuccess; }

// ---- errors
const char* hipGetErrorName(hipError_t e) {
    switch (e) {
        case hipSuccess: return "hipSuccess";
        case hipErrorInvalidValue: return "hipErrorInvalidValue";
        case hipErrorOutOfMemory: return "hipErrorOutOfMemory";
        case hipErrorNotFound: return "hipErrorNotFound";
        case hipErrorNotReady: return "hipErrorNotReady";
        case hipErrorInvalidDevice: return "hipErrorInvalidDevice";
        case hipErrorInvalidImage: return "hipErrorInvalidImage";
        default: return "hipError (emulated)";
    }
}
const char* hipGetErrorString(hipError_t e) { return hipGetErrorName(e); }

// ---- memory
hipError_t hipMalloc(void** p, std::size_t n) { return allocate(p, n, true); }
hipError_t hipFree(void* p) { return release(p); }
hipError_t hipHostMalloc(void** p, std::size_t n, unsigned) { return allocate(p, n, false); }
hipError_t hipHostFree(void* p) { return release(p); }
hipError_t hipHostGetDevicePointer(void** d, void* h, unsigned) { *d = h; return hipSuccess; }

hipError_t hipMemGetAllocationGranularity(std::size_t* g, const hipMemAllocationProp*, hipMemAllocationGranularity_flags) { *g = kGranule; return hipSuccess; }
hipError_t hipMemAddressReserve(void** out, std::size_t n, std::size_t, void*, unsigned long long) {
    if (n == 0 || n % kGranule) return hipErrorInvalidValue;
    const std::size_t raw = n + 2 * kGranule;
    void* const m = mmap(nullptr, raw, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m == MAP_FAILED) return hipErrorOutOfMemory;
    char* const base = as<char*>(round_up(as<std::size_t>(m) + 1, kGranule));
    const std::lock_guard lock(g_mutex);
    Reserved& r = reserved()[base];
    r.bytes = n;
    r.raw = m;
    r.raw_bytes = raw;
    *out = base;
    return hipSuccess;
}
hipError_t hipMemAddressFree(void* p, std::size_t) {
    const std::lock_guard lock(g_mutex);
    const auto r = reserved().find(static_cast<char*>(p));
    if (r == reserved().end() || !r->second.mapped.empty()) return hipErrorInvalidValue;
    munmap(r->second.raw, r->second.raw_bytes);
    reserved().erase(r);
    return hipSuccess;
}
hipError_t hipMemCreate(hipMemGenericAllocationHandle_t* h, std::size_t n, const hipMemAllocationProp*, unsigned long long) {
    if (n == 0 || n % kGranule) return hipErrorInvalidValue;
    if (g_used + n > vram()) return hipErrorOutOfMemory;
    const int fd = memfd_create("emulated VRAM", MFD_CLOEXEC);
    if (fd < 0 || ftruncate(fd, static_cast<off_t>(n)) != 0) return hipErrorOutOfMemory;
    g_used += n;
    *h = as<hipMemGenericAllocationHandle_t>(new Physical{fd, n});
    return hipSuccess;
}
hipError_t hipMemRelease(hipMemGenericAllocationHandle_t h) {   // the memory lives on while it is mapped
    auto* const p = as<Physical*>(h);
    close(p->fd);
    g_used -= p->bytes;
    delete p;
    return hipSuccess;
}
hipError_t hipMemMap(void* at, std::size_t n, std::size_t offset, hipMemGenericAllocationHandle_t h, unsigned long long) {
    const std::lock_guard lock(g_mutex);
    auto* const r = reserved_at(at);
    if (!r) return hipErrorInvalidValue;
    const std::size_t from = static_cast<std::size_t>(static_cast<char*>(at) - r->first);
    if (from + n > r->second.bytes || r->second.mapped.count(from)) return hipErrorInvalidValue;
    if (mmap(at, n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, as<Physical*>(h)->fd, static_cast<off_t>(offset)) == MAP_FAILED) return hipErrorOutOfMemory;
    r->second.mapped[from] = n;
    publish(*r);
    return hipSuccess;
}
hipError_t hipMemSetAccess(void*, std::size_t, const hipMemAccessDesc*, std::size_t) { return hipSuccess; }
hipError_t hipMemUnmap(void* at, std::size_t n) {
    const std::lock_guard lock(g_mutex);
    auto* const r = reserved_at(at);
    if (!r) return hipErrorInvalidValue;
    const std::size_t from = static_cast<std::size_t>(static_cast<char*>(at) - r->first);
    const auto m = r->second.mapped.find(from);
    if (m == r->second.mapped.end() || m->second != n) return hipErrorInvalidValue;
    mmap(at, n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
    r->second.mapped.erase(m);
    publish(*r);
    return hipSuccess;
}

hipError_t hipMemcpy(void* to, const void* from, std::size_t n, hipMemcpyKind) { return copy(to, from, n); }
hipError_t hipMemcpyAsync(void* to, const void* from, std::size_t n, hipMemcpyKind, hipStream_t) { return copy(to, from, n); }
hipError_t hipMemcpyHtoD(hipDeviceptr_t to, const void* from, std::size_t n) { return copy(to, from, n); }
hipError_t hipMemcpyDtoH(void* to, hipDeviceptr_t from, std::size_t n) { return copy(to, from, n); }
hipError_t hipMemset(void* to, int value, std::size_t n) { return fill(to, value, n); }
hipError_t hipMemsetAsync(void* to, int value, std::size_t n, hipStream_t) { return fill(to, value, n); }
hipError_t hipMemsetD32Async(hipDeviceptr_t to, int value, std::size_t count, hipStream_t) {
    if (!fits(to, 4 * count)) return hipErrorInvalidValue;
    std::fill_n(static_cast<int*>(to), count, value);
    return hipSuccess;
}

// ---- streams and events
hipError_t hipStreamCreate(hipStream_t* s) { *s = as<hipStream_t>(new Stream); return hipSuccess; }
hipError_t hipStreamCreateWithFlags(hipStream_t* s, unsigned) { return hipStreamCreate(s); }
hipError_t hipStreamCreateWithPriority(hipStream_t* s, unsigned, int) { return hipStreamCreate(s); }
hipError_t hipStreamDestroy(hipStream_t s) { delete as<Stream*>(s); return hipSuccess; }
hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
hipError_t hipStreamQuery(hipStream_t) { return hipSuccess; }
hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned) { return hipSuccess; }
hipError_t hipEventCreate(hipEvent_t* e) { *e = as<hipEvent_t>(new Event); return hipSuccess; }
hipError_t hipEventCreateWithFlags(hipEvent_t* e, unsigned) { return hipEventCreate(e); }
hipError_t hipEventDestroy(hipEvent_t e) { delete as<Event*>(e); return hipSuccess; }
hipError_t hipEventRecord(hipEvent_t e, hipStream_t) { *as<Event*>(e) = {std::chrono::steady_clock::now(), true}; return hipSuccess; }
hipError_t hipEventQuery(hipEvent_t) { return hipSuccess; }
hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
hipError_t hipEventElapsedTime(float* ms, hipEvent_t a, hipEvent_t b) {
    const Event &x = *as<Event*>(a), &y = *as<Event*>(b);
    if (!x.recorded || !y.recorded) return hipErrorInvalidHandle;
    *ms = std::chrono::duration<float, std::milli>(y.at - x.at).count();
    return hipSuccess;
}

// ---- code
hipError_t hipModuleLoadData(hipModule_t* m, const void* image) {
    try {
        *m = as<hipModule_t>(new emu::Program(image));
        return hipSuccess;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "emulated device: %s\n", e.what());
        return hipErrorInvalidImage;
    }
}
hipError_t hipModuleUnload(hipModule_t m) { delete as<emu::Program*>(m); return hipSuccess; }
hipError_t hipModuleGetFunction(hipFunction_t* f, hipModule_t m, const char* name) {
    const emu::Kernel* const k = as<emu::Program*>(m)->kernel(name);
    *f = as<hipFunction_t>(const_cast<emu::Kernel*>(k));
    return k ? hipSuccess : hipErrorNotFound;
}
hipError_t hipKernelGetParamInfo(hipKernel_t f, std::size_t i, std::size_t* offset, std::size_t* size) {
    for (const emu::Kernel::Arg& a : as<const emu::Kernel*>(f)->args)
        if (!a.kind.starts_with("hidden_") && i-- == 0) {
            *offset = a.offset;
            *size = a.size;
            return hipSuccess;
        }
    return hipErrorInvalidValue;
}
hipError_t hipModuleGetGlobal(hipDeviceptr_t* p, std::size_t* n, hipModule_t m, const char* name) {
    std::size_t bytes = 0;
    void* const s = as<emu::Program*>(m)->symbol(name, bytes);
    if (p) *p = s;
    if (n) *n = bytes;
    return s ? hipSuccess : hipErrorNotFound;
}
static hipError_t start(hipFunction_t f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, void** args, bool together) {
    if (!f || gx * gy * gz == 0 || bx * by * bz == 0 || bx * by * bz > 1024) return hipErrorInvalidValue;
    emu::launch(*as<const emu::Kernel*>(f), {gx, gy, gz}, {bx, by, bz}, args, together);
    return hipSuccess;
}
hipError_t hipModuleLaunchKernel(hipFunction_t f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned, hipStream_t, void** args, void**) {
    return start(f, gx, gy, gz, bx, by, bz, args, false);
}
hipError_t hipModuleLaunchCooperativeKernel(hipFunction_t f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned, hipStream_t, void** args) {
    return start(f, gx, gy, gz, bx, by, bz, args, true);
}

} // extern "C"
