// The part of the HIP runtime that the engine and its tests use, for the emulated device. The device works beside the host, on a thread of its own: launches, asynchronous copies and events one after
// the other, in the order of the calls. That is one of the orders in which the hardware may do it, whatever the streams. A blocking call waits for all of it first, as the null stream does.
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif
#include <hip/hip_runtime_api.h>

#include "emu.h"

namespace {

class Device {
public:
    // Returns the number of the job
    emu::u64 add(std::function<void()> job) {
        const std::lock_guard lock(m_);
        if (!thread_.joinable()) thread_ = std::thread([this] { work(); });
        jobs_.push_back(std::move(job));
        more_.notify_one();
        return ++asked_;
    }
    bool ended(emu::u64 job) const { return done_ >= job; }
    void wait(emu::u64 job) {
        std::unique_lock lock(m_);
        idle_.wait(lock, [&] { return ended(job); });
    }
    void drain() {
        std::unique_lock lock(m_);
        idle_.wait(lock, [&] { return ended(asked_); });
    }

private:
    void work() {
        for (std::unique_lock lock(m_);;) {
            more_.wait(lock, [&] { return !jobs_.empty(); });
            const std::function<void()> job = std::move(jobs_.front());
            jobs_.pop_front();
            lock.unlock();
            job();
            lock.lock();
            ++done_;
            idle_.notify_all();
        }
    }
    std::mutex m_;
    std::condition_variable more_, idle_;
    std::deque<std::function<void()>> jobs_;
    emu::u64 asked_ = 0;
    std::atomic<emu::u64> done_{0};
    std::thread thread_;
};
Device& device() { static auto* d = new Device; return *d; }   // never destroyed: its thread runs to the end of the process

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
    device().drain();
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

struct Event { std::chrono::steady_clock::time_point at{}; emu::u64 job = 0; };   // job 0: not recorded
struct Stream { emu::u64 last = 0; };
std::set<Stream*>& streams() { static std::set<Stream*> s; return s; }
// The stream behind a handle. The runtime answers with an error when it has been destroyed, and nobody looks at the errors of a destructor
Stream& stream_of(hipStream_t s) {
    const std::lock_guard lock(g_mutex);
    const auto p = streams().find(reinterpret_cast<Stream*>(s));
    if (p != streams().end()) return **p;
    std::fprintf(stderr, "emulated device: a call for a stream that does not exist (any more)\n");
    std::abort();
}
void queue(hipStream_t s, std::function<void()> job) {
    Stream* const x = s ? &stream_of(s) : nullptr;
    const emu::u64 n = device().add(std::move(job));
    if (x) x->last = n;
}
hipError_t copy_now(void* to, const void* from, std::size_t n) {
    device().drain();
    return copy(to, from, n);
}
hipError_t fill_now(void* to, int value, std::size_t n) {
    device().drain();
    return fill(to, value, n);
}
bool ours(const void* p) { const auto a = reinterpret_cast<emu::u64>(p); return emu::ranges().has(a, a + 1); }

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
hipError_t hipDeviceSynchronize() { device().drain(); return hipSuccess; }
hipError_t hipDeviceGetStreamPriorityRange(int* least, int* greatest) { *least = 1; *greatest = -1; return hipSuccess; }
hipError_t hipDeviceGetAttribute(int* v, hipDeviceAttribute_t a, int) {
    if (a == hipDeviceAttributeCooperativeLaunch) *v = 1;
    if (a == hipDeviceAttributeWallClockRate) *v = 100000;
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
    device().drain();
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
    device().drain();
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

hipError_t hipMemcpy(void* to, const void* from, std::size_t n, hipMemcpyKind) { return copy_now(to, from, n); }
hipError_t hipMemcpyAsync(void* to, const void* from, std::size_t n, hipMemcpyKind, hipStream_t s) {
    if (!ours(to) || !ours(from)) return copy_now(to, from, n);   // memory that is not pinned: the caller may do with it what it likes when the call returns
    if (!fits(to, n) || !fits(from, n)) return hipErrorInvalidValue;
    queue(s, [=] { std::memmove(to, from, n); });
    return hipSuccess;
}
hipError_t hipMemcpyHtoD(hipDeviceptr_t to, const void* from, std::size_t n) { return copy_now(to, from, n); }
hipError_t hipMemcpyDtoH(void* to, hipDeviceptr_t from, std::size_t n) { return copy_now(to, from, n); }
hipError_t hipMemset(void* to, int value, std::size_t n) { return fill_now(to, value, n); }
hipError_t hipMemsetAsync(void* to, int value, std::size_t n, hipStream_t s) {
    if (!fits(to, n)) return hipErrorInvalidValue;
    queue(s, [=] { std::memset(to, value, n); });
    return hipSuccess;
}
hipError_t hipMemsetD32Async(hipDeviceptr_t to, int value, std::size_t count, hipStream_t s) {
    if (!fits(to, 4 * count)) return hipErrorInvalidValue;
    queue(s, [=] { std::fill_n(static_cast<int*>(to), count, value); });
    return hipSuccess;
}

// ---- streams and events
hipError_t hipStreamCreate(hipStream_t* s) {
    const std::lock_guard lock(g_mutex);
    *s = as<hipStream_t>(*streams().insert(new Stream).first);
    return hipSuccess;
}
hipError_t hipStreamCreateWithFlags(hipStream_t* s, unsigned) { return hipStreamCreate(s); }
hipError_t hipStreamCreateWithPriority(hipStream_t* s, unsigned, int) { return hipStreamCreate(s); }
hipError_t hipStreamDestroy(hipStream_t s) {
    Stream* const x = &stream_of(s);
    device().drain();
    const std::lock_guard lock(g_mutex);
    streams().erase(x);
    delete x;
    return hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t s) { if (s) device().wait(stream_of(s).last); else device().drain(); return hipSuccess; }
hipError_t hipStreamQuery(hipStream_t s) { return device().ended(stream_of(s).last) ? hipSuccess : hipErrorNotReady; }
hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned) { return hipSuccess; }   // what was recorded before runs before
hipError_t hipEventCreate(hipEvent_t* e) { *e = as<hipEvent_t>(new Event); return hipSuccess; }
hipError_t hipEventCreateWithFlags(hipEvent_t* e, unsigned) { return hipEventCreate(e); }
hipError_t hipEventDestroy(hipEvent_t e) { device().wait(as<Event*>(e)->job); delete as<Event*>(e); return hipSuccess; }
hipError_t hipEventRecord(hipEvent_t e, hipStream_t s) {
    Event* const x = as<Event*>(e);
    device().wait(x->job);
    x->job = device().add([x] { x->at = std::chrono::steady_clock::now(); });
    if (s) stream_of(s).last = x->job;
    return hipSuccess;
}
hipError_t hipEventQuery(hipEvent_t e) { return device().ended(as<Event*>(e)->job) ? hipSuccess : hipErrorNotReady; }
hipError_t hipEventSynchronize(hipEvent_t e) { device().wait(as<Event*>(e)->job); return hipSuccess; }
hipError_t hipEventElapsedTime(float* ms, hipEvent_t a, hipEvent_t b) {
    const Event &x = *as<Event*>(a), &y = *as<Event*>(b);
    if (!x.job || !y.job) return hipErrorInvalidHandle;
    if (!device().ended(x.job) || !device().ended(y.job)) return hipErrorNotReady;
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
hipError_t hipModuleUnload(hipModule_t m) { device().drain(); delete as<emu::Program*>(m); return hipSuccess; }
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
hipError_t hipModuleLaunchKernel(hipFunction_t f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned, hipStream_t s, void** args, void**) {
    if (!f || gx * gy * gz == 0 || bx * by * bz == 0 || bx * by * bz > 1024) return hipErrorInvalidValue;
    const emu::Kernel& k = *as<const emu::Kernel*>(f);
    struct Args { std::vector<std::vector<char>> bytes; std::vector<void*> at; };
    const auto a = std::make_shared<Args>();
    for (const emu::Kernel::Arg& p : k.args) {
        if (p.kind.starts_with("hidden_")) continue;
        const char* const from = static_cast<const char*>(args[a->bytes.size()]);
        a->bytes.emplace_back(from, from + p.size);
    }
    for (auto& b : a->bytes) a->at.push_back(b.data());
    queue(s, [=, &k] {
        constexpr unsigned kTogether = 64;   // workgroups that surely fit on the card at once: they may wait for each other
        emu::launch(k, {gx, gy, gz}, {bx, by, bz}, a->at.data(), gx * gy * gz <= kTogether);
    });
    return hipSuccess;
}
hipError_t hipModuleLaunchCooperativeKernel(hipFunction_t f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned flags, hipStream_t s, void** args) {
    return hipModuleLaunchKernel(f, gx, gy, gz, bx, by, bz, flags, s, args, nullptr);
}

} // extern "C"
