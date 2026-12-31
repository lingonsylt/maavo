#pragma once
// Device selection, streams, events and a plain device buffer (spec section 7).
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include "gpu/hip_check.h"

namespace maavo::gpu {

struct DeviceInfo {
    int index = -1;               // HIP device ordinal
    std::string name;             // marketing name, e.g. "AMD Radeon RX 7800 XT"
    std::string arch;             // gcnArchName without feature suffixes, e.g. "gfx1101"
    std::size_t vram_total = 0;   // bytes (hipDeviceProp totalGlobalMem)
    int compute_units = 0;
    int wave_size = 0;
    int clock_khz = 0;            // max engine clock as reported by HIP
    int l2_bytes = 0;
    int max_shared_per_block = 0;
};

// Picks the device whose gcnArchName starts with "gfx1101" and that has the most
// VRAM (the target machine also has an iGPU, gfx1036). Returns false with the
// reason in `why` if there is none (the engine only runs on its targets).
bool find_gfx1101(DeviceInfo& out, std::string& why);

// find_gfx1101() + hipSetDevice(). Throws std::runtime_error with the reason on failure.
DeviceInfo select_gfx1101();

// Free/total VRAM of the current device (hipMemGetInfo). Used by tests to skip when
// another process holds the GPU.
void vram_info(std::size_t& free_bytes, std::size_t& total_bytes);

// The VRAM of a card that no program holds, from the driver's counter: hipMemGetInfo does not see what other programs draw with. A look takes about 10 us; memory that is given back shows up within 50 ms.
class FreeVram {
public:
    explicit FreeVram(int device);   // HIP ordinal. Throws "unavailable: <reason>" when there is no such counter
    std::size_t operator()() const;
private:
    std::string used_;               // the file
    std::size_t total_ = 0;
};

class Event {
public:
    explicit Event(unsigned flags = hipEventDefault) { MAAVO_HIP(hipEventCreateWithFlags(&e_, flags)); }
    ~Event() { if (e_) (void)hipEventDestroy(e_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    hipEvent_t get() const { return e_; }
    void record(hipStream_t s = nullptr) { MAAVO_HIP(hipEventRecord(e_, s)); }
    void sync() { MAAVO_HIP(hipEventSynchronize(e_)); }
    // What is launched on s from now on starts after the last record() of the event
    void hold(hipStream_t s) const { MAAVO_HIP(hipStreamWaitEvent(s, e_, 0)); }
    // milliseconds from `start` to this event (both recorded and this one synchronised)
    float since(const Event& start) const {
        float ms = 0;
        MAAVO_HIP(hipEventElapsedTime(&ms, start.e_, e_));
        return ms;
    }
private:
    hipEvent_t e_ = nullptr;
};

// Owning device allocation (hipMalloc). The engine's arena (later) replaces this
// for the decode path; kernels and tests use it directly.
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t bytes) { alloc(bytes); }
    ~DeviceBuffer() { release(); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr; o.n_ = 0; }
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) { release(); p_ = o.p_; n_ = o.n_; o.p_ = nullptr; o.n_ = 0; }
        return *this;
    }
    void alloc(std::size_t bytes) {
        release();
        MAAVO_HIP(hipMalloc(&p_, bytes ? bytes : 1));
        n_ = bytes;
    }
    void release() { if (p_) { (void)hipFree(p_); p_ = nullptr; n_ = 0; } }
    void* data() const { return p_; }
    template <class T> T* as() const { return static_cast<T*>(p_); }
    std::size_t size() const { return n_; }
    void upload(const void* host, std::size_t bytes, std::size_t dst_off = 0) {
        MAAVO_HIP(hipMemcpy(static_cast<char*>(p_) + dst_off, host, bytes, hipMemcpyHostToDevice));
    }
    void download(void* host, std::size_t bytes, std::size_t src_off = 0) const {
        MAAVO_HIP(hipMemcpy(host, static_cast<const char*>(p_) + src_off, bytes, hipMemcpyDeviceToHost));
    }
    void zero() { MAAVO_HIP(hipMemset(p_, 0, n_)); }
private:
    void* p_ = nullptr;
    std::size_t n_ = 0;
};

// Owning pinned host allocation (hipHostMalloc), which kernels can read and write under its device address.
class PinnedBuffer {
public:
    PinnedBuffer() = default;
    explicit PinnedBuffer(std::size_t bytes) { ensure(bytes); }
    ~PinnedBuffer() { release(); }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    void ensure(std::size_t bytes) {   // at least so many bytes; growing loses the content
        if (bytes <= n_) return;
        release();
        MAAVO_HIP(hipHostMalloc(&host_, bytes, hipHostMallocDefault));
        MAAVO_HIP(hipHostGetDevicePointer(&dev_, host_, 0));
        n_ = bytes;
    }
    void release() { if (host_) (void)hipHostFree(host_); host_ = dev_ = nullptr; n_ = 0; }
    template <class T = std::uint8_t> T* host() const { return static_cast<T*>(host_); }
    template <class T = std::uint8_t> T* dev() const { return static_cast<T*>(dev_); }
    std::size_t size() const { return n_; }
private:
    void *host_ = nullptr, *dev_ = nullptr;
    std::size_t n_ = 0;
};

// Owning pinned host array. Kernels read and write it under the same address. Converts to a pointer to its first element.
template <class T>
class Pinned {
public:
    Pinned() = default;
    explicit Pinned(std::size_t n, unsigned flags = hipHostMallocDefault) { alloc(n, flags); }
    ~Pinned() { release(); }
    Pinned(Pinned&& o) noexcept : p_(std::exchange(o.p_, nullptr)) {}
    Pinned& operator=(Pinned&& o) noexcept { std::swap(p_, o.p_); return *this; }
    void alloc(std::size_t n, unsigned flags = hipHostMallocDefault) {
        release();
        void* p = nullptr;
        MAAVO_HIP(hipHostMalloc(&p, n * sizeof(T), flags));
        p_ = static_cast<T*>(p);
    }
    void release() { if (p_) (void)hipHostFree(p_); p_ = nullptr; }
    operator T*() const { return p_; }
    T* operator->() const { return p_; }
private:
    T* p_ = nullptr;
};

} // namespace maavo::gpu
