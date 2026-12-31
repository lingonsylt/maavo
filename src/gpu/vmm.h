#pragma once
// HIP virtual memory helper. A contiguous device virtual-address range whose chunks are backed by physical allocations (hipMemCreate) that are mapped ONCE, at engine open.
// Kernels see ordinary device pointers, so a buffer addressed as base + pos * row keeps its pointer however the physical memory is shared out.
//
// M7.4c: the driver's map / unmap / create / release are never called at runtime. Runtime remapping of physical memory between VA ranges (M7.2, M7.4, M7.4b) gave "Page not present" faults,
// chunks that were not usable right after hipMemMap, and NaN hidden states after a reset. Now every mapping is made at open:
//  * map_new(): chunks backed by new physical handles owned by the region (the expert-cache arena, the KV memory that is not shared);
//  * map_alias(): a chunk backed by a handle that another region owns (one physical handle in two VA ranges: the KV chunks that share the arena's top slot rows).
// Growing the KV and giving memory back are then purely logical (Engine::Impl::kv_grow_to / kv_shrink, ExpertCache::retire / unretire).
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpu/hip_check.h"

namespace maavo::gpu {

class VmmRegion {
public:
    VmmRegion() = default;
    ~VmmRegion() { release(); }
    VmmRegion(const VmmRegion&) = delete;
    VmmRegion& operator=(const VmmRegion&) = delete;
    VmmRegion(VmmRegion&& o) noexcept : base_(o.base_), va_(o.va_), chunk_(o.chunk_), ch_(std::move(o.ch_)) { o.base_ = nullptr; o.va_ = 0; o.ch_.clear(); }
    VmmRegion& operator=(VmmRegion&& o) noexcept {
        if (this != &o) { release(); base_ = o.base_; va_ = o.va_; chunk_ = o.chunk_; ch_ = std::move(o.ch_); o.base_ = nullptr; o.va_ = 0; o.ch_.clear(); }
        return *this;
    }

    // Recommended physical granularity (2 MiB on this machine); chunk sizes are multiples of it.
    static std::size_t granularity() {
        hipMemAllocationProp prop = make_prop();
        std::size_t g = 0;
        MAAVO_HIP(hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityRecommended));
        return g;
    }

    // Reserves `va_bytes` of address space (rounded up to `chunk`); nothing is mapped yet. chunk must be a multiple of the granularity.
    void reserve(std::size_t va_bytes, std::size_t chunk) {
        release();
        const std::size_t g = granularity();
        if (chunk == 0 || chunk % g != 0) throw std::runtime_error("vmm: chunk " + std::to_string(chunk) + " is not a multiple of the granularity " + std::to_string(g));
        chunk_ = chunk;
        va_ = (va_bytes + chunk - 1) / chunk * chunk;
        void* p = nullptr;
        MAAVO_HIP(hipMemAddressReserve(&p, va_ ? va_ : chunk, 0, nullptr, 0));
        base_ = static_cast<std::uint8_t*>(p);
        ch_.assign(va_ / chunk_, Chunk{});
    }

    // Open time only. Maps chunks [first, first + count) to new physical allocations owned by this region and makes them read-write. Throws "unavailable: ..." when the driver refuses.
    void map_new(std::size_t first, std::size_t count) {
        check_range(first, count);
        hipMemAllocationProp prop = make_prop();
        for (std::size_t i = first; i < first + count; ++i) {
            if (ch_[i].state) throw std::logic_error("vmm: chunk " + std::to_string(i) + " is already mapped");
            hipMemGenericAllocationHandle_t h{};
            const hipError_t e = hipMemCreate(&h, chunk_, &prop, 0);
            if (e != hipSuccess) throw std::runtime_error(std::string("unavailable: vmm: hipMemCreate failed (") + hipGetErrorString(e) + ")");
            const hipError_t m = hipMemMap(base_ + i * chunk_, chunk_, 0, h, 0);
            if (m != hipSuccess) { (void)hipMemRelease(h); throw std::runtime_error(std::string("unavailable: vmm: hipMemMap failed (") + hipGetErrorString(m) + ")"); }
            ch_[i] = Chunk{h, kOwned};
        }
        set_access(first, count);
    }

    // Open time only. Maps chunk `idx` to a physical allocation that another region owns (that region must outlive this one, and be released after it), or an earlier chunk of this one. Call set_access() for the run afterwards.
    void map_alias(std::size_t idx, hipMemGenericAllocationHandle_t h) {
        check_range(idx, 1);
        if (ch_[idx].state) throw std::logic_error("vmm: chunk " + std::to_string(idx) + " is already mapped");
        const hipError_t m = hipMemMap(base_ + idx * chunk_, chunk_, 0, h, 0);
        if (m != hipSuccess) throw std::runtime_error(std::string("unavailable: vmm: hipMemMap (alias) failed (") + hipGetErrorString(m) + ")");
        ch_[idx] = Chunk{h, kAlias};
    }

    // Makes the mapped chunks [first, first + count) read-write for this device.
    void set_access(std::size_t first, std::size_t count) {
        if (!count) return;
        check_range(first, count);
        hipMemAccessDesc ad{};
        ad.location = make_prop().location;
        ad.flags = hipMemAccessFlagsProtReadWrite;
        const hipError_t a = hipMemSetAccess(base_ + first * chunk_, count * chunk_, &ad, 1);
        if (a != hipSuccess) throw std::runtime_error(std::string("unavailable: vmm: hipMemSetAccess failed (") + hipGetErrorString(a) + ")");
    }

    hipMemGenericAllocationHandle_t handle(std::size_t idx) const { check_range(idx, 1); return ch_[idx].h; }
    bool mapped_chunk(std::size_t idx) const { return idx < ch_.size() && ch_[idx].state != 0; }

    std::uint8_t* base() const { return base_; }
    std::size_t chunks() const { return ch_.size(); }
    std::size_t reserved() const { return va_; }
    std::size_t chunk() const { return chunk_; }
    // bytes backed by physical allocations this region owns
    std::size_t owned_bytes() const { std::size_t n = 0; for (const Chunk& c : ch_) n += c.state == kOwned ? chunk_ : 0; return n; }

    void release() {
        if (!base_) return;
        bool any = false;
        for (const Chunk& c : ch_) any = any || c.state;
        if (any) (void)hipDeviceSynchronize();   // hipMemUnmap does not wait for work in flight on the range
        for (std::size_t i = ch_.size(); i-- > 0;) {
            if (!ch_[i].state) continue;
            (void)hipMemUnmap(base_ + i * chunk_, chunk_);
            if (ch_[i].state == kOwned) (void)hipMemRelease(ch_[i].h);
        }
        ch_.clear();
        (void)hipMemAddressFree(base_, va_ ? va_ : chunk_);
        base_ = nullptr;
        va_ = 0;
    }

private:
    static constexpr std::uint8_t kOwned = 1, kAlias = 2;
    struct Chunk {
        hipMemGenericAllocationHandle_t h{};
        std::uint8_t state = 0;   // 0 unmapped, kOwned, kAlias
    };
    void check_range(std::size_t first, std::size_t count) const {
        if (first + count > ch_.size()) throw std::logic_error("vmm: chunks " + std::to_string(first) + ".." + std::to_string(first + count) + " exceed the reserved range of " + std::to_string(ch_.size()));
    }
    static hipMemAllocationProp make_prop() {
        int dev = 0;
        MAAVO_HIP(hipGetDevice(&dev));
        hipMemAllocationProp prop{};
        prop.type = hipMemAllocationTypePinned;
        prop.location.type = hipMemLocationTypeDevice;
        prop.location.id = dev;
        return prop;
    }

    std::uint8_t* base_ = nullptr;
    std::size_t va_ = 0, chunk_ = 0;
    std::vector<Chunk> ch_;
};

} // namespace maavo::gpu
