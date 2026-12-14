// Task 7 (stretch): dispatch through the HSA runtime directly (own AQL queue, kernel-dispatch
// packets, barrier-AND packets). Measures the per-packet sustained rate and a 400-packet chain.
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <fstream>
#include <sstream>

#include "common.h"

namespace {
struct Hsa {
    hsa_agent_t gpu{}, cpu{};
    bool have_gpu = false, have_cpu = false;
    hsa_queue_t* q = nullptr;
    hsa_region_t kernarg_region{};
    bool have_kernarg = false;
    hsa_amd_memory_pool_t dev_pool{};
    bool have_pool = false;
    uint64_t ko_empty = 0, ko_tiny = 0;
    uint32_t kasz_empty = 0, kasz_tiny = 0;
};

#define HS(call, what)                                                                                 \
    do {                                                                                               \
        hsa_status_t s_ = (call);                                                                      \
        if (s_ != HSA_STATUS_SUCCESS) {                                                                \
            const char* m_ = nullptr;                                                                  \
            hsa_status_string(s_, &m_);                                                                \
            throw std::string(what) + ": " + (m_ ? m_ : "?") + " (" + std::to_string((int)s_) + ")";  \
        }                                                                                              \
    } while (0)

hsa_status_t agent_cb(hsa_agent_t a, void* data) {
    Hsa* h = (Hsa*)data;
    hsa_device_type_t t;
    hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
    if (t == HSA_DEVICE_TYPE_GPU && !h->have_gpu) {
        char name[64] = {0};
        hsa_agent_get_info(a, HSA_AGENT_INFO_NAME, name);
        if (std::strcmp(name, "gfx1101") == 0) { h->gpu = a; h->have_gpu = true; }
    } else if (t == HSA_DEVICE_TYPE_CPU && !h->have_cpu) {
        h->cpu = a; h->have_cpu = true;
    }
    return HSA_STATUS_SUCCESS;
}
hsa_status_t pool_cb(hsa_amd_memory_pool_t p, void* data) {
    Hsa* h = (Hsa*)data;
    hsa_amd_segment_t seg;
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    uint32_t flags = 0;
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && !h->have_pool) { h->dev_pool = p; h->have_pool = true; }
    return HSA_STATUS_SUCCESS;
}
hsa_status_t region_cb(hsa_region_t r, void* data) {
    Hsa* h = (Hsa*)data;
    hsa_region_segment_t seg;
    hsa_region_get_info(r, HSA_REGION_INFO_SEGMENT, &seg);
    if (seg != HSA_REGION_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    uint32_t flags = 0;
    hsa_region_get_info(r, HSA_REGION_INFO_GLOBAL_FLAGS, &flags);
    if ((flags & HSA_REGION_GLOBAL_FLAG_KERNARG) && !h->have_kernarg) { h->kernarg_region = r; h->have_kernarg = true; }
    return HSA_STATUS_SUCCESS;
}

// Enqueue a kernel-dispatch packet. `ring` = ring the doorbell now. Returns packet index.
uint64_t submit_dispatch(hsa_queue_t* q, uint64_t ko, void* kernarg, uint32_t nwg, hsa_signal_t sig, bool barrier,
                         hsa_fence_scope_t acq, hsa_fence_scope_t rel, bool ring) {
    uint64_t idx = hsa_queue_add_write_index_relaxed(q, 1);
    while (idx - hsa_queue_load_read_index_relaxed(q) >= q->size) {}
    auto* p = (hsa_kernel_dispatch_packet_t*)q->base_address + (idx & (q->size - 1));
    p->workgroup_size_x = 256; p->workgroup_size_y = 1; p->workgroup_size_z = 1;
    p->reserved0 = 0;
    p->grid_size_x = nwg * 256; p->grid_size_y = 1; p->grid_size_z = 1;
    p->private_segment_size = 0; p->group_segment_size = 0;
    p->kernel_object = ko; p->kernarg_address = kernarg; p->reserved2 = 0;
    p->completion_signal = sig;
    uint16_t header = (uint16_t)((HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                                 ((barrier ? 1 : 0) << HSA_PACKET_HEADER_BARRIER) |
                                 (acq << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                                 (rel << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
    uint16_t setup = 1;  // 1 dimension
    __atomic_store_n((uint32_t*)p, (uint32_t)header | ((uint32_t)setup << 16), __ATOMIC_RELEASE);
    if (ring) hsa_signal_store_relaxed(q->doorbell_signal, idx);
    return idx;
}

uint64_t submit_barrier_and(hsa_queue_t* q, hsa_signal_t dep, bool ring) {
    uint64_t idx = hsa_queue_add_write_index_relaxed(q, 1);
    while (idx - hsa_queue_load_read_index_relaxed(q) >= q->size) {}
    auto* p = (hsa_barrier_and_packet_t*)q->base_address + (idx & (q->size - 1));
    std::memset(((char*)p) + 4, 0, sizeof(hsa_barrier_and_packet_t) - 4);
    p->dep_signal[0] = dep;
    uint16_t header = (uint16_t)((HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) | (1 << HSA_PACKET_HEADER_BARRIER) |
                                 (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                                 (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
    __atomic_store_n((uint32_t*)p, (uint32_t)header, __ATOMIC_RELEASE);
    if (ring) hsa_signal_store_relaxed(q->doorbell_signal, idx);
    return idx;
}

void wait_sig(hsa_signal_t s) {
    hsa_signal_wait_scacquire(s, HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_ACTIVE);
}
}  // namespace

void section_hsa(Ctx& c) {
    const int W = c.opt.warmup, R = c.opt.runs;
    Hsa h;
    bool inited = false;
    try {
        HS(hsa_init(), "hsa_init");
        inited = true;
        HS(hsa_iterate_agents(agent_cb, &h), "hsa_iterate_agents");
        if (!h.have_gpu) throw std::string("no gfx1101 agent found");
        HS(hsa_amd_agent_iterate_memory_pools(h.gpu, pool_cb, &h), "iterate pools");
        if (!h.have_pool) throw std::string("no coarse-grained global pool on the GPU agent");
        HS(hsa_agent_iterate_regions(h.gpu, region_cb, &h), "iterate regions");
        if (!h.have_kernarg) throw std::string("no kernarg region found on the GPU agent");
        uint32_t qmax = 0;
        hsa_agent_get_info(h.gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &qmax);
        uint32_t qsize = std::min<uint32_t>(qmax, 4096);
        HS(hsa_queue_create(h.gpu, qsize, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, UINT32_MAX, UINT32_MAX, &h.q), "hsa_queue_create");

        // --- load the code object (raw ELF)
        std::ifstream f(c.opt.hsa_co, std::ios::binary);
        if (!f) throw std::string("cannot open ") + c.opt.hsa_co;
        std::stringstream ss;
        ss << f.rdbuf();
        static std::string img;
        img = ss.str();
        hsa_code_object_reader_t reader;
        HS(hsa_code_object_reader_create_from_memory(img.data(), img.size(), &reader), "code_object_reader");
        hsa_executable_t exec;
        HS(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &exec), "executable_create");
        HS(hsa_executable_load_agent_code_object(exec, h.gpu, reader, nullptr, nullptr), "load_agent_code_object");
        HS(hsa_executable_freeze(exec, nullptr), "executable_freeze");
        auto sym = [&](const char* name, uint64_t& ko, uint32_t& kasz) {
            hsa_executable_symbol_t s;
            HS(hsa_executable_get_symbol_by_name(exec, name, &h.gpu, &s), std::string("symbol ") + name);
            HS(hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &ko), "kernel object");
            HS(hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &kasz), "kernarg size");
        };
        sym("h_empty.kd", h.ko_empty, h.kasz_empty);
        sym("h_tiny.kd", h.ko_tiny, h.kasz_tiny);

        // --- buffers and kernargs
        void *d0 = nullptr, *d1 = nullptr;
        HS(hsa_amd_memory_pool_allocate(h.dev_pool, 2048 * 4, 0, &d0), "alloc d0");
        HS(hsa_amd_memory_pool_allocate(h.dev_pool, 2048 * 4, 0, &d1), "alloc d1");
        void *ka_empty = nullptr, *ka_ab = nullptr, *ka_ba = nullptr;
        HS(hsa_memory_allocate(h.kernarg_region, 256, &ka_empty), "kernarg alloc");
        HS(hsa_memory_allocate(h.kernarg_region, 256, &ka_ab), "kernarg alloc");
        HS(hsa_memory_allocate(h.kernarg_region, 256, &ka_ba), "kernarg alloc");
        std::memset(ka_empty, 0, 256);
        std::memset(ka_ab, 0, 256);
        std::memset(ka_ba, 0, 256);
        ((void**)ka_ab)[0] = d0; ((void**)ka_ab)[1] = d1;  // in=d0, out=d1
        ((void**)ka_ba)[0] = d1; ((void**)ka_ba)[1] = d0;
        std::vector<float> init(2048), outv(2048);
        for (int i = 0; i < 2048; ++i) init[i] = (float)i;
        auto reset = [&]() { HS(hsa_memory_copy(d0, init.data(), 2048 * 4), "copy init"); };
        const int CH = 400;
        auto check_ok = [&]() {
            HS(hsa_memory_copy(outv.data(), d0, 2048 * 4), "copy back");  // after an even chain the result is in d0
            for (int i = 0; i < 2048; ++i)
                if (outv[i] != (float)(i + CH)) return false;
            return true;
        };
        auto check = [&](const char* what) {
            if (!check_ok()) { std::fprintf(stderr, "FAIL %s: chain result wrong\n", what); std::exit(3); }
        };

        hsa_signal_t done;
        HS(hsa_signal_create(1, 0, nullptr, &done), "signal create");
        std::string qinfo = "own AQL queue (HSA_QUEUE_TYPE_SINGLE, " + std::to_string(qsize) + " entries); kernel objects from an unbundled code object loaded with hsa_code_object_reader; kernarg in the kernarg region; packets submitted by the host thread with a release store of the header and a doorbell write";
        const hsa_fence_scope_t AG = HSA_FENCE_SCOPE_AGENT;

        // (a) sustained rate of empty kernels, N packets, one completion signal on the last
        struct Mode { const char* name; bool barrier; int ring_every; hsa_fence_scope_t scope; };
        for (Mode m : {Mode{"no barrier bit, doorbell per packet, agent scope fences", false, 1, AG},
                       Mode{"barrier bit on every packet (serialised), doorbell per packet, agent scope fences", true, 1, AG},
                       Mode{"no barrier bit, one doorbell per 64 packets", false, 64, AG},
                       Mode{"barrier bit on every packet, one doorbell per 64 packets", true, 64, AG},
                       Mode{"barrier bit on every packet, doorbell per packet, SYSTEM scope fences", true, 1, HSA_FENCE_SCOPE_SYSTEM},
                       Mode{"barrier bit on every packet, doorbell per packet, NO fences (floor; unsafe for dependent data)", true, 1, HSA_FENCE_SCOPE_NONE}}) {
            const int N = c.opt.quick ? 2000 : 10000;
            std::vector<double> us;
            auto one = [&]() {
                hsa_signal_store_relaxed(done, 1);
                double t0 = now_us();
                for (int i = 0; i < N; ++i) {
                    bool last = (i == N - 1);
                    bool ring = last || ((i + 1) % m.ring_every == 0);
                    submit_dispatch(h.q, h.ko_empty, ka_empty, 1, last ? done : hsa_signal_t{0}, m.barrier, m.scope, m.scope, ring);
                }
                wait_sig(done);
                us.push_back((now_us() - t0) / N);
            };
            for (int i = 0; i < W; ++i) one();
            us.clear();
            for (int i = 0; i < R; ++i) one();
            c.add(make_rec("7a", std::string("HSA empty dispatch sustained: ") + m.name, "us/packet", "chrono (first packet write to last completion signal)", us, W,
                           "N=" + std::to_string(N) + " empty kernels (1 WG x 256); " + qinfo));
        }

        // (b) single dispatch + wait round trip
        {
            const int N = c.opt.quick ? 200 : 2000;
            std::vector<double> med;
            auto one = [&]() {
                std::vector<double> v;
                for (int i = 0; i < N; ++i) {
                    hsa_signal_store_relaxed(done, 1);
                    double t0 = now_us();
                    submit_dispatch(h.q, h.ko_empty, ka_empty, 1, done, false, AG, HSA_FENCE_SCOPE_SYSTEM, true);
                    wait_sig(done);
                    v.push_back(now_us() - t0);
                }
                med.push_back(percentile(v, 0.5));
            };
            for (int i = 0; i < W; ++i) one();
            med.clear();
            for (int i = 0; i < R; ++i) one();
            c.add(make_rec("7b", "HSA single dispatch + completion-signal wait (per-run median)", "us", "chrono", med, W,
                           "each run: median of N=" + std::to_string(N) + "; completion signal is a default (interrupt-capable) signal waited with active polling; release fence SYSTEM, acquire AGENT"));
        }

        // (c) dependent chain of 400, ordering by the barrier bit
        {
            std::vector<double> us;
            auto one = [&]() {
                reset();
                hsa_signal_store_relaxed(done, 1);
                double t0 = now_us();
                for (int i = 0; i < CH; ++i) {
                    bool last = (i == CH - 1);
                    submit_dispatch(h.q, h.ko_tiny, (i & 1) ? ka_ba : ka_ab, 8, last ? done : hsa_signal_t{0}, true, AG, last ? HSA_FENCE_SCOPE_SYSTEM : AG, true);
                }
                wait_sig(done);
                us.push_back(now_us() - t0);
            };
            for (int i = 0; i < W; ++i) one();
            us.clear();
            for (int i = 0; i < R; ++i) one();
            check("hsa chain barrier-bit");
            c.add(make_rec("7c", "HSA chain of 400 tiny kernels, barrier bit ordering, doorbell per packet", "us/chain", "chrono (first packet write to last completion signal)", us, W,
                           "same kernel body as task 1c (8 WG x 256, out=in+1, 2048 floats, ping-pong); result verified = init+400; " + qinfo));
            std::vector<double> per;
            for (double u : us) per.push_back(u / CH);
            c.add(make_rec("7c", "HSA chain of 400 tiny kernels, barrier bit ordering, per kernel", "us/kernel", "chrono / 400", per, W, "as above"));
        }
        // (c2) same, one doorbell for the whole chain (all packets written first)
        {
            std::vector<double> us;
            auto one = [&]() {
                reset();
                hsa_signal_store_relaxed(done, 1);
                double t0 = now_us();
                for (int i = 0; i < CH; ++i) {
                    bool last = (i == CH - 1);
                    submit_dispatch(h.q, h.ko_tiny, (i & 1) ? ka_ba : ka_ab, 8, last ? done : hsa_signal_t{0}, true, AG, last ? HSA_FENCE_SCOPE_SYSTEM : AG, last);
                }
                wait_sig(done);
                us.push_back(now_us() - t0);
            };
            for (int i = 0; i < W; ++i) one();
            us.clear();
            for (int i = 0; i < R; ++i) one();
            check("hsa chain one doorbell");
            c.add(make_rec("7c", "HSA chain of 400 tiny kernels, barrier bit ordering, ONE doorbell at the end", "us/chain", "chrono (first packet write to last completion signal)", us, W,
                           "all 400 packets written before the single doorbell write; result verified; " + qinfo));
        }

        // (c3) chain with no acquire/release fences at all: the floor, and does the data still come out right?
        {
            std::vector<double> us;
            auto one = [&]() {
                reset();
                hsa_signal_store_relaxed(done, 1);
                double t0 = now_us();
                for (int i = 0; i < CH; ++i) {
                    bool last = (i == CH - 1);
                    submit_dispatch(h.q, h.ko_tiny, (i & 1) ? ka_ba : ka_ab, 8, last ? done : hsa_signal_t{0}, true,
                                    HSA_FENCE_SCOPE_NONE, last ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_NONE, true);
                }
                wait_sig(done);
                us.push_back(now_us() - t0);
            };
            for (int i = 0; i < W; ++i) one();
            us.clear();
            for (int i = 0; i < R; ++i) one();
            bool ok = check_ok();
            Rec r = make_rec("7c", std::string("HSA chain of 400 tiny kernels, barrier bit, NO acquire/release fences between kernels (last one SYSTEM release)") + (ok ? " [result correct]" : " [RESULT WRONG: needs the fences]"), "us/chain",
                             "chrono (first packet write to last completion signal)", us, W,
                             std::string("floor measurement; result ") + (ok ? "verified correct (not a guarantee of safety)" : "WRONG without fences") + "; " + qinfo);
            c.add(r);
        }

        // (d) chain ordered by barrier-AND packets + per-kernel completion signals
        for (int kind = 0; kind < 2; ++kind) {
            std::vector<hsa_signal_t> sigs(CH);
            bool ok = true;
            for (int i = 0; i < CH; ++i) {
                hsa_status_t s = (kind == 0) ? hsa_signal_create(1, 0, nullptr, &sigs[i])
                                             : hsa_amd_signal_create(1, 0, nullptr, HSA_AMD_SIGNAL_AMD_GPU_ONLY, &sigs[i]);
                if (s != HSA_STATUS_SUCCESS) { ok = false; break; }
            }
            std::string nm = std::string("HSA chain of 400 tiny kernels, per-kernel completion signal + barrier-AND packet, ") +
                             (kind == 0 ? "default (interrupt-capable) signals" : "AMD GPU-only signals");
            if (!ok) { c.unavailable("7d", nm, "signal creation failed"); continue; }
            std::vector<double> us;
            auto one = [&]() {
                reset();
                hsa_signal_store_relaxed(done, 1);
                for (int i = 0; i < CH; ++i) hsa_signal_store_relaxed(sigs[i], 1);
                double t0 = now_us();
                for (int i = 0; i < CH; ++i) {
                    bool last = (i == CH - 1);
                    // the kernel signals sigs[i]; the next packet is a barrier-AND on it. The last kernel signals `done`.
                    submit_dispatch(h.q, h.ko_tiny, (i & 1) ? ka_ba : ka_ab, 8, last ? done : sigs[i], false, AG, last ? HSA_FENCE_SCOPE_SYSTEM : AG, true);
                    if (!last) submit_barrier_and(h.q, sigs[i], true);
                }
                wait_sig(done);
                us.push_back(now_us() - t0);
            };
            for (int i = 0; i < W; ++i) one();
            us.clear();
            for (int i = 0; i < R; ++i) one();
            check("hsa chain barrier-AND");
            c.add(make_rec("7d", nm, "us/chain", "chrono (first packet write to last completion signal)", us, W,
                           "dispatch (no barrier bit, completion signal s_i) then barrier-AND(dep s_i, barrier bit) before the next dispatch: 799 packets per chain; result verified; " + qinfo));
            std::vector<double> per;
            for (double u : us) per.push_back(u / CH);
            c.add(make_rec("7d", nm + " [per kernel]", "us/kernel", "chrono / 400", per, W, "as above"));
            for (auto& s : sigs) hsa_signal_destroy(s);
        }

        hsa_signal_destroy(done);
        hsa_queue_destroy(h.q);
        hsa_memory_free(ka_empty); hsa_memory_free(ka_ab); hsa_memory_free(ka_ba);
        hsa_amd_memory_pool_free(d0); hsa_amd_memory_pool_free(d1);
        hsa_executable_destroy(exec);
        hsa_code_object_reader_destroy(reader);
    } catch (const std::string& e) {
        c.unavailable("7", "HSA AQL dispatch", e);
    }
    if (inited) hsa_shut_down();
}
