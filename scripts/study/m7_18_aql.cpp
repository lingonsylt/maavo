// M7.18: direct AQL dispatch through the ROCr (HSA) API, user level. Same in-kernel stamps as m7_18_gap.hip, but the AQL packet header
// (barrier bit, acquire / release fence scope), the doorbell policy and the completion signal are chosen here.
//   m7_18_aql --co k.co --M 200 --reps 20 --rounds 3 --cfg kernel:wgs:spin_us:acq:rel:bar:db[:sigmode]
//   acq / rel: 0 none, 1 agent, 2 system.  bar: barrier bit 0/1.  db: b = one doorbell write after all M packets, e = one per packet.
//   sigmode: l = completion signal on the last packet only (default), a = on every packet, b = a barrier-AND packet (no deps) between packets.
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#define CK(x) do { hsa_status_t s_ = (x); if (s_ != HSA_STATUS_SUCCESS) { const char* m_ = nullptr; hsa_status_string(s_, &m_); fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #x, m_ ? m_ : "?"); exit(2); } } while (0)
using clk = std::chrono::steady_clock;
static double us_since(clk::time_point t) { return std::chrono::duration<double, std::micro>(clk::now() - t).count(); }

struct Cfg { std::string kern; int wgs; double spin_us; int acq, rel, bar; char db; char sig; int psz; int thr; };
struct PoolInfo { hsa_amd_memory_pool_t gpu_coarse{}, cpu_kernarg{}, cpu_fine{}; bool g = false, k = false, f = false; };
static hsa_agent_t gpu, cpu; static bool have_gpu = false, have_cpu = false;
static PoolInfo P;

int main(int argc, char** argv) {
    std::string co = "k.co"; int M = 200, reps = 20, rounds = 3; std::vector<Cfg> cfgs;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--co") co = argv[++i]; else if (a == "--M") M = atoi(argv[++i]); else if (a == "--reps") reps = atoi(argv[++i]); else if (a == "--rounds") rounds = atoi(argv[++i]);
        else if (a == "--cfg") { char kn[32]; int w, acq, rel, bar; double s; char db = 'b', sg = 'l'; char dbs[4] = "b", sgs[4] = "l"; int psz = -1, thr = 256;
            int n = sscanf(argv[++i], "%31[^:]:%d:%lf:%d:%d:%d:%3[^:]:%3[^:]:%d:%d", kn, &w, &s, &acq, &rel, &bar, dbs, sgs, &psz, &thr); if (n < 6) { fprintf(stderr, "bad cfg\n"); return 1; }
            if (n >= 7) db = dbs[0]; if (n >= 8) sg = sgs[0]; cfgs.push_back({kn, w, s, acq, rel, bar, db, sg, psz, thr}); }
    }
    CK(hsa_init());
    CK(hsa_iterate_agents([](hsa_agent_t a, void*) { hsa_device_type_t t; hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
        if (t == HSA_DEVICE_TYPE_GPU && !have_gpu) { gpu = a; have_gpu = true; } if (t == HSA_DEVICE_TYPE_CPU && !have_cpu) { cpu = a; have_cpu = true; } return HSA_STATUS_SUCCESS; }, nullptr));
    CK(hsa_amd_agent_iterate_memory_pools(gpu, [](hsa_amd_memory_pool_t p, void*) { hsa_amd_segment_t seg; hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
        uint32_t fl; hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &fl); if (seg == HSA_AMD_SEGMENT_GLOBAL && (fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && !P.g) { P.gpu_coarse = p; P.g = true; } return HSA_STATUS_SUCCESS; }, nullptr));
    CK(hsa_amd_agent_iterate_memory_pools(cpu, [](hsa_amd_memory_pool_t p, void*) { hsa_amd_segment_t seg; hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
        uint32_t fl; hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &fl); if (seg == HSA_AMD_SEGMENT_GLOBAL && (fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) && !P.k) { P.cpu_kernarg = p; P.k = true; } return HSA_STATUS_SUCCESS; }, nullptr));
    if (!P.g || !P.k) { fprintf(stderr, "pools missing\n"); return 1; }

    // code object
    hsa_code_object_reader_t rd; FILE* fp = fopen(co.c_str(), "rb"); if (!fp) { perror("co"); return 1; } int fd = fileno(fp);
    CK(hsa_code_object_reader_create_from_file(fd, &rd));
    hsa_executable_t ex; CK(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &ex));
    CK(hsa_executable_load_agent_code_object(ex, gpu, rd, nullptr, nullptr)); CK(hsa_executable_freeze(ex, nullptr));

    hsa_queue_t* q; CK(hsa_queue_create(gpu, 4096, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, UINT32_MAX, UINT32_MAX, &q));
    hsa_signal_t sig; CK(hsa_signal_create(1, 0, nullptr, &sig));
    std::vector<hsa_signal_t> sigs(M); for (auto& s : sigs) CK(hsa_signal_create(1, 0, nullptr, &s));
    size_t tsn = 4 * (size_t)(M + 4); unsigned long long* d_ts; CK(hsa_amd_memory_pool_allocate(P.gpu_coarse, tsn * 8, 0, (void**)&d_ts));
    unsigned* d_bar; CK(hsa_amd_memory_pool_allocate(P.gpu_coarse, 4 * (size_t)(M + 4), 0, (void**)&d_bar));
    CK(hsa_amd_agents_allow_access(1, &cpu, nullptr, d_ts)); CK(hsa_amd_agents_allow_access(1, &cpu, nullptr, d_bar));
    std::vector<unsigned long long> h_init(tsn), h_ts(tsn); std::vector<unsigned> h_zero(M + 4, 0);
    for (int i = 0; i < M + 4; i++) { h_init[4*i] = ~0ull; h_init[4*i+1] = 0; h_init[4*i+2] = ~0ull; h_init[4*i+3] = 0; }
    struct Res { std::vector<double> gap, dur, spread, wall_per, enq_per; }; std::vector<Res> R(cfgs.size());
    struct Sym { uint64_t obj; uint32_t kasz, grp, prv; }; std::vector<Sym> syms(cfgs.size());
    std::vector<char*> kargs(cfgs.size());
    for (size_t ci = 0; ci < cfgs.size(); ci++) {
        hsa_executable_symbol_t s; std::string nm = cfgs[ci].kern + ".kd";
        CK(hsa_executable_get_symbol_by_name(ex, nm.c_str(), &gpu, &s));
        hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &syms[ci].obj);
        hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &syms[ci].kasz);
        hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &syms[ci].grp);
        hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &syms[ci].prv);
        size_t stride = (syms[ci].kasz + 63) & ~63ull; void* ka; CK(hsa_amd_memory_pool_allocate(P.cpu_kernarg, stride * M, 0, &ka)); CK(hsa_amd_agents_allow_access(1, &gpu, nullptr, ka));
        memset(ka, 0, stride * M); kargs[ci] = (char*)ka;
        for (int i = 0; i < M; i++) { char* k = kargs[ci] + stride * i; *(unsigned long long*)(k + 0) = (unsigned long long)d_ts; *(int*)(k + 8) = i; *(unsigned*)(k + 12) = (unsigned)(cfgs[ci].spin_us * 100.0);
            if (cfgs[ci].kern.rfind("k_gbar", 0) == 0) { *(unsigned long long*)(k + 16) = (unsigned long long)d_bar; *(int*)(k + 24) = cfgs[ci].wgs; } }
        fprintf(stderr, "# %s: kernarg %u B, group %u B, private %u B/lane\n", cfgs[ci].kern.c_str(), syms[ci].kasz, syms[ci].grp, syms[ci].prv);
    }

    for (int round = 0; round < rounds; round++) {
        for (size_t ci = 0; ci < cfgs.size(); ci++) {
            const Cfg& c = cfgs[ci]; size_t stride = (syms[ci].kasz + 63) & ~63ull;
            for (int rep = -2; rep < reps; rep++) {
                CK(hsa_memory_copy(d_ts, h_init.data(), tsn * 8)); CK(hsa_memory_copy(d_bar, h_zero.data(), 4 * (size_t)(M + 4)));
                hsa_signal_store_screlease(sig, 1); for (auto& s : sigs) hsa_signal_store_relaxed(s, 1);
                uint64_t base = hsa_queue_add_write_index_relaxed(q, 0);   // current write index
                auto t0 = clk::now(); uint64_t idx = base; int npk = 0;
                for (int i = 0; i < M; i++) {
                    if (c.sig == 'b' && i > 0) {   // barrier-AND packet with no dependencies: tests the cost of an extra CP packet
                        hsa_barrier_and_packet_t* bp = (hsa_barrier_and_packet_t*)q->base_address + (idx & (q->size - 1)); memset(bp, 0, sizeof *bp);
                        uint16_t h = (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) | (1 << HSA_PACKET_HEADER_BARRIER) | (c.acq << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) | (c.rel << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
                        __atomic_store_n(&bp->header, h, __ATOMIC_RELEASE); idx++; npk++;
                    }
                    hsa_kernel_dispatch_packet_t* p = (hsa_kernel_dispatch_packet_t*)q->base_address + (idx & (q->size - 1));
                    p->setup = 1; p->workgroup_size_x = c.thr; p->workgroup_size_y = 1; p->workgroup_size_z = 1; p->reserved0 = 0;
                    p->grid_size_x = c.wgs * c.thr; p->grid_size_y = 1; p->grid_size_z = 1; p->private_segment_size = c.psz >= 0 ? c.psz : syms[ci].prv; p->group_segment_size = syms[ci].grp;
                    p->kernel_object = syms[ci].obj; p->kernarg_address = kargs[ci] + stride * i; p->reserved2 = 0;
                    p->completion_signal = (c.sig == 'a') ? sigs[i] : (i == M - 1 ? sig : hsa_signal_t{0});
                    uint16_t h = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) | (c.bar << HSA_PACKET_HEADER_BARRIER) | (c.acq << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) | (c.rel << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
                    __atomic_store_n((uint32_t*)p, (uint32_t)h | ((uint32_t)p->setup << 16), __ATOMIC_RELEASE); idx++; npk++;
                    if (c.db == 'e') { hsa_queue_store_write_index_relaxed(q, idx); hsa_signal_store_relaxed(q->doorbell_signal, idx - 1); }
                }
                if (c.db == 'b') { hsa_queue_store_write_index_relaxed(q, idx); hsa_signal_store_screlease(q->doorbell_signal, idx - 1); }
                double enq = us_since(t0);
                if (c.sig == 'a') for (int i = 0; i < M; i++) hsa_signal_wait_scacquire(sigs[i], HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_ACTIVE);
                else hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_ACTIVE);
                double wall = us_since(t0);
                if (rep < 0) continue;
                CK(hsa_memory_copy(h_ts.data(), d_ts, tsn * 8));
                for (int i = 2; i < M - 1; i++) {
                    R[ci].gap.push_back((double)((long long)h_ts[4*(i+1)] - (long long)h_ts[4*i+3]) / 100.0);
                    R[ci].dur.push_back((double)(h_ts[4*i+3] - h_ts[4*i]) / 100.0 - c.spin_us);
                    R[ci].spread.push_back((double)(h_ts[4*i+1] - h_ts[4*i]) / 100.0);
                }
                R[ci].wall_per.push_back(wall / M); R[ci].enq_per.push_back(enq / M);
            }
        }
    }
    auto qf = [](std::vector<double> v, double p) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[(size_t)(p * (v.size() - 1))]; };
    printf("%-10s %4s %6s acq rel bar db sg psz thr | gap_us p10 med p90 | durExtra_us med | wgSpread_us med | wall/launch_us med | enq/launch_us med\n", "kernel", "wgs", "spin");
    for (size_t ci = 0; ci < cfgs.size(); ci++) { const Cfg& c = cfgs[ci]; Res& r = R[ci];
        printf("%-10s %4d %6.1f %3d %3d %3d  %c  %c %4d %4d | %7.2f %7.2f %7.2f | %7.2f | %7.2f | %8.2f | %8.2f\n", c.kern.c_str(), c.wgs, c.spin_us, c.acq, c.rel, c.bar, c.db, c.sig, c.psz, c.thr,
               qf(r.gap, .1), qf(r.gap, .5), qf(r.gap, .9), qf(r.dur, .5), qf(r.spread, .5), qf(r.wall_per, .5), qf(r.enq_per, .5)); }
    return 0;
}
