// M7.18: LD_PRELOAD shim that logs every AQL packet the HIP runtime submits (raw 64 bytes + queue id + index) at doorbell time.
//   M718_SHIM_OUT=<file> LD_PRELOAD=libm718shim.so <hip program>;  decode with scripts/study/m7_18_pkts.py
// It only reads the queue ring; it changes no packet and no timing beyond the copy (one memcpy of 64 bytes per packet).
#include <hsa/hsa.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>
struct Q { hsa_queue_t* q; uint64_t next; int id; };
static std::vector<Q> qs; static std::mutex mu; static FILE* out;
template <class F> static F real(const char* n) { return (F)dlsym(RTLD_NEXT, n); }
static void dump(Q& q, uint64_t last) {
    if (!out) { const char* p = getenv("M718_SHIM_OUT"); out = fopen(p ? p : "/dev/null", "wb"); }
    for (; q.next <= last; q.next++) {
        const char* pk = (const char*)q.q->base_address + 64 * (q.next & (q.q->size - 1));
        int id = q.id; uint64_t ix = q.next; fwrite(&id, 4, 1, out); fwrite(&ix, 8, 1, out); fwrite(pk, 64, 1, out);
    }
    fflush(out);
}
extern "C" hsa_status_t hsa_queue_create(hsa_agent_t a, uint32_t size, hsa_queue_type32_t t, void (*cb)(hsa_status_t, hsa_queue_t*, void*), void* d, uint32_t ps, uint32_t gs, hsa_queue_t** q) {
    auto f = real<decltype(&hsa_queue_create)>("hsa_queue_create"); hsa_status_t s = f(a, size, t, cb, d, ps, gs, q);
    if (s == HSA_STATUS_SUCCESS) { std::lock_guard<std::mutex> l(mu); qs.push_back({*q, 0, (int)qs.size()}); }
    return s;
}
static void ring(hsa_signal_t sig, hsa_signal_value_t v) {
    std::lock_guard<std::mutex> l(mu);
    for (auto& q : qs) if (q.q->doorbell_signal.handle == sig.handle) { if (v >= 0 && (uint64_t)v >= q.next) dump(q, (uint64_t)v); return; }
}
extern "C" void hsa_signal_store_relaxed(hsa_signal_t s, hsa_signal_value_t v) { ring(s, v); real<decltype(&hsa_signal_store_relaxed)>("hsa_signal_store_relaxed")(s, v); }
extern "C" void hsa_signal_store_screlease(hsa_signal_t s, hsa_signal_value_t v) { ring(s, v); real<decltype(&hsa_signal_store_screlease)>("hsa_signal_store_screlease")(s, v); }
extern "C" void hsa_signal_silent_store_relaxed(hsa_signal_t s, hsa_signal_value_t v) { ring(s, v); real<decltype(&hsa_signal_silent_store_relaxed)>("hsa_signal_silent_store_relaxed")(s, v); }
