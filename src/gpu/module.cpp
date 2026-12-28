#include "gpu/module.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace maavo::gpu {

// Defined in the registry_<engine>.cpp that CMake generates (cmake/maavo_gpu.cmake).
extern "C" const EmbeddedCode* const maavo_embedded_codes[];
extern "C" const unsigned maavo_embedded_code_count;

const EmbeddedCode* find_embedded(const std::string& name) {
    for (unsigned i = 0; i < maavo_embedded_code_count; ++i)
        if (name == maavo_embedded_codes[i]->name) return maavo_embedded_codes[i];
    return nullptr;
}

Module::Module(const std::string& name) : name_(name) {
    // Developer override (M3.4 experiments): MAAVO_CODE_<name>=/path/to/file.co loads that code object instead of the embedded
    // one. Explicit and logged; never set in normal runs.
    if (const char* ov = std::getenv(("MAAVO_CODE_" + name).c_str())) {
        std::ifstream f(ov, std::ios::binary);
        if (!f) throw std::runtime_error(std::string("MAAVO_CODE_") + name + ": cannot open " + ov);
        std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        std::fprintf(stderr, "module %s: code object overridden by %s (%zu bytes)\n", name.c_str(), ov, buf.size());
        hipError_t e = hipModuleLoadData(&m_, buf.data());
        if (e != hipSuccess) throw std::runtime_error(std::string("hipModuleLoadData(override) failed: ") + hipGetErrorString(e));
        return;
    }
    const EmbeddedCode* c = find_embedded(name);
    if (!c) throw std::runtime_error("no embedded code object named '" + name + "'");
    hipError_t e = hipModuleLoadData(&m_, c->data);
    if (e != hipSuccess)
        throw std::runtime_error("hipModuleLoadData('" + name + "') failed: " + hipGetErrorString(e) +
                                 " (code object built for another architecture?)");
}

Module::~Module() {
    if (m_) (void)hipModuleUnload(m_);
}

hipFunction_t Module::function(const char* kernel) const {
    hipFunction_t f = nullptr;
    hipError_t e = hipModuleGetFunction(&f, m_, kernel);
    if (e != hipSuccess)
        throw std::runtime_error("kernel '" + std::string(kernel) + "' not found in module '" + name_ +
                                 "': " + hipGetErrorString(e));
    return f;
}

bool Module::has_function(const char* kernel) const {
    hipFunction_t f = nullptr;
    return hipModuleGetFunction(&f, m_, kernel) == hipSuccess;
}

void* Module::global(const char* symbol, std::size_t* bytes) const {
    hipDeviceptr_t p = nullptr;
    std::size_t n = 0;
    hipError_t e = hipModuleGetGlobal(&p, &n, m_, symbol);
    if (e != hipSuccess)
        throw std::runtime_error("global '" + std::string(symbol) + "' not found in module '" + name_ +
                                 "': " + hipGetErrorString(e));
    if (bytes) *bytes = n;
    return p;
}

} // namespace maavo::gpu

namespace maavo::gpu {

bool Module::has_global(const char* symbol) const {
    hipDeviceptr_t p = nullptr;
    std::size_t n = 0;
    return hipModuleGetGlobal(&p, &n, m_, symbol) == hipSuccess;
}

bool kv_guard_present(const Module& m) { return m.has_global("g_kvg"); }

void kv_guard_set_limit(const Module& m, int positions) {
    if (!m.has_global("g_kvg")) return;
    MAAVO_HIP(hipMemcpyHtoD(m.global("g_kvg"), &positions, sizeof positions));
}

KvGuardHit kv_guard_take(const Module& m) {
    KvGuardHit h;
    if (!m.has_global("g_kvg")) return h;
    int rec[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    void* p = m.global("g_kvg");
    MAAVO_HIP(hipMemcpyDtoH(rec, p, sizeof rec));
    h.count = rec[1];
    h.kind = rec[2];
    h.value = rec[3];
    h.limit = rec[4];
    h.block = rec[5];
    if (rec[1]) {   // clear the record, keep the limit
        const int zero[7] = {0, 0, 0, 0, 0, 0, 0};
        MAAVO_HIP(hipMemcpyHtoD(static_cast<char*>(p) + sizeof(int), zero, sizeof zero));
    }
    return h;
}

} // namespace maavo::gpu
