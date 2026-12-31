#include "gpu/module.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

void Module::load() {
    const hipError_t e = hipModuleLoadData(&m_, data_);
    if (e != hipSuccess)
        throw std::runtime_error("hipModuleLoadData('" + name_ + "') failed: " + hipGetErrorString(e) + " (code object built for another architecture?)");
}

void Module::load_file(const std::string& file) {
    std::ifstream f(file, std::ios::binary);
    if (!f) throw std::runtime_error("module " + name_ + ": cannot open " + file);
    own_.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    data_ = own_.data();
    size_ = own_.size();
    std::fprintf(stderr, "module %s: code object overridden by %s (%zu bytes)\n", name_.c_str(), file.c_str(), size_);
    load();
}

Module::Module(const std::string& name, const std::string& file) : name_(name) { load_file(file); }

Module::Module(const std::string& name) : name_(name) {
    // Developer override: MAAVO_CODE_<name>=/path/to/file.co loads that code object instead of the embedded one. Explicit and logged; never set in normal runs.
    if (const char* ov = std::getenv(("MAAVO_CODE_" + name).c_str())) { load_file(ov); return; }
    const EmbeddedCode* c = find_embedded(name);
    if (!c) throw std::runtime_error("no embedded code object named '" + name + "'");
    data_ = c->data;
    size_ = c->size;
    load();
}

namespace {
// The parts of the ELF64 format the symbol table needs. Read by offset: <elf.h> is not everywhere.
class Image {
public:
    Image(const unsigned char* p, std::size_t n) : p_(p), n_(n) {
        constexpr char kBundle[] = "__CLANG_OFFLOAD_BUNDLE__";
        if (n < 32 || std::memcmp(p, kBundle, 24) != 0) return;
        std::size_t at = 32;
        for (std::uint64_t left = get<std::uint64_t>(24); left > 0; --left) {   // entries: offset, size, length of the target name, target name
            const auto off = get<std::uint64_t>(at), size = get<std::uint64_t>(at + 8), len = get<std::uint64_t>(at + 16);
            if (text(at + 24, len).find("amdgcn") != std::string::npos) {
                need(off, size);
                p_ = p + off;
                n_ = size;
                return;
            }
            at += 24 + len;
        }
        throw std::runtime_error("code object: the bundle has no amdgcn entry");
    }
    template <class T>
    T get(std::size_t at) const {
        need(at, sizeof(T));
        T v;
        std::memcpy(&v, p_ + at, sizeof(T));
        return v;
    }
    std::string text(std::size_t at, std::size_t len) const {
        need(at, len);
        return {reinterpret_cast<const char*>(p_ + at), len};
    }
    std::string text(std::size_t at) const {   // zero-terminated
        need(at, 1);
        const void* end = std::memchr(p_ + at, 0, n_ - at);
        if (!end) throw std::runtime_error("code object: truncated string table");
        return {reinterpret_cast<const char*>(p_ + at), static_cast<std::size_t>(static_cast<const unsigned char*>(end) - (p_ + at))};
    }

private:
    void need(std::size_t at, std::size_t len) const {
        if (at > n_ || len > n_ - at) throw std::runtime_error("code object: truncated image");
    }
    const unsigned char* p_;
    std::size_t n_;
};
} // namespace

std::vector<CodeFunction> code_functions(const unsigned char* data, std::size_t size, const std::string& prefix, const std::string& anchor) {
    const Image f(data, size);
    if (f.text(0, 5) != "\x7f" "ELF\x02") throw std::runtime_error("code object: not an ELF64 image");
    const auto sections = f.get<std::uint64_t>(0x28);
    const auto header = f.get<std::uint16_t>(0x3A), count = f.get<std::uint16_t>(0x3C);
    std::vector<CodeFunction> out;
    long long base = -1;
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t s = sections + i * header;
        if (f.get<std::uint32_t>(s + 4) != 2) continue;   // SHT_SYMTAB
        const std::size_t strings = f.get<std::uint64_t>(sections + f.get<std::uint32_t>(s + 0x28) * std::size_t(header) + 0x18);
        const auto first = f.get<std::uint64_t>(s + 0x18), bytes = f.get<std::uint64_t>(s + 0x20);
        for (std::size_t at = first; at + 24 <= first + bytes; at += 24) {   // Elf64_Sym: name, info, other, section, value, size
            const std::string name = f.text(strings + f.get<std::uint32_t>(at));
            const auto value = static_cast<long long>(f.get<std::uint64_t>(at + 8));
            if (name == anchor) base = value;
            if ((f.get<std::uint8_t>(at + 4) & 15) == 2 && name.compare(0, prefix.size(), prefix) == 0)   // STT_FUNC
                out.push_back({name, value, static_cast<std::size_t>(f.get<std::uint64_t>(at + 16))});
        }
    }
    if (base < 0) throw std::runtime_error("code object: no symbol '" + anchor + "'");
    for (CodeFunction& c : out) c.at -= base;
    return out;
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

Kernel::Kernel(const Module& m, const std::string& name) : f_(m.function(name.c_str())), name_(name) {
    for (;;) {
        std::size_t offset = 0, size = 0;
        const hipError_t e = hipKernelGetParamInfo(reinterpret_cast<hipKernel_t>(f_), sizes_.size(), &offset, &size);
        if (e == hipErrorInvalidValue) return;   // behind the last one
        if (e != hipSuccess) throw_hip(e, "hipKernelGetParamInfo", __FILE__, __LINE__);
        sizes_.push_back(size);
    }
}

void Kernel::check(std::initializer_list<std::size_t> given) const {
    if (std::equal(given.begin(), given.end(), sizes_.begin(), sizes_.end())) return;
    const auto list = [](const auto& sizes) {
        std::string s = std::to_string(sizes.size()) + " (bytes:";
        for (const std::size_t n : sizes) s += " " + std::to_string(n);
        return s + ")";
    };
    throw std::logic_error("kernel '" + name_ + "' has " + list(sizes_) + " parameters, but the launch has " + list(given) + " arguments");
}

const Kernel& Launcher::find(const std::string& name) const {
    const auto it = kernels_.find(name);
    return it != kernels_.end() ? it->second : kernels_.emplace(name, Kernel(module_, name)).first->second;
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
