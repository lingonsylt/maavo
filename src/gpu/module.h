#pragma once
// Embedded code objects and the launch of their kernels. Device code is compiled offline (cmake/maavo_gpu.cmake) into a code object that the binary holds as a byte array and loads at startup;
// the host never needs the HIP compiler. Kernels are extern "C".
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <vector>

#include "gpu/embedded_code.h"
#include "gpu/hip_check.h"

namespace maavo::gpu {

// From the kernel set of the program's engine (maavo_kernel_set). nullptr if no code object of that name was embedded.
const EmbeddedCode* find_embedded(const std::string& name);

// A function in the machine code of a code object
struct CodeFunction {
    std::string name;     // its symbol (mangled)
    long long at;         // bytes from the anchor
    std::size_t bytes;
};
// The functions of a code object (an ELF image, or the bundle hipcc makes of it) whose symbol starts with `prefix`, with their places relative to the symbol `anchor`. The distance between two
// symbols does not depend on where the object is loaded. Throws when the image cannot be read or has no such anchor.
std::vector<CodeFunction> code_functions(const unsigned char* data, std::size_t size, const std::string& prefix, const std::string& anchor);

class Module {
public:
    // Loads the embedded code object `name`; throws if it is not embedded or the
    // load fails (a code object for the wrong architecture fails here, loudly).
    explicit Module(const std::string& name);
    Module(const std::string& name, const std::string& file);   // the code object in `file` instead of the embedded one
    ~Module();
    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;
    Module(Module&&) = delete;

    hipFunction_t function(const char* kernel) const;   // throws if missing
    bool has_function(const char* kernel) const;
    // Size in bytes of a __device__ global (e.g. a lookup table) and its address.
    void* global(const char* symbol, std::size_t* bytes = nullptr) const;
    bool has_global(const char* symbol) const;   // M7.11: false when the code object has no such __device__ global (no throw)
    const std::string& name() const { return name_; }
    std::vector<CodeFunction> functions(const std::string& prefix, const std::string& anchor) const { return code_functions(data_, size_, prefix, anchor); }

private:
    void load_file(const std::string& file);
    void load();
    hipModule_t m_ = nullptr;
    std::string name_;
    std::vector<unsigned char> own_;        // the code object when it came from a file
    const unsigned char* data_ = nullptr;
    std::size_t size_ = 0;
};

// M7.11: KV overrun guard of a code object built with -DMAAVO_KV_GUARD=1 (src/kernels/hip/kv_guard.h). A code object without the guard has no `g_kvg` global: present() is false and the
// other calls do nothing.
struct KvGuardHit {
    int count = 0;    // violations since the last take()
    int kind = 0;     // first violation: 1 K/V write, 2 raw indexer key write, 3 pooled key write, 4 K/V read, 5 pooled key read, 6 raw indexer key read
    int value = 0;    // the position (or last position of the block) that was out of range
    int limit = 0;    // addressable positions at that time
    int block = 0;    // workgroup of the first violation
};
bool kv_guard_present(const Module& m);
void kv_guard_set_limit(const Module& m, int positions);   // synchronous
KvGuardHit kv_guard_take(const Module& m);                 // reads and clears the record (synchronous)

// A kernel and the sizes of its parameters.
// The driver takes the arguments of a launch as a list of addresses. It does not count them: a kernel whose caller leaves one out reads whatever lies behind the list. A launch therefore compares
// its arguments with the parameters that the code object declares, and throws when the number or a size differs. An argument of the right size and the wrong type still goes unnoticed.
class Kernel {
public:
    Kernel() = default;
    Kernel(const Module& m, const std::string& name);   // throws if the module has no such kernel

    // grid: workgroups; block: threads of a workgroup
    template <class... A>
    void launch(dim3 grid, unsigned block, hipStream_t stream, A... args) const {
        void* list[] = {static_cast<void*>(&args)..., nullptr};
        check({sizeof(A)...});
        MAAVO_HIP(hipModuleLaunchKernel(f_, grid.x, grid.y, grid.z, block, 1, 1, 0, stream, list, nullptr));
    }
    // All workgroups are on the GPU at the same time and may wait for each other
    template <class... A>
    void launch_cooperative(unsigned grid, unsigned block, hipStream_t stream, A... args) const {
        void* list[] = {static_cast<void*>(&args)..., nullptr};
        check({sizeof(A)...});
        MAAVO_HIP(hipModuleLaunchCooperativeKernel(f_, grid, 1, 1, block, 1, 1, 0, stream, list));
    }
    explicit operator bool() const { return f_ != nullptr; }

private:
    void check(std::initializer_list<std::size_t> given) const;
    hipFunction_t f_ = nullptr;
    std::string name_;
    std::vector<std::size_t> sizes_;
};

// The kernels of one embedded code object, launched by name
class Launcher {
public:
    explicit Launcher(const std::string& object) : module_(object) {}
    template <class... A>
    void launch(const std::string& kernel, dim3 grid, unsigned block, hipStream_t stream, A... args) const {
        find(kernel).launch(grid, block, stream, args...);
        ++launches;
    }
    bool has(const char* kernel) const { return module_.has_function(kernel); }
    const Module& module() const { return module_; }
    mutable std::uint64_t launches = 0;   // through this object

private:
    const Kernel& find(const std::string& name) const;
    Module module_;
    mutable std::unordered_map<std::string, Kernel> kernels_;   // those launched so far
};

} // namespace maavo::gpu
