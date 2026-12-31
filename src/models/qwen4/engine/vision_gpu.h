#pragma once
// Vision encoder on the GPU (M11.2, docs/spec/qwen4exp_vision.md): preprocessed image in, image tokens in host memory out.
// open() only reads the file: streams, code objects and pinned memory are created by the first encode() (M11.3b). The class owns no other device memory: every call works inside a block given by the caller, so that it can later run in the
// expert-cache slots that the prefill borrows. The weights stay in the memory-mapped file; they pass through a pinned staging buffer into two weight
// buffers inside the block, one is filled while the other is used. All writes into the block are made by shaders (the rule for cache slots).
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/gguf/gguf.h"
#include "models/qwen4/ref/vision.h"

namespace maavo::engine {

struct VisionGpuOptions {
    cpu::ref::MergerGelu merger_gelu = cpu::ref::MergerGelu::Erf;   // Tanh: parity runs against llama.cpp
    int copy_threads = 2;    // host threads that copy the file's weights into the staging buffer (limited by memory bandwidth: more were slower)
    bool profile = false;    // GPU time per phase in VisionGpuStats::phase_ms (adds two events per launch)
};

struct VisionGpuStats {
    double ms_total = 0;        // host wall time of the call
    double ms_stage = 0;        // of which: host copies from the file mapping into the staging buffer
    double ms_wait = 0;         // of which: waiting for a free staging buffer
    std::uint64_t weight_bytes = 0;
    std::uint64_t launches = 0;
    std::vector<std::pair<std::string, double>> phase_ms;   // profile only. "copy" runs on its own stream beside the others
};

class VisionGpu {
public:
    // Checks the file like the CPU reference and also what the kernels need. Uses no GPU. The file must outlive the object.
    // nullptr with `error` on any mismatch.
    static std::unique_ptr<VisionGpu> open(const gguf::GgufFile& f, const VisionGpuOptions& opt, std::string& error);
    ~VisionGpu();
    VisionGpu(const VisionGpu&) = delete;
    VisionGpu& operator=(const VisionGpu&) = delete;

    const cpu::ref::VisionConfig& config() const;
    // Size of the block for an image of n_tokens (any grid shape). Grows with n_tokens.
    std::size_t required_bytes(int n_tokens) const;

    // Debug tap: called with the hidden state after the patch embedding (layer -1) and after every block. Slow: synchronises every time.
    using Tap = std::function<void(int layer, const float* h, int rows, int cols)>;

    // Encodes one image (the HIP device must be selected) inside mem[0 .. bytes) (device memory, 256-byte aligned). Returns n_tokens rows of config().n_out floats in row-major grid
    // order, in pinned host memory that stays valid until the next call. The block is free again on return, also when the call throws.
    const float* encode(const cpu::ref::PreprocessedImage& img, void* mem, std::size_t bytes, VisionGpuStats* stats = nullptr, const Tap& tap = nullptr);

private:
    VisionGpu();
    struct Plan;                   // the file: configuration, weight stages, layout of the block
    struct Impl;                   // the plan with everything that lives on the device or is pinned
    std::unique_ptr<Plan> plan_;
    std::unique_ptr<Impl> p_;
};

} // namespace maavo::engine
