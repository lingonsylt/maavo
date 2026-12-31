#pragma once
// Gemma 4 26B-A4B on the GPU, checked against llama.cpp but not optimised (docs/RUNBOOK_new_model.md, step 2): one launch per operation, no expert cache, no drafting.
// Everything but the experts is in VRAM. The experts go there layer by layer until only `vram_reserve_mib` would be left; the GPU reads the others from pinned host memory.
#include <cstdint>
#include <memory>
#include <string>

#include "core/gguf/gguf.h"
#include "models/gemma4/config.h"

namespace maavo::gemma4 {

struct EngineOptions {
    int ctx = 8192;               // positions
    int vram_reserve_mib = 512;   // left free for the desktop
};

enum class Logits { None, Last, All };

class Engine {
public:
    static constexpr int kBatch = 32;   // tokens per eval() at most

    // nullptr with `error`: another model, not enough memory, no usable GPU. The file must stay open only during the call.
    static std::unique_ptr<Engine> open(const gguf::GgufFile& f, const EngineOptions& opt, std::string& error);
    ~Engine();

    const Config& config() const;
    int context() const;
    int position() const;         // tokens evaluated so far
    int expert_layers_in_vram() const;

    // Evaluates n tokens (1..kBatch) at position(). Returns the logits of the last token or of all n (n_vocab floats each, valid until the next call), nullptr for None.
    // Throws std::runtime_error; the state is then undefined until reset().
    const float* eval(const std::int32_t* tokens, int n, Logits want);

    void reset();
    // Goes back to `position`. false, and nothing changes, when a sliding layer no longer holds all the positions it would need there.
    bool rewind(int position);

private:
    struct Impl;
    explicit Engine(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> d_;
};

} // namespace maavo::gemma4
