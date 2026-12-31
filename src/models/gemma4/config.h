#pragma once
// Hyperparameters of Gemma 4 26B-A4B, read from the GGUF. Anything that is not this architecture is refused with the reason.
#include <cstdint>
#include <string>
#include <vector>

#include "core/gguf/gguf.h"

namespace maavo::gemma4 {

struct LayerShape {
    bool sliding = true;   // attends to the last `Config::window` positions only
    int n_head_kv = 0;
    int head_dim = 0;
};

struct Config {
    int n_layer = 0, n_embd = 0, n_vocab = 0, n_head = 0, n_ff = 0;
    int n_expert = 0, n_expert_used = 0, n_ff_exp = 0;
    int window = 0;                 // positions a sliding layer sees, the current one included
    int context_train = 0;
    float rms_eps = 0, logit_softcap = 0;
    float rope_base = 0, rope_base_sliding = 0;
    std::vector<LayerShape> layers;

    int max_head_dim() const { int d = 0; for (const LayerShape& l : layers) d = l.head_dim > d ? l.head_dim : d; return d; }

    // false with `error` when a key is missing or the file is another architecture or variant (per-layer embeddings, shared KV layers).
    static bool from_gguf(const gguf::GgufFile& f, Config& out, std::string& error);
};

} // namespace maavo::gemma4
