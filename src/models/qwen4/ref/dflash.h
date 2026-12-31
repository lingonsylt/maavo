#pragma once
// DflashDrafter: CPU reference (F32 math) of the Qwen4-35B-A3B "DFlash2" block drafter (RadixArk Dflash2,
// Unsloth GGUF dflash-Qwen4-35B-A3B-*.gguf), task M8.1. Spec: docs/spec/dflash.md.
//
// What it computes (llama.cpp src/models/dflash.cpp + dflash2.cpp, MIT, read as the specification):
//  * Context: the target's features at `target_layers`, concatenated (the attention input of those layers after the
//    hyper-connection mix; llama.cpp takes the plain mean of the 4 streams instead, which costs acceptance: spec section 3), go through fc (n_target*n_embd -> n_embd) and enc.output_norm; every drafter layer turns that into context
//    K/V (wk, wv, per-head k_norm, RoPE at the target position). Injected once per context position.
//  * Block: [anchor, MASK x (B-1)] at positions p .. p+B-1, one forward over the 5 layers. Per layer:
//    rmsnorm -> dynamic depthwise conv (kernel 2, block-local, left zero padded) -> q/k/v -> per-head q/k norm
//    -> RoPE -> causal sliding-window attention over [context cells < p, block cells <= own] -> wo -> conv ->
//    residual -> rmsnorm -> conv -> SwiGLU -> conv -> residual. Then output_norm and the TARGET's output head.
//  * Selector: per block position the top-16 logits' tokens are candidates; a low-rank pairwise score
//    (predecessor x successor x gate) over the previous position's candidates picks the draft token by a
//    greedy walk from position 1 (whose predecessor is the anchor token).
// No GPU, no llama.cpp code is linked. Unsupported variants (no conv/selector tensors, post norms, sinks,
// d2t, own embeddings) fail loudly in open().
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/gguf/gguf.h"
#include "models/qwen4/ref/model.h"

namespace maavo::cpu::ref {

struct DflashConfig {
    int n_layer = 0, n_embd = 0, n_ff = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_rot = 0;
    float rope_base = 0, rms_eps = 0;
    int block_size = 0;                 // trained block (anchor + masks)
    int conv_kernel = 0, conv_group = 0;
    int sel_rank = 0, sel_topk = 0;
    bool causal = false;
    int n_swa = 0;                      // 0: no window
    std::vector<int> target_layers;     // layer INPUT indices of the target (llama.cpp numbering)
    std::int32_t mask_token = -1;
    int n_target_embd = 0;              // hidden size of one target feature
    int n_vocab = 0;
    std::string describe() const;
};

// Result of the selector walk for one head (candidate set) over one block.
struct DflashDraft {
    std::vector<std::int32_t> tokens;       // selector walk, one token per block position 1..B-1
    std::vector<float> conf;                // 1 / sum_k exp(s_k - s_max) of the walk's step (the llama.cpp p_min quantity)
    std::vector<std::int32_t> argmax;       // plain argmax of the block logits (no selector), same positions
};

class DflashDrafter {
public:
    static std::unique_ptr<DflashDrafter> open(const gguf::GgufFile& f, RefModel& target, std::string& error);
    ~DflashDrafter();

    const DflashConfig& config() const;
    // Bytes of every tensor of the drafter by role, for the cost table (from the file, not estimated).
    struct Bytes { std::uint64_t fc = 0, layers = 0, selector_hidden = 0, selector_tables = 0, norms_other = 0; };
    Bytes bytes() const;

    // ---- context (draft-side K/V) ----
    void reset();
    int n_ctx() const;
    // feats: [n][n_target_layers * n_target_embd] for positions n_ctx() .. n_ctx()+n-1.
    void inject(const float* feats, int n);

    // ---- block ----
    // One forward over [anchor, MASK x (B-1)] at positions p..p+B-1, attending to context cells [0, p).
    // The block's own K/V are not kept. hidden: [B][n_embd] (after output_norm). B in 2..64.
    void block_forward(std::int32_t anchor, int p, int B, std::vector<float>& hidden);
    // Target output head over rows 1..B-1 of `hidden`: logits [(B-1)][n_vocab].
    void head_logits(const std::vector<float>& hidden, int B, std::vector<float>& logits);
    // Selector gate rows for positions 1..B-1: [(B-1)][sel_rank].
    void gates(const std::vector<float>& hidden, int B, std::vector<float>& gate);
    // Greedy selector walk. Candidates at each position are the sel_topk best logits among the first V tokens of
    // `order` (token ids, most frequent first); order == nullptr means ids 0..V-1 (V == n_vocab: all tokens).
    DflashDraft walk(std::int32_t anchor, int B, const std::vector<float>& logits, const std::vector<float>& gate,
                     const std::int32_t* order, int V) const;
    // The whole selector lattice (for sampled drafting): ids [(B-1)][sel_topk] and scores [(B-1)][sel_topk][sel_topk] = score of candidate c after the
    // candidate a of the position before (position 1: every row a is the row of the anchor token). Same candidates and arithmetic as walk().
    void lattice(std::int32_t anchor, int B, const std::vector<float>& logits, const std::vector<float>& gate, const std::int32_t* order, int V,
                 std::vector<std::int32_t>& ids, std::vector<float>& scores) const;

private:
    DflashDrafter();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace maavo::cpu::ref
