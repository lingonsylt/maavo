#include "core/pack/classify.h"

#include <algorithm>
#include <cstdlib>
#include <set>
#include <unordered_map>

namespace maavo::pack {

const char* role_name(Role r) {
    switch (r) {
        case Role::Dense: return "dense";
        case Role::ExpertUnit: return "expert_unit";
        case Role::Engram: return "engram";
        case Role::TokenEmbd: return "token_embd";
        case Role::Mtp: return "mtp";
        case Role::Vision: return "vision";
    }
    return "?";
}

const char* expert_part_name(ExpertPart p) {
    switch (p) {
        case ExpertPart::None: return "none";
        case ExpertPart::Gate: return "gate";
        case ExpertPart::Up: return "up";
        case ExpertPart::Down: return "down";
    }
    return "?";
}

namespace {

struct Pattern {
    const char* name;
    Role role;
    ExpertPart part;
    int rank;
};

// Tensors that live under "blk.<N>." (suffix match is exact). Rank = v0
// execution order inside a layer: MTP prologue (negative), attention-side
// hyper-connection and mixer, FFN-side hyper-connection, router and shared
// expert, per-layer-embedding (ple), MTP head. The intra-layer order is a
// grouping, not a kernel schedule; it will be refined with the model spec
// (docs/spec/qwen4exp_model.md) in a later pack version.
const Pattern kLayerPatterns[] = {
    {"nextn.enorm.weight", Role::Dense, ExpertPart::None, -30},
    {"nextn.hnorm.weight", Role::Dense, ExpertPart::None, -20},
    {"nextn.eh_proj.weight", Role::Dense, ExpertPart::None, -10},
    {"hc_attn_norm.weight", Role::Dense, ExpertPart::None, 0},
    {"hc_attn_down_inject.weight", Role::Dense, ExpertPart::None, 1},
    {"hc_attn_up.weight", Role::Dense, ExpertPart::None, 2},
    // Gated DeltaNet mixer
    {"attn_qkv_gate.weight", Role::Dense, ExpertPart::None, 10},
    {"ssm_conv1d.weight", Role::Dense, ExpertPart::None, 11},
    {"ssm_a", Role::Dense, ExpertPart::None, 12},
    {"ssm_dt.bias", Role::Dense, ExpertPart::None, 13},
    {"ssm_beta_alpha.weight", Role::Dense, ExpertPart::None, 14},
    {"ssm_norm.weight", Role::Dense, ExpertPart::None, 15},
    {"ssm_out.weight", Role::Dense, ExpertPart::None, 16},
    // Qwen sparse attention mixer and its indexer
    {"attn_q.weight", Role::Dense, ExpertPart::None, 20},
    {"attn_q_norm.weight", Role::Dense, ExpertPart::None, 21},
    {"attn_k.weight", Role::Dense, ExpertPart::None, 22},
    {"attn_k_norm.weight", Role::Dense, ExpertPart::None, 23},
    {"attn_v.weight", Role::Dense, ExpertPart::None, 24},
    {"attn_output.weight", Role::Dense, ExpertPart::None, 25},
    {"indexer.q_norm.weight", Role::Dense, ExpertPart::None, 30},
    {"indexer.q_proj.weight", Role::Dense, ExpertPart::None, 31},
    {"indexer.k_norm.weight", Role::Dense, ExpertPart::None, 32},
    {"indexer.k_proj.weight", Role::Dense, ExpertPart::None, 33},
    // FFN side
    {"hc_ffn_norm.weight", Role::Dense, ExpertPart::None, 40},
    {"hc_ffn_down_inject.weight", Role::Dense, ExpertPart::None, 41},
    {"hc_ffn_up.weight", Role::Dense, ExpertPart::None, 42},
    {"ffn_gate_inp.weight", Role::Dense, ExpertPart::None, 50},
    {"ffn_gate_inp_shexp.weight", Role::Dense, ExpertPart::None, 51},
    {"ffn_gate_shexp.weight", Role::Dense, ExpertPart::None, 52},
    {"ffn_up_shexp.weight", Role::Dense, ExpertPart::None, 53},
    {"ffn_down_shexp.weight", Role::Dense, ExpertPart::None, 54},
    // Routed experts (3D, one slice per expert)
    {"ffn_gate_exps.weight", Role::ExpertUnit, ExpertPart::Gate, 0},
    {"ffn_up_exps.weight", Role::ExpertUnit, ExpertPart::Up, 0},
    {"ffn_down_exps.weight", Role::ExpertUnit, ExpertPart::Down, 0},
    // Per-layer input embedding projections (ple_*)
    {"ple_key.weight", Role::Dense, ExpertPart::None, 60},
    {"ple_value.weight", Role::Dense, ExpertPart::None, 61},
    {"ple_conv1d.weight", Role::Dense, ExpertPart::None, 62},
    {"ple_norm_key.weight", Role::Dense, ExpertPart::None, 63},
    {"ple_norm_query.weight", Role::Dense, ExpertPart::None, 64},
    {"ple_norm_conv.weight", Role::Dense, ExpertPart::None, 65},
    // MTP head
    {"nextn.hc_head_norm.weight", Role::Dense, ExpertPart::None, 80},
    {"nextn.hc_head_down.weight", Role::Dense, ExpertPart::None, 81},
    {"nextn.hc_head_up.weight", Role::Dense, ExpertPart::None, 82},
};

// Top-level tensors. Head tensors run after the last layer, in rank order.
const Pattern kTopPatterns[] = {
    {"token_embd.weight", Role::TokenEmbd, ExpertPart::None, 0},
    {"per_layer_token_embd.weight", Role::Engram, ExpertPart::None, 0},
    {"output_hc_norm.weight", Role::Dense, ExpertPart::None, 0},
    {"output_hc_down.weight", Role::Dense, ExpertPart::None, 1},
    {"output_hc_up.weight", Role::Dense, ExpertPart::None, 2},
    {"output_norm.weight", Role::Dense, ExpertPart::None, 3},
    {"output.weight", Role::Dense, ExpertPart::None, 4},
};

// "blk.<digits>.<suffix>": returns false if the name has another shape.
bool split_layer_name(const std::string& name, int& layer, std::string& suffix) {
    if (name.compare(0, 4, "blk.") != 0) return false;
    std::size_t i = 4;
    std::size_t j = i;
    while (j < name.size() && name[j] >= '0' && name[j] <= '9') ++j;
    if (j == i || j >= name.size() || name[j] != '.' || j - i > 6) return false;
    layer = std::atoi(name.substr(i, j - i).c_str());
    suffix = name.substr(j + 1);
    return true;
}

bool starts_with(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }

} // namespace

ClassifyResult classify_tensors_lenient(const std::vector<std::string>& names) {
    ClassifyResult res;
    res.cls.resize(names.size());
    res.matched.assign(names.size(), false);
    std::set<int> mtp;
    for (std::size_t k = 0; k < names.size(); ++k) {
        int layer = -1;
        std::string suffix;
        if (split_layer_name(names[k], layer, suffix) && starts_with(suffix, "nextn.")) mtp.insert(layer);
    }
    for (std::size_t k = 0; k < names.size(); ++k) {
        const std::string& n = names[k];
        Classified c;
        int layer = -1;
        std::string suffix;
        if (split_layer_name(n, layer, suffix)) {
            for (const Pattern& p : kLayerPatterns) {
                if (suffix != p.name) continue;
                c.role = p.role;
                c.layer = layer;
                c.part = p.part;
                c.rank = p.rank;
                if (c.role == Role::Dense && mtp.count(layer)) c.role = Role::Mtp;
                res.matched[k] = true;
                break;
            }
        } else {
            for (const Pattern& p : kTopPatterns) {
                if (n != p.name) continue;
                c.role = p.role;
                c.part = p.part;
                c.rank = p.rank;
                res.matched[k] = true;
                break;
            }
            // The vision tower of a multimodal GGUF; recognised so that it is
            // reported as unsupported rather than as an unknown tensor.
            if (!res.matched[k] && (starts_with(n, "v.") || starts_with(n, "mm."))) {
                c.role = Role::Vision;
                res.matched[k] = true;
            }
        }
        res.cls[k] = c;
    }
    res.mtp_layers.assign(mtp.begin(), mtp.end());
    return res;
}

bool classify_tensors(const std::vector<std::string>& names,
                      std::vector<Classified>& out, std::string& error) {
    ClassifyResult r = classify_tensors_lenient(names);
    std::string bad;
    std::size_t n_bad = 0;
    for (std::size_t k = 0; k < names.size(); ++k) {
        if (r.matched[k]) continue;
        if (n_bad < 8) bad += (n_bad ? ", " : "") + names[k];
        ++n_bad;
    }
    if (n_bad) {
        error = "no classification pattern matches " + std::to_string(n_bad) + " tensor(s): " + bad +
                (n_bad > 8 ? ", ..." : "") +
                " (add an explicit pattern to src/core/pack/classify.cpp; tensors are never guessed or dropped)";
        return false;
    }
    out = std::move(r.cls);
    return true;
}

} // namespace maavo::pack
