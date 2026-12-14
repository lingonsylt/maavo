#pragma once
// Tensor classification by explicit name patterns (no heuristics). A tensor
// that matches no pattern is an error: the converter never silently drops or
// misfiles a tensor.
#include <string>
#include <vector>

namespace maavo::pack {

enum class Role {
    Dense,       // resident dense weights, per-layer and head
    ExpertUnit,  // routed expert tensors (3D, one slice per expert)
    Engram,      // per_layer_token_embd: referenced, never copied
    TokenEmbd,   // token_embd (lookup only)
    Mtp,         // dense tensors of the MTP (nextn) layer
    Vision,      // vision tower tensors (a text GGUF has none; v0 refuses them)
};
const char* role_name(Role r);

enum class ExpertPart { None, Gate, Up, Down };
const char* expert_part_name(ExpertPart p);

struct Classified {
    Role role = Role::Dense;
    int layer = -1;           // blk.<layer>; -1 for tensors outside any block
    ExpertPart part = ExpertPart::None;
    int rank = 0;             // execution-order rank inside the layer (or the head)
};

// Classifies every tensor by name. `names` order is irrelevant. The MTP layer
// set is derived from the names: a layer that owns any `blk.N.nextn.*` tensor is
// an MTP layer, and its non-expert tensors get Role::Mtp.
// On failure returns false with `error` naming the first unmatched tensor
// (all unmatched names are listed).
bool classify_tensors(const std::vector<std::string>& names,
                      std::vector<Classified>& out, std::string& error);

// Same, but never fails: unmatched tensors get valid=false (used by
// maavo-inspect, which must still be able to list odd files).
struct ClassifyResult {
    std::vector<Classified> cls;
    std::vector<bool> matched;
    std::vector<int> mtp_layers;
};
ClassifyResult classify_tensors_lenient(const std::vector<std::string>& names);

} // namespace maavo::pack
