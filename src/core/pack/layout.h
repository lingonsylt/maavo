#pragma once
// Pack v0 layout planning: pure computation from a GGUF's header (no tensor
// data is read). The plan assigns every byte range of the data section and
// builds the JSON header.
//
// Data section order (all regions 4096-aligned, offsets relative to data_start):
//   kvdata | token_embd | dense | mtp | experts
#include <cstdint>
#include <string>
#include <vector>

#include "core/gguf/gguf.h"
#include "core/json.h"
#include "core/pack/classify.h"
#include "core/pack/kv_codec.h"

namespace maavo::pack {

struct RegionPlan {
    std::string name;
    std::uint64_t offset = 0;  // relative to data_start, 4096-aligned
    std::uint64_t bytes = 0;   // payload extent (the region is padded to the next one)
    std::uint64_t count = 0;   // entries (tensors / kv arrays / expert units)
};

// A copied tensor (dense, token_embd, mtp dense).
struct TensorPlan {
    const gguf::TensorInfo* src = nullptr;
    Classified cls;
    std::string region;
    std::uint64_t offset = 0;  // relative to data_start, 256-aligned
};

struct ExpertPartPlan {
    const gguf::TensorInfo* src = nullptr;
    std::uint64_t bytes = 0;           // per expert
    std::uint64_t offset_in_unit = 0;  // 256-aligned
    std::uint64_t ne0 = 0, ne1 = 0;    // per-expert matrix shape (ggml order)
};

struct ExpertLayerPlan {
    int layer = 0;
    bool is_mtp = false;
    std::uint32_t n_experts = 0;
    std::uint64_t unit_bytes = 0;      // multiple of 4096
    std::uint64_t offset = 0;          // start of the layer's units, relative to data_start
    ExpertPartPlan part[3];            // gate, up, down
    std::vector<std::uint32_t> storage_order;  // storage position -> expert_id (v0: identity)
};

struct KvRegionPlan {
    const gguf::Kv* kv = nullptr;
    KvRegionSpec spec;
    std::uint64_t offset = 0;          // relative to data_start, 64-aligned inside the kvdata region
};

struct EngramPlan {
    const gguf::TensorInfo* src = nullptr;
};

struct SourceShard {
    std::string path;       // absolute
    std::string file;       // base name
    std::uint64_t size = 0;
};

struct PackPlan {
    const gguf::GgufFile* gguf = nullptr;
    std::string gguf_path;                    // as given (shard 1)
    std::vector<RegionPlan> regions;          // in data order; empty regions omitted
    std::vector<TensorPlan> tensors;          // copied tensors, offset order
    std::vector<ExpertLayerPlan> expert_layers;  // ascending layer
    std::vector<KvRegionPlan> kv_regions;
    EngramPlan engram;                        // engram.src == nullptr: none
    std::vector<int> mtp_layers;
    std::vector<Classified> classes;          // per gguf tensor (same order as gguf.tensors())
    std::uint64_t data_bytes = 0;             // data section size (4096-multiple)

    // Filled by finish_header().
    std::string header_json;                  // compact JSON, padded with spaces
    std::uint64_t header_bytes = 0;           // = header_json.size(); 16 + header_bytes is 4096-aligned
    std::uint64_t data_start() const { return 16 + header_bytes; }
    std::uint64_t file_bytes() const { return data_start() + data_bytes; }
};

// Builds the layout. Fails (error set) when a tensor matches no pattern, an
// expert layer is incomplete or inconsistent, a vision tensor is present, a
// type is unknown, etc.
bool build_plan(const gguf::GgufFile& gguf, const std::string& gguf_path,
                PackPlan& plan, std::string& error);

// Builds the JSON header (needs source shard sizes) and fills header_json /
// header_bytes. Called after build_plan.
bool finish_header(PackPlan& plan, std::string& error);

// Absolute path + base name of every shard of the source GGUF.
std::vector<SourceShard> source_shards(const gguf::GgufFile& gguf);

// The JSON value of the header (before serialisation).
mj::Value header_value(const PackPlan& plan);

} // namespace maavo::pack
