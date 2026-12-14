#pragma once
// Pack v0 reader: mmap of a .maavo file, tensor views, expert-unit views by
// (layer, expert_id), KV access and the engram reference.
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/gguf/gguf.h"
#include "core/json.h"
#include "core/pack/classify.h"
#include "platform/platform.h"

namespace maavo::pack {

struct PackTensor {
    std::string name;
    std::uint32_t type_id = 0;
    const quant::TypeInfo* type = nullptr;
    std::uint32_t n_dims = 0;
    std::uint64_t ne[4] = {1, 1, 1, 1};
    std::uint64_t bytes = 0;
    Role role = Role::Dense;
    int layer = -1;
    ExpertPart part = ExpertPart::None;
    bool has_data = false;                 // false for expert members and the engram
    std::uint64_t offset = 0;              // relative to data_start (valid when has_data)
    const std::uint8_t* data = nullptr;    // nullptr when !has_data
};

struct ExpertPartView {
    const std::uint8_t* data = nullptr;
    std::uint64_t bytes = 0;
    std::uint32_t type_id = 0;
    std::uint64_t ne0 = 0, ne1 = 0;        // per-expert matrix shape (ggml order)
    std::uint64_t offset = 0;              // relative to data_start
};
struct ExpertUnitView {
    std::uint32_t expert_id = 0;
    int layer = 0;
    const std::uint8_t* unit = nullptr;    // start of the unit (4096-aligned in the file)
    std::uint64_t unit_bytes = 0;
    std::uint64_t offset = 0;              // relative to data_start
    ExpertPartView gate, up, down;
};

struct EngramRef {
    bool present = false;
    std::string tensor;
    std::uint32_t shard_index = 0;         // 1-based
    std::string shard_path, shard_file;
    std::uint64_t shard_size = 0;
    std::uint64_t offset = 0;              // absolute, inside the shard file
    std::uint64_t bytes = 0;
    std::uint32_t type_id = 0;
    std::uint64_t ne[4] = {1, 1, 1, 1};
    std::uint32_t n_dims = 0;
};

struct PackOpenOptions {
    // Map the engram shard and validate the reference against its tensor table.
    bool resolve_engram = true;
    // If non-empty and the recorded shard path does not exist, look for the
    // recorded file name in this directory. This is an explicit override; the
    // resolved path is reported by engram_path().
    std::string engram_dir;
};

// Region payload of a long KV array stored outside the JSON.
struct KvRegionView {
    std::string dtype;                     // "u32", "f32", "string_u32len", "bytes", ...
    std::uint64_t count = 0;
    const std::uint8_t* data = nullptr;
    std::uint64_t bytes = 0;
};

class PackFile {
public:
    static std::unique_ptr<PackFile> open(const std::string& path, std::string& error,
                                          const PackOpenOptions& opt = PackOpenOptions());
    ~PackFile();
    PackFile(const PackFile&) = delete;
    PackFile& operator=(const PackFile&) = delete;

    const std::string& path() const { return path_; }
    std::uint64_t file_size() const { return map_.size; }
    std::uint64_t header_bytes() const { return header_bytes_; }
    std::uint64_t data_start() const { return 16 + header_bytes_; }
    const mj::Value& header() const { return header_; }
    const std::uint8_t* base() const { return static_cast<const std::uint8_t*>(map_.data); }
    const std::uint8_t* at(std::uint64_t data_offset) const { return base() + data_start() + data_offset; }

    // ---- tensors (every tensor of the source GGUF, including expert members and the engram)
    const std::vector<PackTensor>& tensors() const { return tensors_; }
    const PackTensor* find_tensor(const std::string& name) const;

    // ---- experts
    std::vector<int> expert_layers() const;
    std::uint32_t n_experts(int layer) const;     // 0 if the layer has no experts
    std::uint64_t unit_bytes(int layer) const;    // 0 if the layer has no experts
    // Lookup is always by expert id, through the header's table.
    std::optional<ExpertUnitView> expert_unit(int layer, std::uint32_t expert_id) const;
    // Expert ids in storage order (v0: ascending ids). Empty if the layer has no experts.
    const std::vector<std::uint32_t>& storage_order(int layer) const;

    // ---- KV (model section)
    const mj::Value* model_kv(const std::string& key) const;   // the JSON entry
    std::optional<std::string> kv_string(const std::string& key) const;
    std::optional<std::uint64_t> kv_u64(const std::string& key) const;
    std::optional<KvRegionView> kv_region(const std::string& key) const;
    std::string arch() const;

    // ---- engram
    const EngramRef& engram() const { return engram_; }
    bool engram_resolved() const { return engram_data_ != nullptr; }
    const std::string& engram_path() const { return engram_path_; }
    // Pointer to the engram table bytes inside the mapped shard (nullptr unless resolved).
    const std::uint8_t* engram_data() const { return engram_data_; }

private:
    PackFile() = default;
    struct ExpertLayer {
        int layer = 0;
        std::uint32_t n_experts = 0;
        std::uint64_t unit_bytes = 0;
        std::uint64_t offset = 0;
        std::vector<ExpertUnitView> by_id;          // indexed by expert_id
        std::vector<std::uint32_t> storage_order;   // storage position -> expert_id
    };
    friend struct PackOpener;

    std::string path_;
    platform::MappedFile map_;
    std::uint64_t header_bytes_ = 0;
    mj::Value header_;
    std::vector<PackTensor> tensors_;
    std::unordered_map<std::string, std::size_t> tensor_index_;
    std::vector<ExpertLayer> expert_layers_;
    EngramRef engram_;
    std::unique_ptr<gguf::GgufFile> engram_gguf_;
    const std::uint8_t* engram_data_ = nullptr;
    std::string engram_path_;
};

} // namespace maavo::pack
