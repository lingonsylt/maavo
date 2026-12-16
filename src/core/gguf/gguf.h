#pragma once
// Read-only, mmap-based GGUF v3 reader with multi-shard support
// (docs/spec/engine_architecture.md section 3). Platform-independent: files are
// mapped through platform::map_file_readonly (src/platform/platform.h).
//
// Format reference (MIT): ref/llama.cpp/ggml/include/gguf.h (magic, version,
// default alignment 32) and the GGUF spec it implements.
//
// Rules:
//  * Nothing is guessed. A tensor with an unknown ggml type id is listed with
//    its number and flagged (TensorInfo::unknown_type()); asking for its data
//    size is an error and its data pointer is null.
//  * Every offset, size and alignment is validated; any violation makes open()
//    fail with a message naming the shard and the offending item.
//  * Array KVs are lazy: only their extent is recorded at open; elements are
//    decoded on access.
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/quant/types.h"
#include "platform/platform.h"

namespace maavo::gguf {

constexpr std::uint32_t kGgufVersion = 3;
constexpr std::uint64_t kDefaultAlignment = 32;  // ggml/include/gguf.h:47

// Numeric ids are the GGUF on-disk ids.
enum class KvType : std::uint32_t {
    U8 = 0, I8 = 1, U16 = 2, I16 = 3, U32 = 4, I32 = 5, F32 = 6, Bool = 7,
    String = 8, Array = 9, U64 = 10, I64 = 11, F64 = 12,
};
// "u32", "string", ... Never throws.
const char* kv_type_name(KvType t);
// Bytes of one element of a fixed-size scalar type; 0 for String/Array.
std::uint32_t kv_scalar_size(KvType t);

// A lazily decoded array. Elements are little-endian, packed.
class ArrayView {
public:
    KvType elem_type = KvType::U8;
    std::uint64_t count = 0;
    const std::uint8_t* data = nullptr;  // first element byte (inside the mapping)
    std::uint64_t data_bytes = 0;        // bytes the elements occupy

    bool is_string() const { return elem_type == KvType::String; }
    bool is_numeric() const { return !is_string(); }

    // Numeric access (i < count; checked, throws std::out_of_range).
    // u64_at fails (throws) for signed/float element types, etc.: use the
    // accessor matching elem_type; i64_at accepts any integer type, f64_at any
    // numeric type.
    std::uint64_t u64_at(std::uint64_t i) const;
    std::int64_t i64_at(std::uint64_t i) const;
    double f64_at(std::uint64_t i) const;
    // String arrays: element i. Builds a per-array offset index on first use
    // (one pass over the array), then O(1).
    std::string_view string_at(std::uint64_t i) const;

private:
    mutable std::vector<std::uint64_t> str_offsets_;  // offsets of each element's length field
};

struct Kv {
    std::string key;
    KvType type = KvType::U8;
    std::uint32_t shard = 0;      // 0-based shard index it came from
    std::uint64_t u = 0;          // U8/U16/U32/U64/Bool payload
    std::int64_t i = 0;           // I8/I16/I32/I64 payload
    double f = 0.0;               // F32/F64 payload
    std::string_view s;           // String payload (inside the mapping)
    ArrayView arr;                // Array payload

    // Typed access. nullopt when the stored type does not allow the request
    // (no silent conversion between unrelated types).
    std::optional<std::uint64_t> as_u64() const;      // any integer type, value >= 0
    std::optional<std::int64_t> as_i64() const;       // any integer type that fits
    std::optional<double> as_f64() const;             // floats and integers
    std::optional<bool> as_bool() const;              // Bool only
    std::optional<std::string_view> as_string() const;  // String only
    bool is_array() const { return type == KvType::Array; }
};

struct TensorInfo {
    std::string name;
    std::uint32_t type_id = 0;
    const quant::TypeInfo* type = nullptr;  // nullptr: unknown type id
    std::uint32_t n_dims = 0;
    std::uint64_t ne[4] = {1, 1, 1, 1};     // ggml order: ne[0] is contiguous
    std::uint32_t shard = 0;                // 0-based
    std::uint64_t offset = 0;               // relative to the shard's data section
    std::uint64_t file_offset = 0;          // absolute offset inside the shard file
    bool size_known = false;                // false exactly when the type is unknown
    std::uint64_t n_bytes = 0;              // valid iff size_known
    const std::uint8_t* data = nullptr;     // nullptr iff !size_known

    bool unknown_type() const { return type == nullptr; }
    std::uint64_t n_elements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
};

// Data size of a tensor. For an unknown type id this is an error
// ("unsupported: ...") and `out` is untouched.
bool tensor_data_size(const TensorInfo& t, std::uint64_t& out, std::string& error);

struct ShardInfo {
    std::string path;
    std::uint64_t file_size = 0;
    std::uint32_t version = 0;
    std::uint64_t kv_count = 0;
    std::uint64_t tensor_count = 0;
    std::uint64_t alignment = kDefaultAlignment;  // general.alignment or the default
    std::uint64_t data_offset = 0;                // start of the tensor data section
    platform::MappedFile map;
    std::vector<Kv> kvs;                          // this shard's KVs
};

struct OpenOptions {
    // true: given shard 1, find and open all shards (split.count / split.no and
    // the -0000N-of-0000M.gguf name pattern). false: open exactly this one file
    // (used to validate a standalone shard such as the engram shard 2).
    bool resolve_shards = true;
};

class GgufFile {
public:
    // nullptr on failure with `error` set. For split files pass shard 1.
    static std::unique_ptr<GgufFile> open(const std::string& path, std::string& error,
                                          const OpenOptions& opt = OpenOptions());
    ~GgufFile();
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    const std::string& path() const { return path_; }
    const std::vector<ShardInfo>& shards() const { return shards_; }
    // M7.5: drops this process's page-table entries of every shard's mapping (platform::release_mapped_pages); the data stays readable
    // M7.5: release_mapped_pages(), then asks the OS to drop every shard's clean pages from its page cache (platform::evict_file_cache)
    void evict_cache() const { release_mapped_pages(); for (const ShardInfo& s : shards_) platform::evict_file_cache(s.path); }
    // M10.2b: evict_cache() for every shard but `keep` (the shard that holds the engram table stays warm across server restarts)
    void evict_cache_except(std::uint32_t keep) const {
        for (std::size_t i = 0; i < shards_.size(); ++i) {
            if (i == keep) continue;
            platform::release_mapped_pages(shards_[i].map);
            platform::evict_file_cache(shards_[i].path);
        }
    }
    void release_mapped_pages() const { for (const ShardInfo& s : shards_) platform::release_mapped_pages(s.map); }
    // M7.11: drops the pages of one tensor (this process's mapping of them, then the clean page cache) after its bytes were copied somewhere else. Edge pages shared with a
    // neighbouring tensor stay. A hint; nothing is lost, a later access reads the file again.
    void evict_tensor(const TensorInfo& t) const {
        if (!t.data || !t.n_bytes || t.shard >= shards_.size()) return;
        const ShardInfo& s = shards_[t.shard];
        platform::release_mapped_range(s.map, t.data, t.n_bytes);
        platform::evict_file_range(s.path, t.file_offset, t.n_bytes);
    }
    // M7.11: the same for a byte range given by a pointer into one of this file's mappings (a no-op for any other pointer, e.g. a converted host copy).
    void evict_range(const void* p, std::uint64_t n) const {
        const auto* b = static_cast<const std::uint8_t*>(p);
        for (const ShardInfo& s : shards_) {
            const auto* m = static_cast<const std::uint8_t*>(s.map.data);
            if (!m || b < m || b + n > m + s.map.size) continue;
            platform::release_mapped_range(s.map, p, n);
            platform::evict_file_range(s.path, static_cast<std::uint64_t>(b - m), n);
            return;
        }
    }
    // KVs of the first shard (shard 1 carries the model metadata).
    const std::vector<Kv>& kvs() const { return shards_.front().kvs; }
    const Kv* kv(const std::string& key) const;  // nullptr if absent
    // Convenience typed lookups on shard 1's KVs; nullopt if absent or of the wrong type.
    std::optional<std::uint64_t> kv_u64(const std::string& key) const;
    std::optional<std::string_view> kv_string(const std::string& key) const;

    // All shards' tensors: shard order, then file order.
    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    const TensorInfo* find_tensor(const std::string& name) const;

private:
    GgufFile() = default;
    std::string path_;
    std::vector<ShardInfo> shards_;
    std::vector<TensorInfo> tensors_;
    friend struct Opener;
};

// "dir/foo-00001-of-00002.gguf" -> prefix "dir/foo", index 1, total 2.
// Returns false when the name does not follow the split pattern.
bool parse_split_name(const std::string& path, std::string& prefix,
                      std::uint32_t& index, std::uint32_t& total);
std::string make_split_name(const std::string& prefix, std::uint32_t index,
                            std::uint32_t total);

} // namespace maavo::gguf
