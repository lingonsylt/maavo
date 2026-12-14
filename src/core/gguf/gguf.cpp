#include "core/gguf/gguf.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <unordered_set>

static_assert(std::endian::native == std::endian::little,
              "the GGUF and pack readers assume a little-endian host");

namespace maavo::gguf {

// ---------------------------------------------------------------- KV types

const char* kv_type_name(KvType t) {
    switch (t) {
        case KvType::U8: return "u8";
        case KvType::I8: return "i8";
        case KvType::U16: return "u16";
        case KvType::I16: return "i16";
        case KvType::U32: return "u32";
        case KvType::I32: return "i32";
        case KvType::F32: return "f32";
        case KvType::Bool: return "bool";
        case KvType::String: return "string";
        case KvType::Array: return "array";
        case KvType::U64: return "u64";
        case KvType::I64: return "i64";
        case KvType::F64: return "f64";
    }
    return "?";
}

std::uint32_t kv_scalar_size(KvType t) {
    switch (t) {
        case KvType::U8: case KvType::I8: case KvType::Bool: return 1;
        case KvType::U16: case KvType::I16: return 2;
        case KvType::U32: case KvType::I32: case KvType::F32: return 4;
        case KvType::U64: case KvType::I64: case KvType::F64: return 8;
        default: return 0;
    }
}

namespace {

bool is_integer_type(KvType t) {
    switch (t) {
        case KvType::U8: case KvType::I8: case KvType::U16: case KvType::I16:
        case KvType::U32: case KvType::I32: case KvType::U64: case KvType::I64:
            return true;
        default: return false;
    }
}
bool is_unsigned_type(KvType t) {
    return t == KvType::U8 || t == KvType::U16 || t == KvType::U32 || t == KvType::U64;
}

template <typename T>
T load_le(const std::uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));
    return v;
}

std::uint64_t align_up(std::uint64_t v, std::uint64_t a) { return (v + a - 1) / a * a; }

} // namespace

// ---------------------------------------------------------------- ArrayView

std::uint64_t ArrayView::u64_at(std::uint64_t i) const {
    if (i >= count) throw std::out_of_range("gguf array index out of range");
    switch (elem_type) {
        case KvType::U8: return load_le<std::uint8_t>(data + i);
        case KvType::U16: return load_le<std::uint16_t>(data + i * 2);
        case KvType::U32: return load_le<std::uint32_t>(data + i * 4);
        case KvType::U64: return load_le<std::uint64_t>(data + i * 8);
        case KvType::Bool: return load_le<std::uint8_t>(data + i);
        default: throw std::logic_error("u64_at: array element type is not unsigned");
    }
}

std::int64_t ArrayView::i64_at(std::uint64_t i) const {
    if (i >= count) throw std::out_of_range("gguf array index out of range");
    switch (elem_type) {
        case KvType::I8: return load_le<std::int8_t>(data + i);
        case KvType::I16: return load_le<std::int16_t>(data + i * 2);
        case KvType::I32: return load_le<std::int32_t>(data + i * 4);
        case KvType::I64: return load_le<std::int64_t>(data + i * 8);
        case KvType::U8: case KvType::U16: case KvType::U32: case KvType::U64: {
            const std::uint64_t u = u64_at(i);
            if (u > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
                throw std::range_error("i64_at: unsigned element does not fit in int64");
            return static_cast<std::int64_t>(u);
        }
        default: throw std::logic_error("i64_at: array element type is not an integer");
    }
}

double ArrayView::f64_at(std::uint64_t i) const {
    if (i >= count) throw std::out_of_range("gguf array index out of range");
    switch (elem_type) {
        case KvType::F32: return load_le<float>(data + i * 4);
        case KvType::F64: return load_le<double>(data + i * 8);
        default:
            if (is_unsigned_type(elem_type)) return static_cast<double>(u64_at(i));
            return static_cast<double>(i64_at(i));
    }
}

std::string_view ArrayView::string_at(std::uint64_t i) const {
    if (!is_string()) throw std::logic_error("string_at: array element type is not string");
    if (i >= count) throw std::out_of_range("gguf array index out of range");
    if (str_offsets_.empty() && count > 0) {
        str_offsets_.reserve(static_cast<std::size_t>(count));
        std::uint64_t pos = 0;
        for (std::uint64_t k = 0; k < count; ++k) {
            str_offsets_.push_back(pos);
            pos += 8 + load_le<std::uint64_t>(data + pos);  // validated at open
        }
    }
    const std::uint64_t pos = str_offsets_[static_cast<std::size_t>(i)];
    const std::uint64_t len = load_le<std::uint64_t>(data + pos);
    return std::string_view(reinterpret_cast<const char*>(data + pos + 8),
                            static_cast<std::size_t>(len));
}

// ---------------------------------------------------------------- Kv access

std::optional<std::uint64_t> Kv::as_u64() const {
    if (type == KvType::Bool) return std::nullopt;
    if (is_unsigned_type(type)) return u;
    if (is_integer_type(type)) {
        if (i < 0) return std::nullopt;
        return static_cast<std::uint64_t>(i);
    }
    return std::nullopt;
}
std::optional<std::int64_t> Kv::as_i64() const {
    if (type == KvType::Bool) return std::nullopt;
    if (is_unsigned_type(type)) {
        if (u > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
            return std::nullopt;
        return static_cast<std::int64_t>(u);
    }
    if (is_integer_type(type)) return i;
    return std::nullopt;
}
std::optional<double> Kv::as_f64() const {
    if (type == KvType::F32 || type == KvType::F64) return f;
    if (type == KvType::Bool) return std::nullopt;
    if (is_unsigned_type(type)) return static_cast<double>(u);
    if (is_integer_type(type)) return static_cast<double>(i);
    return std::nullopt;
}
std::optional<bool> Kv::as_bool() const {
    if (type == KvType::Bool) return u != 0;
    return std::nullopt;
}
std::optional<std::string_view> Kv::as_string() const {
    if (type == KvType::String) return s;
    return std::nullopt;
}

bool tensor_data_size(const TensorInfo& t, std::uint64_t& out, std::string& error) {
    if (!t.size_known) {
        error = "unsupported: tensor '" + t.name + "' has ggml type id " +
                std::to_string(t.type_id) +
                " which is not in the type table; its data size is unknown and is never guessed";
        return false;
    }
    out = t.n_bytes;
    return true;
}

// ---------------------------------------------------------------- split names

bool parse_split_name(const std::string& path, std::string& prefix,
                      std::uint32_t& index, std::uint32_t& total) {
    // "<prefix>-NNNNN-of-MMMMM.gguf" : 5 digits each.
    static const char kExt[] = ".gguf";
    const std::size_t ext_len = sizeof(kExt) - 1;
    const std::size_t tail_len = 1 + 5 + 4 + 5 + ext_len;  // -NNNNN-of-MMMMM.gguf
    if (path.size() <= tail_len) return false;
    const std::size_t t = path.size() - tail_len;
    if (path.compare(path.size() - ext_len, ext_len, kExt) != 0) return false;
    if (path[t] != '-' || path.compare(t + 6, 4, "-of-") != 0) return false;
    auto digits5 = [&](std::size_t at, std::uint32_t& v) {
        v = 0;
        for (std::size_t k = 0; k < 5; ++k) {
            const char c = path[at + k];
            if (c < '0' || c > '9') return false;
            v = v * 10 + static_cast<std::uint32_t>(c - '0');
        }
        return true;
    };
    std::uint32_t a = 0, b = 0;
    if (!digits5(t + 1, a) || !digits5(t + 10, b)) return false;
    prefix = path.substr(0, t);
    index = a;
    total = b;
    return true;
}

std::string make_split_name(const std::string& prefix, std::uint32_t index,
                            std::uint32_t total) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "-%05u-of-%05u.gguf", index, total);
    return prefix + buf;
}

// ---------------------------------------------------------------- parsing

namespace {

struct ParseError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Cursor {
    const std::uint8_t* base;
    std::uint64_t size;
    std::uint64_t pos = 0;
    const std::string* where;  // shard path for messages

    [[noreturn]] void fail(const std::string& msg) const {
        throw ParseError(*where + ": " + msg + " (at byte " + std::to_string(pos) + ")");
    }
    void need(std::uint64_t n, const char* what) const {
        if (n > size || pos > size - n)
            fail(std::string("truncated file: need ") + std::to_string(n) + " bytes for " + what +
                 ", " + std::to_string(size - std::min(pos, size)) + " remain");
    }
    template <typename T>
    T get(const char* what) {
        need(sizeof(T), what);
        const T v = load_le<T>(base + pos);
        pos += sizeof(T);
        return v;
    }
    // GGUF string: u64 length + bytes. Returns (offset of bytes, length).
    std::pair<std::uint64_t, std::uint64_t> get_string(const char* what) {
        const std::uint64_t len = get<std::uint64_t>(what);
        need(len, what);
        const std::uint64_t at = pos;
        pos += len;
        return {at, len};
    }
};

constexpr std::uint64_t kMaxCount = std::uint64_t{1} << 28;  // sanity cap on KV/tensor/array counts
constexpr std::uint32_t kMaxDims = 4;                        // GGML_MAX_DIMS

void parse_array_kv(Cursor& c, Kv& kv) {
    const std::uint32_t et = c.get<std::uint32_t>("array element type");
    if (et > 12 || et == static_cast<std::uint32_t>(KvType::Array))
        c.fail(et == 9 ? "KV '" + kv.key + "': nested arrays are not supported"
                       : "KV '" + kv.key + "': invalid array element type id " + std::to_string(et));
    const std::uint64_t count = c.get<std::uint64_t>("array length");
    if (count > kMaxCount)
        c.fail("KV '" + kv.key + "': implausible array length " + std::to_string(count));
    kv.arr.elem_type = static_cast<KvType>(et);
    kv.arr.count = count;
    kv.arr.data = c.base + c.pos;
    const std::uint32_t es = kv_scalar_size(kv.arr.elem_type);
    if (es != 0) {
        const std::uint64_t bytes = count * es;  // count <= 2^28, es <= 8: no overflow
        c.need(bytes, "array elements");
        c.pos += bytes;
        kv.arr.data_bytes = bytes;
    } else {  // string elements: walk the length prefixes (cheap, validates bounds)
        const std::uint64_t start = c.pos;
        for (std::uint64_t k = 0; k < count; ++k) c.get_string("array string element");
        kv.arr.data_bytes = c.pos - start;
    }
}

void parse_kv(Cursor& c, Kv& kv) {
    const auto key = c.get_string("KV key");
    if (key.second == 0 || key.second > 65535) c.fail("KV key has invalid length " + std::to_string(key.second));
    kv.key.assign(reinterpret_cast<const char*>(c.base + key.first), static_cast<std::size_t>(key.second));
    const std::uint32_t tid = c.get<std::uint32_t>("KV type");
    if (tid > 12) c.fail("KV '" + kv.key + "': invalid value type id " + std::to_string(tid));
    kv.type = static_cast<KvType>(tid);
    switch (kv.type) {
        case KvType::U8: kv.u = c.get<std::uint8_t>("u8"); break;
        case KvType::I8: kv.i = c.get<std::int8_t>("i8"); break;
        case KvType::U16: kv.u = c.get<std::uint16_t>("u16"); break;
        case KvType::I16: kv.i = c.get<std::int16_t>("i16"); break;
        case KvType::U32: kv.u = c.get<std::uint32_t>("u32"); break;
        case KvType::I32: kv.i = c.get<std::int32_t>("i32"); break;
        case KvType::U64: kv.u = c.get<std::uint64_t>("u64"); break;
        case KvType::I64: kv.i = c.get<std::int64_t>("i64"); break;
        case KvType::F32: kv.f = c.get<float>("f32"); break;
        case KvType::F64: kv.f = c.get<double>("f64"); break;
        case KvType::Bool: {
            const std::uint8_t b = c.get<std::uint8_t>("bool");
            if (b > 1) c.fail("KV '" + kv.key + "': bool value " + std::to_string(b) + " is neither 0 nor 1");
            kv.u = b;
            break;
        }
        case KvType::String: {
            const auto s = c.get_string("string value");
            kv.s = std::string_view(reinterpret_cast<const char*>(c.base + s.first),
                                    static_cast<std::size_t>(s.second));
            break;
        }
        case KvType::Array: parse_array_kv(c, kv); break;
    }
}

} // namespace

struct Opener {
    // Parses one shard file. Returns false and sets error on any violation.
    static bool parse_shard(const std::string& path, std::uint32_t shard_index,
                            ShardInfo& si, std::vector<TensorInfo>& tensors,
                            std::string& error) {
        platform::MapResult mr = platform::map_file_readonly(path);
        if (!mr.ok) {
            error = mr.error;
            return false;
        }
        si.path = path;
        si.map = mr.file;
        si.file_size = mr.file.size;
        const std::uint8_t* base = static_cast<const std::uint8_t*>(mr.file.data);
        try {
            Cursor c{base, si.file_size, 0, &si.path};
            if (si.file_size < 4 || std::memcmp(base, "GGUF", 4) != 0)
                c.fail("not a GGUF file (bad magic)");
            c.pos = 4;
            si.version = c.get<std::uint32_t>("version");
            if (si.version != kGgufVersion)
                c.fail("unsupported GGUF version " + std::to_string(si.version) +
                       " (only version 3 is supported)");
            si.tensor_count = c.get<std::uint64_t>("tensor count");
            si.kv_count = c.get<std::uint64_t>("KV count");
            if (si.tensor_count > kMaxCount || si.kv_count > kMaxCount)
                c.fail("implausible counts: tensors=" + std::to_string(si.tensor_count) +
                       " kvs=" + std::to_string(si.kv_count));
            if (si.kv_count * 12 > si.file_size || si.tensor_count * 24 > si.file_size)
                c.fail("counts exceed what the file size can hold");

            std::unordered_set<std::string> seen;
            si.kvs.reserve(static_cast<std::size_t>(si.kv_count));
            for (std::uint64_t k = 0; k < si.kv_count; ++k) {
                Kv kv;
                kv.shard = shard_index;
                parse_kv(c, kv);
                if (!seen.insert(kv.key).second) c.fail("duplicate KV key '" + kv.key + "'");
                si.kvs.push_back(std::move(kv));
            }

            si.alignment = kDefaultAlignment;
            for (const Kv& kv : si.kvs) {
                if (kv.key != "general.alignment") continue;
                const auto a = kv.as_u64();
                if (!a || *a == 0 || (*a & (*a - 1)) != 0)
                    c.fail("general.alignment must be a nonzero power of two integer");
                si.alignment = *a;
            }

            struct Raw {
                std::string name;
                std::uint32_t type_id, n_dims;
                std::uint64_t ne[4], offset;
            };
            std::vector<Raw> raws;
            raws.reserve(static_cast<std::size_t>(si.tensor_count));
            for (std::uint64_t t = 0; t < si.tensor_count; ++t) {
                Raw r{};
                const auto nm = c.get_string("tensor name");
                if (nm.second == 0 || nm.second > 65535)
                    c.fail("tensor " + std::to_string(t) + " has invalid name length");
                r.name.assign(reinterpret_cast<const char*>(base + nm.first), static_cast<std::size_t>(nm.second));
                r.n_dims = c.get<std::uint32_t>("tensor n_dims");
                if (r.n_dims == 0 || r.n_dims > kMaxDims)
                    c.fail("tensor '" + r.name + "': n_dims " + std::to_string(r.n_dims) +
                           " is outside 1.." + std::to_string(kMaxDims));
                for (int d = 0; d < 4; ++d) r.ne[d] = 1;
                for (std::uint32_t d = 0; d < r.n_dims; ++d) {
                    r.ne[d] = c.get<std::uint64_t>("tensor dim");
                    if (r.ne[d] == 0) c.fail("tensor '" + r.name + "': zero-sized dimension");
                }
                r.type_id = c.get<std::uint32_t>("tensor type");
                r.offset = c.get<std::uint64_t>("tensor offset");
                raws.push_back(std::move(r));
            }
            si.data_offset = align_up(c.pos, si.alignment);
            if (si.data_offset > si.file_size)
                c.fail("tensor data section starts at " + std::to_string(si.data_offset) +
                       " beyond the file size " + std::to_string(si.file_size));
            const std::uint64_t data_size = si.file_size - si.data_offset;

            std::unordered_set<std::string> names;
            for (Raw& r : raws) {
                if (!names.insert(r.name).second)
                    c.fail("duplicate tensor name '" + r.name + "'");
                TensorInfo t;
                t.name = std::move(r.name);
                t.type_id = r.type_id;
                t.type = quant::type_info(r.type_id);
                t.n_dims = r.n_dims;
                for (int d = 0; d < 4; ++d) t.ne[d] = r.ne[d];
                t.shard = shard_index;
                t.offset = r.offset;
                if (r.offset % si.alignment != 0)
                    c.fail("tensor '" + t.name + "': offset " + std::to_string(r.offset) +
                           " is not a multiple of the alignment " + std::to_string(si.alignment));
                if (r.offset > data_size)
                    c.fail("tensor '" + t.name + "': offset " + std::to_string(r.offset) +
                           " is beyond the data section (" + std::to_string(data_size) + " bytes)");
                t.file_offset = si.data_offset + r.offset;
                if (t.type) {
                    std::string e;
                    if (!quant::tensor_bytes(t.type_id, t.ne, t.n_bytes, e))
                        c.fail("tensor '" + t.name + "': " + e);
                    if (t.n_bytes > data_size - r.offset)
                        c.fail("tensor '" + t.name + "': " + std::to_string(t.n_bytes) +
                               " bytes at offset " + std::to_string(r.offset) +
                               " run past the end of the file (data section is " +
                               std::to_string(data_size) + " bytes)");
                    t.size_known = true;
                    t.data = base + t.file_offset;
                }
                tensors.push_back(std::move(t));
            }

            // Known-size tensors of this shard must not overlap each other.
            std::vector<const TensorInfo*> by_off;
            const std::size_t first = tensors.size() - raws.size();
            for (std::size_t k = first; k < tensors.size(); ++k)
                if (tensors[k].size_known) by_off.push_back(&tensors[k]);
            std::sort(by_off.begin(), by_off.end(),
                      [](const TensorInfo* a, const TensorInfo* b) { return a->offset < b->offset; });
            for (std::size_t k = 1; k < by_off.size(); ++k)
                if (by_off[k - 1]->offset + by_off[k - 1]->n_bytes > by_off[k]->offset)
                    c.fail("tensors '" + by_off[k - 1]->name + "' and '" + by_off[k]->name + "' overlap");
        } catch (const ParseError& e) {
            error = e.what();
            return false;
        }
        return true;
    }

    static std::unique_ptr<GgufFile> open(const std::string& path, std::string& error,
                                          const OpenOptions& opt) {
        std::unique_ptr<GgufFile> f(new GgufFile());
        f->path_ = path;
        // Shards are held in a vector that is never resized after the loop below,
        // so the data pointers stay valid. Reserve first.
        std::uint32_t total = 1;
        std::string prefix;
        std::uint32_t idx_in_name = 0, total_in_name = 0;
        const bool named_split = parse_split_name(path, prefix, idx_in_name, total_in_name);

        f->shards_.reserve(1);
        f->shards_.emplace_back();
        if (!parse_shard(path, 0, f->shards_[0], f->tensors_, error)) return nullptr;

        if (opt.resolve_shards) {
            const Kv* kc = nullptr;
            const Kv* kn = nullptr;
            for (const Kv& kv : f->shards_[0].kvs) {
                if (kv.key == "split.count") kc = &kv;
                else if (kv.key == "split.no") kn = &kv;
            }
            std::optional<std::uint64_t> split_count, split_no;
            if (kc) {
                split_count = kc->as_u64();
                if (!split_count) { error = path + ": KV split.count is not an unsigned integer"; return nullptr; }
            }
            if (kn) {
                split_no = kn->as_u64();
                if (!split_no) { error = path + ": KV split.no is not an unsigned integer"; return nullptr; }
            }
            if (named_split) {
                if (idx_in_name != 1) {
                    error = path + ": this is shard " + std::to_string(idx_in_name) +
                            " of " + std::to_string(total_in_name) +
                            "; open shard 1 (" + make_split_name(prefix, 1, total_in_name) + ")";
                    return nullptr;
                }
                if (!split_count) {
                    error = path + ": file name says split " + std::to_string(total_in_name) +
                            " shards but KV split.count is missing";
                    return nullptr;
                }
                if (*split_count != total_in_name) {
                    error = path + ": file name says " + std::to_string(total_in_name) +
                            " shards but split.count = " + std::to_string(*split_count);
                    return nullptr;
                }
                if (!split_no || *split_no != 0) {
                    error = path + ": shard 1 must carry split.no = 0 (0-based); found " +
                            (split_no ? std::to_string(*split_no) : std::string("no split.no KV"));
                    return nullptr;
                }
                total = total_in_name;
            } else if (split_count && *split_count > 1) {
                error = path + ": KV split.count = " + std::to_string(*split_count) +
                        " but the file name does not follow the -NNNNN-of-MMMMM.gguf pattern";
                return nullptr;
            }
        }
        if (total > 1) {
            f->shards_.reserve(total);  // already holds shard 0; moves keep map handles
            for (std::uint32_t s = 2; s <= total; ++s) {
                const std::string sp = make_split_name(prefix, s, total);
                f->shards_.emplace_back();
                if (!platform::path_exists(sp)) {
                    error = path + ": split shard " + std::to_string(s) + " of " +
                            std::to_string(total) + " is missing: " + sp;
                    return nullptr;
                }
                if (!parse_shard(sp, s - 1, f->shards_.back(), f->tensors_, error)) return nullptr;
                ShardInfo& si = f->shards_.back();
                std::optional<std::uint64_t> sc, sn;
                for (const Kv& kv : si.kvs) {
                    if (kv.key == "split.count") sc = kv.as_u64();
                    else if (kv.key == "split.no") sn = kv.as_u64();
                }
                if (!sc || *sc != total || !sn || *sn != s - 1) {
                    error = sp + ": split metadata mismatch (expected split.count=" +
                            std::to_string(total) + ", split.no=" + std::to_string(s - 1) +
                            "; found split.count=" + (sc ? std::to_string(*sc) : "none") +
                            ", split.no=" + (sn ? std::to_string(*sn) : "none") + ")";
                    return nullptr;
                }
            }
            // tensor name uniqueness across shards
            std::unordered_set<std::string> names;
            for (const TensorInfo& t : f->tensors_)
                if (!names.insert(t.name).second) {
                    error = path + ": tensor '" + t.name + "' appears in more than one shard";
                    return nullptr;
                }
            if (const Kv* k = f->kv("split.tensors.count")) {
                const auto n = k->as_u64();
                if (!n || *n != f->tensors_.size()) {
                    error = path + ": split.tensors.count = " +
                            (n ? std::to_string(*n) : std::string("(not an integer)")) +
                            " but the shards hold " + std::to_string(f->tensors_.size()) + " tensors";
                    return nullptr;
                }
            }
        }
        return f;
    }
};

std::unique_ptr<GgufFile> GgufFile::open(const std::string& path, std::string& error,
                                         const OpenOptions& opt) {
    error.clear();
    std::unique_ptr<GgufFile> f;
    try {
        f = Opener::open(path, error, opt);
    } catch (const std::exception& e) {
        error = path + ": internal error while reading: " + e.what();
        f.reset();
    }
    return f;
}

GgufFile::~GgufFile() {
    for (ShardInfo& s : shards_) platform::unmap_file(s.map);
}

const Kv* GgufFile::kv(const std::string& key) const {
    for (const Kv& k : shards_.front().kvs)
        if (k.key == key) return &k;
    return nullptr;
}
std::optional<std::uint64_t> GgufFile::kv_u64(const std::string& key) const {
    const Kv* k = kv(key);
    return k ? k->as_u64() : std::nullopt;
}
std::optional<std::string_view> GgufFile::kv_string(const std::string& key) const {
    const Kv* k = kv(key);
    return k ? k->as_string() : std::nullopt;
}
const TensorInfo* GgufFile::find_tensor(const std::string& name) const {
    for (const TensorInfo& t : tensors_)
        if (t.name == name) return &t;
    return nullptr;
}

} // namespace maavo::gguf
