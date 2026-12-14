#include "core/pack/kv_codec.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "core/pack/format.h"

namespace maavo::pack {

namespace {
constexpr std::uint64_t kMaxExactDouble = std::uint64_t{1} << 53;

mj::Value float_value(double d, mj::Value* entry) {
    if (std::isfinite(d)) return mj::Value::number(d);
    if (entry) entry->set("encoding", mj::Value::string("special_float"));
    return mj::Value::string(std::isnan(d) ? "nan" : (d > 0 ? "inf" : "-inf"));
}
} // namespace

bool utf8_valid(std::string_view s) {
    std::size_t i = 0;
    const std::size_t n = s.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) { ++i; continue; }
        std::size_t len = 0;
        std::uint32_t cp = 0;
        if (c >= 0xC2 && c <= 0xDF) { len = 2; cp = c & 0x1F; }
        else if (c >= 0xE0 && c <= 0xEF) { len = 3; cp = c & 0x0F; }
        else if (c >= 0xF0 && c <= 0xF4) { len = 4; cp = c & 0x07; }
        else return false;
        if (i + len > n) return false;
        for (std::size_t k = 1; k < len; ++k) {
            const unsigned char cc = static_cast<unsigned char>(s[i + k]);
            if ((cc & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (len == 3 && (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF))) return false;
        if (len == 4 && (cp < 0x10000 || cp > 0x10FFFF)) return false;
        i += len;
    }
    return true;
}

mj::Value exact_u64(std::uint64_t v) {
    if (v <= kMaxExactDouble) return mj::Value::integer(static_cast<long long>(v));
    return mj::Value::string(std::to_string(v));
}
mj::Value exact_i64(std::int64_t v) {
    const std::int64_t lim = static_cast<std::int64_t>(kMaxExactDouble);
    if (v >= -lim && v <= lim) return mj::Value::integer(v);
    return mj::Value::string(std::to_string(v));
}

bool kv_uses_region(const gguf::Kv& kv) {
    if (kv.type == gguf::KvType::String) return !utf8_valid(kv.s);
    if (kv.type != gguf::KvType::Array) return false;
    if (kv.arr.count > kInlineArrayMax) return true;
    if (kv.arr.is_string())
        for (std::uint64_t i = 0; i < kv.arr.count; ++i)
            if (!utf8_valid(kv.arr.string_at(i))) return true;
    return false;
}

bool kv_region_spec(const gguf::Kv& kv, KvRegionSpec& out, std::string& error) {
    if (kv.type == gguf::KvType::String) {
        out.dtype = "bytes";
        out.count = out.bytes = kv.s.size();
        return true;
    }
    out.count = kv.arr.count;
    if (kv.arr.is_string()) {
        out.dtype = "string_u32len";
        std::uint64_t total = 0;
        for (std::uint64_t i = 0; i < kv.arr.count; ++i) {
            const std::uint64_t len = kv.arr.string_at(i).size();
            if (len > std::numeric_limits<std::uint32_t>::max()) {
                error = "KV '" + kv.key + "': array string element " + std::to_string(i) +
                        " is longer than 4 GiB";
                return false;
            }
            total += 4 + len;
        }
        out.bytes = total;
    } else {
        out.dtype = gguf::kv_type_name(kv.arr.elem_type);
        out.bytes = kv.arr.data_bytes;
    }
    return true;
}

bool kv_region_stream(const gguf::Kv& kv, const ByteSink& sink, std::string& error) {
    if (kv.type == gguf::KvType::String) return sink(kv.s.data(), kv.s.size());
    if (!kv.arr.is_string()) return kv.arr.data_bytes == 0 || sink(kv.arr.data, static_cast<std::size_t>(kv.arr.data_bytes));
    std::vector<char> buf;
    buf.reserve(1 << 20);
    for (std::uint64_t i = 0; i < kv.arr.count; ++i) {
        const std::string_view s = kv.arr.string_at(i);
        if (s.size() > std::numeric_limits<std::uint32_t>::max()) {
            error = "KV '" + kv.key + "': string element too long";
            return false;
        }
        const std::uint32_t len = static_cast<std::uint32_t>(s.size());
        char lb[4];
        std::memcpy(lb, &len, 4);
        buf.insert(buf.end(), lb, lb + 4);
        buf.insert(buf.end(), s.begin(), s.end());
        if (buf.size() >= (1u << 20)) {
            if (!sink(buf.data(), buf.size())) return false;
            buf.clear();
        }
    }
    return buf.empty() || sink(buf.data(), buf.size());
}

mj::Value kv_to_json(const gguf::Kv& kv, const KvRegionSpec* region, std::uint64_t region_offset) {
    using gguf::KvType;
    mj::Value e = mj::Value::object();
    e.set("type", mj::Value::string(gguf::kv_type_name(kv.type)));
    auto region_json = [&]() {
        mj::Value r = mj::Value::object();
        r.set("offset", exact_u64(region_offset));
        r.set("bytes", exact_u64(region->bytes));
        r.set("dtype", mj::Value::string(region->dtype));
        r.set("count", exact_u64(region->count));
        return r;
    };
    switch (kv.type) {
        case KvType::U8: case KvType::U16: case KvType::U32: case KvType::U64:
            e.set("value", exact_u64(kv.u));
            if (!e["value"].is_number()) e.set("encoding", mj::Value::string("decimal_string"));
            break;
        case KvType::I8: case KvType::I16: case KvType::I32: case KvType::I64:
            e.set("value", exact_i64(kv.i));
            if (!e["value"].is_number()) e.set("encoding", mj::Value::string("decimal_string"));
            break;
        case KvType::F32: case KvType::F64:
            e.set("value", float_value(kv.f, &e));
            break;
        case KvType::Bool:
            e.set("value", mj::Value::boolean(kv.u != 0));
            break;
        case KvType::String:
            if (region) e.set("region", region_json());
            else e.set("value", mj::Value::string(std::string(kv.s)));
            break;
        case KvType::Array: {
            e.set("elem_type", mj::Value::string(gguf::kv_type_name(kv.arr.elem_type)));
            e.set("count", exact_u64(kv.arr.count));
            if (region) {
                e.set("region", region_json());
                break;
            }
            mj::Value vals = mj::Value::array();
            bool decimal_strings = false;
            for (std::uint64_t i = 0; i < kv.arr.count; ++i) {
                switch (kv.arr.elem_type) {
                    case KvType::String:
                        vals.push_back(mj::Value::string(std::string(kv.arr.string_at(i))));
                        break;
                    case KvType::Bool:
                        vals.push_back(mj::Value::boolean(kv.arr.u64_at(i) != 0));
                        break;
                    case KvType::F32: case KvType::F64: {
                        mj::Value tmp = mj::Value::object();
                        mj::Value v = float_value(kv.arr.f64_at(i), &tmp);
                        if (tmp.has_key("encoding")) decimal_strings = true;  // special_float marker
                        vals.push_back(std::move(v));
                        break;
                    }
                    case KvType::U8: case KvType::U16: case KvType::U32: case KvType::U64: {
                        mj::Value v = exact_u64(kv.arr.u64_at(i));
                        if (!v.is_number()) decimal_strings = true;
                        vals.push_back(std::move(v));
                        break;
                    }
                    default: {
                        mj::Value v = exact_i64(kv.arr.i64_at(i));
                        if (!v.is_number()) decimal_strings = true;
                        vals.push_back(std::move(v));
                        break;
                    }
                }
            }
            if (decimal_strings) e.set("encoding", mj::Value::string("mixed_exact_strings"));
            e.set("values", std::move(vals));
            break;
        }
    }
    return e;
}

} // namespace maavo::pack
