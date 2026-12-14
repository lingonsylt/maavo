#pragma once
// Encoding of GGUF KV pairs into the pack header (JSON) and, for long arrays
// and non-UTF-8 strings, into separate data regions.
//
// JSON entry of a KV (object keyed by the KV name):
//   scalar : {"type":"u32","value":123}
//            u64/i64 beyond +-2^53 and non-finite floats are stored as strings
//            with "encoding":"decimal_string" / "encoding":"special_float".
//   string : {"type":"string","value":"..."}   (valid UTF-8, inline)
//            {"type":"string","region":{offset,bytes,dtype:"bytes",count}} otherwise
//   array  : {"type":"array","elem_type":"u32","count":N,"values":[...]}   (N <= 256)
//            {"type":"array","elem_type":"string","count":N,"region":{offset,bytes,dtype,count}}
// Region payloads: numeric arrays are the raw little-endian elements (dtype =
// element type name); string arrays are N records of {u32 length, bytes}
// (dtype "string_u32len"). Offsets in "region" are relative to the pack's data
// start, like every other offset in the header.
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

#include "core/gguf/gguf.h"
#include "core/json.h"

namespace maavo::pack {

bool utf8_valid(std::string_view s);

// true when this KV's payload goes to a data region instead of the JSON.
bool kv_uses_region(const gguf::Kv& kv);

struct KvRegionSpec {
    std::string dtype;
    std::uint64_t count = 0;   // elements (bytes for dtype "bytes")
    std::uint64_t bytes = 0;
};
// Only for kv_uses_region(kv). Fails for strings longer than 4 GiB - 1.
bool kv_region_spec(const gguf::Kv& kv, KvRegionSpec& out, std::string& error);

using ByteSink = std::function<bool(const void*, std::size_t)>;
// Streams the region payload of `kv` (exactly spec.bytes bytes) to the sink;
// false if the sink refuses (error then comes from the caller's sink).
bool kv_region_stream(const gguf::Kv& kv, const ByteSink& sink, std::string& error);

// JSON entry for the KV. `region` and `region_offset` are used only when
// kv_uses_region(kv).
mj::Value kv_to_json(const gguf::Kv& kv, const KvRegionSpec* region,
                     std::uint64_t region_offset);

// Exact integer as JSON: a number up to 2^53, a decimal string beyond.
mj::Value exact_u64(std::uint64_t v);
mj::Value exact_i64(std::int64_t v);

} // namespace maavo::pack
