#pragma once
// Test helper: writes small synthetic GGUF v3 files (single or multi-shard)
// with typed KVs and tensors of any ggml type, shaped like the real model's but
// tiny. Also used to craft deliberately broken files.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "core/gguf/gguf.h"
#include "core/quant/types.h"
#include "test_framework.h"

namespace maavo_tests {

namespace fs = std::filesystem;

// Unwraps an optional by value (CHECK_EQ binds references, so .value() on a
// temporary optional would dangle).
template <typename T>
T need(std::optional<T> o) {
    if (!o) throw mft::CheckFailure("expected a value, got an empty optional");
    return *o;
}

// RAII scratch directory under the OS temp dir.
struct TempDir {
    std::string path;
    TempDir() {
        static int counter = 0;
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = (fs::temp_directory_path() / ("maavo_test_" + std::to_string(stamp) + "_" +
                                              std::to_string(counter++))).string();
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    std::string file(const std::string& name) const { return (fs::path(path) / name).string(); }
};

inline std::vector<std::uint8_t> read_all(const std::string& p) {
    std::FILE* f = std::fopen(p.c_str(), "rb");
    std::vector<std::uint8_t> v;
    if (!f) return v;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    v.resize(static_cast<std::size_t>(n));
    if (n > 0 && std::fread(v.data(), 1, v.size(), f) != v.size()) v.clear();
    std::fclose(f);
    return v;
}
inline bool write_all(const std::string& p, const std::vector<std::uint8_t>& v) {
    std::FILE* f = std::fopen(p.c_str(), "wb");
    if (!f) return false;
    const bool ok = v.empty() || std::fwrite(v.data(), 1, v.size(), f) == v.size();
    std::fclose(f);
    return ok;
}

class SynthGguf {
public:
    struct Options {
        std::uint32_t version = 3;
        bool write_alignment_kv = false;   // emit general.alignment in every shard
        std::uint64_t alignment = 32;
        bool split_kvs = true;             // emit split.count / split.no / split.tensors.count
    };
    Options opt;

    // ---- KVs (all go to shard 1)
    void kv_u8(const std::string& k, std::uint8_t v) { scalar(k, 0, &v, 1); }
    void kv_i8(const std::string& k, std::int8_t v) { scalar(k, 1, &v, 1); }
    void kv_u16(const std::string& k, std::uint16_t v) { scalar(k, 2, &v, 2); }
    void kv_i16(const std::string& k, std::int16_t v) { scalar(k, 3, &v, 2); }
    void kv_u32(const std::string& k, std::uint32_t v) { scalar(k, 4, &v, 4); }
    void kv_i32(const std::string& k, std::int32_t v) { scalar(k, 5, &v, 4); }
    void kv_f32(const std::string& k, float v) { scalar(k, 6, &v, 4); }
    void kv_bool(const std::string& k, bool v) { const std::uint8_t b = v; scalar(k, 7, &b, 1); }
    void kv_u64(const std::string& k, std::uint64_t v) { scalar(k, 10, &v, 8); }
    void kv_i64(const std::string& k, std::int64_t v) { scalar(k, 11, &v, 8); }
    void kv_f64(const std::string& k, double v) { scalar(k, 12, &v, 8); }
    void kv_str(const std::string& k, const std::string& v) {
        std::vector<std::uint8_t> b;
        put_str(b, v);
        kvs_.push_back({k, 8, std::move(b)});
    }
    template <typename T>
    void kv_arr(const std::string& k, std::uint32_t elem_type, const std::vector<T>& vals) {
        std::vector<std::uint8_t> b;
        put<std::uint32_t>(b, elem_type);
        put<std::uint64_t>(b, vals.size());
        for (const T& v : vals) put<T>(b, v);
        kvs_.push_back({k, 9, std::move(b)});
    }
    void kv_arr_bool(const std::string& k, const std::vector<bool>& vals) {
        std::vector<std::uint8_t> b;
        put<std::uint32_t>(b, 7);
        put<std::uint64_t>(b, vals.size());
        for (bool v : vals) b.push_back(v ? 1 : 0);
        kvs_.push_back({k, 9, std::move(b)});
    }
    void kv_arr_str(const std::string& k, const std::vector<std::string>& vals) {
        std::vector<std::uint8_t> b;
        put<std::uint32_t>(b, 8);
        put<std::uint64_t>(b, vals.size());
        for (const std::string& v : vals) put_str(b, v);
        kvs_.push_back({k, 9, std::move(b)});
    }
    // raw KV with arbitrary type id (for malformed-file tests)
    void kv_raw(const std::string& k, std::uint32_t type, std::vector<std::uint8_t> payload) {
        kvs_.push_back({k, type, std::move(payload)});
    }

    // ---- tensors. Data is deterministic pseudo-random bytes (seeded by the name)
    // unless given. `shard` is 0-based.
    struct Tensor {
        std::string name;
        std::uint32_t type_id = 0;
        std::vector<std::uint64_t> dims;
        std::vector<std::uint8_t> data;
        std::uint32_t shard = 0;
        bool override_offset = false;   // for broken-file tests
        std::uint64_t offset = 0;
    };
    Tensor& add_tensor(const std::string& name, std::uint32_t type_id,
                       std::vector<std::uint64_t> dims, std::uint32_t shard = 0) {
        Tensor t;
        t.name = name;
        t.type_id = type_id;
        t.dims = std::move(dims);
        t.shard = shard;
        std::uint64_t ne[4] = {1, 1, 1, 1};
        for (std::size_t i = 0; i < t.dims.size(); ++i) ne[i] = t.dims[i];
        std::uint64_t n = 0;
        std::string err;
        if (!maavo::quant::tensor_bytes(type_id, ne, n, err)) n = 0;
        t.data = pseudo_random(name, static_cast<std::size_t>(n));
        tensors_.push_back(std::move(t));
        return tensors_.back();
    }
    // A tensor of an arbitrary (possibly unknown) type with an explicit size.
    Tensor& add_raw_tensor(const std::string& name, std::uint32_t type_id,
                           std::vector<std::uint64_t> dims, std::size_t bytes, std::uint32_t shard = 0) {
        Tensor t;
        t.name = name;
        t.type_id = type_id;
        t.dims = std::move(dims);
        t.shard = shard;
        t.data = pseudo_random(name, bytes);
        tensors_.push_back(std::move(t));
        return tensors_.back();
    }
    std::vector<Tensor>& tensors() { return tensors_; }

    static std::vector<std::uint8_t> pseudo_random(const std::string& seed, std::size_t n) {
        std::uint64_t s = 1469598103934665603ull;
        for (char c : seed) s = (s ^ static_cast<std::uint8_t>(c)) * 1099511628211ull;
        std::vector<std::uint8_t> v(n);
        for (std::size_t i = 0; i < n; ++i) {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            v[i] = static_cast<std::uint8_t>(s >> 24);
        }
        return v;
    }

    // Writes n_shards files named <dir>/<base>-0000k-of-0000n.gguf (or <dir>/<base>.gguf
    // when n_shards == 1) and returns their paths.
    std::vector<std::string> write(const std::string& dir, const std::string& base, std::uint32_t n_shards) const {
        std::vector<std::string> paths;
        for (std::uint32_t s = 0; s < n_shards; ++s) {
            std::string p = n_shards == 1 ? (fs::path(dir) / (base + ".gguf")).string()
                                          : maavo::gguf::make_split_name((fs::path(dir) / base).string(), s + 1, n_shards);
            write_all(p, build_shard(s, n_shards));
            paths.push_back(p);
        }
        return paths;
    }

    std::vector<std::uint8_t> build_shard(std::uint32_t shard, std::uint32_t n_shards) const {
        std::vector<Kv> kvs;
        if (shard == 0) kvs = kvs_;
        if (opt.write_alignment_kv) {
            std::vector<std::uint8_t> b;
            put<std::uint32_t>(b, static_cast<std::uint32_t>(opt.alignment));
            kvs.push_back({"general.alignment", 4, std::move(b)});
        }
        std::vector<const Tensor*> ts;
        for (const Tensor& t : tensors_)
            if (t.shard == shard) ts.push_back(&t);
        if (n_shards > 1 && opt.split_kvs) {
            auto u16 = [](std::uint16_t v) { std::vector<std::uint8_t> b; put<std::uint16_t>(b, v); return b; };
            kvs.push_back({"split.no", 2, u16(static_cast<std::uint16_t>(shard))});
            kvs.push_back({"split.count", 2, u16(static_cast<std::uint16_t>(n_shards))});
            std::vector<std::uint8_t> b;
            put<std::int32_t>(b, static_cast<std::int32_t>(tensors_.size()));
            kvs.push_back({"split.tensors.count", 5, std::move(b)});
        }
        std::vector<std::uint8_t> out;
        out.insert(out.end(), {'G', 'G', 'U', 'F'});
        put<std::uint32_t>(out, opt.version);
        put<std::uint64_t>(out, ts.size());
        put<std::uint64_t>(out, kvs.size());
        for (const Kv& k : kvs) {
            put_str(out, k.key);
            put<std::uint32_t>(out, k.type);
            out.insert(out.end(), k.payload.begin(), k.payload.end());
        }
        // tensor infos with sequential aligned offsets
        std::uint64_t off = 0;
        std::vector<std::uint64_t> offs;
        for (const Tensor* t : ts) {
            off = (off + opt.alignment - 1) / opt.alignment * opt.alignment;
            offs.push_back(t->override_offset ? t->offset : off);
            off += t->data.size();
        }
        for (std::size_t i = 0; i < ts.size(); ++i) {
            put_str(out, ts[i]->name);
            put<std::uint32_t>(out, static_cast<std::uint32_t>(ts[i]->dims.size()));
            for (std::uint64_t d : ts[i]->dims) put<std::uint64_t>(out, d);
            put<std::uint32_t>(out, ts[i]->type_id);
            put<std::uint64_t>(out, offs[i]);
        }
        auto pad = [&](std::size_t base_len) {
            while ((out.size() - base_len) % opt.alignment) out.push_back(0);
        };
        pad(0);
        const std::size_t data_start = out.size();
        for (std::size_t i = 0; i < ts.size(); ++i) {
            if (ts[i]->override_offset) continue;
            while (out.size() - data_start < offs[i]) out.push_back(0);
            out.insert(out.end(), ts[i]->data.begin(), ts[i]->data.end());
        }
        return out;
    }

    template <typename T>
    static void put(std::vector<std::uint8_t>& b, T v) {
        std::uint8_t tmp[sizeof(T)];
        std::memcpy(tmp, &v, sizeof(T));
        b.insert(b.end(), tmp, tmp + sizeof(T));
    }
    static void put_str(std::vector<std::uint8_t>& b, const std::string& s) {
        put<std::uint64_t>(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    }

private:
    struct Kv {
        std::string key;
        std::uint32_t type;
        std::vector<std::uint8_t> payload;
    };
    void scalar(const std::string& k, std::uint32_t type, const void* v, std::size_t n) {
        std::vector<std::uint8_t> b(n);
        std::memcpy(b.data(), v, n);
        kvs_.push_back({k, type, std::move(b)});
    }
    std::vector<Kv> kvs_;
    std::vector<Tensor> tensors_;
};

// A tiny model shaped like the real one: 2 main layers + 1 MTP layer (block 2), 8 experts
// per layer, expert tensors 3D [256, 4, 8], mixed quant types, an engram table in shard 2.
struct TinyModel {
    static constexpr std::uint32_t kExperts = 8;
    static constexpr std::uint32_t kLayers = 3;  // blocks 0,1 main; block 2 = MTP
    std::vector<std::string> tokens;
    std::vector<std::int32_t> token_types;

    SynthGguf build(bool two_shards = true) {
        using namespace maavo::quant;
        SynthGguf g;
        g.kv_str("general.architecture", "qwen4exp");
        g.kv_str("general.name", "Tiny");
        g.kv_u32("qwen4exp.block_count", kLayers);
        g.kv_u32("qwen4exp.expert_count", kExperts);
        g.kv_u32("qwen4exp.nextn_predict_layers", 1);
        g.kv_f32("qwen4exp.rope.freq_base", 10000000.0f);
        g.kv_bool("tokenizer.ggml.add_bos_token", false);
        g.kv_u8("t.u8", 200);
        g.kv_i8("t.i8", -100);
        g.kv_u16("t.u16", 60000);
        g.kv_i16("t.i16", -30000);
        g.kv_i32("t.i32", -5);
        g.kv_i64("t.i64", -123456789012345ll);
        g.kv_u64("t.u64_small", 4294967296ull);
        g.kv_u64("t.u64_huge", 18446744073709551615ull);   // beyond 2^53: exact string in the pack
        g.kv_i64("t.i64_min", std::numeric_limits<std::int64_t>::min());
        g.kv_f64("t.f64", 0.1);
        g.kv_f32("t.nan", std::numeric_limits<float>::quiet_NaN());
        g.kv_f32("t.inf", std::numeric_limits<float>::infinity());
        g.kv_str("tokenizer.chat_template", "{% if x %}h\xC3\xA9llo \xE2\x82\xAC \"q\" \\ \t\n\x01 end{% endif %}");
        g.kv_str("t.empty", "");
        g.kv_str("t.bad_utf8", std::string("ab\xFF\xFE" "cd", 6));
        g.kv_arr<std::int32_t>("t.sections", 5, {11, 11, 10, 0});
        g.kv_arr<std::uint64_t>("t.u64_arr", 10, {1ull, 9007199254740993ull});   // second beyond 2^53
        g.kv_arr<float>("t.f32_arr", 6, {0.5f, -2.0f});
        g.kv_arr_bool("t.bools", {true, false, true});
        g.kv_arr_str("t.short_strings", {"a", "b\xC3\xA9", "ccc"});
        g.kv_arr_str("t.bad_utf8_arr", {"ok", std::string("\xC0\x80", 2)});
        tokens.clear();
        token_types.clear();
        for (int i = 0; i < 300; ++i) {   // long arrays (> 256) go to data regions
            tokens.push_back("tok" + std::to_string(i) + (i % 7 == 0 ? "\xC4\xA0" : ""));
            token_types.push_back(i % 5);
        }
        g.kv_arr_str("tokenizer.ggml.tokens", tokens);
        g.kv_arr<std::int32_t>("tokenizer.ggml.token_type", 5, token_types);

        g.add_tensor("token_embd.weight", GGML_Q5_K, {256, 40});
        for (std::uint32_t l = 0; l < kLayers; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            const bool mtp = l == kLayers - 1;
            g.add_tensor(b + "hc_attn_norm.weight", GGML_F32, {64});
            g.add_tensor(b + "hc_attn_down_inject.weight", mtp ? GGML_Q5_K : GGML_Q8_0, {256, 6});
            g.add_tensor(b + "hc_ffn_norm.weight", GGML_F32, {64});
            if (!mtp && l % 2 == 0) {
                g.add_tensor(b + "attn_qkv_gate.weight", GGML_Q5_K, {256, 12});
                g.add_tensor(b + "ssm_a", GGML_F32, {8});
                g.add_tensor(b + "ssm_conv1d.weight", GGML_F32, {4, 16});
            } else {
                g.add_tensor(b + "attn_q.weight", mtp ? GGML_Q5_K : GGML_Q8_0, {256, 8});
                g.add_tensor(b + "attn_q_norm.weight", GGML_F32, {32});
                g.add_tensor(b + "indexer.k_proj.weight", GGML_BF16, {64, 4});
            }
            g.add_tensor(b + "ffn_gate_inp.weight", GGML_F32, {64, kExperts});
            g.add_tensor(b + "ffn_gate_shexp.weight", mtp ? GGML_Q5_K : GGML_Q8_0, {256, 4});
            g.add_tensor(b + "ffn_gate_exps.weight", mtp ? GGML_Q5_K : GGML_IQ4_XS, {256, 4, kExperts});
            g.add_tensor(b + "ffn_up_exps.weight", mtp ? GGML_Q5_K : GGML_IQ4_XS, {256, 4, kExperts});
            g.add_tensor(b + "ffn_down_exps.weight", mtp ? GGML_Q5_K : GGML_Q4_K, {256, 4, kExperts});
            if (mtp) {
                g.add_tensor(b + "nextn.enorm.weight", GGML_F32, {64});
                g.add_tensor(b + "nextn.hnorm.weight", GGML_F32, {64});
                g.add_tensor(b + "nextn.eh_proj.weight", GGML_Q5_K, {256, 2});
            }
        }
        g.add_tensor("output.weight", GGML_Q6_K, {256, 16});
        g.add_tensor("output_hc_norm.weight", GGML_F32, {64});
        g.add_tensor("per_layer_token_embd.weight", GGML_IQ4_NL, {64, 100}, two_shards ? 1 : 0);
        return g;
    }
};

} // namespace maavo_tests
