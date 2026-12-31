// GGUF v3 reader tests on synthetic files (no model files needed), plus a
// header-only check of the real UD-IQ4_XS shards when they are present.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>

#include "core/gguf/classify.h"
#include "core/gguf/gguf.h"
#include "gguf_writer.h"
#include "platform/platform.h"
#include "test_framework.h"

using namespace maavo;
using namespace maavo_tests;
using gguf::KvType;

namespace {

std::unique_ptr<gguf::GgufFile> open_ok(const std::string& p) {
    std::string err;
    auto g = gguf::GgufFile::open(p, err);
    if (!g) throw mft::CheckFailure("open failed: " + err);
    return g;
}
std::string open_err(const std::string& p, const gguf::OpenOptions& o = gguf::OpenOptions()) {
    std::string err;
    auto g = gguf::GgufFile::open(p, err, o);
    if (g) throw mft::CheckFailure("open unexpectedly succeeded: " + p);
    return err;
}
bool has(const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; }

} // namespace

MAAVO_TEST(gguf_typed_kvs_roundtrip) {
    TempDir td;
    TinyModel tm;
    SynthGguf g = tm.build(false);
    const auto paths = g.write(td.path, "tiny", 1);
    auto f = open_ok(paths[0]);

    CHECK_EQ(f->shards().size(), 1u);
    CHECK_EQ(f->shards()[0].version, 3u);
    CHECK_EQ(need(f->kv_string("general.architecture")), std::string_view("qwen4exp"));
    CHECK_EQ(need(f->kv_u64("qwen4exp.expert_count")), 8u);
    CHECK_EQ(need(f->kv("t.u8")->as_u64()), 200u);
    CHECK_EQ(need(f->kv("t.i8")->as_i64()), -100);
    CHECK_EQ(need(f->kv("t.u16")->as_u64()), 60000u);
    CHECK_EQ(need(f->kv("t.i16")->as_i64()), -30000);
    CHECK_EQ(need(f->kv("t.i32")->as_i64()), -5);
    CHECK_EQ(need(f->kv("t.i64")->as_i64()), -123456789012345ll);
    CHECK_EQ(need(f->kv("t.u64_huge")->as_u64()), 18446744073709551615ull);
    CHECK(!f->kv("t.u64_huge")->as_i64().has_value());       // does not fit: no silent wrap
    CHECK(!f->kv("t.i32")->as_u64().has_value());            // negative: no silent wrap
    CHECK_EQ(need(f->kv("t.f64")->as_f64()), 0.1);
    CHECK_EQ(need(f->kv("qwen4exp.rope.freq_base")->as_f64()), 10000000.0);
    CHECK(f->kv("tokenizer.ggml.add_bos_token")->as_bool().has_value());
    CHECK(!f->kv("tokenizer.ggml.add_bos_token")->as_bool().value());
    CHECK(!f->kv("general.name")->as_u64().has_value());      // no cross-type conversion
    CHECK(!f->kv("t.u8")->as_string().has_value());
    CHECK(!f->kv("t.u8")->as_bool().has_value());
    CHECK(f->kv("no.such.key") == nullptr);
    CHECK_EQ(f->kv("t.empty")->as_string().value().size(), 0u);
    const auto tmpl = f->kv_string("tokenizer.chat_template").value();
    CHECK(tmpl.find("\xE2\x82\xAC") != std::string_view::npos);
}

MAAVO_TEST(gguf_arrays_are_lazy_and_typed) {
    TempDir td;
    TinyModel tm;
    SynthGguf g = tm.build(false);
    auto f = open_ok(g.write(td.path, "tiny", 1)[0]);

    const gguf::Kv* secs = f->kv("t.sections");
    CHECK(secs && secs->is_array());
    CHECK(secs->arr.elem_type == KvType::I32);
    CHECK_EQ(secs->arr.count, 4u);
    CHECK_EQ(secs->arr.i64_at(0), 11);
    CHECK_EQ(secs->arr.i64_at(2), 10);
    CHECK_EQ(secs->arr.f64_at(1), 11.0);
    bool threw = false;
    try { secs->arr.i64_at(4); } catch (const std::out_of_range&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { secs->arr.string_at(0); } catch (const std::logic_error&) { threw = true; }
    CHECK(threw);

    const gguf::Kv* u = f->kv("t.u64_arr");
    CHECK_EQ(u->arr.u64_at(1), 9007199254740993ull);

    const gguf::Kv* fl = f->kv("t.f32_arr");
    CHECK_EQ(fl->arr.f64_at(0), 0.5);
    CHECK_EQ(fl->arr.f64_at(1), -2.0);

    const gguf::Kv* b = f->kv("t.bools");
    CHECK(b->arr.elem_type == KvType::Bool);
    CHECK_EQ(b->arr.u64_at(0), 1u);
    CHECK_EQ(b->arr.u64_at(1), 0u);

    const gguf::Kv* s = f->kv("t.short_strings");
    CHECK(s->arr.is_string());
    CHECK_EQ(s->arr.count, 3u);
    CHECK_EQ(std::string(s->arr.string_at(1)), std::string("b\xC3\xA9"));
    CHECK_EQ(std::string(s->arr.string_at(2)), std::string("ccc"));
    CHECK_EQ(std::string(s->arr.string_at(0)), std::string("a"));

    const gguf::Kv* tk = f->kv("tokenizer.ggml.tokens");
    CHECK_EQ(tk->arr.count, 300u);
    CHECK_EQ(std::string(tk->arr.string_at(299)), tm.tokens[299]);
    CHECK_EQ(std::string(tk->arr.string_at(0)), tm.tokens[0]);
    CHECK_EQ(std::string(tk->arr.string_at(7)), tm.tokens[7]);
    const gguf::Kv* tt = f->kv("tokenizer.ggml.token_type");
    CHECK_EQ(tt->arr.count, 300u);
    CHECK_EQ(tt->arr.i64_at(103), 103 % 5);
}

MAAVO_TEST(gguf_tensor_table_and_data_pointers) {
    TempDir td;
    TinyModel tm;
    SynthGguf g = tm.build(false);
    auto f = open_ok(g.write(td.path, "tiny", 1)[0]);
    CHECK_EQ(f->tensors().size(), g.tensors().size());
    for (const SynthGguf::Tensor& st : g.tensors()) {
        const gguf::TensorInfo* t = f->find_tensor(st.name);
        CHECK(t != nullptr);
        CHECK_EQ(t->type_id, st.type_id);
        CHECK(!t->unknown_type());
        CHECK(t->size_known);
        CHECK_EQ(t->n_dims, static_cast<std::uint32_t>(st.dims.size()));
        for (std::size_t d = 0; d < st.dims.size(); ++d) CHECK_EQ(t->ne[d], st.dims[d]);
        CHECK_EQ(t->n_bytes, static_cast<std::uint64_t>(st.data.size()));
        CHECK_EQ(t->offset % 32, 0u);
        CHECK(std::memcmp(t->data, st.data.data(), st.data.size()) == 0);
        std::uint64_t n = 0;
        std::string err;
        CHECK(gguf::tensor_data_size(*t, n, err));
        CHECK_EQ(n, t->n_bytes);
    }
    const gguf::TensorInfo* e = f->find_tensor("blk.0.ffn_gate_exps.weight");
    CHECK_EQ(e->n_dims, 3u);
    CHECK_EQ(e->ne[2], 8u);
    CHECK(f->find_tensor("nope") == nullptr);
}

MAAVO_TEST(gguf_multi_shard_resolution) {
    TempDir td;
    TinyModel tm;
    SynthGguf g = tm.build(true);
    const auto paths = g.write(td.path, "Tiny-UD", 2);
    CHECK(paths[0].find("-00001-of-00002.gguf") != std::string::npos);
    auto f = open_ok(paths[0]);
    CHECK_EQ(f->shards().size(), 2u);
    CHECK_EQ(f->tensors().size(), g.tensors().size());
    const gguf::TensorInfo* e = f->find_tensor("per_layer_token_embd.weight");
    CHECK(e != nullptr);
    CHECK_EQ(e->shard, 1u);
    CHECK(f->find_tensor("token_embd.weight")->shard == 0u);
    CHECK_EQ(f->shards()[1].kvs.size(), 3u);   // split.no, split.count, split.tensors.count
    CHECK_EQ(f->shards()[1].path, paths[1]);
    // the engram tensor's bytes are served from shard 2's mapping
    const auto& src = g.tensors().back();
    CHECK(std::memcmp(e->data, src.data.data(), src.data.size()) == 0);

    // opening only shard 2's file without shard resolution works as a standalone file
    gguf::OpenOptions solo;
    solo.resolve_shards = false;
    std::string err;
    auto s2 = gguf::GgufFile::open(paths[1], err, solo);
    CHECK(s2 != nullptr);
    CHECK_EQ(s2->tensors().size(), 1u);
    CHECK_EQ(s2->tensors()[0].file_offset, s2->shards()[0].data_offset);
}

MAAVO_TEST(gguf_split_errors) {
    TempDir td;
    TinyModel tm;
    SynthGguf g = tm.build(true);
    const auto paths = g.write(td.path, "Tiny", 2);
    // opening shard 2 as if it were the entry point is refused with a pointer to shard 1
    std::string e = open_err(paths[1]);
    CHECK(has(e, "open shard 1"));
    // missing shard 2
    fs::remove(paths[1]);
    e = open_err(paths[0]);
    CHECK(has(e, "shard 2 of 2 is missing"));
    // split KV claims 3 shards but the name says 2
    SynthGguf g2 = tm.build(true);
    {
        const auto ps = g2.write(td.path, "Bad", 2);
        auto bytes = read_all(ps[0]);
        const std::string needle = "split.count";
        auto it = std::search(bytes.begin(), bytes.end(), needle.begin(), needle.end());
        CHECK(it != bytes.end());
        // key(8-byte len already before) + 11 chars + u32 type(2=u16) + u16 value
        const std::size_t val = static_cast<std::size_t>(it - bytes.begin()) + needle.size() + 4;
        bytes[val] = 3;
        write_all(ps[0], bytes);
        e = open_err(ps[0]);
        CHECK(has(e, "split.count"));
    }
    // a split-named file without split KVs
    SynthGguf g3 = tm.build(true);
    g3.opt.split_kvs = false;
    {
        const auto ps = g3.write(td.path, "NoKv", 2);
        e = open_err(ps[0]);
        CHECK(has(e, "split.count is missing"));
    }
    // split KVs on a file whose name has no pattern
    {
        SynthGguf g4 = tm.build(true);
        const auto ps = g4.write(td.path, "plain", 2);
        fs::copy_file(ps[0], fs::path(td.path) / "renamed.gguf");
        e = open_err((fs::path(td.path) / "renamed.gguf").string());
        CHECK(has(e, "does not follow"));
    }
}

MAAVO_TEST(gguf_split_name_parsing) {
    std::string prefix;
    std::uint32_t i = 0, n = 0;
    CHECK(gguf::parse_split_name("/a/b/Model-UD-IQ4_XS-00001-of-00002.gguf", prefix, i, n));
    CHECK_EQ(prefix, std::string("/a/b/Model-UD-IQ4_XS"));
    CHECK_EQ(i, 1u);
    CHECK_EQ(n, 2u);
    CHECK(!gguf::parse_split_name("/a/b/Model.gguf", prefix, i, n));
    CHECK(!gguf::parse_split_name("Model-1-of-2.gguf", prefix, i, n));
    CHECK(!gguf::parse_split_name("Model-0000a-of-00002.gguf", prefix, i, n));
    CHECK_EQ(gguf::make_split_name("X", 3, 12), std::string("X-00003-of-00012.gguf"));
}

MAAVO_TEST(gguf_unknown_type_is_listed_and_flagged) {
    TempDir td;
    SynthGguf g;
    g.kv_str("general.architecture", "x");
    g.add_tensor("good", 8, {32});
    g.add_raw_tensor("weird", 9999, {64}, 100);     // unknown ggml type id
    g.add_tensor("good2", 0, {8});
    auto f = open_ok(g.write(td.path, "unk", 1)[0]);
    CHECK_EQ(f->tensors().size(), 3u);
    const gguf::TensorInfo* w = f->find_tensor("weird");
    CHECK(w != nullptr);
    CHECK_EQ(w->type_id, 9999u);
    CHECK(w->unknown_type());
    CHECK(!w->size_known);
    CHECK(w->data == nullptr);
    std::uint64_t n = 123;
    std::string err;
    CHECK(!gguf::tensor_data_size(*w, n, err));
    CHECK(has(err, "unsupported"));
    CHECK(has(err, "9999"));
    CHECK_EQ(n, 123u);
    // the neighbours are unaffected
    CHECK(f->find_tensor("good")->size_known);
    CHECK(f->find_tensor("good2")->size_known);
    CHECK(f->find_tensor("good2")->data != nullptr);
}

MAAVO_TEST(gguf_rejects_malformed_files) {
    TempDir td;
    auto good_model = [] { TinyModel tm; return tm.build(false); };
    SynthGguf g = good_model();
    const std::string p = g.write(td.path, "ok", 1)[0];
    const std::vector<std::uint8_t> good = read_all(p);

    // bad magic
    auto b = good;
    b[0] = 'X';
    write_all(td.file("magic.gguf"), b);
    CHECK(has(open_err(td.file("magic.gguf")), "bad magic"));

    // wrong version
    SynthGguf g2 = good_model();
    g2.opt.version = 2;
    CHECK(has(open_err(g2.write(td.path, "v2", 1)[0]), "version 2"));

    // truncated inside the tensor data
    b = good;
    b.resize(b.size() - 100);
    write_all(td.file("trunc.gguf"), b);
    CHECK(has(open_err(td.file("trunc.gguf")), "past the end of the file"));

    // truncated inside the header
    b = good;
    b.resize(200);
    write_all(td.file("trunc2.gguf"), b);
    {
        const std::string e = open_err(td.file("trunc2.gguf"));
        CHECK(has(e, "truncated") || has(e, "exceed"));
    }
    b.resize(40);   // inside the KV section: must be reported as truncated
    write_all(td.file("trunc3.gguf"), b);
    CHECK(has(open_err(td.file("trunc3.gguf")), "truncated") || has(open_err(td.file("trunc3.gguf")), "exceed"));

    // not there at all
    CHECK(has(open_err(td.file("missing.gguf")), "unavailable"));

    // empty file
    write_all(td.file("empty.gguf"), {});
    CHECK(has(open_err(td.file("empty.gguf")), "empty"));

    // garbage counts
    b = good;
    for (int i = 0; i < 8; ++i) b[8 + i] = 0xFF;  // tensor_count = 2^64-1
    write_all(td.file("count.gguf"), b);
    CHECK(has(open_err(td.file("count.gguf")), "implausible"));

    // out-of-range KV type id
    SynthGguf g3;
    g3.kv_raw("bad", 77, {0, 0, 0, 0});
    CHECK(has(open_err(g3.write(td.path, "kvtype", 1)[0]), "invalid value type"));

    // nested arrays are not supported (loudly)
    SynthGguf g4;
    {
        std::vector<std::uint8_t> payload;
        SynthGguf::put<std::uint32_t>(payload, 9);   // elem type array
        SynthGguf::put<std::uint64_t>(payload, 0);
        g4.kv_raw("nested", 9, payload);
    }
    CHECK(has(open_err(g4.write(td.path, "nested", 1)[0]), "nested arrays"));

    // string length past the end of the file
    SynthGguf g5;
    {
        std::vector<std::uint8_t> payload;
        SynthGguf::put<std::uint64_t>(payload, 1ull << 40);
        g5.kv_raw("longstr", 8, payload);
    }
    CHECK(has(open_err(g5.write(td.path, "longstr", 1)[0]), "truncated"));

    // duplicate KV and duplicate tensor names
    SynthGguf g6;
    g6.kv_u32("a", 1);
    g6.kv_u32("a", 2);
    CHECK(has(open_err(g6.write(td.path, "dupkv", 1)[0]), "duplicate KV"));
    SynthGguf g7;
    g7.add_tensor("t", 0, {4});
    g7.add_tensor("t", 0, {4});
    CHECK(has(open_err(g7.write(td.path, "duptensor", 1)[0]), "duplicate tensor"));

    // zero dim / too many dims
    SynthGguf g8;
    g8.add_raw_tensor("z", 0, {4, 0}, 0);
    CHECK(has(open_err(g8.write(td.path, "zerodim", 1)[0]), "zero-sized"));
    SynthGguf g9;
    g9.add_raw_tensor("many", 0, {1, 1, 1, 1, 1}, 4);
    CHECK(has(open_err(g9.write(td.path, "manydims", 1)[0]), "n_dims"));
}

MAAVO_TEST(gguf_validates_tensor_offsets_alignment_and_bounds) {
    TempDir td;
    // ne0 not a multiple of the block size
    {
        SynthGguf g;
        g.add_raw_tensor("odd", 23 /*IQ4_XS*/, {100}, 136);
        CHECK(has(open_err(g.write(td.path, "odd", 1)[0]), "multiple of the block size"));
    }
    // misaligned tensor offset
    {
        SynthGguf g;
        g.add_tensor("a", 0, {16});
        g.add_tensor("b", 0, {16});
        g.tensors()[1].override_offset = true;
        g.tensors()[1].offset = 70;   // not a multiple of 32
        CHECK(has(open_err(g.write(td.path, "misal", 1)[0]), "multiple of the alignment"));
    }
    // offset beyond the data section
    {
        SynthGguf g;
        g.add_tensor("a", 0, {16});
        g.tensors()[0].override_offset = true;
        g.tensors()[0].offset = 1ull << 20;
        CHECK(has(open_err(g.write(td.path, "oob", 1)[0]), "beyond the data section"));
    }
    // overlapping tensors
    {
        SynthGguf g;
        g.add_tensor("a", 0, {32});    // 128 bytes
        g.add_tensor("b", 0, {32});
        g.tensors()[1].override_offset = true;
        g.tensors()[1].offset = 64;    // inside a
        // keep the file long enough: a occupies 0..128, b would end at 192
        auto& pad = g.add_tensor("pad", 0, {64});
        (void)pad;
        const std::string e = open_err(g.write(td.path, "overlap", 1)[0]);
        CHECK(has(e, "overlap"));
    }
    // custom alignment (general.alignment) is honoured, and bad values refused
    {
        SynthGguf g;
        g.opt.write_alignment_kv = true;
        g.opt.alignment = 64;
        g.add_tensor("a", 0, {10});    // 40 bytes
        g.add_tensor("b", 0, {10});
        auto f = open_ok(g.write(td.path, "al64", 1)[0]);
        CHECK_EQ(f->shards()[0].alignment, 64u);
        CHECK_EQ(f->find_tensor("b")->offset, 64u);
        CHECK_EQ(f->shards()[0].data_offset % 64, 0u);
        SynthGguf h;
        h.opt.write_alignment_kv = true;
        h.opt.alignment = 48;          // not a power of two
        h.add_tensor("a", 0, {10});
        // the writer pads with a non-power-of-two alignment; the reader must refuse
        CHECK(has(open_err(h.write(td.path, "al48", 1)[0]), "power of two"));
    }
    // default alignment is 32 when the KV is absent
    {
        SynthGguf g;
        g.add_tensor("a", 0, {10});
        g.add_tensor("b", 0, {10});
        auto f = open_ok(g.write(td.path, "al32", 1)[0]);
        CHECK_EQ(f->shards()[0].alignment, 32u);
        CHECK_EQ(f->find_tensor("b")->offset, 64u);   // 40 -> next multiple of 32
    }
}

MAAVO_TEST(classify_patterns_and_unmatched_failure) {
    std::vector<std::string> names = {
        "token_embd.weight", "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
        "blk.0.ffn_down_exps.weight", "blk.0.hc_attn_norm.weight", "blk.40.nextn.enorm.weight",
        "blk.40.attn_q.weight", "blk.40.ffn_gate_exps.weight", "per_layer_token_embd.weight",
        "output.weight", "output_hc_norm.weight"};
    std::vector<gguf::Classified> cls;
    std::string err;
    CHECK(gguf::classify_tensors(names, cls, err));
    CHECK(cls[0].role == gguf::Role::TokenEmbd);
    CHECK(cls[1].role == gguf::Role::ExpertUnit && cls[1].part == gguf::ExpertPart::Gate && cls[1].layer == 0);
    CHECK(cls[2].part == gguf::ExpertPart::Up);
    CHECK(cls[3].part == gguf::ExpertPart::Down);
    CHECK(cls[4].role == gguf::Role::Dense && cls[4].layer == 0);
    CHECK(cls[5].role == gguf::Role::Mtp && cls[5].layer == 40);
    CHECK(cls[6].role == gguf::Role::Mtp);                       // dense tensor of the MTP layer
    CHECK(cls[7].role == gguf::Role::ExpertUnit);                // its experts stay expert units
    CHECK(cls[8].role == gguf::Role::Engram);
    CHECK(cls[9].role == gguf::Role::Dense && cls[9].layer == -1);
    names.push_back("blk.3.mystery.weight");
    names.push_back("whatever");
    CHECK(!gguf::classify_tensors(names, cls, err));
    CHECK(has(err, "blk.3.mystery.weight"));
    CHECK(has(err, "whatever"));
    CHECK(has(err, "2 tensor"));
}

// ---- real model (header only: mmap, no tensor data is touched)
namespace {
std::string find_real_shard1() {
    if (const char* e = std::getenv("MAAVO_REAL_GGUF")) return e;
    const char* home = std::getenv("HOME");
    if (!home) return "";
    const fs::path snaps = fs::path(home) / ".cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots";
    std::error_code ec;
    for (const auto& s : fs::directory_iterator(snaps, ec)) {
        const fs::path p = s.path() / "UD-IQ4_XS" / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
        if (fs::exists(p, ec)) return p.string();
    }
    return "";
}
} // namespace

MAAVO_TEST(gguf_real_ud_iq4_xs_matches_recorded_tensor_list) {
    const std::string p = find_real_shard1();
    const fs::path tsv = fs::path(MAAVO_SOURCE_DIR) / "docs/spec/qwen4exp_ud-iq4_xs_tensors.tsv";
    if (p.empty() || !fs::exists(p)) {
        std::printf("SKIPPED: real UD-IQ4_XS GGUF missing (looked under ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF)\n");
        return;
    }
    if (!fs::exists(tsv)) {
        std::printf("SKIPPED: %s missing\n", tsv.string().c_str());
        return;
    }
    auto f = open_ok(p);
    CHECK_EQ(f->shards().size(), 2u);
    CHECK_EQ(f->tensors().size(), 912u);
    CHECK_EQ(need(f->kv_string("general.architecture")), std::string_view("qwen4exp"));
    CHECK_EQ(need(f->kv_u64("qwen4exp.block_count")), 41u);
    CHECK_EQ(f->kv("tokenizer.ggml.tokens")->arr.count, 248320u);

    // Every tensor equals the independently recorded list (gguf-py, docs/spec/*.tsv):
    // name, type, shape, exact byte count and absolute file offset.
    std::ifstream in(tsv);
    std::string line;
    std::size_t rows = 0;
    std::uint64_t total = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#' || line.rfind("shard\t", 0) == 0) continue;
        std::vector<std::string> c;
        std::stringstream ss(line);
        std::string cell;
        while (std::getline(ss, cell, '\t')) c.push_back(cell);
        CHECK_EQ(c.size(), 6u);
        const gguf::TensorInfo* t = f->find_tensor(c[1]);
        if (!t) throw mft::CheckFailure("tensor from the tsv missing in the reader: " + c[1]);
        CHECK_EQ(t->shard + 1, static_cast<std::uint32_t>(std::stoul(c[0])));
        CHECK_EQ(quant::type_name(t->type_id), c[2]);
        std::string shape = "[";
        for (std::uint32_t d = 0; d < t->n_dims; ++d) shape += (d ? "," : "") + std::to_string(t->ne[d]);
        CHECK_EQ(shape + "]", c[3]);
        CHECK_EQ(t->n_bytes, std::stoull(c[4]));
        CHECK_EQ(t->file_offset, std::stoull(c[5]));
        total += t->n_bytes;
        ++rows;
    }
    CHECK_EQ(rows, 912u);
    CHECK_EQ(total, 32025533952ull);  // 32.03 GB

    // Per-class totals of plan section 4.2.
    std::vector<std::string> names;
    for (const auto& t : f->tensors()) names.push_back(t.name);
    const auto cr = gguf::classify_tensors_lenient(names);
    std::map<gguf::Role, std::uint64_t> bytes;
    for (std::size_t k = 0; k < names.size(); ++k) {
        CHECK(cr.matched[k]);
        bytes[cr.cls[k].role] += f->tensors()[k].n_bytes;
    }
    CHECK_EQ(bytes[gguf::Role::ExpertUnit], 18001952768ull);   // 18.00 GB
    CHECK_EQ(bytes[gguf::Role::Engram], 11520258048ull);       // 11.52 GB
    CHECK_EQ(bytes[gguf::Role::TokenEmbd], 349634560ull);      // 0.35 GB
    CHECK_EQ(bytes[gguf::Role::Dense] + bytes[gguf::Role::Mtp], 2153688576ull);  // 2.15 GB
    CHECK_EQ(cr.mtp_layers.size(), 1u);
    CHECK_EQ(cr.mtp_layers[0], 40);
}

// Robustness: a reader of untrusted files must fail cleanly, never crash.
MAAVO_TEST(gguf_truncation_and_bit_flips_never_crash) {
    TempDir td;
    TinyModel tm;
    SynthGguf g = tm.build(false);
    const std::string p = g.write(td.path, "fz", 1)[0];
    const std::vector<std::uint8_t> good = read_all(p);
    const std::string t = td.file("t.gguf");
    std::size_t opened_ok = 0, refused = 0;
    // every truncation length in the header region, then a stride through the data
    for (std::size_t n = 1; n < good.size(); n += (n < 1500 ? 1 : 211)) {
        std::vector<std::uint8_t> b(good.begin(), good.begin() + static_cast<std::ptrdiff_t>(n));
        write_all(t, b);
        std::string err;
        auto f = gguf::GgufFile::open(t, err);
        if (f) {
            ++opened_ok;
            for (const auto& ts : f->tensors()) CHECK(ts.data == nullptr || ts.n_bytes > 0);
        } else {
            CHECK(!err.empty());
            ++refused;
        }
    }
    CHECK(refused > 100);
    // deterministic single-byte corruption of the header
    std::uint64_t s = 88172645463325252ull;
    for (int i = 0; i < 1500; ++i) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        auto b = good;
        const std::size_t at = static_cast<std::size_t>(s % 2500);
        b[at] = static_cast<std::uint8_t>(s >> 40);
        write_all(t, b);
        std::string err;
        auto f = gguf::GgufFile::open(t, err);
        if (f) {
            // whatever opened must be fully iterable without touching memory outside the mapping
            for (const auto& kv : f->kvs()) {
                if (kv.is_array() && kv.arr.is_string() && kv.arr.count)
                    CHECK(kv.arr.string_at(kv.arr.count - 1).size() < good.size());
            }
        } else CHECK(!err.empty());
    }
    (void)opened_ok;
}

// maavo-inspect as a real process
MAAVO_TEST(gguf_inspect_lists_classes_and_flags_unknown_types) {
    const std::string tool = platform::exe_dir() + "/maavo-inspect";
    if (!platform::path_exists(tool)) { std::printf("SKIPPED: %s is not built\n", tool.c_str()); return; }
    TempDir td;
    TinyModel tm;
    auto r = platform::run_command(tool, {tm.build(true).write(td.path, "Tiny-UD-IQ4_XS", 2)[0]});
    CHECK(r.ok);
    for (const char* line : {"routed experts (all layers)", "engram (per_layer_token_embd)", "of which MTP layer", "tokenizer.ggml.tokens", "match"}) CHECK(has(r.output, line));

    SynthGguf u;
    u.kv_str("general.architecture", "x");
    u.add_raw_tensor("weird.weight", 4242, {64}, 32);
    r = platform::run_command(tool, {u.write(td.path, "unk", 1)[0]});
    CHECK_EQ(r.exit_code, 3);
    CHECK(has(r.output, "UNKNOWN(4242)") && has(r.output, "UNKNOWN TYPE 4242"));
    r = platform::run_command(tool, {td.path + "/missing.gguf"});
    CHECK_EQ(r.exit_code, 1);
}
