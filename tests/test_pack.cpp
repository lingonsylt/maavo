// maavo pack v0: planner, writer, reader, verifier and the two CLI tools, on
// small synthetic multi-shard GGUF files (shaped like the real model, tiny).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "core/gguf/gguf.h"
#include "core/pack/format.h"
#include "core/pack/layout.h"
#include "core/pack/reader.h"
#include "core/pack/verify.h"
#include "core/pack/writer.h"
#include "gguf_writer.h"
#include "platform/platform.h"
#include "test_framework.h"

using namespace maavo;
using namespace maavo_tests;

namespace {

bool has(const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; }

struct Fixture {
    TempDir td;
    TinyModel tm;
    SynthGguf synth;
    std::vector<std::string> shard_paths;
    std::unique_ptr<gguf::GgufFile> g;
    pack::PackPlan plan;
    std::string pack_path;

    explicit Fixture(bool reverse_storage = false) {
        synth = tm.build(true);
        shard_paths = synth.write(td.path, "Tiny-UD-IQ4_XS", 2);
        std::string err;
        g = gguf::GgufFile::open(shard_paths[0], err);
        if (!g) throw mft::CheckFailure("fixture open: " + err);
        if (!pack::build_plan(*g, shard_paths[0], plan, err)) throw mft::CheckFailure("fixture plan: " + err);
        if (reverse_storage)
            for (auto& l : plan.expert_layers) std::reverse(l.storage_order.begin(), l.storage_order.end());
        if (!pack::finish_header(plan, err)) throw mft::CheckFailure("fixture header: " + err);
        pack_path = td.file("tiny.maavo");
        pack::WriteOptions wo;
        wo.check_disk_space = true;
        if (!pack::write_pack(plan, pack_path, wo, err)) throw mft::CheckFailure("fixture write: " + err);
    }
};

std::unique_ptr<pack::PackFile> open_pack(const std::string& p, const pack::PackOpenOptions& o = pack::PackOpenOptions()) {
    std::string err;
    auto f = pack::PackFile::open(p, err, o);
    if (!f) throw mft::CheckFailure("pack open failed: " + err);
    return f;
}
std::string pack_open_err(const std::string& p, const pack::PackOpenOptions& o = pack::PackOpenOptions()) {
    std::string err;
    auto f = pack::PackFile::open(p, err, o);
    if (f) throw mft::CheckFailure("pack open unexpectedly succeeded");
    return err;
}

} // namespace

MAAVO_TEST(pack_roundtrip_verifies_every_byte) {
    Fixture fx;
    auto p = open_pack(fx.pack_path);
    pack::VerifyReport rep;
    std::string err;
    pack::VerifyOptions vo;
    if (!pack::verify_pack(*p, *fx.g, vo, rep, err)) throw mft::CheckFailure(err);
    // 3 layers x 3 expert tensors x 8 experts
    CHECK_EQ(rep.expert_parts_compared, 3u * 3u * 8u);
    CHECK(rep.tensors_compared > 20);
    CHECK(rep.bytes_compared > 0);
    CHECK(rep.engram_checked);
    CHECK(rep.engram_bytes_compared);
    CHECK_EQ(rep.kvs_compared, fx.g->kvs().size());
    CHECK(rep.kv_region_bytes_compared > 0);
    CHECK(rep.padding_bytes_checked > 0);
    // total payload accounted: every GGUF byte except the engram table
    std::uint64_t expect = 0;
    for (const auto& t : fx.g->tensors())
        if (t.name != "per_layer_token_embd.weight") expect += t.n_bytes;
    CHECK_EQ(rep.bytes_compared, expect);
}

MAAVO_TEST(pack_file_size_equals_dry_run_plan) {
    Fixture fx;
    CHECK_EQ(static_cast<std::uint64_t>(platform::file_size(fx.pack_path)), fx.plan.file_bytes());
    CHECK_EQ(fx.plan.file_bytes() % pack::kRegionAlign, 0u);
    // the plan alone (no write) already knows every region offset
    CHECK(!fx.plan.regions.empty());
    std::uint64_t prev_end = 0;
    for (const auto& r : fx.plan.regions) {
        CHECK_EQ(r.offset % pack::kRegionAlign, 0u);
        CHECK(r.offset >= prev_end);
        prev_end = r.offset + r.bytes;
    }
    CHECK(prev_end <= fx.plan.data_bytes);
}

MAAVO_TEST(pack_alignment_rules_hold) {
    Fixture fx;
    auto p = open_pack(fx.pack_path);
    CHECK_EQ((16 + p->header_bytes()) % 4096, 0u);
    CHECK_EQ(p->data_start() % 4096, 0u);
    CHECK_EQ(p->file_size(), fx.plan.file_bytes());
    // prefix
    CHECK(std::memcmp(p->base(), "MAAVOPK\0", 8) == 0);
    std::uint32_t ver, hb;
    std::memcpy(&ver, p->base() + 8, 4);
    std::memcpy(&hb, p->base() + 12, 4);
    CHECK_EQ(ver, 0u);
    CHECK_EQ(static_cast<std::uint64_t>(hb), p->header_bytes());
    // regions are 4096-aligned
    for (const auto& [name, r] : p->header().find("regions")->members())
        CHECK_EQ(static_cast<std::uint64_t>(r.find("offset")->as_integer()) % 4096, 0u);
    // dense / mtp / token_embd tensors: 256-aligned
    std::size_t copied = 0;
    for (const pack::PackTensor& t : p->tensors()) {
        if (!t.has_data) continue;
        CHECK_EQ(t.offset % 256, 0u);
        CHECK_EQ(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(t.data) -
                                            reinterpret_cast<std::uintptr_t>(p->base())) % 256, (16 + p->header_bytes()) % 256);
        ++copied;
    }
    CHECK(copied > 20);
    // expert units: 4096-aligned, parts 256-aligned, unit padded to 4096, gate/up/down in this order
    for (int layer : p->expert_layers()) {
        const std::uint64_t ub = p->unit_bytes(layer);
        CHECK_EQ(ub % 4096, 0u);
        for (std::uint32_t e = 0; e < p->n_experts(layer); ++e) {
            const auto u = p->expert_unit(layer, e);
            CHECK(u.has_value());
            CHECK_EQ(u->offset % 4096, 0u);
            CHECK_EQ(u->gate.offset % 256, 0u);
            CHECK_EQ(u->up.offset % 256, 0u);
            CHECK_EQ(u->down.offset % 256, 0u);
            CHECK(u->gate.offset == u->offset);
            CHECK(u->up.offset >= u->gate.offset + u->gate.bytes);
            CHECK(u->down.offset >= u->up.offset + u->up.bytes);
            CHECK(u->down.offset + u->down.bytes <= u->offset + ub);
        }
    }
    // the synthetic experts are not 256-multiples: alignment padding really occurred.
    // layer 0: gate IQ4_XS [256,4] = 544 B -> up at 768; down Q4_K 576 B; unit 4096.
    const auto u0 = p->expert_unit(0, 0);
    CHECK_EQ(u0->gate.bytes, 544u);
    CHECK_EQ(u0->up.offset - u0->offset, 768u);
    CHECK_EQ(u0->down.offset - u0->offset, 1536u);
    CHECK_EQ(p->unit_bytes(0), 4096u);
    // layer 2 is the MTP layer (Q5_K experts): 704 B parts
    const auto u23 = p->expert_unit(2, 3);
    CHECK_EQ(u23->gate.bytes, 704u);
}

MAAVO_TEST(pack_expert_lookup_by_id_matches_gguf_slices) {
    for (int reversed = 0; reversed < 2; ++reversed) {
        Fixture fx(reversed != 0);
        auto p = open_pack(fx.pack_path);
        CHECK_EQ(p->expert_layers().size(), 3u);
        for (int layer = 0; layer < 3; ++layer) {
            const std::string b = "blk." + std::to_string(layer) + ".ffn_";
            CHECK_EQ(p->n_experts(layer), 8u);
            // storage order is the table order (reversed in the second run), lookup is by id
            const auto& order = p->storage_order(layer);
            CHECK_EQ(order.size(), 8u);
            CHECK_EQ(order.front(), reversed ? 7u : 0u);
            for (std::uint32_t e = 0; e < 8; ++e) {
                const auto u = p->expert_unit(layer, e);
                CHECK(u.has_value());
                CHECK_EQ(u->expert_id, e);
                const char* names[3] = {"gate_exps.weight", "up_exps.weight", "down_exps.weight"};
                const pack::ExpertPartView* parts[3] = {&u->gate, &u->up, &u->down};
                for (int pi = 0; pi < 3; ++pi) {
                    const gguf::TensorInfo* t = fx.g->find_tensor(b + names[pi]);
                    CHECK(t != nullptr);
                    const std::uint64_t per = t->n_bytes / 8;
                    CHECK_EQ(parts[pi]->bytes, per);
                    CHECK_EQ(parts[pi]->type_id, t->type_id);
                    CHECK_EQ(parts[pi]->ne0, t->ne[0]);
                    CHECK_EQ(parts[pi]->ne1, t->ne[1]);
                    CHECK(std::memcmp(parts[pi]->data, t->data + e * per, per) == 0);
                }
            }
            CHECK(!p->expert_unit(layer, 8).has_value());
        }
        CHECK(!p->expert_unit(9, 0).has_value());
        pack::VerifyReport rep;
        std::string err;
        if (!pack::verify_pack(*p, *fx.g, pack::VerifyOptions(), rep, err)) throw mft::CheckFailure(err);
        if (reversed) {
            // storage order really differs: the unit for expert 0 is the last slot of its layer
            const auto u = p->expert_unit(0, 0);
            CHECK_EQ(u->offset, fx.plan.expert_layers[0].offset + 7 * fx.plan.expert_layers[0].unit_bytes);
        }
    }
}

MAAVO_TEST(pack_engram_is_referenced_not_copied_and_resolves) {
    Fixture fx;
    auto p = open_pack(fx.pack_path);
    const pack::PackTensor* t = p->find_tensor("per_layer_token_embd.weight");
    CHECK(t != nullptr);
    CHECK(t->role == pack::Role::Engram);
    CHECK(!t->has_data);
    CHECK(p->engram().present);
    CHECK_EQ(p->engram().shard_index, 2u);
    CHECK_EQ(p->engram().shard_file, std::string("Tiny-UD-IQ4_XS-00002-of-00002.gguf"));
    CHECK_EQ(p->engram().type_id, 20u);   // IQ4_NL
    CHECK(p->engram_resolved());
    const gguf::TensorInfo* src = fx.g->find_tensor("per_layer_token_embd.weight");
    CHECK_EQ(p->engram().offset, src->file_offset);
    CHECK_EQ(p->engram().bytes, src->n_bytes);
    CHECK(std::memcmp(p->engram_data(), src->data, src->n_bytes) == 0);
    // not copied: the pack is smaller than the sum of its payload plus the engram table
    std::uint64_t payload = 0;
    for (const auto& pt : fx.plan.tensors) payload += pt.src->n_bytes;
    CHECK(fx.plan.file_bytes() < payload + src->n_bytes + 1000000);
    const auto& sub = *fx.g;
    std::uint64_t all = 0;
    for (const auto& x : sub.tensors()) all += x.n_bytes;
    CHECK(static_cast<std::uint64_t>(platform::file_size(fx.pack_path)) < all + 6 * 4096 + 200000);
    bool found_engram_bytes_in_pack = false;
    const auto raw = read_all(fx.pack_path);
    const auto needle = std::vector<std::uint8_t>(src->data, src->data + 64);
    found_engram_bytes_in_pack = std::search(raw.begin(), raw.end(), needle.begin(), needle.end()) != raw.end();
    CHECK(!found_engram_bytes_in_pack);   // the engram bytes are nowhere in the pack file
}

MAAVO_TEST(pack_engram_missing_shard_fails_loudly_and_override_works) {
    Fixture fx;
    const std::string moved_dir = fx.td.file("moved");
    fs::create_directories(moved_dir);
    fs::rename(fx.shard_paths[1], fs::path(moved_dir) / fs::path(fx.shard_paths[1]).filename());
    // no override: a clear error naming the shard
    const std::string e = pack_open_err(fx.pack_path);
    CHECK(has(e, "engram shard is missing"));
    CHECK(has(e, "00002-of-00002"));
    // inspect-style open without resolving still works, and reports unresolved
    pack::PackOpenOptions no;
    no.resolve_engram = false;
    auto p0 = open_pack(fx.pack_path, no);
    CHECK(!p0->engram_resolved());
    CHECK(p0->engram().present);
    // explicit directory override
    pack::PackOpenOptions ov;
    ov.engram_dir = moved_dir;
    auto p1 = open_pack(fx.pack_path, ov);
    CHECK(p1->engram_resolved());
    CHECK(has(p1->engram_path(), "moved"));
    // a different file with the right name is refused
    SynthGguf other;
    other.kv_str("general.architecture", "x");
    other.add_tensor("per_layer_token_embd.weight", 20, {64, 10});
    fs::path imposter = fs::path(moved_dir) / fs::path(fx.shard_paths[1]).filename();
    write_all(imposter.string(), other.build_shard(0, 1));
    const std::string e2 = pack_open_err(fx.pack_path, ov);
    CHECK(has(e2, "recorded") || has(e2, "disagrees"));
}

MAAVO_TEST(pack_kv_roundtrip_including_regions_and_exact_numbers) {
    Fixture fx;
    auto p = open_pack(fx.pack_path);
    CHECK_EQ(p->arch(), std::string("qwen4exp"));
    CHECK_EQ(need(p->kv_u64("qwen4exp.expert_count")), 8u);
    // text with non-ASCII, quotes, backslash, tab, newline and a control char survives JSON
    const auto tmpl = p->kv_string("tokenizer.chat_template");
    CHECK(tmpl.has_value());
    CHECK_EQ(*tmpl, std::string(*fx.g->kv_string("tokenizer.chat_template")));
    // exact 64-bit values beyond 2^53 go through a decimal string
    const mj::Value* huge = p->model_kv("t.u64_huge");
    CHECK(huge && huge->find("value")->is_string());
    CHECK_EQ(huge->find("value")->as_string(), std::string("18446744073709551615"));
    CHECK_EQ(p->model_kv("t.i64_min")->find("value")->as_string(), std::string("-9223372036854775808"));
    CHECK_EQ(need(p->kv_u64("t.u64_small")), 4294967296ull);
    // non-finite floats are marked, not emitted as invalid JSON
    CHECK_EQ(p->model_kv("t.nan")->find("value")->as_string(), std::string("nan"));
    CHECK_EQ(p->model_kv("t.inf")->find("value")->as_string(), std::string("inf"));
    // long arrays: tokens (string_u32len) and token_type (i32) live in data regions
    const auto toks = p->kv_region("tokenizer.ggml.tokens");
    CHECK(toks.has_value());
    CHECK_EQ(toks->dtype, std::string("string_u32len"));
    CHECK_EQ(toks->count, 300u);
    std::uint64_t pos = 0;
    for (std::uint32_t i = 0; i < 300; ++i) {
        std::uint32_t len;
        std::memcpy(&len, toks->data + pos, 4);
        pos += 4;
        CHECK_EQ(std::string(reinterpret_cast<const char*>(toks->data + pos), len), fx.tm.tokens[i]);
        pos += len;
    }
    CHECK_EQ(pos, toks->bytes);
    const auto tt = p->kv_region("tokenizer.ggml.token_type");
    CHECK(tt.has_value());
    CHECK_EQ(tt->dtype, std::string("i32"));
    for (std::uint32_t i = 0; i < 300; ++i) {
        std::int32_t v;
        std::memcpy(&v, tt->data + 4 * i, 4);
        CHECK_EQ(v, fx.tm.token_types[i]);
    }
    CHECK_EQ(toks->bytes % 1, 0u);
    // invalid UTF-8 never goes through JSON: string KV and short string array use regions
    const auto bad = p->kv_region("t.bad_utf8");
    CHECK(bad.has_value());
    CHECK_EQ(bad->dtype, std::string("bytes"));
    CHECK_EQ(std::string(reinterpret_cast<const char*>(bad->data), bad->bytes), std::string("ab\xFF\xFE" "cd", 6));
    CHECK(p->kv_region("t.bad_utf8_arr").has_value());
    // short arrays stay inline
    const mj::Value* sh = p->model_kv("t.short_strings");
    CHECK(sh && sh->find("values") && sh->find("values")->items().size() == 3);
    CHECK(!p->kv_region("t.sections").has_value());
    // KV regions are 64-aligned inside the 4096-aligned kvdata region
    CHECK_EQ(static_cast<std::uint64_t>(p->model_kv("tokenizer.ggml.token_type")->find("region")->find("offset")->as_integer()) % 64, 0u);
}

MAAVO_TEST(pack_verify_detects_corruption) {
    Fixture fx;
    auto raw = read_all(fx.pack_path);
    auto verify_bytes = [&](const std::vector<std::uint8_t>& bytes, const char* name) {
        const std::string path = fx.td.file(name);
        write_all(path, bytes);
        std::string err;
        auto p = pack::PackFile::open(path, err);
        if (!p) return std::string("OPEN:") + err;
        pack::VerifyReport rep;
        if (pack::verify_pack(*p, *fx.g, pack::VerifyOptions(), rep, err)) return std::string();
        return err;
    };
    CHECK(verify_bytes(raw, "clean.maavo").empty());

    auto p = open_pack(fx.pack_path);
    // flip one byte inside a dense tensor
    {
        auto b = raw;
        const pack::PackTensor* t = p->find_tensor("blk.1.attn_q.weight");
        CHECK(t && t->has_data);
        b[p->data_start() + t->offset + 5] ^= 0x40;
        const std::string e = verify_bytes(b, "dense.maavo");
        CHECK(has(e, "blk.1.attn_q.weight"));
        CHECK(has(e, "byte 5"));
    }
    // flip one byte inside an expert part
    {
        auto b = raw;
        const auto u = p->expert_unit(1, 5);
        b[p->data_start() + u->up.offset + 100] ^= 1;
        const std::string e = verify_bytes(b, "expert.maavo");
        CHECK(has(e, "layer 1 expert 5"));
    }
    // a non-zero padding byte
    {
        auto b = raw;
        const auto u = p->expert_unit(0, 0);
        b[p->data_start() + u->gate.offset + u->gate.bytes + 3] = 0x7f;   // gap between gate and up
        const std::string e = verify_bytes(b, "pad.maavo");
        CHECK(has(e, "padding"));
    }
    // truncated file, bad magic, unsupported version
    {
        auto b = raw;
        b.resize(b.size() - 4096);
        CHECK(has(verify_bytes(b, "trunc.maavo"), "truncated or corrupt"));
        b = raw;
        b[0] = 'Z';
        CHECK(has(verify_bytes(b, "magic.maavo"), "bad magic"));
        b = raw;
        b[8] = 1;
        CHECK(has(verify_bytes(b, "ver.maavo"), "unsupported pack version"));
        b.assign(raw.begin(), raw.begin() + 100);
        CHECK(has(verify_bytes(b, "short.maavo"), "truncated inside the header"));
    }
    // a pack checked against a different GGUF (one tensor differs by one byte)
    {
        SynthGguf other = fx.tm.build(true);
        other.tensors()[3].data[0] ^= 0xff;
        fs::create_directories(fx.td.file("other"));
        const auto ps = other.write(fx.td.file("other"), "Tiny-UD-IQ4_XS", 2);
        std::string err;
        auto og = gguf::GgufFile::open(ps[0], err);
        CHECK(og != nullptr);
        pack::VerifyReport rep;
        CHECK(!pack::verify_pack(*p, *og, pack::VerifyOptions(), rep, err));
        CHECK(has(err, other.tensors()[3].name.c_str()));
    }
}

MAAVO_TEST(pack_converter_refuses_what_it_cannot_classify_or_size) {
    TempDir td;
    TinyModel tm;
    // an unclassifiable tensor
    {
        SynthGguf g = tm.build(false);
        g.add_tensor("blk.0.mystery.weight", 0, {16});
        std::string err;
        auto f = gguf::GgufFile::open(g.write(td.path, "mystery", 1)[0], err);
        CHECK(f != nullptr);
        pack::PackPlan plan;
        CHECK(!pack::build_plan(*f, "x", plan, err));
        CHECK(has(err, "blk.0.mystery.weight"));
        CHECK(has(err, "no classification pattern"));
    }
    // an unknown quant type
    {
        SynthGguf g = tm.build(false);
        g.add_raw_tensor("blk.1.attn_k.weight", 777, {256}, 64);
        std::string err;
        auto f = gguf::GgufFile::open(g.write(td.path, "unk", 1)[0], err);
        CHECK(f != nullptr);
        pack::PackPlan plan;
        CHECK(!pack::build_plan(*f, "x", plan, err));
        CHECK(has(err, "unknown ggml type id 777"));
    }
    // an incomplete expert triple
    {
        SynthGguf g = tm.build(false);
        auto& ts = g.tensors();
        ts.erase(std::remove_if(ts.begin(), ts.end(), [](const SynthGguf::Tensor& t) { return t.name == "blk.1.ffn_up_exps.weight"; }), ts.end());
        std::string err;
        auto f = gguf::GgufFile::open(g.write(td.path, "inc", 1)[0], err);
        CHECK(f != nullptr);
        pack::PackPlan plan;
        CHECK(!pack::build_plan(*f, "x", plan, err));
        CHECK(has(err, "missing expert up"));
    }
    // a vision tensor
    {
        SynthGguf g = tm.build(false);
        g.add_tensor("v.blk.0.attn_q.weight", 0, {16});
        std::string err;
        auto f = gguf::GgufFile::open(g.write(td.path, "vis", 1)[0], err);
        pack::PackPlan plan;
        CHECK(!pack::build_plan(*f, "x", plan, err));
        CHECK(has(err, "vision"));
    }
    // a single-file (non-split) model with the engram inside works too
    {
        SynthGguf g = tm.build(false);
        std::string err;
        auto f = gguf::GgufFile::open(g.write(td.path, "single", 1)[0], err);
        pack::PackPlan plan;
        CHECK(pack::build_plan(*f, "single.gguf", plan, err));
        CHECK(plan.engram.src != nullptr);
        CHECK_EQ(plan.engram.src->shard, 0u);
    }
}

MAAVO_TEST(pack_dense_tensors_are_in_execution_order) {
    Fixture fx;
    std::vector<std::pair<int, int>> seq;   // (layer-or-big, rank) of the "dense" region
    std::uint64_t prev = 0;
    bool first = true;
    int prev_layer = -1;
    bool head_seen = false;
    for (const auto& t : fx.plan.tensors) {
        if (t.region != "dense") continue;
        if (!first) CHECK(t.offset > prev);
        first = false;
        prev = t.offset;
        if (t.cls.layer < 0) head_seen = true;
        else {
            CHECK(!head_seen);                 // the head follows the last layer
            CHECK(t.cls.layer >= prev_layer);  // layers ascend
            prev_layer = t.cls.layer;
        }
    }
    CHECK(head_seen);
    CHECK_EQ(prev_layer, 1);   // layer 2 is the MTP layer: its dense tensors are in region "mtp"
    int mtp_n = 0;
    for (const auto& t : fx.plan.tensors)
        if (t.region == "mtp") { CHECK_EQ(t.cls.layer, 2); ++mtp_n; }
    CHECK(mtp_n >= 8);
    // the MTP prologue (enorm, hnorm, eh_proj) comes first inside the mtp region
    const auto it = std::find_if(fx.plan.tensors.begin(), fx.plan.tensors.end(), [](const pack::TensorPlan& t) { return t.region == "mtp"; });
    CHECK_EQ(it->src->name, std::string("blk.2.nextn.enorm.weight"));
}

// ---- the two CLI tools, run as real processes
namespace {
std::string tool_path(const char* name) { return platform::exe_dir() + "/" + name; }
bool tools_available() {
    return platform::path_exists(tool_path("maavo-pack")) && platform::path_exists(tool_path("maavo-inspect"));
}
}

MAAVO_TEST(cli_pack_dry_run_then_pack_verify_then_inspect) {
    if (!tools_available()) {
        std::printf("SKIPPED: %s or %s missing (build the maavo-pack and maavo-inspect targets)\n",
                    tool_path("maavo-pack").c_str(), tool_path("maavo-inspect").c_str());
        return;
    }
    TempDir td;
    TinyModel tm;
    SynthGguf g = tm.build(true);
    const auto paths = g.write(td.path, "Tiny-UD-IQ4_XS", 2);
    const std::string out = td.file("cli.maavo");

    // dry run: prints the plan, writes nothing
    auto r = platform::run_command(tool_path("maavo-pack"), {paths[0], out, "--dry-run"});
    CHECK(r.ok);
    CHECK(has(r.output, "layout plan"));
    CHECK(has(r.output, "kvdata"));
    CHECK(has(r.output, "experts"));
    CHECK(has(r.output, "engram reference (NOT copied)"));
    CHECK(has(r.output, "nothing written"));
    CHECK(!platform::path_exists(out));
    // the dry run's predicted size is the real size
    const std::string key = "pack file size: ";
    const auto at = r.output.find(key);
    CHECK(at != std::string::npos);
    const std::uint64_t predicted = std::stoull(r.output.substr(at + key.size()));

    r = platform::run_command(tool_path("maavo-pack"), {paths[0], out, "--verify", "--quiet"});
    if (!r.ok) throw mft::CheckFailure("maavo-pack failed: " + r.output);
    CHECK(has(r.output, "VERIFY OK"));
    CHECK(has(r.output, "expert slices compared byte for byte  : 72"));
    CHECK_EQ(static_cast<std::uint64_t>(platform::file_size(out)), predicted);
    CHECK(!platform::path_exists(out + ".tmp"));

    // refuses to overwrite without --force
    r = platform::run_command(tool_path("maavo-pack"), {paths[0], out, "--quiet"});
    CHECK(!r.ok);
    CHECK(has(r.output, "exists"));
    r = platform::run_command(tool_path("maavo-pack"), {paths[0], out, "--verify-only", "--quiet"});
    CHECK(r.ok);
    CHECK(has(r.output, "VERIFY OK"));

    // inspect: GGUF and pack
    r = platform::run_command(tool_path("maavo-inspect"), {paths[0]});
    CHECK(r.ok);
    CHECK(has(r.output, "routed experts (all layers)"));
    CHECK(has(r.output, "engram (per_layer_token_embd)"));
    CHECK(has(r.output, "of which MTP layer"));
    CHECK(has(r.output, "tokenizer.ggml.tokens"));
    CHECK(has(r.output, "match"));
    r = platform::run_command(tool_path("maavo-inspect"), {out, "--no-tensors"});
    CHECK(r.ok);
    CHECK(has(r.output, "maavo pack v0"));
    CHECK(has(r.output, "Engram reference"));
    CHECK(has(r.output, "layer  2:   8 experts"));

    // unknown types: listed and flagged, exit 3
    SynthGguf u;
    u.kv_str("general.architecture", "x");
    u.add_raw_tensor("weird.weight", 4242, {64}, 32);
    const auto up = u.write(td.path, "unk", 1);
    r = platform::run_command(tool_path("maavo-inspect"), {up[0]});
    CHECK(!r.ok);
    CHECK_EQ(r.exit_code, 3);
    CHECK(has(r.output, "UNKNOWN(4242)"));
    CHECK(has(r.output, "UNKNOWN TYPE 4242"));
    // and maavo-pack refuses it
    r = platform::run_command(tool_path("maavo-pack"), {up[0], td.file("u.maavo"), "--dry-run"});
    CHECK(!r.ok);
}

// ---- real model: layout plan only (header read, nothing written)
MAAVO_TEST(pack_real_ud_iq4_xs_layout_plan) {
    std::string p;
    if (const char* e = std::getenv("MAAVO_REAL_GGUF")) p = e;
    else if (const char* home = std::getenv("HOME")) {
        std::error_code ec;
        const fs::path snaps = fs::path(home) / ".cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots";
        for (const auto& s : fs::directory_iterator(snaps, ec)) {
            const fs::path c = s.path() / "UD-IQ4_XS" / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
            if (fs::exists(c, ec)) p = c.string();
        }
    }
    if (p.empty() || !fs::exists(p)) {
        std::printf("SKIPPED: real UD-IQ4_XS GGUF missing\n");
        return;
    }
    std::string err;
    auto g = gguf::GgufFile::open(p, err);
    CHECK(g != nullptr);
    pack::PackPlan plan;
    if (!pack::build_plan(*g, p, plan, err) || !pack::finish_header(plan, err)) throw mft::CheckFailure(err);
    CHECK_EQ(plan.expert_layers.size(), 41u);
    std::uint64_t units = 0;
    for (const auto& l : plan.expert_layers) {
        CHECK_EQ(l.n_experts, 256u);
        CHECK_EQ(l.unit_bytes % 4096, 0u);
        units += l.n_experts;
    }
    CHECK_EQ(units, 41u * 256u);
    CHECK_EQ(plan.expert_layers[0].unit_bytes, 1703936u);    // IQ4_XS gate+up, Q4_K down
    CHECK_EQ(plan.expert_layers[40].unit_bytes, 2162688u);   // MTP layer: all Q5_K
    CHECK(plan.expert_layers[40].is_mtp);
    CHECK(plan.engram.src != nullptr);
    CHECK_EQ(plan.engram.src->n_bytes, 11520258048ull);
    CHECK_EQ(plan.engram.src->shard, 1u);
    CHECK_EQ(plan.data_bytes % 4096, 0u);
    CHECK_EQ((16 + plan.header_bytes) % 4096, 0u);
}

MAAVO_TEST(pack_header_corruption_never_crashes_the_reader) {
    Fixture fx;
    const auto raw = read_all(fx.pack_path);
    const std::string t = fx.td.file("fz.maavo");
    pack::PackOpenOptions po;
    po.resolve_engram = false;
    std::uint64_t s = 1234567890123456789ull;
    std::size_t refused = 0;
    for (int i = 0; i < 1500; ++i) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        auto b = raw;
        const std::size_t at = static_cast<std::size_t>(s % 30000) % (16 + 30000);
        if (at < b.size()) b[at] = static_cast<std::uint8_t>(s >> 40);
        write_all(t, b);
        std::string err;
        auto f = pack::PackFile::open(t, err, po);
        if (!f) { CHECK(!err.empty()); ++refused; continue; }
        // an accepted file must still serve every table lookup safely
        for (int layer : f->expert_layers())
            for (std::uint32_t e = 0; e < f->n_experts(layer); ++e) {
                const auto u = f->expert_unit(layer, e);
                CHECK(u.has_value());
                CHECK(u->gate.data >= f->base() && u->down.data + u->down.bytes <= f->base() + f->file_size());
            }
    }
    CHECK(refused > 0);
    // truncation at every 4 KiB boundary and a few odd sizes
    for (std::size_t n = 0; n < raw.size(); n += 4093) {
        std::vector<std::uint8_t> b(raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(n));
        write_all(t, b);
        std::string err;
        auto f = pack::PackFile::open(t, err, po);
        CHECK(f == nullptr);
    }
}

// The real model's pack header (41 x 256 expert units, 912 tensors, 70 KVs) is a
// ~2.4 MB JSON. Write only that header into a SPARSE file of the full pack size
// (no data is written or read) and open it with the reader: exercises header
// generation, parsing, all structural validation and the engram reference
// against the real shard 2, at real scale, without converting anything.
MAAVO_TEST(pack_real_header_at_full_scale_in_a_sparse_file) {
    std::string p;
    if (const char* e = std::getenv("MAAVO_REAL_GGUF")) p = e;
    else if (const char* home = std::getenv("HOME")) {
        std::error_code ec;
        const fs::path snaps = fs::path(home) / ".cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots";
        for (const auto& s : fs::directory_iterator(snaps, ec)) {
            const fs::path c = s.path() / "UD-IQ4_XS" / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
            if (fs::exists(c, ec)) p = c.string();
        }
    }
    if (p.empty() || !fs::exists(p)) {
        std::printf("SKIPPED: real UD-IQ4_XS GGUF missing\n");
        return;
    }
    std::string err;
    auto g = gguf::GgufFile::open(p, err);
    CHECK(g != nullptr);
    pack::PackPlan plan;
    if (!pack::build_plan(*g, p, plan, err) || !pack::finish_header(plan, err)) throw mft::CheckFailure(err);

    TempDir td;
    const std::string out = td.file("real_header.maavo");
    {
        std::vector<std::uint8_t> head(16);
        std::memcpy(head.data(), pack::kMagic, 8);
        const std::uint32_t ver = 0, hb = static_cast<std::uint32_t>(plan.header_bytes);
        std::memcpy(head.data() + 8, &ver, 4);
        std::memcpy(head.data() + 12, &hb, 4);
        head.insert(head.end(), plan.header_json.begin(), plan.header_json.end());
        CHECK(write_all(out, head));
        std::error_code ec;
        fs::resize_file(out, plan.file_bytes(), ec);   // sparse: allocates nothing
        if (ec) {
            std::printf("SKIPPED: cannot create a sparse file of %llu bytes here: %s\n",
                        static_cast<unsigned long long>(plan.file_bytes()), ec.message().c_str());
            return;
        }
    }
    const auto t0 = platform::now_ns();
    auto f = open_pack(out);
    const double ms = static_cast<double>(platform::now_ns() - t0) / 1e6;
    std::printf("  (real-scale header open: %.1f ms, header %llu bytes)\n", ms,
                static_cast<unsigned long long>(f->header_bytes()));
    CHECK_EQ(f->file_size(), plan.file_bytes());
    CHECK_EQ(f->tensors().size(), 912u);
    CHECK_EQ(f->expert_layers().size(), 41u);
    CHECK_EQ(f->n_experts(0), 256u);
    CHECK_EQ(f->unit_bytes(40), 2162688u);
    CHECK(f->engram_resolved());                 // the real shard 2 was mapped and matched
    CHECK_EQ(f->engram().bytes, 11520258048ull);
    CHECK_EQ(f->kv_string("general.architecture").value_or(""), std::string("qwen4exp"));
    CHECK_EQ(f->kv_u64("qwen4exp.block_count").value_or(0), 41u);
    const auto toks = f->kv_region("tokenizer.ggml.tokens");
    CHECK(toks.has_value());
    CHECK_EQ(toks->count, 248320u);
    for (int layer : f->expert_layers())
        for (std::uint32_t e : {0u, 17u, 255u}) {
            const auto u = f->expert_unit(layer, e);
            CHECK(u.has_value());
            CHECK_EQ(u->offset % 4096, 0u);
        }
}

// A 24 MiB tensor crosses the writer's 8 MiB write chunk several times, and a ~7 MB
// string array is streamed to its KV region in 1 MiB pieces. (The verifier's 64 MiB
// compare step is not crossed here.)
MAAVO_TEST(pack_large_spans_cross_write_chunks) {
    TempDir td;
    TinyModel tm;
    SynthGguf g = tm.build(false);
    g.add_tensor("output_norm.weight", quant::GGML_F32, {6291456});          // 24 MiB, dense head
    std::vector<std::string> many;
    for (int i = 0; i < 400000; ++i) many.push_back("merge_" + std::to_string(i) + " x");   // ~7 MB string array
    g.kv_arr_str("tokenizer.ggml.merges", many);
    std::string err;
    auto gf = gguf::GgufFile::open(g.write(td.path, "big", 1)[0], err);
    CHECK(gf != nullptr);
    pack::PackPlan plan;
    if (!pack::build_plan(*gf, "big.gguf", plan, err) || !pack::finish_header(plan, err)) throw mft::CheckFailure(err);
    const std::string out = td.file("big.maavo");
    if (!pack::write_pack(plan, out, pack::WriteOptions(), err)) throw mft::CheckFailure(err);
    auto p = open_pack(out);
    pack::VerifyReport rep;
    if (!pack::verify_pack(*p, *gf, pack::VerifyOptions(), rep, err)) throw mft::CheckFailure(err);
    CHECK(rep.bytes_compared > (24u << 20));
    CHECK(rep.kv_region_bytes_compared > (6u << 20));
    // the 24 MiB tensor sits in the dense head, 256-aligned, after all layers
    const pack::PackTensor* t = p->find_tensor("output_norm.weight");
    CHECK(t && t->has_data);
    CHECK_EQ(t->bytes, 6291456ull * 4);
    CHECK_EQ(t->offset % 256, 0u);
}
