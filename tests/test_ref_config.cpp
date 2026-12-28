// ModelConfig: from_gguf on synthetic and real files, validate() on the supported layout (task M2.1).
#include <cstdlib>
#include <filesystem>
#include <string>

#include "core/gguf/gguf.h"
#include "models/qwen4/config.h"
#include "gguf_writer.h"
#include "test_framework.h"

using maavo::model::ModelConfig;
using namespace maavo_tests;
namespace fs = std::filesystem;

namespace {
std::string real_shard1() {
    const char* home = std::getenv("HOME");
    if (!home) return "";
    std::error_code ec;
    const fs::path snaps = fs::path(home) / ".cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots";
    if (!fs::exists(snaps, ec)) return "";
    for (const auto& s : fs::directory_iterator(snaps, ec)) {
        const fs::path p = s.path() / "UD-IQ4_XS" / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
        if (fs::exists(p, ec)) return p.string();
    }
    return "";
}

// The supported layout with the real model's values, built by hand.
ModelConfig real_values() {
    ModelConfig c;
    c.arch = "qwen4exp";
    c.n_layer_all = 41; c.n_nextn = 1; c.n_layer = 40; c.context_length = 262144;
    c.n_embd = 2048; c.n_vocab = 248320; c.rms_eps = 1e-6f;
    c.n_head = 16; c.n_head_kv = 2; c.head_dim = 256; c.n_rot = 64; c.rope_freq_base = 1e7f;
    c.rope_sections[0] = 11; c.rope_sections[1] = 11; c.rope_sections[2] = 10; c.rope_sections[3] = 0;
    c.idx_n_head = 4; c.idx_head_dim = 128; c.idx_top_k = 2048;
    c.n_expert = 256; c.n_expert_used = 8; c.n_ff_exp = 512; c.n_ff_shexp = 512;
    c.ssm_conv_kernel = 4; c.ssm_d_state = 128; c.ssm_n_group = 16; c.ssm_dt_rank = 32; c.ssm_d_inner = 4096;
    c.hc = 4; c.hc_lr = 256;
    c.ple_layers = {1}; c.ple_ngram = 3; c.ple_heads_per_ngram = 8; c.ple_conv_kernel = 4;
    c.ple_eos_token = 248044; c.ple_image_token = 248056; c.ple_head_dim = 128;
    c.ple_multipliers = {1, 2, 3};
    for (int h = 0; h < 16; ++h) { c.ple_head_offsets.push_back(1000u * static_cast<unsigned>(h)); c.ple_head_vocab.push_back(997); }
    for (int il = 0; il < 41; ++il) {
        const bool qsa = il == 40 || il % 4 == 3;
        c.recurrent.push_back(qsa ? 0 : 1);
        c.compress_ratios.push_back(qsa ? 4 : 0);
    }
    return c;
}
} // namespace

MAAVO_TEST(ref_config_validate_accepts_the_supported_layout_and_names_the_first_mismatch) {
    ModelConfig c = real_values();
    std::string err;
    CHECK(c.validate(err));
    CHECK_EQ(c.n_layer, 40u);
    CHECK_EQ(c.hc_dim(), 8192u);
    CHECK_EQ(c.gdn_conv_dim(), 8192u);
    CHECK_EQ(c.q_total(), 4096u);
    CHECK_EQ(c.kv_total(), 512u);
    CHECK_EQ(c.ple_n_heads(), 16u);
    CHECK(c.is_recurrent(0) && c.is_recurrent(2) && !c.is_recurrent(3));
    CHECK(c.is_qsa(3) && c.is_qsa(39) && c.is_qsa(40) && !c.is_qsa(0));
    CHECK_EQ(c.kpool(3), 4);
    CHECK_EQ(c.kpool(0), 0);
    CHECK_EQ(c.mtp_layer(), 40);
    CHECK(c.is_ple(1) && !c.is_ple(0));
    // each broken field is refused with a message that names it
    struct Case { const char* what; void (*mutate)(ModelConfig&); const char* expect; };
    const Case cases[] = {
        {"arch", [](ModelConfig& m) { m.arch = "llama"; }, "architecture"},
        {"ratio", [](ModelConfig& m) { m.compress_ratios[3] = 8; }, "compress ratio"},
        {"rope", [](ModelConfig& m) { m.rope_freq_base = 1e4f; }, "freq_base"},
        {"eps", [](ModelConfig& m) { m.rms_eps = 1e-5f; }, "epsilon"},
        {"sections", [](ModelConfig& m) { m.rope_sections[0] = 12; }, "dimension_sections"},
        {"pattern length", [](ModelConfig& m) { m.recurrent.pop_back(); }, "pattern"},
        {"ple heads", [](ModelConfig& m) { m.ple_head_vocab.pop_back(); }, "head_vocab"},
        {"recurrent with ratio", [](ModelConfig& m) { m.compress_ratios[0] = 4; }, "recurrent"},
    };
    for (const Case& k : cases) {
        ModelConfig m = real_values();
        k.mutate(m);
        std::string e;
        CHECK(!m.validate(e));
        if (e.find(k.expect) == std::string::npos) std::printf("  case %s: message was '%s'\n", k.what, e.c_str());
        CHECK(e.find(k.expect) != std::string::npos);
    }
}

MAAVO_TEST(ref_config_from_gguf_reports_missing_keys_instead_of_defaulting) {
    TinyModel tm;
    SynthGguf g = tm.build(false);  // has block_count etc. but none of the attention / MoE / GDN KVs
    TempDir td;
    const auto paths = g.write(td.path, "tiny", 1);
    std::string err;
    auto f = maavo::gguf::GgufFile::open(paths[0], err);
    CHECK(f != nullptr);
    ModelConfig c;
    CHECK(!ModelConfig::from_gguf(*f, c, err));
    CHECK(!err.empty());
}

MAAVO_TEST(ref_config_real_model_values_and_pattern) {
    const std::string model = real_shard1();
    if (model.empty()) { std::printf("  (skipped: real model not present)\n"); return; }
    std::string err;
    auto f = maavo::gguf::GgufFile::open(model, err);
    CHECK(f != nullptr);
    ModelConfig c;
    CHECK(ModelConfig::from_gguf(*f, c, err));
    CHECK(c.validate(err));
    CHECK_EQ(c.n_vocab, 248320u);
    CHECK_EQ(c.n_layer, 40u);
    CHECK_EQ(c.n_expert, 256u);
    CHECK_EQ(c.n_expert_used, 8u);
    CHECK_EQ(c.idx_top_k, 2048u);
    CHECK_EQ(c.ple_eos_token, 248044u);
    int gdn = 0, qsa = 0;
    for (std::uint32_t il = 0; il < c.n_layer; ++il) {
        if (c.is_recurrent(il)) ++gdn; else ++qsa;
        // the pattern is 3 x GDN then QSA
        CHECK_EQ(c.is_qsa(il), il % 4 == 3);
    }
    CHECK_EQ(gdn, 30);
    CHECK_EQ(qsa, 10);
    CHECK(c.is_qsa(40));  // the MTP block
}
