// Speculative greedy decoding with the native MTP block (M5.2) must reproduce plain greedy decoding token for token: 9 maavo-run prompts
// (bench/prompts) plus 3 multilingual prompts of the M5.1 study, chat template with thinking on, fixed k = 1, 2, 3 and adaptive k.
// A second case runs the full-vocabulary draft head (one launch per draft step). Skips with a reason when the model file is missing.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

#include "core/gguf/gguf.h"
#include "core/tokenizer/chat_template.h"
#include "core/tokenizer/tokenizer.h"
#include "engine/engine.h"
#include "engine/spec.h"
#include "test_framework.h"

namespace fs = std::filesystem;
using namespace maavo;

namespace {
std::string find_model() {
    if (const char* e = std::getenv("MAAVO_IQ2_MODEL")) return e;
    const char* home = std::getenv("HOME");
    if (!home) return {};
    const fs::path c = fs::path(home) / "ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf";
    std::error_code ec;
    return fs::exists(c, ec) ? c.string() : std::string();
}

// UD-IQ4_XS: its MTP block (block 40) stores every dense weight, including hc_attn_up / hc_ffn_up / nextn.hc_head_up, as Q5_K (M4.1b).
std::string find_iq4xs_model() {
    if (const char* e = std::getenv("MAAVO_IQ4XS_MODEL")) return e;
    const char* home = std::getenv("HOME");
    if (!home) return {};
    std::error_code ec;
    const fs::path snaps = fs::path(home) / ".cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots";
    if (!fs::is_directory(snaps, ec)) return {};
    for (const auto& d : fs::directory_iterator(snaps, ec)) {
        const fs::path c = d.path() / "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
        if (fs::exists(c, ec)) return c.string();
    }
    return {};
}

std::string slurp(const std::string& p) {
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    std::string t = ss.str();
    while (!t.empty() && (t.back() == '\n' || t.back() == '\r')) t.pop_back();
    return t;
}

const char* kPrompts[] = {"bench/prompts/chat_1.txt", "bench/prompts/chat_2.txt", "bench/prompts/chat_3.txt", "bench/prompts/code_1.txt", "bench/prompts/code_2.txt", "bench/prompts/code_3.txt",
                          "bench/prompts/math_1.txt", "bench/prompts/math_2.txt", "bench/prompts/math_3.txt", "bench/mtp_study/prompts/ml_de.txt", "bench/mtp_study/prompts/ml_zh.txt",
                          "bench/mtp_study/prompts/ml_sv.txt"};

struct Fx {
    std::unique_ptr<gguf::GgufFile> file;
    std::unique_ptr<tok::Tokenizer> tk;
    std::unique_ptr<engine::Engine> eng;
};

bool open_fx(Fx& f, int mtp_vocab, std::string& err, bool iq4xs = false) {
    const std::string path = iq4xs ? find_iq4xs_model() : find_model();
    if (path.empty()) { std::printf("SKIPPED: %s model missing (set %s)\n", iq4xs ? "UD-IQ4_XS" : "UD-IQ2_XXS", iq4xs ? "MAAVO_IQ4XS_MODEL" : "MAAVO_IQ2_MODEL"); return false; }
    f.file = gguf::GgufFile::open(path, err);
    if (!f.file) return false;
    f.tk = tok::Tokenizer::from_gguf(*f.file, err);
    if (!f.tk) return false;
    engine::EngineOptions eo;
    eo.prefill_chunk = 0;   // M6.2: batched prefill (default) is not under test here
    eo.max_ctx = 1024;
    eo.verbose = false;
    eo.exec = engine::ExecMode::Window;
    eo.persistent_coop = true;
    eo.mtp = true;
    eo.mtp_vocab = mtp_vocab;
    eo.mtp_vocab_list = "config/draft_vocab_corpus.i32";
    f.eng = engine::Engine::open(*f.file, eo, err);
    return f.eng != nullptr;
}

std::vector<std::int32_t> prompt_ids(Fx& f, const std::string& path) {
    tok::ChatRequest req;
    tok::ChatMessage m;
    m.role = "user";
    m.content = slurp(path);
    CHECK(!m.content.empty());
    req.messages.push_back(m);
    req.add_generation_prompt = true;
    std::string text, err;
    CHECK(tok::render_chat(req, text, err));
    return f.tk->encode(text, true, false);
}

// returns the number of mismatching runs
int exact_case(Fx& f, int n_new, const std::vector<int>& ks, bool adaptive, std::size_t first, std::size_t last, long* rounds_out) {
    int bad = 0;
    auto eog = [&](std::int32_t t) { return f.tk->is_eog(t); };
    for (std::size_t pi = first; pi < last; ++pi) {
        const std::vector<std::int32_t> ids = prompt_ids(f, kPrompts[pi]);
        const std::vector<std::int32_t> ref = engine::generate_plain(*f.eng, ids, n_new, eog);
        CHECK(ref.size() >= 16);
        auto run = [&](const engine::SpecConfig& sc, const char* what) {
            engine::SpecStats st;
            const std::vector<std::int32_t> out = engine::generate_spec(*f.eng, ids, n_new, eog, sc, st);
            if (rounds_out) *rounds_out += st.rounds;
            if (out != ref) {
                ++bad;
                std::size_t i = 0;
                while (i < out.size() && i < ref.size() && out[i] == ref[i]) ++i;
                std::printf("MISMATCH %s %s: first difference at generated token %zu (spec %d, plain %d), lengths %zu vs %zu\n", kPrompts[pi], what, i, i < out.size() ? out[i] : -1,
                            i < ref.size() ? ref[i] : -1, out.size(), ref.size());
            }
        };
        for (int k : ks) {
            engine::SpecConfig sc;
            sc.k = k;
            run(sc, k == 1 ? "k=1" : k == 2 ? "k=2" : "k=3");
        }
        if (adaptive) {
            engine::SpecConfig sc;
            sc.adaptive = true;
            run(sc, "adaptive");
        }
    }
    return bad;
}
} // namespace

MAAVO_TEST(spec_exact_reduced_head) {
    Fx f;
    std::string err;
    if (!open_fx(f, 8192, err)) {
        if (!err.empty()) std::printf("SKIPPED or failed: %s\n", err.c_str());
        CHECK(err.empty());
        return;
    }
    CHECK(f.eng->mtp_enabled());
    long rounds = 0;
    const int bad = exact_case(f, 192, {1, 2, 3}, true, 0, sizeof(kPrompts) / sizeof(kPrompts[0]), &rounds);
    std::printf("reduced head (V = %d): %ld speculative rounds, %d mismatching runs\n", f.eng->mtp_head_rows(), rounds, bad);
    CHECK(rounds > 100);
    CHECK(bad == 0);
}

MAAVO_TEST(spec_exact_full_head) {
    Fx f;
    std::string err;
    if (!open_fx(f, 0, err)) {
        if (!err.empty()) std::printf("SKIPPED or failed: %s\n", err.c_str());
        CHECK(err.empty());
        return;
    }
    CHECK(f.eng->mtp_head_rows() == static_cast<int>(f.eng->config().n_vocab));
    long rounds = 0;
    const int bad = exact_case(f, 96, {3}, true, 0, 12, &rounds);
    std::printf("full head: %ld speculative rounds, %d mismatching runs\n", rounds, bad);
    CHECK(bad == 0);
}

// The Q5_K hc up path of the window / MTP kernels (M4.1b): the draft runs block 40 of UD-IQ4_XS with Q5_K up projections. A wrong up projection would not change
// the verified output (the verify pass decides), so besides exactness the test requires that the drafts are mostly right: with a broken block the
// first draft is accepted in far fewer rounds.
MAAVO_TEST(spec_iq4xs_q5k_hc_up) {
    Fx f;
    std::string err;
    if (!open_fx(f, 8192, err, true)) {
        if (!err.empty()) std::printf("SKIPPED or failed: %s\n", err.c_str());
        CHECK(err.empty());
        return;
    }
    CHECK(f.eng->mtp_enabled());
    const std::vector<std::int32_t> ids = prompt_ids(f, kPrompts[0]);
    auto eog = [&](std::int32_t t) { return f.tk->is_eog(t); };
    const std::vector<std::int32_t> ref = engine::generate_plain(*f.eng, ids, 96, eog);
    engine::SpecConfig sc;
    sc.k = 2;
    engine::SpecStats st;
    const std::vector<std::int32_t> out = engine::generate_spec(*f.eng, ids, 96, eog, sc, st);
    std::printf("IQ4_XS Q5_K hc up: %ld rounds, d1 accepted %ld of %ld\n", st.rounds, st.accepted[1], st.reached[1]);
    CHECK(out == ref);
    CHECK(st.reached[1] > 20);
    CHECK(st.accepted[1] * 10 >= st.reached[1] * 3);
}
