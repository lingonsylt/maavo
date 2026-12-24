// Speculative greedy decoding with the native MTP block (M5.2) must reproduce plain greedy decoding token for token: 9 maavo-run prompts
// (bench/prompts) plus 3 multilingual prompts of the M5.1 study, chat template with thinking on, fixed k = 1, 2, 3 and adaptive k.
// A second case runs the full-vocabulary draft head (one launch per draft step). Skips with a reason when the model file is missing.
#include <algorithm>
#include <cstdio>
#include <cstring>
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
#include "gpu_pool.h"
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

// M7.5: the engine comes from the shared pool (gpu_pool.h): a subtest asking for the same model and options as the previous one reuses the open engine after reset().
struct Fx {
    gguf::GgufFile* file = nullptr;
    tok::Tokenizer* tk = nullptr;
    engine::Engine* eng = nullptr;
};

bool open_fx(Fx& f, int mtp_vocab, std::string& err, bool iq4xs = false) {
    const std::string path = iq4xs ? find_iq4xs_model() : find_model();
    if (path.empty()) { std::printf("SKIPPED: %s model missing (set %s)\n", iq4xs ? "UD-IQ4_XS" : "UD-IQ2_XXS", iq4xs ? "MAAVO_IQ4XS_MODEL" : "MAAVO_IQ2_MODEL"); return false; }
    const engine::EngineOptions eo = gputest::iq2w_options(mtp_vocab);   // M7.5: canonical options, so that the reduced-head test shares its engine with the window and spec-sampling tests
    f.eng = gputest::pool_engine(path, eo, err);
    if (!f.eng) return false;
    f.file = gputest::pool().file.get();
    f.tk = gputest::pool_tokenizer(err);
    return f.tk != nullptr;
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

// Replay the same position with every supported draft count. Check the
// caller's tail as well as the tokens, including catch-up without a result.
static void check_draft_counts(Fx& f) {
    auto& e = *f.eng;
    e.reset();
    const auto ids = prompt_ids(f, kPrompts[0]);
    const auto next = engine::prefill_window(e, ids, true);
    const int pos = e.mtp_past(), hs = -1;
    std::int32_t expected[4] = {-1, -1, -1, -1};
    e.mtp_draft(pos, &next, &hs, 1, 4, expected);
    for (auto t : expected) CHECK(t >= 0 && t < static_cast<int>(e.config().n_vocab));
    for (int n = 0; n <= 4; ++n) {
        std::int32_t out[5] = {-1, -1, -1, -1, -1};
        e.mtp_draft(pos, &next, &hs, 1, n, n ? out : nullptr);
        CHECK(e.mtp_past() == pos + 1);
        for (int i = 0; i < 5; ++i) CHECK(out[i] == (i < n ? expected[i] : -1));
    }
}

MAAVO_TEST(spec_exact_reduced_head) {
    Fx f;
    std::string err;
    if (!open_fx(f, 8192, err)) {
        if (!err.empty()) std::printf("SKIPPED or failed: %s\n", err.c_str());
        CHECK(err.empty());
        return;
    }
    CHECK(f.eng->mtp_enabled());
    check_draft_counts(f);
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
    check_draft_counts(f);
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

// Quick tier only (M7.5; not part of the gpu_spec ctest entry, whose prefix is spec_): the same exactness property on 3 prompts, fixed k = 2 and adaptive k, 64 tokens, on the shared engine.
// spec_exact_reduced_head covers 12 prompts, k = 1, 2, 3 and adaptive with 192 tokens each.
MAAVO_TEST(quick_spec_exact) {
    Fx f;
    std::string err;
    if (!open_fx(f, 8192, err)) {
        if (!err.empty()) std::printf("SKIPPED or failed: %s\n", err.c_str());
        CHECK(err.empty());
        return;
    }
    CHECK(f.eng->mtp_enabled());
    long rounds = 0;
    int bad = 0;
    auto eog = [&](std::int32_t t) { return f.tk->is_eog(t); };
    for (std::size_t pi : {std::size_t(0), std::size_t(3), std::size_t(6)}) {   // chat_1, code_1, math_1
        const std::vector<std::int32_t> ids = prompt_ids(f, kPrompts[pi]);
        const std::vector<std::int32_t> ref = engine::generate_plain(*f.eng, ids, 64, eog);
        CHECK(ref.size() >= 16);
        for (int k : {2, 0}) {
            engine::SpecConfig sc;
            if (k) sc.k = k; else sc.adaptive = true;
            engine::SpecStats st;
            const std::vector<std::int32_t> out = engine::generate_spec(*f.eng, ids, 64, eog, sc, st);
            rounds += st.rounds;
            if (out != ref) { ++bad; std::printf("MISMATCH %s k=%d\n", kPrompts[pi], k); }
        }
    }
    std::printf("quick spec: %ld rounds, %d mismatching runs\n", rounds, bad);
    CHECK(rounds > 30);
    CHECK(bad == 0);
}

// M9.5b: a speculative request that ends mid-window must leave the engine where plain decode of the same request leaves it: the same n_past (the last delivered token is not evaluated)
// and the MTP cache in step with it. Otherwise the next turn cannot continue the live state and re-prefills the previous turn's tokens, so its KV rows (and tokens) differ from plain.
// max_new 17..28 ends the request at every offset of the 4-token windows, fixed k = 3 and adaptive.
MAAVO_TEST(quick_spec_end_state) {
    Fx f;
    std::string err;
    if (!open_fx(f, 8192, err)) {
        if (!err.empty()) std::printf("SKIPPED or failed: %s\n", err.c_str());
        CHECK(err.empty());
        return;
    }
    CHECK(f.eng->mtp_enabled());
    auto eog = [&](std::int32_t t) { return f.tk->is_eog(t); };
    const std::vector<std::int32_t> ids = prompt_ids(f, kPrompts[0]);
    int bad = 0, runs = 0;
    for (int mn = 17; mn <= 28; ++mn) {
        const std::vector<std::int32_t> ref = engine::generate_plain(*f.eng, ids, mn, eog);
        const int np_plain = f.eng->n_past();
        for (int k : {3, 0}) {
            engine::SpecConfig sc;
            if (k) sc.k = k; else sc.adaptive = true;
            engine::SpecStats st;
            const std::vector<std::int32_t> out = engine::generate_spec(*f.eng, ids, mn, eog, sc, st);
            ++runs;
            if (out != ref || f.eng->n_past() != np_plain || f.eng->mtp_past() != f.eng->n_past()) {
                ++bad;
                std::printf("MISMATCH max_new=%d k=%d: n_past %d (plain %d), mtp_past %d, tokens %s\n", mn, k, f.eng->n_past(), np_plain, f.eng->mtp_past(), out == ref ? "equal" : "differ");
            }
        }
    }
    for (int space = 0; space <= 4; ++space) {
        engine::GenParams gp;
        gp.max_new = 10;
        gp.ctx_limit = static_cast<int>(ids.size()) + space;
        std::vector<std::int32_t> ref;
        const auto plain = engine::generate(*f.eng, ids, gp, eog, nullptr, nullptr, {}, &ref);
        CHECK(plain.context_limited && plain.stop == engine::GenStop::MaxTokens);
        const auto history = f.eng->sequence();
        const auto snapshot = f.eng->state_snapshot();
        for (int k : {1, 2, 3, 0}) {
            engine::SpecConfig sc;
            if (k) sc.k = k; else sc.adaptive = true;
            std::vector<std::int32_t> out;
            const auto o = engine::generate(*f.eng, ids, gp, eog, &sc, nullptr, {}, &out);
            CHECK(o.stop == plain.stop && o.context_limited && out == ref);
            CHECK(f.eng->sequence() == history && f.eng->n_past() == gp.ctx_limit && f.eng->mtp_past() == gp.ctx_limit);
            const auto actual = f.eng->state_snapshot();
            CHECK(actual.size() == snapshot.size());
            for (std::size_t i = 0; i < snapshot.size(); ++i)
                CHECK(actual[i].data.size() == snapshot[i].data.size() &&
                      (actual[i].data.empty() || !std::memcmp(actual[i].data.data(), snapshot[i].data.data(), actual[i].data.size() * sizeof(float))));
        }
    }
    std::printf("quick spec end state: %d runs, %d mismatching\n", runs, bad);
    CHECK(bad == 0);
}

// V7: the rows of the draft head that follow the request. Every row must hold the model file's bytes for its token after any sequence of requests, the rows must depend on the request only,
// quantized embedding rows must give the drafts of the F32 table, and the greedy output must stay the plain one.
static void request_rows_case(const std::string& path) {
    std::vector<std::vector<std::int32_t>> drafts[2], rows[2];
    for (int q = 0; q < 2; ++q) {
        engine::EngineOptions eo = gputest::iq2w_options(8192);
        eo.mtp_request_rows = 512;
        eo.mtp_quant_emb = q == 1;
        std::string err;
        Fx f;
        f.eng = gputest::pool_engine(path, eo, err);
        if (!f.eng) std::printf("open failed: %s\n", err.c_str());
        CHECK(f.eng != nullptr);
        f.tk = gputest::pool_tokenizer(err);
        engine::Engine& e = *f.eng;
        CHECK(e.mtp_rows_audit() == 0);
        const auto base = e.mtp_row_tokens();
        auto eog = [&](std::int32_t t) { return f.tk->is_eog(t); };
        for (int pass = 0; pass < 2; ++pass)                    // the second pass meets rows left by other requests
            for (std::size_t pi : {std::size_t(3), std::size_t(10), std::size_t(11), std::size_t(3)}) {
                const auto ids = prompt_ids(f, kPrompts[pi]);
                const auto ref = engine::generate_plain(e, ids, 48, eog);
                engine::SpecConfig sc;
                sc.k = 3;
                engine::SpecStats st;
                CHECK(engine::generate_spec(e, ids, 48, eog, sc, st) == ref);
                CHECK(e.mtp_rows_audit() == 0);
                rows[q].push_back(e.mtp_row_tokens());
                drafts[q].push_back({static_cast<std::int32_t>(st.rounds), static_cast<std::int32_t>(st.accepted[1]), static_cast<std::int32_t>(st.accepted[2]), static_cast<std::int32_t>(st.accepted[3])});
                for (std::int32_t t : ids) CHECK(std::find(rows[q].back().begin(), rows[q].back().end(), t) != rows[q].back().end());   // fewer than 512 new tokens: all have a row
                engine::GenParams gp;                          // sampled: creates the sampler's maps on the first pass, updates them later
                gp.max_new = 24;
                gp.sampling.temperature = 1.0f;
                gp.seed = 5;
                std::vector<std::int32_t> a, b;
                engine::generate(e, ids, gp, eog, &sc, nullptr, {}, &a);
                CHECK(e.mtp_rows_audit() == 0);
                e.mtp_request_rows(nullptr, 0);                // back to the plain list
                CHECK(e.mtp_row_tokens() == base && e.mtp_rows_audit() == 0);
                engine::generate(e, ids, gp, eog, &sc, nullptr, {}, &b);
                CHECK(a == b);
            }
        for (std::size_t i = 0; i < 4; ++i) CHECK(rows[q][i] == rows[q][i + 4] && drafts[q][i] == drafts[q][i + 4]);
        CHECK(rows[q][0] == rows[q][3]);
        // ids outside the vocabulary (image positions) are skipped; more new tokens than rows: the latest ones win
        std::vector<std::int32_t> many;
        for (std::int32_t t = 100000; t < 101000; ++t) many.push_back(t);
        many.push_back(-1);
        many.push_back(static_cast<std::int32_t>(e.config().n_vocab));
        e.mtp_request_rows(many.data(), static_cast<int>(many.size()));
        const auto r = e.mtp_row_tokens();
        CHECK(e.mtp_rows_audit() == 0 && std::count_if(r.begin(), r.end(), [](std::int32_t t) { return t >= 100488 && t < 101000; }) == 512);
    }
    CHECK(rows[0] == rows[1] && drafts[0] == drafts[1]);
}

MAAVO_TEST(spec_request_rows) {   // token_embd Q5_K; the IQ2_XXS file has IQ4_NL there, which mtp_quant_emb refuses
    const std::string path = find_iq4xs_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ4_XS model missing (set MAAVO_IQ4XS_MODEL)\n"); return; }
    request_rows_case(path);
}
MAAVO_TEST(spec_request_rows_q8) {   // the abliterated file: token_embd and output Q8_0, its own MTP block
    std::string path;
    if (const char* e = std::getenv("MAAVO_AD_MODEL")) path = e;
    else if (const char* h = std::getenv("HOME")) path = std::string(h) + "/ai/models/gguf/qwen4-uncensored/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS.gguf";
    std::error_code ec;
    if (!fs::exists(path, ec)) path.clear();
    if (path.empty()) { std::printf("SKIPPED: the abliterated AD-IQ4_XS model is missing (set MAAVO_AD_MODEL)\n"); return; }
    request_rows_case(path);
}
