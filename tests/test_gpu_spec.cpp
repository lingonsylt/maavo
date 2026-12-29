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

// The sampling settings of the fused-round tests. [0]: greedy, [5] and [6]: settings the fused round leaves to the ordinary path (no top-k, penalties).
static std::vector<sampling::Params> round_settings() {
    std::vector<sampling::Params> sps(7);
    sps[1].temperature = 1.f; sps[1].top_k = 20; sps[1].top_p = 0.95f;
    sps[2].temperature = 0.7f; sps[2].top_k = 40; sps[2].top_p = 1.f;
    sps[3].temperature = 1.5f; sps[3].top_k = 5; sps[3].top_p = 0.5f; sps[3].min_p = 0.05f;
    sps[4].temperature = 1.f; sps[4].top_k = 1; sps[4].top_p = 0.95f;
    sps[5].temperature = 1.f; sps[5].top_k = 0; sps[5].top_p = 0.95f;
    sps[6] = sps[1]; sps[6].repeat_penalty = 1.1f; sps[6].penalty_last_n = 64;
    return sps;
}

// Task V2: every EngineOptions::round_opts mask must give the tokens of mask 0, greedy and sampled (same seed), for several filter settings and draft lengths, and leave the same end state.
MAAVO_TEST(quick_spec_round_opts) {
    Fx f;
    std::string err;
    if (!open_fx(f, 8192, err)) {
        if (!err.empty()) std::printf("SKIPPED or failed: %s\n", err.c_str());
        CHECK(err.empty());
        return;
    }
    struct Off { engine::Engine& e; ~Off() { e.debug_set_round_opts(0); } } off{*f.eng};
    auto eog = [&](std::int32_t t) { return f.tk->is_eog(t); };
    const std::vector<sampling::Params> sps = round_settings();
    const std::uint64_t fb0 = f.eng->stats().round_fallbacks;
    int runs = 0, bad = 0;
    long rounds = 0, fused = 0;
    for (std::size_t pi : {std::size_t(0), std::size_t(3), std::size_t(9)}) {
        const std::vector<std::int32_t> ids = prompt_ids(f, kPrompts[pi]);
        for (std::size_t s = 0; s < sps.size(); ++s)
            for (int k : {1, 2, 3, 0}) {
                engine::SpecConfig sc;
                if (k) sc.k = k; else { sc.adaptive = true; sc.static_cost = true; }
                engine::GenParams gp;
                gp.max_new = 49 + k;
                gp.sampling = sps[s];
                gp.seed = 77 + pi;
                std::vector<std::int32_t> ref;
                int np = 0;
                for (unsigned mask : {0u, engine::kRoundCutCatch, engine::kRoundChain, engine::kRoundChain | engine::kRoundCutCatch, engine::kRoundCutCatch | engine::kRoundPlainDraft,
                                      engine::kRoundChain | engine::kRoundCutCatch | engine::kRoundDbgOverflow}) {
                    f.eng->debug_set_round_opts(mask);
                    std::vector<std::int32_t> out;
                    engine::SpecStats st;
                    engine::generate(*f.eng, ids, gp, eog, &sc, &st, {}, &out);
                    ++runs;
                    rounds += st.rounds;
                    if (f.eng->round_ready(gp.sampling)) fused += st.rounds;
                    if (!mask) { ref = out; np = f.eng->n_past(); }
                    else if (out != ref || f.eng->n_past() != np || f.eng->mtp_past() != np) {
                        ++bad;
                        std::size_t i = 0;
                        while (i < out.size() && i < ref.size() && out[i] == ref[i]) ++i;
                        std::printf("MISMATCH prompt %zu sampling %zu k=%d mask %u: first difference at token %zu, n_past %d (reference %d), mtp_past %d\n", pi, s, k, mask, i, f.eng->n_past(), np,
                                    f.eng->mtp_past());
                    }
                }
            }
    }
    std::printf("round options: %d runs, %ld rounds, %ld fused, %llu fallbacks, %d mismatching\n", runs, rounds, fused,
                static_cast<unsigned long long>(f.eng->stats().round_fallbacks - fb0), bad);
    CHECK(fused > 500);
    CHECK(f.eng->stats().round_fallbacks > fb0);   // the forced overflows
    CHECK(bad == 0);
}

// The confidence gate inside the fused round (the kernel decides) against the gate of the ordinary path (the host decides between two launches): same tokens, same rounds, same numbers of
// computed and verified drafts at the same seed, and the same end state. request_rows / quant_emb: the draft head of V7, which the sampled chain must read like the ordinary draft.
static void round_gate_case(const std::string& path, int request_rows, bool quant_emb, const std::vector<std::size_t>& prompts) {
    engine::EngineOptions eo = gputest::iq2w_options(8192);
    eo.mtp_request_rows = request_rows;
    eo.mtp_quant_emb = quant_emb;
    std::string err;
    Fx f;
    f.eng = gputest::pool_engine(path, eo, err);
    if (!f.eng) std::printf("open failed: %s\n", err.c_str());
    CHECK(f.eng != nullptr);
    f.tk = gputest::pool_tokenizer(err);
    engine::Engine& e = *f.eng;
    struct Off { engine::Engine& e; ~Off() { e.debug_set_round_opts(0); } } off{e};
    auto eog = [&](std::int32_t t) { return f.tk->is_eog(t); };
    const std::vector<sampling::Params> sps = round_settings();
    struct G { sampling::DraftGate gate; int kmax; };
    const G gates[] = {{{0.9, 0.7}, 3}, {{0.5, 0.25}, 3}, {{0.5, 0.25}, 2}};   // the default; one that computes the third draft more often; the second draft's own decision is the last one
    const engine::EngineStats s0 = e.stats();
    int runs = 0, bad = 0;
    long rounds = 0, by_k[4] = {}, steps = 0;
    for (std::size_t pi : prompts) {
        const std::vector<std::int32_t> ids = prompt_ids(f, kPrompts[pi]);
        for (std::size_t s = 0; s < sps.size(); ++s)
            for (const G& g : gates) {
                engine::SpecConfig sc;
                sc.adaptive = sc.static_cost = true;
                sc.kmax = g.kmax;
                sc.gate = g.gate;
                engine::GenParams gp;
                gp.max_new = 50;
                gp.sampling = sps[s];
                gp.seed = 177 + pi;
                std::vector<std::int32_t> ref;
                engine::SpecStats rs;
                int np = 0;
                for (unsigned mask : {0u, engine::kRoundCutCatch, engine::kRoundChain | engine::kRoundCutCatch, engine::kRoundChain | engine::kRoundCutCatch | engine::kRoundDbgOverflow}) {
                    e.debug_set_round_opts(mask);
                    const std::uint64_t f0 = e.stats().round_fused, o0 = e.stats().round_ordinary;
                    std::vector<std::int32_t> out;
                    engine::SpecStats st;
                    engine::generate(e, ids, gp, eog, &sc, &st, {}, &out);
                    ++runs;
                    rounds += st.rounds;
                    const std::uint64_t fused = e.stats().round_fused - f0, ordinary = e.stats().round_ordinary - o0;
                    const bool chain = (mask & engine::kRoundChain) != 0;
                    CHECK(fused == (chain && s >= 1 && s <= 4 ? static_cast<std::uint64_t>(st.rounds) : 0u));       // every such round really ran fused
                    CHECK(ordinary == (chain && s >= 5 ? static_cast<std::uint64_t>(st.rounds) : 0u));             // the others are counted, not silent
                    if (chain && s >= 1 && s <= 4) {
                        for (int k = 0; k < 4; ++k) by_k[k] += st.rounds_k[k];
                        steps += st.draft_steps;
                    }
                    if (!mask) { ref = out; rs = st; np = e.n_past(); continue; }
                    const bool same_rounds = st.rounds == rs.rounds && st.draft_steps == rs.draft_steps && std::equal(st.rounds_k, st.rounds_k + 4, rs.rounds_k);
                    if (out != ref || !same_rounds || e.n_past() != np || e.mtp_past() != np) {
                        ++bad;
                        std::size_t i = 0;
                        while (i < out.size() && i < ref.size() && out[i] == ref[i]) ++i;
                        std::printf("MISMATCH prompt %zu sampling %zu gate %g/%g kmax %d mask %u: first difference at token %zu of %zu, rounds %ld (reference %ld), drafts computed %ld (%ld), n_past %d (%d), mtp_past %d\n",
                                    pi, s, g.gate.first, g.gate.second, g.kmax, mask, i, ref.size(), st.rounds, rs.rounds, st.draft_steps, rs.draft_steps, e.n_past(), np, e.mtp_past());
                    }
                }
            }
    }
    const engine::EngineStats& s1 = e.stats();
    std::printf("round gate (request rows %d%s): %d runs, %ld rounds, %llu fused, %llu repeated on the ordinary path, %llu not fused; fused rounds with 1 / 2 / 3 verified drafts %ld / %ld / %ld, %ld drafts computed; "
                "%d mismatching\n", request_rows, quant_emb ? ", quantized embedding rows" : "", runs, rounds, static_cast<unsigned long long>(s1.round_fused - s0.round_fused),
                static_cast<unsigned long long>(s1.round_fallbacks - s0.round_fallbacks), static_cast<unsigned long long>(s1.round_ordinary - s0.round_ordinary), by_k[1], by_k[2], by_k[3], steps, bad);
    CHECK(by_k[1] > 50 && by_k[2] > 50 && by_k[3] > 50);
    CHECK(steps > by_k[1] + 2 * by_k[2] + 3 * by_k[3]);     // second drafts that were computed and then dropped occur
    CHECK(s1.round_fallbacks > s0.round_fallbacks);         // the forced overflows
    CHECK(bad == 0);
}

MAAVO_TEST(spec_round_gate_plain) {
    const std::string path = find_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    round_gate_case(path, 0, false, {0, 3, 9});
}
MAAVO_TEST(spec_round_gate_rows) {
    const std::string path = find_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    round_gate_case(path, 512, false, {0, 3, 9});
}
MAAVO_TEST(spec_round_gate_quant) {   // token_embd Q5_K: the sampled chain dequantizes the embedding rows itself
    const std::string path = find_iq4xs_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ4_XS model missing (set MAAVO_IQ4XS_MODEL)\n"); return; }
    round_gate_case(path, 512, true, {3, 11});
}

// The first round after the request rows of the draft head changed (two prompts in turn), with 0, 1 and 2 drafts allowed by the context limit and with a gate that nothing passes (one verified
// draft). Every mask must give the tokens of the ordinary path; the forced overflows (each fifth fused round) meet every case.
MAAVO_TEST(spec_round_rows_edge) {
    const std::string path = find_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    engine::EngineOptions eo = gputest::iq2w_options(8192);
    eo.mtp_request_rows = 512;
    std::string err;
    Fx f;
    f.eng = gputest::pool_engine(path, eo, err);
    if (!f.eng) std::printf("open failed: %s\n", err.c_str());
    CHECK(f.eng != nullptr);
    f.tk = gputest::pool_tokenizer(err);
    engine::Engine& e = *f.eng;
    struct Off { engine::Engine& e; ~Off() { e.debug_set_round_opts(0); } } off{e};
    auto eog = [&](std::int32_t t) { return f.tk->is_eog(t); };
    const std::vector<std::int32_t> ids[2] = {prompt_ids(f, kPrompts[3]), prompt_ids(f, kPrompts[10])};
    const std::uint64_t fb0 = e.stats().round_fallbacks;
    int runs = 0, bad = 0, unchanged = 0;
    long none = 0;
    for (int c = 0; c < 8; ++c) {   // context room 1..3 (0, 1, 2 drafts) and unlimited, with the gate that nothing passes and with none
        std::vector<std::int32_t> ref[2];
        int np[2] = {};
        engine::SpecConfig sc;
        sc.adaptive = sc.static_cost = true;
        if (c & 4) sc.gate = {1.0, 1.0};
        const int room = (c & 3) + 1;
        for (unsigned mask : {0u, engine::kRoundCutCatch, engine::kRoundChain | engine::kRoundCutCatch, engine::kRoundChain | engine::kRoundCutCatch | engine::kRoundDbgOverflow})
            for (int rep = 0; rep < (mask & engine::kRoundDbgOverflow ? 6 : 1); ++rep)
                for (int q = 0; q < 2; ++q) {
                    e.debug_set_round_opts(mask);
                    engine::GenParams gp;
                    gp.max_new = 6;
                    gp.ctx_limit = room < 4 ? static_cast<int>(ids[q].size()) + room : 0;
                    gp.sampling.temperature = 1.f; gp.sampling.top_k = 20; gp.sampling.top_p = 0.95f;
                    gp.seed = 31 + c;
                    std::vector<std::int32_t> out;
                    engine::SpecStats st;
                    engine::generate(e, ids[q], gp, eog, &sc, &st, {}, &out);
                    ++runs;
                    none += st.rounds == 0;
                    unchanged += e.stats().mtp_rows_changed == 0;
                    if (!mask) { ref[q] = out; np[q] = e.n_past(); }
                    else if (out != ref[q] || e.n_past() != np[q]) { ++bad; std::printf("MISMATCH case %d prompt %d mask %u: %zu tokens (reference %zu)\n", c, q, mask, out.size(), ref[q].size()); }
                }
    }
    CHECK(e.mtp_rows_audit() == 0);
    std::printf("first round after a row change: %d runs (%ld without a drafting round), %llu rounds repeated on the ordinary path, %d runs without a row change, %d mismatching\n", runs, none,
                static_cast<unsigned long long>(e.stats().round_fallbacks - fb0), unchanged, bad);
    CHECK(unchanged == 0 && none > 0 && e.stats().round_fallbacks > fb0);
    CHECK(bad == 0);
}

// Review r2, F1: an error on the host's side of a fused round (the gather of the window's rows, a draft or a window that never reports) must not cost more than the request: after reset() the
// same engine gives the tokens and the state of a fresh one. With the expert cache, whose open pass such an error would otherwise poison. F4: MAAVO_ROUND_OPTS is refused unless it is a supported mask.
MAAVO_TEST(spec_round_error_recovers) {
    const std::string path = find_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    engine::EngineOptions eo = gputest::iq2w_options(8192);
    eo.experts = engine::ExpertMode::Cache;
    eo.cache_slots = 64;
    std::string err;
    gputest::pool_close();
    gguf::GgufFile* file = gputest::pool_file(path, err);
    CHECK(file != nullptr);
    const char* const old = std::getenv("MAAVO_ROUND_OPTS");
    const std::string keep = old ? old : "";
    for (const char* v : {"abc", "12x", " 12", "-4", "0x0c", "16", "24", "1024", "99999999999"}) {
        setenv("MAAVO_ROUND_OPTS", v, 1);
        err.clear();
        const auto none = gputest::open_engine(*file, eo, err);
        if (none || err.find("MAAVO_ROUND_OPTS") == std::string::npos) std::printf("MAAVO_ROUND_OPTS='%s' was not refused: %s\n", v, err.c_str());
        CHECK(!none && err.find("MAAVO_ROUND_OPTS") != std::string::npos);
    }
    if (old) setenv("MAAVO_ROUND_OPTS", keep.c_str(), 1); else unsetenv("MAAVO_ROUND_OPTS");
    err.clear();
    Fx f;
    f.eng = gputest::pool_engine(path, eo, err);
    if (!f.eng) std::printf("open failed: %s\n", err.c_str());
    CHECK(f.eng != nullptr);
    f.tk = gputest::pool_tokenizer(err);
    engine::Engine& e = *f.eng;
    struct Off { engine::Engine& e; ~Off() { e.debug_fail_round(0, 0); e.debug_set_round_opts(0); } } off{e};
    e.debug_set_round_opts(engine::kRoundChain | engine::kRoundCutCatch);
    const std::vector<std::int32_t> ids = prompt_ids(f, kPrompts[3]);
    engine::SpecConfig sc;
    sc.adaptive = sc.static_cost = true;
    engine::GenParams gp;
    gp.max_new = 40;
    gp.sampling.temperature = 1.f; gp.sampling.top_k = 20; gp.sampling.top_p = 0.95f;
    gp.seed = 5;
    auto go = [&](std::vector<std::int32_t>& out) {
        out.clear();
        engine::SpecStats st;
        engine::generate(e, ids, gp, [&](std::int32_t t) { return f.tk->is_eog(t); }, &sc, &st, {}, &out);
        return st.rounds;
    };
    std::vector<std::int32_t> ref, out;
    const engine::EngineStats a = e.stats();
    const long rounds = go(ref);   // the first request of this engine
    const engine::EngineStats b = e.stats();
    const auto state = e.state_snapshot(true);
    CHECK(e.expert_mode() == engine::ExpertMode::Cache && rounds > 0);
    CHECK(b.round_fused - a.round_fused == static_cast<std::uint64_t>(rounds));
    std::printf("fresh engine: %zu tokens, %ld rounds, all fused; windows counted %llu, minor faults of the gathers %llu\n", ref.size(), rounds, static_cast<unsigned long long>(b.win_calls - a.win_calls),
                b.win_gather_minor - a.win_gather_minor);
    CHECK(b.win_calls - a.win_calls >= static_cast<std::uint64_t>(rounds));   // F2 (prompt windows count too)
    int cases = 0, bad = 0;
    for (int where : {1, 2, 3, 4, 5})   // 5: 4 on the ordinary path
        for (int skip : {0, 1, 7}) {
            const bool fused = where < 5;
            e.debug_set_round_opts(fused ? engine::kRoundChain | engine::kRoundCutCatch : 0);
            e.debug_fail_round(std::min(where, 4), skip);
            std::string what;
            try { go(out); } catch (const std::exception& ex) { what = ex.what(); }
            const int stale = where >= 4 ? e.debug_hc_records() : 0;   // a record left by the aborted pass could be taken by the next one (hc_fused.h)
            const bool hit = what.find(where == 1 ? "injected failure" : where == 2 ? "MTP kernel of a fused round" : where >= 4 ? "grid barrier timed out" : "window kernel of a fused round") != std::string::npos;
            const bool stopped = out.size() < ref.size() && std::equal(out.begin(), out.end(), ref.begin());
            std::string after;
            std::size_t diff = 0;
            const std::uint64_t f0 = e.stats().round_fused;
            try {
                go(out);
                const auto s = e.state_snapshot(true);
                diff = s.size() != state.size();
                for (std::size_t i = 0; i < s.size() && i < state.size(); ++i)
                    diff += s[i].name != state[i].name || s[i].layer != state[i].layer || s[i].data.size() != state[i].data.size() || std::memcmp(s[i].data.data(), state[i].data.data(), s[i].data.size() * 4) != 0;
            } catch (const std::exception& ex) { after = ex.what(); }
            ++cases;
            if (!hit || !stopped || !after.empty() || out != ref || diff || stale || e.stats().round_fused - f0 != static_cast<std::uint64_t>(fused ? rounds : 0)) {
                ++bad;
                std::printf("MISMATCH where %d skip %d: error '%s', next request '%s', tokens %s, %zu tensors differ, %d records left\n", where, skip, what.c_str(), after.c_str(), out == ref ? "equal" : "DIFFERENT", diff, stale);
            }
        }
    std::printf("error inside a fused round, then reset and the same request: %d cases, %d mismatching\n", cases, bad);
    CHECK(bad == 0);
}

// Drafts copied from the text (SpecConfig::copy_min, Engine::copy_round, Engine::verify_copied), with the expert cache.
// 1. The rule: rounds whose drafts are the tokens of plain sampling, some of them replaced by another token, must give the tokens of plain sampling, accept exactly the drafts before the first
//    replaced one and leave the state of plain decoding, for every sampling setting, fused, repeated after an overflow, and on the ordinary path.
// 2. decode(): on a prompt that asks for a copy, with a match length of 2 so that wrong proposals are common: greedy output equals plain greedy, sampled output is the same for every round_opts mask
//    and when the request pauses and resumes, and the request ends where plain decoding ends.
// 3. An error inside such a round costs the request only.
MAAVO_TEST(spec_copied_drafts) {
    const std::string path = find_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    engine::EngineOptions eo = gputest::iq2w_options(8192);
    eo.experts = engine::ExpertMode::Cache;
    eo.cache_slots = 64;
    std::string err;
    Fx f;
    f.eng = gputest::pool_engine(path, eo, err);
    if (!f.eng) std::printf("open failed: %s\n", err.c_str());
    CHECK(f.eng != nullptr);
    f.tk = gputest::pool_tokenizer(err);
    engine::Engine& e = *f.eng;
    struct Off { engine::Engine& e; ~Off() { e.debug_fail_round(0, 0); e.debug_set_round_opts(0); } } off{e};
    auto eog = [&](std::int32_t t) { return f.tk->is_eog(t); };
    auto never = [](std::int32_t) { return false; };
    auto same_state = [&](const auto& a, bool mtp) {
        const auto b = e.state_snapshot(mtp);
        if (a.size() != b.size()) return false;
        for (std::size_t i = 0; i < a.size(); ++i)
            if (a[i].name != b[i].name || a[i].layer != b[i].layer || a[i].data.size() != b[i].data.size() || (!a[i].data.empty() && std::memcmp(a[i].data.data(), b[i].data.data(), a[i].data.size() * 4)))
                return false;
        return true;
    };
    constexpr unsigned kFused = engine::kRoundChain | engine::kRoundCutCatch;
    const std::vector<sampling::Params> sps = round_settings();

    // 1
    const int n_new = 48;
    int runs = 0, bad = 0;
    long rounds = 0, accepted = 0, rejected = 0;
    const std::uint64_t fused0 = e.stats().round_fused, fb0 = e.stats().round_fallbacks;
    for (std::size_t pi : {std::size_t(0), std::size_t(3)}) {
        const std::vector<std::int32_t> ids = prompt_ids(f, kPrompts[pi]);
        const int n0 = static_cast<int>(ids.size());
        for (std::size_t s = 1; s < sps.size(); ++s) {
            engine::GenParams gp;
            gp.max_new = n_new;
            gp.sampling = sps[s];
            gp.seed = 900 + pi;
            std::vector<std::int32_t> ref;
            e.debug_set_round_opts(0);
            engine::generate(e, ids, gp, never, nullptr, nullptr, {}, &ref);
            const auto state = e.state_snapshot();
            std::vector<engine::Engine::StateTensor> with_mtp;   // of the ordinary path: plain decoding does not fill the cache of the MTP block
            for (unsigned mask : {0u, kFused, kFused | engine::kRoundDbgOverflow}) {
                if (mask && s >= 5) continue;   // settings without a fused round
                e.debug_set_round_opts(mask);
                e.reset();
                std::vector<std::int32_t> hist = ids;
                hist.push_back(engine::prefill_window(e, ids, true, &sps[s], gp.seed));
                std::int32_t ctoks[4] = {hist.back()}, am[4];
                int hsel[4] = {-1}, nc = 1, cpos = n0, P = n0, turn = 0;
                bool ok = hist.back() == ref[0];
                while (ok && P < n0 + n_new - 1) {
                    const int left = n0 + n_new - 1 - P;   // positions to evaluate until plain decoding stops
                    const int g = P - n0 + 1;              // index of the next token
                    int k = std::min(1 + turn % 3, left - 1);
                    if (k == 0) {   // one position left: no draft fits
                        e.mtp_draft(cpos, ctoks, hsel, nc, 0, nullptr);
                        e.eval_window_keep(&hist.back(), 1, P, am);
                        ok = e.sample_row(0, sps[s], hist.data(), static_cast<int>(hist.size()), gp.seed, static_cast<std::uint64_t>(g)) == ref[static_cast<std::size_t>(g)];
                        break;
                    }
                    std::int32_t d[3];
                    const int wrong = turn % 4 == 3 ? k : (turn / 4 + turn) % (k + 1);   // index of the replaced draft, k: none
                    for (int j = 0; j < k; ++j) d[j] = ref[static_cast<std::size_t>(g + j)];
                    if (wrong < k) d[wrong] = d[wrong] == 1000 ? 1001 : 1000;
                    const int nh = static_cast<int>(hist.size());
                    engine::Engine::VerifyResult v;
                    if (mask) v = e.copy_round(cpos, ctoks, hsel, nc, k, sps[s], hist.data(), nh, gp.seed, static_cast<std::uint64_t>(g), hist.back(), P, d, am).v;
                    else {
                        std::int32_t win[4] = {hist.back()};
                        std::copy(d, d + k, win + 1);
                        e.mtp_draft(cpos, ctoks, hsel, nc, 0, nullptr);
                        e.eval_window_keep(win, k + 1, P, am);
                        v = e.verify_copied(k, sps[s], hist.data(), nh, d, gp.seed, static_cast<std::uint64_t>(g));
                    }
                    ok = v.accepted == wrong && v.token == ref[static_cast<std::size_t>(g + wrong)] && e.mtp_past() == P + 1;
                    if (!ok) std::printf("round %d at token %d: %d drafts, %d accepted (expected %d), token %d (plain %d), mtp_past %d\n", turn, g, k, v.accepted, wrong, v.token, ref[static_cast<std::size_t>(g + wrong)], e.mtp_past());
                    if (v.accepted < k) e.rollback(P + v.accepted + 1);
                    accepted += v.accepted;
                    rejected += v.accepted < k;
                    ++rounds;
                    ++turn;
                    cpos = P + 1;
                    nc = v.accepted + 1;
                    for (int j = 0; j < nc; ++j) { ctoks[j] = j < v.accepted ? d[j] : v.token; hsel[j] = j; hist.push_back(ctoks[j]); }
                    P += nc;
                }
                ++runs;
                if (!mask) with_mtp = e.state_snapshot(true);
                const bool state_ok = same_state(state, false) && same_state(with_mtp, true);
                if (!ok || !state_ok) { ++bad; std::printf("MISMATCH prompt %zu sampling %zu mask %u: tokens %s, state %s\n", pi, s, mask, ok ? "equal" : "DIFFER", state_ok ? "equal" : "DIFFERS"); }
            }
        }
    }
    std::printf("copied drafts, plain sampling's own tokens: %d runs, %ld rounds, %ld drafts accepted, %ld rounds with a rejection, %llu fused, %llu repeated, %d mismatching\n", runs, rounds, accepted, rejected,
                static_cast<unsigned long long>(e.stats().round_fused - fused0), static_cast<unsigned long long>(e.stats().round_fallbacks - fb0), bad);
    CHECK(rounds > 300 && accepted > 200 && rejected > 100);
    CHECK(e.stats().round_fused - fused0 > 150 && e.stats().round_fallbacks > fb0);
    CHECK(bad == 0);

    // 2
    tok::ChatRequest req;
    tok::ChatMessage m;
    m.role = "user";
    m.content = "Repeat this function exactly, but rename `total` to `sum`. Answer with the code only.\n\n```python\ndef mean(values):\n    total = 0.0\n    count = 0\n    for value in values:\n"
                "        if value is None:\n            continue\n        total += float(value)\n        count += 1\n    if count == 0:\n        raise ValueError(\"mean of an empty list\")\n    return total / count\n```\n";
    req.messages.push_back(m);
    req.add_generation_prompt = true;
    std::string text;
    CHECK(tok::render_chat(req, text, err));
    const std::vector<std::int32_t> ids = f.tk->encode(text, true, false);
    engine::SpecConfig sc;
    sc.adaptive = sc.static_cost = true;
    sc.gate = {0.9, 0.7};
    engine::SpecConfig off_sc = sc;
    off_sc.copy_min = -1;
    sc.copy_min = 2;
    int runs2 = 0, bad2 = 0;
    engine::SpecStats sum;
    for (std::size_t s = 0; s < sps.size(); ++s)
        for (const int extra : {static_cast<int>(s % 3), 3}) {   // different ends of the request; 3: at the context limit
            engine::GenParams gp;
            gp.max_new = 120 + extra;
            gp.sampling = sps[s];
            gp.seed = 41;
            if (extra == 3) gp.ctx_limit = static_cast<int>(ids.size()) + 100;
            std::vector<std::int32_t> ref;
            int np = 0;
            if (s == 0) {
                e.debug_set_round_opts(0);
                engine::generate(e, ids, gp, eog, nullptr, nullptr, {}, &ref);
                np = e.n_past();
            }
            for (unsigned mask : {0u, kFused, kFused | engine::kRoundDbgOverflow}) {
                e.debug_set_round_opts(mask);
                std::vector<std::int32_t> out;
                engine::SpecStats st;
                engine::generate(e, ids, gp, eog, &sc, &st, {}, &out);
                sum.copy_rounds += st.copy_rounds; sum.copy_drafted += st.copy_drafted; sum.copy_accepted += st.copy_accepted; sum.rounds += st.rounds;
                if (ref.empty()) { ref = out; np = e.n_past(); }
                // the same request in pieces
                std::vector<std::int32_t> parts;
                e.reset();
                std::int32_t next = engine::prefill_window(e, ids, true, &gp.sampling, gp.seed);
                engine::GenParams rp = gp;
                engine::DraftController ctl(sc);
                rp.ctl = &ctl;
                for (int piece = 0; piece < 100; ++piece) {
                    std::vector<std::int32_t> prompt = ids;
                    prompt.insert(prompt.end(), parts.begin(), parts.end());
                    rp.resume = piece > 0;
                    rp.resume_done = static_cast<long>(parts.size());
                    const std::size_t stop_at = parts.size() + 17;
                    engine::GenHooks h;
                    h.yield = [&] { return parts.size() >= stop_at; };
                    const auto o = engine::decode(e, prompt, next, rp, eog, &sc, nullptr, h, &parts);
                    if (o.stop != engine::GenStop::Yield) break;
                    next = o.pending;
                }
                ++runs2;
                if (out != ref || parts != ref || e.n_past() != np || e.mtp_past() != np) {
                    ++bad2;
                    std::printf("MISMATCH sampling %zu max_new %d mask %u: %s, in pieces %s, n_past %d (%d), mtp_past %d\n", s, gp.max_new, mask, out == ref ? "equal" : "DIFFERS", parts == ref ? "equal" : "DIFFERS",
                                e.n_past(), np, e.mtp_past());
                }
            }
            engine::SpecStats st;
            std::vector<std::int32_t> out;
            engine::generate(e, ids, gp, eog, &off_sc, &st, {}, &out);
            CHECK(st.copy_rounds == 0);   // switched off
        }
    std::printf("copied drafts in decode: %d runs, %d mismatching; %ld of %ld rounds with copied drafts, %ld of %ld drafts accepted\n", runs2, bad2, sum.copy_rounds, sum.rounds, sum.copy_accepted, sum.copy_drafted);
    CHECK(sum.copy_rounds > 200 && sum.copy_accepted > 200 && sum.copy_accepted < sum.copy_drafted);
    CHECK(bad2 == 0);

    // 3
    engine::GenParams gp;
    gp.max_new = 60;
    gp.sampling = sps[1];
    gp.seed = 41;
    sc.copy_min = 1;
    e.debug_set_round_opts(kFused);
    std::vector<std::int32_t> ref, out;
    engine::generate(e, ids, gp, eog, &sc, nullptr, {}, &ref);
    const auto state = e.state_snapshot(true);
    int cases = 0, bad3 = 0;
    for (int where : {1, 3, 4})
        for (int skip = 0; skip < 4; ++skip) {
            e.debug_fail_round(where, skip);
            bool threw = false;
            out.clear();
            try { engine::generate(e, ids, gp, eog, &sc, nullptr, {}, &out); } catch (const std::exception&) { threw = true; }
            e.debug_fail_round(0, 0);
            out.clear();
            std::string after;
            try { engine::generate(e, ids, gp, eog, &sc, nullptr, {}, &out); } catch (const std::exception& ex) { after = ex.what(); }
            ++cases;
            if (!threw || out != ref || !after.empty() || !same_state(state, true)) { ++bad3; std::printf("MISMATCH where %d skip %d: %s, next request '%s', tokens %s\n", where, skip, threw ? "threw" : "did not throw", after.c_str(), out == ref ? "equal" : "DIFFERENT"); }
        }
    std::printf("error inside a round, then the same request: %d cases, %d mismatching\n", cases, bad3);
    CHECK(bad3 == 0);
}
