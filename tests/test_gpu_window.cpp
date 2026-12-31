// Window kernel on the real UD-IQ2_XXS model: greedy decoding must give the tokens of the engine that launches one kernel per operation (ExecMode::Ops), a pass over N = 2..4 consecutive positions must give exactly the argmax ids and
// the logits of N sequential single-token passes (same arithmetic per token, tested bit for bit), and rolling back inside a window
// must restore the recurrent state and the KV length (re-evaluating different tokens after a rollback equals a fresh sequential run).
// Skips with a reason when the model file is missing.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "core/gguf/gguf.h"
#include "models/qwen4/engine/engine.h"
#include "gpu_pool.h"
#include "test_framework.h"

namespace fs = std::filesystem;
using namespace maavo;

namespace {
using gputest::find_iq2_model;

const std::vector<std::int32_t> kPrompt = {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 814, 20139, 1204, 264,
                                           5010, 1898, 13325, 264, 869, 11, 2583, 45776, 321, 799, 2526, 3010, 13, 248046, 198, 248045, 74455, 198, 248068};

// M7.5: the three window tests share one pooled engine (they used to open four). max_ctx 2304 serves all of them: the long-context test needs it, the others only use positions < 256
// (the KV is addressed by position, so the capacity does not change what a short sequence computes).
struct Fx {
    gguf::GgufFile* file = nullptr;
    engine::Engine* eng = nullptr;
    std::size_t V = 0;
};
bool open_fx(Fx& f, std::string& err) {
    const std::string path = find_iq2_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return false; }
    const engine::EngineOptions eo = gputest::iq2w_options();   // with the MTP block loaded (the production configuration; the window pass then also keeps its hidden states)
    f.eng = gputest::pool_engine(path, eo, err);
    if (!f.eng) return false;
    f.file = gputest::pool().file.get();
    f.V = f.eng->config().n_vocab;
    return true;
}
void prefill(Fx& f) {
    f.eng->reset();
    for (std::size_t i = 0; i < kPrompt.size(); ++i) f.eng->eval(kPrompt[i], static_cast<int>(i), nullptr, nullptr);
}
// sequential evaluation of toks at positions p0..: argmax + logits per token
void seq_eval(Fx& f, const std::vector<std::int32_t>& toks, int p0, std::vector<std::int32_t>& am, std::vector<float>& lg) {
    am.assign(toks.size(), -1);
    lg.assign(toks.size() * f.V, 0.f);
    for (std::size_t i = 0; i < toks.size(); ++i) f.eng->eval(toks[i], p0 + static_cast<int>(i), lg.data() + i * f.V, &am[i]);
}
std::size_t count_bit_diff(const float* a, const float* b, std::size_t n, double& worst) {
    std::size_t d = 0;
    worst = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (std::memcmp(a + i, b + i, 4) != 0) { ++d; worst = std::max(worst, std::fabs(double(a[i]) - b[i])); }
    }
    return d;
}
} // namespace

MAAVO_TEST(window_matches_sequential) {
    Fx f;
    std::string err;
    if (!open_fx(f, err)) {
        if (!f.file || !f.eng) { if (!err.empty()) std::printf("SKIPPED or failed: %s\n", err.c_str()); }
        CHECK(err.empty());
        return;
    }
    const int P = static_cast<int>(kPrompt.size());
    // reference: greedy continuation of 24 tokens, evaluated one at a time (N = 1 passes)
    prefill(f);
    std::vector<std::int32_t> cont;   // tokens fed
    std::vector<std::int32_t> ref_am;
    std::vector<float> ref_lg;
    {
        std::int32_t next = -1;
        std::vector<float> l(f.V);
        f.eng->reset();
        for (std::size_t i = 0; i < kPrompt.size(); ++i) f.eng->eval(kPrompt[i], static_cast<int>(i), nullptr, i + 1 == kPrompt.size() ? &next : nullptr);
        for (int i = 0; i < 24; ++i) {
            cont.push_back(next);
            std::int32_t am = -1;
            f.eng->eval(next, P + i, l.data(), &am);
            ref_am.push_back(am);
            ref_lg.insert(ref_lg.end(), l.begin(), l.end());
            next = am;
        }
    }
    for (int N = 2; N <= engine::kMaxWindow; ++N) {
        prefill(f);
        std::size_t bit_equal_rows = 0, rows = 0, same_am = 0;
        double worst = 0;
        for (int j = 0; j + N <= 24; j += N) {
            std::int32_t am[engine::kMaxWindow];
            std::vector<float> lg(std::size_t(N) * f.V);
            f.eng->eval_window(cont.data() + j, N, P + j, am, lg.data());
            CHECK(f.eng->n_past() == P + j + N);
            for (int i = 0; i < N; ++i) {
                ++rows;
                same_am += am[i] == ref_am[j + i];
                double w = 0;
                const std::size_t d = count_bit_diff(lg.data() + std::size_t(i) * f.V, ref_lg.data() + std::size_t(j + i) * f.V, f.V, w);
                worst = std::max(worst, w);
                bit_equal_rows += d == 0;
            }
        }
        std::printf("       N=%d: argmax equal %zu/%zu, logits bit-identical %zu/%zu rows, worst |diff| %.3e\n", N, same_am, rows, bit_equal_rows, rows, worst);
        CHECK(same_am == rows);
        CHECK(bit_equal_rows == rows);
    }
    // windows of mixed sizes
    {
        prefill(f);
        const int sizes[] = {3, 1, 5, 2, 4, 5, 3, 1};
        int j = 0;
        std::size_t rows = 0, eq = 0;
        for (int N : sizes) {
            if (j + N > 24) break;
            std::int32_t am[engine::kMaxWindow];
            std::vector<float> lg(std::size_t(N) * f.V);
            f.eng->eval_window(cont.data() + j, N, P + j, am, lg.data());
            for (int i = 0; i < N; ++i) {
                ++rows;
                double w;
                eq += count_bit_diff(lg.data() + std::size_t(i) * f.V, ref_lg.data() + std::size_t(j + i) * f.V, f.V, w) == 0 && am[i] == ref_am[j + i];
            }
            j += N;
        }
        std::printf("       mixed window sizes: %zu/%zu rows bit-identical\n", eq, rows);
        CHECK(eq == rows);
    }
}

MAAVO_TEST(window_rollback) {
    Fx f;
    std::string err;
    if (!open_fx(f, err)) { CHECK(err.empty()); return; }
    const int P = static_cast<int>(kPrompt.size());
    // the largest window A, keep 1 token (rollback to P + 1), then a different window B of 3 tokens; reference = fresh sequential run of {a0, b0, b1, b2}
    constexpr int W = engine::kMaxWindow;
    const std::vector<std::int32_t> A = {760, 1156, 6587, 449, 264}, B = {15673, 314, 1204};
    static_assert(W == 5);
    std::vector<std::int32_t> seq = {A[0], B[0], B[1], B[2]};
    prefill(f);
    std::vector<std::int32_t> ref_am;
    std::vector<float> ref_lg;
    seq_eval(f, seq, P, ref_am, ref_lg);

    prefill(f);
    std::int32_t am[W];
    std::vector<float> lg(W * f.V);
    f.eng->eval_window(A.data(), W, P, am, lg.data());
    CHECK(f.eng->n_past() == P + W);
    f.eng->rollback(P + 1);
    CHECK(f.eng->n_past() == P + 1);
    std::vector<float> lg2(3 * f.V);
    std::int32_t am2[4];
    f.eng->eval_window(B.data(), 3, P + 1, am2, lg2.data());
    std::size_t bad = 0;
    double worst = 0, w = 0;
    for (int i = 0; i < 3; ++i) {
        bad += am2[i] != ref_am[1 + i];
        bad += count_bit_diff(lg2.data() + std::size_t(i) * f.V, ref_lg.data() + std::size_t(1 + i) * f.V, f.V, w) != 0;
        worst = std::max(worst, w);
    }
    // the first token of the first window is still the one evaluated before the rollback: its logits are those of the sequential run
    const std::size_t bad0 = count_bit_diff(lg.data(), ref_lg.data(), f.V, w) != 0 || am[0] != ref_am[0];
    std::printf("       rollback 5 -> 1, then window of 3: mismatching rows %zu (+%zu for the kept token), worst |diff| %.3e\n", bad, bad0, worst);
    CHECK(bad == 0);
    CHECK(bad0 == 0);

    // rollback to the window start (keep nothing), single-token passes afterwards, equal to a fresh run
    f.eng->rollback(P + 1);   // inside the window just evaluated ([P + 1, P + 4]): allowed
    f.eng->rollback(P + 1);
    std::vector<std::int32_t> seq2 = {A[0], 5010, 1898, 13325, 264};
    prefill(f);
    std::vector<std::int32_t> ref2;
    std::vector<float> ref2_lg;
    seq_eval(f, seq2, P, ref2, ref2_lg);
    prefill(f);
    f.eng->eval_window(A.data(), W, P, am, nullptr);
    f.eng->rollback(P);
    CHECK(f.eng->n_past() == P);
    std::vector<std::int32_t> got(seq2.size());
    std::vector<float> got_lg(seq2.size() * f.V);
    f.eng->eval_window(seq2.data(), 2, P, got.data(), got_lg.data());
    f.eng->eval_window(seq2.data() + 2, 3, P + 2, got.data() + 2, got_lg.data() + 2 * f.V);
    std::size_t bad2 = 0;
    for (std::size_t i = 0; i < seq2.size(); ++i) {
        bad2 += got[i] != ref2[i];
        bad2 += count_bit_diff(got_lg.data() + i * f.V, ref2_lg.data() + i * f.V, f.V, w) != 0;
    }
    std::printf("       rollback 5 -> 0, then windows 2 + 3: mismatching rows %zu\n", bad2);
    CHECK(bad2 == 0);

    // errors are loud
    bool threw = false;
    try { f.eng->rollback(P - 1); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { f.eng->rollback(P + 99); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { f.eng->eval_window(A.data(), 4, P + 3, am, nullptr); } catch (const std::exception&) { threw = true; }   // does not continue the sequence
    CHECK(threw);
    threw = false;
    const std::vector<std::int32_t> many(W + 1, 760);
    try { f.eng->eval_window(many.data(), W + 1, P + 5, am, nullptr); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
}

// Memory holds the recurrent state as it was in front of an earlier position than the next one (engine/recurrent.h). Where that is must not show: neither in the state read out nor in the logits,
// also after tokens have been taken back.
MAAVO_TEST(window_state_base) {
    Fx f;
    std::string err;
    if (!open_fx(f, err)) { CHECK(err.empty()); return; }
    engine::Engine& e = *f.eng;
    const std::string file = (fs::temp_directory_path() / "maavo_window_base.state").string();
    const std::vector<std::int32_t>& toks = kPrompt;
    const int T = static_cast<int>(toks.size());
    // evaluates the tokens in passes of the given sizes. twice: every pass runs with other tokens first and is taken back. save: the state in memory moves up to the last token after every pass
    std::vector<float> logits(f.V);
    const auto run = [&](const std::vector<int>& sizes, bool twice, bool save) {
        e.reset();
        for (int pos = 0, i = 0; pos < T; ++i) {
            const int n = std::min(sizes[static_cast<std::size_t>(i) % sizes.size()], T - pos);
            if (twice) {
                const std::int32_t other[4] = {15673 + pos, 314, 1204, 6587};
                e.eval_window(other, n, pos, nullptr, nullptr);
                CHECK(e.window_start() == pos);
                e.rollback(pos + n / 2);   // in two steps
                e.rollback(pos);
            }
            std::vector<float> l(static_cast<std::size_t>(n) * f.V);
            e.eval_window(toks.data() + pos, n, pos, nullptr, l.data());
            pos += n;
            std::copy(l.end() - static_cast<std::ptrdiff_t>(f.V), l.end(), logits.begin());
            if (save) {
                CHECK(e.save_state(file, {}, err));
                CHECK(e.window_start() == pos);
            }
        }
        return e.state_snapshot();
    };
    const auto want = run({1}, false, true);
    const std::vector<float> want_logits = logits;
    int bad = 0, runs = 0;
    for (const std::vector<int>& sizes : {std::vector<int>{1}, {2}, {3}, {4}, {3, 1, 4, 2}, {4, 4, 1}})
        for (bool twice : {false, true}) {
            const int d = gputest::state_diff(want, run(sizes, twice, false));
            const bool same = std::memcmp(logits.data(), want_logits.data(), f.V * 4) == 0;
            if (d != 0 || !same) { ++bad; std::printf("       passes of %d.., %s: %d state tensors and %s logits differ\n", sizes[0], twice ? "every one twice" : "once", d, same ? "no" : "the"); }
            ++runs;
        }
    std::printf("       %d of %d ways to evaluate %d tokens leave another state or other logits\n", bad, runs, T);
    CHECK(bad == 0);
    std::remove(file.c_str());
}

// A pass that fails. While it does not write S back the sequence goes on as if nothing had happened, otherwise nothing but a reset helps.
MAAVO_TEST(window_failed_pass) {
    Fx f;
    std::string err;
    if (!open_fx(f, err)) { CHECK(err.empty()); return; }
    engine::Engine& e = *f.eng;
    const std::string file = (fs::temp_directory_path() / "maavo_window_failed.state").string();
    const std::vector<std::int32_t>& toks = kPrompt;
    const auto throws = [](const char* part, auto&& g) {
        try { g(); } catch (const std::exception& x) {
            if (std::strstr(x.what(), part)) return true;
            std::printf("       another error: %s\n", x.what());
        }
        return false;
    };
    // settings that the grid cannot carry are refused, not cut down
    CHECK(throws("streamers", [&] { e.debug_set_streamers({9}); }));
    CHECK(throws("streamers", [&] { e.debug_set_streamers({2, 5}); }));
    // tokens from..to - 1 one by one, then a pass of four; the logits of the last token
    const auto go = [&](int from, int to) {
        std::vector<float> l(4 * f.V);
        for (int pos = from; pos < to; ++pos) e.eval_window(toks.data() + pos, 1, pos, nullptr, nullptr);
        e.eval_window(toks.data() + to, 4, to, nullptr, l.data());
        return std::vector<float>(l.end() - static_cast<std::ptrdiff_t>(f.V), l.end());
    };
    constexpr int kLast = 18;
    e.reset();
    const std::vector<float> want = go(0, kLast);
    int unharmed = 0, lost = 0;
    for (int at = 1; at <= 16; ++at) {
        e.reset();
        for (int pos = 0; pos < at; ++pos) e.eval_window(toks.data() + pos, 1, pos, nullptr, nullptr);
        e.debug_fail_round(4, 0);
        CHECK(throws("timed out", [&] { e.eval_window(toks.data() + at, 1, at, nullptr, nullptr); }));
        CHECK(e.n_past() == at);
        try {
            CHECK(go(at, kLast) == want);
            ++unharmed;
        } catch (const std::exception& x) {
            CHECK(std::strstr(x.what(), "state was lost") != nullptr);
            CHECK(throws("state was lost", [&] { e.state_snapshot(); }));
            CHECK(throws("state was lost", [&] { e.rollback(at); }));
            CHECK(!e.save_state(file, {}, err) && err.find("state was lost") != std::string::npos);
            ++lost;
        }
    }
    std::printf("       a failed pass after 1 to 16 tokens: %d times without harm, %d times the state was lost\n", unharmed, lost);
    CHECK(unharmed == 15 && lost == 1);
    e.reset();
    CHECK(go(0, kLast) == want);   // a reset makes the engine whole again
    std::remove(file.c_str());
}

// Positions around 2048 (> 512 pooled blocks): the indexer top-k selection is active for the window tokens past 2047. Windows of 2..4 tokens
// and a rollback must again equal the sequential single-token passes bit for bit. The context is filled with a deterministic pseudo-random
// token sequence (the content is irrelevant for the equality, only the code path matters).
MAAVO_TEST(window_long_context_topk) {
    Fx f;
    std::string err;
    if (!open_fx(f, err)) { CHECK(err.empty()); return; }
    const int P = 2042, G = 14;   // window tokens at positions 2042 .. 2055
    auto tok = [&](int i) { return static_cast<std::int32_t>((std::int64_t(i) * 7919 + 13) % 200000 + 100); };
    // M7.5: the 2042-position context is built by window passes once (about 9 s) and saved with Engine::save_state; every later fill() restores that state (20 ms). The restored state
    // is bit-identical to the filled one (window_state_roundtrip), so every comparison below starts from the same state as before; the fill used to run 6 times.
    const std::string state_file = (fs::temp_directory_path() / ("maavo_window_topk_" + std::to_string(P) + ".state")).string();
    bool filled = false;
    auto fill = [&]() {
        if (filled) {
            std::vector<std::int32_t> note;
            CHECK(f.eng->load_state(state_file, note, err));
            CHECK(f.eng->n_past() == P);
            return;
        }
        f.eng->reset();
        for (int i = 0; i < P; i += 4) {
            std::int32_t t[4] = {tok(i), tok(i + 1), tok(i + 2), tok(i + 3)};
            const int n = std::min(4, P - i);
            f.eng->eval_window(t, n, i, nullptr, nullptr);
        }
        CHECK(f.eng->save_state(state_file, {}, err));
        filled = true;
    };
    fill();
    std::vector<std::int32_t> toks(G);
    for (int i = 0; i < G; ++i) toks[i] = tok(P + i);
    std::vector<std::int32_t> ref_am;
    std::vector<float> ref_lg;
    seq_eval(f, toks, P, ref_am, ref_lg);
    for (int N = 2; N <= engine::kMaxWindow; ++N) {
        fill();
        std::size_t rows = 0, eq = 0;
        for (int j = 0; j + N <= G; j += N) {
            std::int32_t am[engine::kMaxWindow];
            std::vector<float> lg(std::size_t(N) * f.V);
            f.eng->eval_window(toks.data() + j, N, P + j, am, lg.data());
            for (int i = 0; i < N; ++i) {
                ++rows;
                double w;
                eq += count_bit_diff(lg.data() + std::size_t(i) * f.V, ref_lg.data() + std::size_t(j + i) * f.V, f.V, w) == 0 && am[i] == ref_am[j + i];
            }
        }
        std::printf("       positions %d..%d, N=%d: %zu/%zu rows bit-identical to sequential\n", P, P + G - 1, N, eq, rows);
        CHECK(eq == rows);
    }
    // rollback across the 2048 boundary: window of 4 at 2046..2049, keep 2, re-evaluate other tokens
    fill();
    std::int32_t am[4];
    f.eng->eval_window(toks.data(), 4, P, am, nullptr);           // 2042..2045
    f.eng->eval_window(toks.data() + 4, 4, P + 4, am, nullptr);   // 2046..2049
    f.eng->rollback(P + 6);                                       // keep 2046, 2047
    const std::int32_t alt[3] = {tok(5000), tok(5001), tok(5002)};
    std::vector<float> lg(3 * f.V);
    std::int32_t am3[4];
    f.eng->eval_window(alt, 3, P + 6, am3, lg.data());
    fill();
    std::vector<std::int32_t> seq(toks.begin(), toks.begin() + 6);
    seq.insert(seq.end(), alt, alt + 3);
    // sequential reference of positions 2042..2050 using the same prefill
    std::vector<std::int32_t> sam;
    std::vector<float> slg;
    seq_eval(f, seq, P, sam, slg);
    std::size_t bad = 0;
    for (int i = 0; i < 3; ++i) {
        double w;
        bad += count_bit_diff(lg.data() + std::size_t(i) * f.V, slg.data() + std::size_t(6 + i) * f.V, f.V, w) != 0 || am3[i] != sam[6 + i];
    }
    std::printf("       rollback across position 2048: mismatching rows %zu of 3\n", bad);
    CHECK(bad == 0);
    std::remove(state_file.c_str());
}

// Engine::save_state / load_state (M7.5) are exact: after 40 window-pass positions of a deterministic sequence the state is saved; the logits of 8 further sequential steps are recorded, the
// engine is reset (and used for something else), the state is loaded, and the same 8 steps must give bit-identical logits and ids; so must a window pass and a rollback from the loaded state.
MAAVO_TEST(window_state_roundtrip) {
    Fx f;
    std::string err;
    if (!open_fx(f, err)) { CHECK(err.empty()); return; }
    const std::string state_file = (fs::temp_directory_path() / "maavo_window_roundtrip.state").string();
    const int P = static_cast<int>(kPrompt.size());
    f.eng->reset();
    for (int i = 0; i < P; i += 4) f.eng->eval_window(kPrompt.data() + i, std::min(4, P - i), i, nullptr, nullptr);
    CHECK(f.eng->save_state(state_file, {7, 9}, err));
    std::vector<std::int32_t> cont(8), am_a, am_b;
    for (int i = 0; i < 8; ++i) cont[i] = static_cast<std::int32_t>(1000 + 37 * i);
    std::vector<float> lg_a, lg_b;
    seq_eval(f, cont, P, am_a, lg_a);
    f.eng->reset();
    for (int i = 0; i < 12; ++i) f.eng->eval(kPrompt[i], i, nullptr, nullptr);   // something else in the engine
    std::vector<std::int32_t> note;
    CHECK(f.eng->load_state(state_file, note, err));
    CHECK(note.size() == 2 && note[0] == 7 && note[1] == 9);
    CHECK(f.eng->n_past() == P);
    CHECK(f.eng->sequence() == std::vector<std::int32_t>(kPrompt.begin(), kPrompt.end()));
    seq_eval(f, cont, P, am_b, lg_b);
    double w;
    const std::size_t bad = count_bit_diff(lg_a.data(), lg_b.data(), lg_a.size(), w);
    std::printf("       state saved after %d positions, restored: %zu of %zu logits differ, ids %s\n", P, bad, lg_a.size(), am_a == am_b ? "equal" : "DIFFER");
    CHECK(bad == 0);
    CHECK(am_a == am_b);
    // a restored engine continues like a live one: window pass + rollback
    CHECK(f.eng->load_state(state_file, note, err));
    std::int32_t am4[4];
    f.eng->eval_window(cont.data(), 4, P, am4, nullptr);
    f.eng->rollback(P + 2);
    CHECK(f.eng->n_past() == P + 2);
    // a state of another shape is refused with a reason, and the engine is left reset
    {
        std::ofstream bad_file(state_file, std::ios::binary | std::ios::trunc);
        bad_file << "not a state file";
    }
    CHECK(!f.eng->load_state(state_file, note, err));
    CHECK(!err.empty());
    CHECK(f.eng->n_past() == 0);
    std::remove(state_file.c_str());
}

// The window kernel against the reference path of the engine (ExecMode::Ops), every position of a prompt and a greedy reply. The two round differently, and where two experts are as good as equal
// that can change the choice, and with it every logit behind it. So the reference takes the experts that the window kernel chose, and each choice must be one that the reference's own router allows:
// no expert left out may beat one that was taken by more than rounding.
MAAVO_TEST(window_matches_ops) {
    gputest::pool_close();   // this test opens engines of its own
    const std::string path = find_iq2_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    std::string err;
    auto file = gguf::GgufFile::open(path, err);
    CHECK(file != nullptr);
    constexpr int kGen = 24;
    const std::size_t P = kPrompt.size(), all = P + kGen;
    const auto open = [&](engine::ExecMode exec) {
        engine::EngineOptions eo;
        eo.prefill_chunk = 0;
        eo.max_ctx = 128;
        eo.verbose = false;
        eo.exec = exec;
        if (exec == engine::ExecMode::Window) eo.experts = engine::ExpertMode::Cache;   // it lists the experts of a pass
        auto e = gputest::open_engine(*file, eo, err);
        if (!e) std::printf("open failed: %s\n", err.c_str());
        return e;
    };
    std::vector<std::int32_t> toks = kPrompt;
    std::vector<int> routes;       // [position][block][8]
    std::vector<float> logits;     // [position][vocabulary]
    std::size_t V = 0, blocks = 0;
    {
        auto e = open(engine::ExecMode::Window);
        CHECK(e != nullptr);
        if (!e) return;
        V = e->config().n_vocab, blocks = e->config().n_layer;
        logits.resize(all * V);
        routes.resize(all * blocks * 8);
        for (std::size_t i = 0; i < all; ++i) {
            std::int32_t next = -1;
            e->eval(toks[i], static_cast<int>(i), logits.data() + i * V, &next);
            e->debug_routes(0, routes.data() + i * blocks * 8);
            if (toks.size() == i + 1) toks.push_back(next);
        }
        CHECK(e->stats().launches_last_eval == 1 && e->stats().barriers_last_eval > 100);
    }
    auto e = open(engine::ExecMode::Ops);
    CHECK(e != nullptr);
    if (!e) return;
    std::size_t at = 0, others = 0, other_ids = 0;
    double gap = -1e9, worst = 0;
    e->debug_set_routes([&](int il, const float* l, int* experts) {
        std::copy_n(routes.data() + (at * blocks + static_cast<std::size_t>(il)) * 8, 8, experts);
        bool taken[256] = {};
        for (int r = 0; r < 8; ++r) taken[experts[r]] = true;
        CHECK(std::count(taken, taken + 256, true) == 8);
        double in = 1e9, out = -1e9;
        for (int x = 0; x < 256; ++x) (taken[x] ? in = std::min(in, double(l[x])) : out = std::max(out, double(l[x])));
        others += out > in;
        gap = std::max(gap, out - in);
    });
    std::vector<float> ref(V);
    for (; at < all; ++at) {
        std::int32_t next = -1;
        e->eval(toks[at], static_cast<int>(at), ref.data(), &next);
        double dd = 0, rr = 0;
        for (std::size_t k = 0; k < V; ++k) {
            const double df = double(logits[at * V + k]) - ref[k];
            dd += df * df;
            rr += double(ref[k]) * ref[k];
        }
        worst = std::max(worst, std::sqrt(dd / rr));
        other_ids += at >= P - 1 && next != toks[at + 1];
    }
    std::printf("       %zu positions with the same experts: logits rel-rms at most %.3e, %zu of %d greedy tokens differ; %zu of %zu choices are not the reference's own, by at most %.3e\n", all, worst, other_ids, kGen + 1,
                others, all * blocks, others ? gap : 0.0);
    CHECK(worst < 1e-3);
    CHECK(gap < 2e-3);
    CHECK(other_ids == 0);
}
