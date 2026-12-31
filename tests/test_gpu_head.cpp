// The output head that looks for the best rows in a sketch of the matrix (kernels/decode_head.h): the sketch against its definition, and the logits of the screened head against those of the full one on the
// real UD-IQ2_XXS model.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "models/qwen4/engine/head_sketch.h"
#include "models/qwen4/engine/spec.h"
#include "gpu_pool.h"
#include "models/qwen4/kernels/decode_params.h"
#include "test_framework.h"

using namespace maavo;

MAAVO_TEST(window_head_sketch) {
    using namespace maavo_pk;
    constexpr int ROWS = 40;
    std::mt19937 rng(7);
    std::normal_distribution<float> gauss;
    std::vector<float> w(std::size_t(ROWS) * kE);
    for (int r = 0; r < ROWS; ++r)
        for (int j = 0; j < kE; ++j) w[std::size_t(r) * kE + j] = r == 3 ? 0.f : gauss(rng) * std::exp2(static_cast<float>(r % 7 - 3 - j / 64 % 3));   // a row of zeros; lanes of different sizes
    w[5 * kE + 100] = 50.f;   // a weight far outside the others
    const auto floats = [](const void* src, float* dst, std::uint64_t n) { std::memcpy(dst, src, n * 4); };
    std::vector<std::uint8_t> fine(engine::fine_bytes(ROWS));
    const auto sketch = engine::sketch_matrix(reinterpret_cast<const std::uint8_t*>(w.data()), kE * 4, ROWS, floats, fine.data());
    double worst_scale = 0, worst_err = 0;   // of both looks
    int wrong = 0, outside = 0;
    for (int r = 0; r < ROWS; ++r) {
        const float* const x = w.data() + std::size_t(r) * kE;
        const std::uint8_t *const b = sketch.get() + std::size_t(r / kSketchRows) * kSketchBlock, *const f = fine.data() + std::size_t(r / kSketchRows) * kFineBlock;
        engine::SketchRow one;
        engine::sketch_row(x, one);
        PSketchRow c, d;
        std::memcpy(&c, b + kSketchUnits + r % kSketchRows * sizeof c, sizeof c);
        std::memcpy(&d, f + kFineUnits + r % kSketchRows * sizeof d, sizeof d);
        wrong += c.unit != one.unit || c.err != one.err || d.unit != one.unit_b || d.err != one.err_b;
        double ww = 0, ws[2] = {}, ee[2] = {};
        for (int j = 0; j < kE; ++j) {
            const int lane = j / 64, m = j % 64 / 16, k = j % 16 / 4, byte = j % 4;
            std::uint32_t word;
            std::memcpy(&word, b + r % kSketchRows * kSketchCodes + lane * 16 + m * 4, 4);
            const int h = (word >> (2 * k + 8 * byte)) & 3, step = b[kSketchSteps + lane * kSketchRows + r % kSketchRows];
            std::memcpy(&word, f + r % kSketchRows * kFineBits + j / 32 * 4, 4);
            const int half = (word >> (j % 32 / 4 + 8 * byte)) & 1;
            wrong += h != one.h[j] || half != one.b[j] || step != one.step[lane];
            const double s[2] = {(2 * h - 3) * double(step) * c.unit, (4 * h + 2 * half - 7) * double(step) * d.unit};
            ww += double(x[j]) * x[j];
            for (int i = 0; i < 2; ++i) {
                ws[i] += double(x[j]) * s[i];
                ee[i] += (x[j] - s[i]) * (x[j] - s[i]);
            }
            // before the row was scaled as a whole, no weight lay more than half a step from its level
            float peak = 0;
            for (int i = 0; i < 64; ++i) peak = std::max(peak, std::fabs(x[lane * 64 + i]));
            float top = 0;
            for (int i = 0; i < kE; ++i) top = std::max(top, std::fabs(x[i]));
            const double u = top / 510. * step;
            outside += std::fabs(x[j] - (h - 1.5) * u) > 0.5001 * u || std::fabs(x[j] - (h + 0.5 * half - 1.75) * u) > 0.2501 * u || 2 * u < peak * 0.9999 || (step > 1 && 2 * (u - top / 510.) > peak * 1.0001);
        }
        if (ww == 0) { wrong += c.unit != 0 || c.err != 0 || d.unit != 0 || d.err != 0; continue; }
        for (int i = 0; i < 2; ++i) {
            worst_scale = std::max(worst_scale, std::fabs(ws[i] / ww - 1));
            worst_err = std::max(worst_err, std::fabs(std::sqrt(ee[i] / kE) / (i ? d : c).err - 1));
        }
        wrong += d.err >= 0.6f * c.err;   // the second bit is worth half of the error
    }
    std::printf("       %d rows: w . sketch / w . w off by at most %.1e, stored error by %.1e\n", ROWS, worst_scale, worst_err);
    CHECK(wrong == 0);
    CHECK(outside == 0);
    CHECK(worst_scale < 1e-4);
    CHECK(worst_err < 1e-3);
}

namespace {
// The parameters of a sampler that looks at the `top` best logits, and with penalties at those of the last tokens
sampling::Params best(int top, bool penalties = false) {
    sampling::Params p;
    if (top > 1) p.temperature = 1.f, p.top_k = top, p.top_p = 0.95f;
    if (penalties) p.repeat_penalty = 1.3f, p.presence_penalty = 0.5f, p.frequency_penalty = 0.2f, p.penalty_last_n = 32;
    return p;
}
int rows_needed(const sampling::Params& p) { return (p.greedy() ? 1 : p.top_k) + (p.has_penalties() ? p.penalty_last_n : 0); }

// Every window of a text twice from the same state, with both heads: the logits that reach the k-th best one have the same bits, all others are below it, the argmax and the draws are the same.
void screened_head(engine::Engine* e) {
    struct Off { engine::Engine& e; ~Off() { e.debug_full_head(false); } } off{*e};
    const std::size_t V = e->config().n_vocab;
    const std::vector<std::int32_t> prompt = {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 814, 20139, 1204, 264,
                                              5010, 1898, 13325, 264, 869, 11, 2583, 45776, 321, 799, 2526, 3010, 13, 248046, 198, 248045, 74455, 198, 248068};
    const int n0 = static_cast<int>(prompt.size()), n_new = 60;
    std::vector<std::int32_t> text = prompt;
    const auto start = [&] {   // returns the best token behind the prompt
        e->reset();
        std::int32_t am[4] = {};
        for (int p = 0; p < n0; p += 4) e->eval_window(prompt.data() + p, std::min(4, n0 - p), p, am);
        return am[(n0 - 1) % 4];
    };
    // a sampled reply: its positions are less certain than those of a greedy one
    text.push_back(start());
    for (int pos = n0; pos < n0 + n_new; ++pos) {
        std::int32_t am = 0;
        e->eval_window_keep(&text.back(), 1, pos, best(40), &am);
        text.push_back(e->sample_row(0, best(40), nullptr, 0, 11, static_cast<std::uint64_t>(pos)));
    }
    constexpr int W = engine::kMaxWindow;
    std::vector<float> full(W * V), part(W * V), z(V);
    for (int N = 1; N <= W; ++N) {
        std::size_t rows = 0, bits = 0, above = 0, low = 0, computed = 0, argmax = 0, draws = 0;
        start();
        for (int pos = n0, i = 0; pos + N <= static_cast<int>(text.size()); pos += N, ++i) {
            const sampling::Params sp = std::vector<sampling::Params>{best(20), best(1), best(100), best(20, true), best(1, true)}[static_cast<std::size_t>(i % 5)];
            const int top = rows_needed(sp);
            std::int32_t am[2][W], tok[2][W];
            for (int h = 0; h < 2; ++h) {
                e->debug_full_head(h == 0);
                e->eval_window_keep(text.data() + pos, N, pos, sp, am[h]);
                for (int r = 0; r < N; ++r) {
                    const int kept = e->debug_window_logits(r, (h ? part : full).data() + std::size_t(r) * V);
                    CHECK(kept == (h ? top : 0));
                    tok[h][r] = e->sample_row(r, sp, text.data(), pos + r + 1, 5, static_cast<std::uint64_t>(pos + r));
                }
                if (h == 0) e->rollback(pos);
            }
            for (int r = 0; r < N; ++r) {
                const float* const a = full.data() + std::size_t(r) * V;
                const float* const b = part.data() + std::size_t(r) * V;
                std::copy(a, a + V, z.begin());
                std::nth_element(z.begin(), z.begin() + (top - 1), z.end(), std::greater<>());
                const float kth = z[static_cast<std::size_t>(top - 1)];
                for (std::size_t t = 0; t < V; ++t) {
                    const bool same = std::memcmp(a + t, b + t, 4) == 0;
                    computed += same;
                    if (a[t] >= kth) bits += !same;
                    else above += !(b[t] < kth);
                    low += b[t] < a[t];
                }
                ++rows;
                argmax += am[0][r] != am[1][r];
                draws += tok[0][r] != tok[1][r];
            }
        }
        std::printf("       N=%d: %zu rows, %.0f of %zu logits computed; best logits with other bits %zu, others not below them %zu, bounds below their logit %zu, other argmax %zu, other draws %zu\n", N, rows,
                    double(computed) / double(rows), V, bits, above, low, argmax, draws);
        CHECK(bits == 0);
        CHECK(above == 0);
        CHECK(low == 0);
        CHECK(argmax == 0);
        CHECK(draws == 0);
    }
    // a draw that needs more logits than the pass has kept is refused
    const int pos = e->n_past();
    std::int32_t am = 0;
    const auto refused = [&](const sampling::Params& sp) {
        try { (void)e->sample_row(0, sp, &text.front(), 1, 1, 1); } catch (const std::runtime_error& x) { return std::string(x.what()).find("best logits") != std::string::npos; }
        return false;
    };
    e->eval_window_keep(&text.back(), 1, pos, best(20), &am);
    CHECK(e->sample_row(0, best(1), nullptr, 0, 1, 1) == am);
    CHECK(refused(best(21)));
    // penalties can take every token of their window out of the best; one that raises logits, or a window without an end, needs all of them
    sampling::Params all, raise = best(20, true), endless = best(20, true);
    all.temperature = 1.f;
    raise.presence_penalty = -0.5f;
    endless.penalty_last_n = -1;
    for (const sampling::Params& p : {all, raise, endless, best(20, true)}) CHECK(refused(p));
    e->rollback(pos);
    e->eval_window_keep(&text.back(), 1, pos, best(20, true), &am);
    CHECK(!refused(best(52)) && refused(best(53)));
    for (const sampling::Params& p : {all, raise, endless, best(129)}) {   // 129: more than the screened head is made for
        e->rollback(pos);
        e->eval_window_keep(&text.back(), 1, pos, p, &am);
        CHECK(!refused(p) && !refused(all));
    }
}

// Drafts from the same state with both heads of the MTP block are the same: those of a greedy chain, those of the general sampler, which needs a launch for each, without and with penalties, and those of
// a fused round.
void screened_drafts(engine::Engine* e) {
    struct Off { engine::Engine& e; ~Off() { e.debug_set_round_opts(0); e.debug_full_head(false); } } off{*e};
    e->debug_set_round_opts(engine::kRoundChain | engine::kRoundCutCatch);
    CHECK(e->mtp_rows_audit() == 0);
    const std::vector<std::int32_t> prompt = {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 814, 20139, 1204, 264, 5010, 1898, 13325, 264};
    constexpr int KINDS = 4, ND = engine::kMaxDrafts;
    int drafts = 0, other[KINDS] = {};
    e->reset();
    std::vector<std::int32_t> text = prompt;
    text.push_back(engine::prefill_window(*e, prompt, true, nullptr, 0));
    for (int i = 0; i < 24; ++i) {
        const int pos = static_cast<int>(text.size()) - 1, kept = -1;
        const std::int32_t token = text.back();
        const std::uint64_t index = static_cast<std::uint64_t>(pos);
        const sampling::Params sp = best(std::vector<int>{20, 48, 2}[static_cast<std::size_t>(i % 3)]);
        std::int32_t d[2][KINDS][ND], am = 0;
        for (int h = 0; h < 2; ++h) {
            e->debug_full_head(h == 0);
            e->mtp_draft(pos, &token, &kept, 1, ND, d[h][0]);
            e->mtp_draft_sampled(pos, &token, &kept, 1, ND, sp, nullptr, 0, 3, index, d[h][1]);
            (void)e->sampled_round(pos, &token, &kept, 1, ND, sp, nullptr, 0, 3, index, token, pos, d[h][2]);
            e->mtp_draft_sampled(pos, &token, &kept, 1, ND, best(20, true), text.data(), pos + 1, 3, index, d[h][3]);
            e->rollback(pos);
        }
        for (int j = 0; j < ND; ++j, ++drafts) {
            for (int k = 0; k < KINDS; ++k) other[k] += d[0][k][j] != d[1][k][j];
            CHECK(d[0][1][j] == d[0][2][j]);
        }
        e->eval_window_keep(&token, 1, pos, sp, &am);
        e->mtp_keep_hidden(0);
        text.push_back(e->sample_row(0, sp, nullptr, 0, 3, index));
    }
    std::printf("       %d drafts with both heads: other tokens in a greedy chain %d, from the general sampler %d, in a fused round %d, with penalties %d\n", drafts, other[0], other[1], other[2], other[3]);
    for (const int n : other) CHECK(n == 0);
}

// The token behind a prefill, for runs that end at different places of a group of 64: its logits against those that the prefill hands out, which come from kernels of their own, its draw with either head
// against the sampler of the host.
void first_tokens(engine::Engine* e) {
    struct Off { engine::Engine& e; ~Off() { e.debug_full_head(false); } } off{*e};
    const std::size_t V = e->config().n_vocab;
    std::mt19937 g(5);
    std::vector<std::int32_t> ids(330);
    for (auto& v : ids) v = std::int32_t(1000 + g() % 20000);
    std::vector<float> want, full(V), part(V);
    std::vector<sampling::Entry> window;
    double worst = 0;
    for (const int n : {1, 63, 64, 65, 200, 256, 330}) {
        e->reset();
        const engine::Engine::PrefillLogits last{n - 1, n, [&](int, const float* l) { want.assign(l, l + V); }};
        std::int32_t am = 0;
        CHECK(e->prefill(ids.data(), n, &am, &last) == n);
        CHECK(want.size() == V);
        e->debug_full_head(true);
        (void)e->first_token(best(20), ids.data(), n, 1, 0);
        CHECK(e->debug_window_logits(0, full.data()) == 0);
        for (std::size_t t = 0; t < V; ++t) worst = std::max(worst, static_cast<double>(std::fabs(full[t] - want[t])));
        for (int i = 0; i < 4; ++i) {
            const sampling::Params sp = std::vector<sampling::Params>{best(20), best(1), best(100), best(20, true)}[static_cast<std::size_t>(i)];
            const std::uint64_t seed = 70 + static_cast<std::uint64_t>(i);
            sampling::build_entries(ids.data(), n, sp.penalty_last_n, static_cast<int>(V), window);
            const std::int32_t host = sampling::process(full.data(), static_cast<int>(V), sp, window.data(), static_cast<int>(window.size())).sample(sampling::rng64(seed, 0, 0));
            e->debug_full_head(true);
            CHECK(e->first_token(sp, ids.data(), n, seed, 0) == host);
            e->debug_full_head(false);
            CHECK(e->first_token(sp, ids.data(), n, seed, 0) == host);
            if (i == 1) CHECK(host == am);
            const int top = rows_needed(sp);
            CHECK(e->debug_window_logits(0, part.data()) == top);
            if (sp.has_penalties()) continue;   // the sampler has changed the row
            std::vector<float> z = full;
            std::nth_element(z.begin(), z.begin() + (top - 1), z.end(), std::greater<>());
            const float kth = z[static_cast<std::size_t>(top - 1)];
            for (std::size_t t = 0; t < V; ++t) CHECK(full[t] >= kth ? part[t] == full[t] : part[t] < kth && part[t] >= full[t]);
        }
    }
    std::printf("       the logits behind a prefill differ from those of its own output kernels by at most %.1e\n", worst);
    CHECK(worst < 0.02);   // rounding: these keep the activations as floats
    // Only the end of a prefill has such a token
    const auto refused = [&] {
        try { (void)e->first_token(best(20), nullptr, 0, 1, 1); } catch (const std::runtime_error& x) { return std::string(x.what()).find("unavailable") != std::string::npos; }
        return false;
    };
    CHECK(!refused());
    std::int32_t am = 0;
    e->eval_window(ids.data(), 1, e->n_past(), &am);
    CHECK(refused());
    e->reset();
    CHECK(refused());
}
} // namespace

MAAVO_TEST(window_screened_head) {
    std::string err;
    const std::string path = gputest::find_iq2_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    engine::Engine* const e = gputest::pool_engine(path, gputest::iq2w_options(), err);
    if (!e) std::printf("engine: %s\n", err.c_str());
    CHECK(e != nullptr);
    screened_head(e);
}

MAAVO_TEST(window_screened_drafts) {
    std::string err;
    const std::string path = gputest::find_iq2_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    engine::Engine* const e = gputest::pool_engine(path, gputest::iq2w_options(), err);
    if (!e) std::printf("engine: %s\n", err.c_str());
    CHECK(e != nullptr);
    screened_drafts(e);
}

// The same in cache mode, where the output matrix stays in host memory: a pass reads the few rows from there that the draft head does not hold. One that computes all logits reads all of it there, or, if
// the cache can lend enough rows, in a copy.
MAAVO_TEST(cache_screened_head) {
    gputest::pool_close();
    std::string err;
    const std::string path = gputest::find_iq2_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    auto file = gguf::GgufFile::open(path, err);
    CHECK(file != nullptr);
    for (const bool lends : {false, true}) {
        engine::EngineOptions eo = gputest::iq2w_options();
        eo.experts = engine::ExpertMode::Cache;
        eo.cache_slots = 64;
        eo.prefill_chunk = lends ? 4096 : 256;   // the cache lends as many rows as the prefill may need
        auto e = gputest::open_engine(*file, eo, err);
        if (!e) std::printf("engine: %s\n", err.c_str());
        CHECK(e != nullptr);
        CHECK(e->stats().head_on_host);
        first_tokens(e.get());
        if (lends) screened_drafts(e.get());
        screened_head(e.get());
        CHECK((e->stats().head_copies > 0) == lends);
        CHECK(e->cache_verify() == 0);
    }
}
