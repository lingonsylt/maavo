// M10.4: the concurrent scheduler of maavo-server (src/models/qwen4/server/scheduler.{h,cpp}) and the engine support it uses.
//   sched_prefill_part_exact      Engine::prefill_part: a prefill run cut into pieces (even offsets from the run start, an odd and an even run start) gives the state, the last
//                                 token and the prefix checkpoint positions of one prefill() call of the run, bit for bit
//   sched_extend_catchup_exact    Engine::ms_load_extend + mtp_catchup: a session stored into a secondary, decoded there in eval_ms passes, then made live again on top of its
//                                 earlier live state equals ms_load of the secondary (state) and keeps the live state's checkpoints; the MTP cache caught up from logged
//                                 hidden states equals the one of the same positions decoded on the live sequence with a settling MTP call
//   sched_concurrent_exact        two agents, two turns each, the second starting while the first decodes (greedy with adaptive speculation; seeded sampled with plain
//                                 decode): every turn's tokens equal the agent served alone (quick tier)
//   sched_agents4_full            four agents, three turns each, staggered, a long prompt among them (full tier)
// Every test uses one pooled UD-IQ2_XXS engine (batched prefill chunk 256, prefix cache, max_ctx 4096). Skips with a reason when the model file is missing.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/gguf/gguf.h"
#include "core/tokenizer/tokenizer.h"
#include "models/qwen4/engine/engine.h"
#include "models/qwen4/engine/spec.h"
#include "models/qwen4/server/engine_backend.h"
#include "models/qwen4/server/scheduler.h"
#include "gpu_pool.h"
#include "test_framework.h"

using namespace maavo;

namespace {

engine::EngineOptions sched_options() {
    engine::EngineOptions eo = gputest::iq2w_options(8192);
    eo.max_ctx = 4096;
    eo.prefill_chunk = 256;
    eo.prefix_cache_mib = 640;
    eo.prefix_interval = 512;
    return eo;
}

struct Env {
    engine::Engine* e = nullptr;
    tok::Tokenizer* tk = nullptr;
};

bool open_env(Env& v) {
    const std::string path = gputest::find_iq2_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return false; }
    std::string err;
    v.e = gputest::pool_engine(path, sched_options(), err);
    if (!v.e) { std::printf("engine open failed: %s\n", err.c_str()); CHECK(false); return false; }
    v.tk = gputest::pool_tokenizer(err);
    if (!v.tk) std::printf("tokenizer: %s\n", err.c_str());
    CHECK(v.tk != nullptr);
    return v.tk != nullptr;
}

int state_diff(const std::vector<engine::Engine::StateTensor>& a, const std::vector<engine::Engine::StateTensor>& b, const char* what) {
    if (a.size() != b.size()) { std::printf("       %s: %zu vs %zu state tensors\n", what, a.size(), b.size()); return 1 << 20; }
    int d = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].name != b[i].name || a[i].layer != b[i].layer || a[i].data.size() != b[i].data.size() ||
            std::memcmp(a[i].data.data(), b[i].data.data(), a[i].data.size() * 4) != 0) {
            if (d++ < 5) std::printf("       %s: state differs: %s layer %d\n", what, a[i].name.c_str(), a[i].layer);
        }
    return d;
}

std::string text_of(int seed, int lines) {
    static const char* const words[] = {"alpha", "kernel", "buffer", "token", "session", "window", "page", "ring", "expert", "cache", "draft", "verify", "prefill", "decode"};
    std::string s;
    std::uint64_t h = 1469598103934665603ull ^ static_cast<std::uint64_t>(seed);
    for (int i = 0; i < lines; ++i) {
        s += "Line " + std::to_string(i) + ":";
        for (int w = 0; w < 9; ++w) {
            h = h * 1099511628211ull + 0x9e3779b97f4a7c15ull;
            s += " ";
            s += words[(h >> 33) % (sizeof words / sizeof words[0])];
        }
        s += ".\n";
    }
    return s;
}

} // namespace

MAAVO_TEST(sched_prefill_part_exact) {
    Env v;
    if (!open_env(v)) return;
    engine::Engine& e = *v.e;
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<std::int32_t> p = v.tk->encode(text_of(1, 120), false, false);
    std::printf("       prompt %zu tokens\n", p.size());
    CHECK(p.size() > 1400 && p.size() < 2600);
    struct Case { int pre; int piece; const char* what; int dec = 0; };
    // dec: tokens decoded one by one after the earlier prefill: the run then starts at pre + dec without the rollback to a multiple of 64 (M6.6c), so an odd start stays odd.
    // M9.17: starts 361 and 364 have their chunk ends at 320 + k * 256, not at multiples of 256.
    // pre: tokens evaluated by an earlier prefill() call (the run starts there); piece: piece length (the last one takes the rest)
    const Case cases[] = {{0, 128, "run start 0, pieces 128"}, {0, 1024, "run start 0, pieces 1024"}, {301, 200, "run start 301 (odd), pieces 200"},
                          {300, 366, "run start 300, pieces 366"}, {0, 2, "run start 0, first piece 2 then 1024"},
                          {364, 200, "run start 364 (rolled back to 320), pieces 200"}, {300, 200, "run start 361 (odd, after decoding), pieces 200", 61}, {301, 200, "run start 364 (after decoding), pieces 200", 63}};
    auto lead_in = [&](const Case& c) {
        if (c.pre > 0) CHECK(e.prefill(p.data(), c.pre, nullptr) == c.pre);
        for (int i = 0; i < c.dec; ++i) {
            const std::int32_t t = p[static_cast<std::size_t>(c.pre + i)];
            std::int32_t am = -1;
            const int pos = e.n_past(), hs = -1;
            e.eval_window(&t, 1, pos, &am, nullptr);
            e.mtp_draft(pos, &t, &hs, 1, 0, nullptr);
            e.mtp_keep_hidden(0);
        }
        CHECK(e.n_past() == c.pre + c.dec);
        CHECK(e.mtp_past() == e.n_past());
    };
    for (const Case& c : cases) {
        const int n = static_cast<int>(p.size());
        // reference: prefill(pre), prefill(rest)
        e.reset();
        std::int32_t a_ref = -1, a = -1;
        lead_in(c);
        const int start = c.pre + c.dec;
        CHECK(e.prefill(p.data() + start, n - start, &a_ref) == n - start);
        const auto s_ref = e.state_snapshot();
        const auto ck_ref = e.prefix_info().positions;
        const int mtp_ref = e.mtp_past();
        // pieces
        e.reset();
        lead_in(c);
        engine::Engine::PrefillRun run;
        run.pos0 = start;
        run.end = n;
        int pos = start, pieces = 0;
        while (pos < n) {
            int m = std::min(n - pos, (c.piece == 2 && pieces > 0) ? 1024 : c.piece);
            m = e.prefill_piece_len(pos, m, n - pos, run.pos0);   // M6.6c: non-final pieces end on multiples of 64 with the chunked GDN scan
            const bool last = pos + m == n;
            CHECK(last || e.prefill_cut_grid() > 0 || ((pos + m - run.pos0) & 1) == 0);
            const int got = e.prefill_part(p.data() + pos, m, run, last ? &a : nullptr);
            CHECK(got == m);
            pos += m;
            ++pieces;
        }
        const auto s = e.state_snapshot();
        const auto ck = e.prefix_info().positions;
        const int d = state_diff(s_ref, s, c.what);
        std::printf("       %s: %d pieces, token %d vs %d, checkpoints %zu vs %zu, mtp %d vs %d, %d state tensors differ\n", c.what, pieces, a, a_ref, ck.size(), ck_ref.size(), e.mtp_past(),
                    mtp_ref, d);
        CHECK(a == a_ref);
        CHECK(ck == ck_ref);
        CHECK(e.mtp_past() == mtp_ref);
        CHECK(d == 0);
    }
    e.reset();
    std::printf("       sched_prefill_part_exact: %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

MAAVO_TEST(sched_extend_catchup_exact) {
    Env v;
    if (!open_env(v)) return;
    engine::Engine& e = *v.e;
    const auto t0 = std::chrono::steady_clock::now();
    std::string err;
    if (!e.ms_configure(2, 2, std::size_t(64) * 2424832, err)) { std::printf("ms_configure: %s\n", err.c_str()); CHECK(false); return; }
    const std::vector<std::int32_t> p = v.tk->encode(text_of(2, 70), false, false);
    const int n = static_cast<int>(p.size());
    const int steps = 13;
    // the MTP drafts after the run (they depend on the MTP cache and the kept hidden state, which state_snapshot does not cover); advances the MTP cache by one position
    auto drafts_now = [&](std::int32_t next, std::int32_t d[3]) {
        const int hs = -1;
        e.mtp_draft(e.n_past(), &next, &hs, 1, 3, d);
    };
    // natural path (what a speculative round's catch-up does): after each N = 1 pass at position p, mtp_draft(p) with the kept hidden state h_{p-1}, then keep h_p
    std::int32_t d_nat[3] = {-1, -1, -1}, next_nat = -1;
    {
        e.reset();
        std::int32_t t = -1;
        CHECK(e.prefill(p.data(), n, &t) == n);
        for (int i = 0; i < steps; ++i) {
            std::int32_t am = -1;
            const int pos = e.n_past();
            e.eval_window(&t, 1, pos, &am, nullptr);
            const int hs = -1;
            e.mtp_draft(pos, &t, &hs, 1, 0, nullptr);
            e.mtp_keep_hidden(0);
            t = am;
        }
        next_nat = t;
        CHECK(e.mtp_past() == e.n_past());
        drafts_now(t, d_nat);
    }
    // reference: prefill, then `steps` greedy tokens on the live sequence (N = 1 window passes), keeping the hidden rows; the MTP cache caught up from them at the end
    std::vector<std::int32_t> toks;
    std::vector<std::vector<float>> hid;
    e.reset();
    std::int32_t t = -1;
    CHECK(e.prefill(p.data(), n, &t) == n);
    CHECK(e.mtp_past() == e.n_past());
    for (int i = 0; i < steps; ++i) {
        toks.push_back(t);
        std::int32_t am = -1;
        e.eval_window(&t, 1, e.n_past(), &am, nullptr);
        hid.emplace_back(static_cast<std::size_t>(e.hidden_size()));
        e.window_hidden_to_host(0, hid.back().data());
        t = am;
    }
    std::vector<const float*> rows;
    for (auto& h : hid) rows.push_back(h.data());
    e.mtp_catchup(rows.data(), steps);
    CHECK(e.mtp_past() == e.n_past());
    CHECK(t == next_nat);
    const auto s_ref = e.state_snapshot();
    const auto ck_ref = e.prefix_info().positions;
    const std::vector<std::int32_t> seq_ref = e.sequence();
    std::int32_t d_ref[3] = {-1, -1, -1};
    drafts_now(t, d_ref);
    // the same with the decode in a secondary: prefill, park (the live state with its checkpoints), ms_store, decode in eval_ms passes, unpark, ms_load_extend, mtp_catchup
    e.reset();
    std::int32_t t2 = -1;
    CHECK(e.prefill(p.data(), n, &t2) == n);
    CHECK(t2 == toks[0]);
    const auto ck_live = e.prefix_info().positions;
    CHECK(e.ms_store(1, err));
    std::vector<std::vector<float>> hid2;
    std::int32_t x = t2;
    for (int i = 0; i < steps; ++i) {
        CHECK(x == toks[static_cast<std::size_t>(i)]);
        engine::Engine::MsRun r;
        r.sid = 1;
        r.tokens = &x;
        r.n = 1;
        std::int32_t am = -1;
        e.eval_ms(&r, 1, &am, nullptr);
        hid2.emplace_back(static_cast<std::size_t>(e.hidden_size()));
        e.window_hidden_to_host(0, hid2.back().data());
        CHECK(std::memcmp(hid2.back().data(), hid[static_cast<std::size_t>(i)].data(), hid2.back().size() * 4) == 0);
        x = am;
    }
    CHECK(e.ms_load_extend(1, err));
    CHECK(e.sequence() == seq_ref);
    CHECK(e.prefix_info().positions == ck_live);
    std::vector<const float*> rows2;
    for (auto& h : hid2) rows2.push_back(h.data());
    CHECK(e.mtp_past() == n);
    e.mtp_catchup(rows2.data(), steps);
    const auto s = e.state_snapshot();
    const int d = state_diff(s_ref, s, "extend + catch-up vs live decode + catch-up");
    std::printf("       extend: %d positions decoded in a secondary, %d state tensors differ, checkpoints %zu (live %zu)\n", steps, d, e.prefix_info().positions.size(), ck_ref.size());
    CHECK(d == 0);
    CHECK(e.prefix_info().positions == ck_ref);
    std::int32_t d_ext[3] = {-1, -1, -1};
    drafts_now(x, d_ext);
    std::printf("       MTP drafts after the run: natural %d %d %d, catch-up %d %d %d, extend + catch-up %d %d %d\n", d_nat[0], d_nat[1], d_nat[2], d_ref[0], d_ref[1], d_ref[2], d_ext[0],
                d_ext[1], d_ext[2]);
    CHECK(std::memcmp(d_nat, d_ref, sizeof d_nat) == 0);
    CHECK(std::memcmp(d_ref, d_ext, sizeof d_ref) == 0);
    e.ms_drop(1);
    e.reset();
    e.ms_release();
    std::printf("       sched_extend_catchup_exact: %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

namespace {

struct AgentSpec {
    std::string context;   // first prompt
    std::vector<std::string> follow;   // appended per later turn
    int max_tokens = 24;
};

// tokens of every turn of every agent; `concurrent`: through a ConcurrentBackend, the agents in threads, agent i (> 0) starting its first turn when agent i - 1 has received
// `stagger` tokens of its first turn
// sampled_mask: bit i set: agent i samples (seeded), else greedy; sampled_k > 0: --spec-sampled-k (sampled requests decode with a fixed draft length: reproducible)
// static_cost: --spec-static-cost (a sampled request keeps the adaptive draft lengths and never shares its passes); top_k: of the sampled agents
std::vector<std::vector<std::vector<std::int32_t>>> run_agents(Env& v, const std::vector<AgentSpec>& ag, bool spec, unsigned sampled_mask, int sampled_k, bool concurrent, int stagger, double wait_ms, std::size_t pool_mib,
                                                               server::ConcurrentBackend::Counters* cnt, std::vector<std::vector<server::GenResult>>* results, bool static_cost = false, int top_k = 40) {
    engine::Engine& e = *v.e;
    std::string err;
    std::vector<std::vector<std::vector<std::int32_t>>> out(ag.size());
    auto make_be = [&]() {
        server::EngineBackendOptions bo;
        bo.ctx = 4096;
        bo.speculative = spec;
        bo.spec_k = 3;
        bo.spec_adaptive = spec;
        bo.spec_sampled_k = sampled_k;
        bo.spec_static_cost = static_cost;
        bo.prefix_reuse = true;
        bo.max_sessions = static_cast<int>(ag.size()) + 2;
        bo.park_mib = 1024;
        bo.spill_gib = 0;
        return server::EngineBackend::create(e, *v.tk, bo, err);
    };
    auto opts = [&](std::size_t i) {
        server::GenOptions go;
        go.max_tokens = ag[i].max_tokens;
        if (sampled_mask >> i & 1u) {
            go.sampling.temperature = 0.8f;
            go.sampling.top_k = top_k;
            go.sampling.top_p = 0.95f;
            go.seed = 1000 + i;
        }
        return go;
    };
    auto agent = [&](server::GenerateBackend& be, std::size_t i, std::atomic<int>* progress) {
        std::vector<std::int32_t> prompt = v.tk->encode(ag[i].context, false, false);
        for (std::size_t turn = 0; turn <= ag[i].follow.size(); ++turn) {
            if (turn > 0) {
                const std::vector<std::int32_t> f = v.tk->encode(ag[i].follow[turn - 1], false, false);
                prompt.insert(prompt.end(), f.begin(), f.end());
            }
            std::vector<std::int32_t> got;
            const server::GenResult r = be.generate(prompt, opts(i), [&](std::int32_t x) {
                got.push_back(x);
                if (progress && turn == 0) progress->fetch_add(1);
                return true;
            }, nullptr);
            if (r.stop == server::StopReason::Error) std::printf("       agent %zu turn %zu: error %s\n", i, turn, r.error.c_str());
            CHECK(r.stop != server::StopReason::Error);
            if (results) (*results)[i].push_back(r);
            out[i].push_back(got);
            prompt.insert(prompt.end(), got.begin(), got.end());
        }
        if (progress) progress->store(1 << 20);
    };
    if (!concurrent) {
        for (std::size_t i = 0; i < ag.size(); ++i) {
            e.reset();
            auto be = make_be();
            CHECK(be != nullptr);
            if (!be) return out;
            agent(*be, i, nullptr);
        }
        e.reset();
        return out;
    }
    e.reset();
    auto be = make_be();
    CHECK(be != nullptr);
    if (!be) return out;
    server::ConcurrencyOptions co;
    co.max_active = std::min<int>(4, static_cast<int>(ag.size()));
    co.pool_mib = pool_mib;
    co.chunk = 256;   // smaller than the engine's chunk: pieces cut prefill chunks
    co.prefill_wait_ms = wait_ms;
    auto cb = server::ConcurrentBackend::create(*static_cast<server::EngineBackend*>(be.get()), co, err);
    if (!cb) { std::printf("       ConcurrentBackend: %s\n", err.c_str()); CHECK(false); return out; }
    std::vector<std::atomic<int>> prog(ag.size());
    for (auto& a : prog) a = 0;
    std::vector<std::thread> th;
    for (std::size_t i = 0; i < ag.size(); ++i) {
        if (i > 0) {
            const auto tw = std::chrono::steady_clock::now();
            while (prog[i - 1].load() < stagger && std::chrono::steady_clock::now() - tw < std::chrono::seconds(60)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        th.emplace_back([&, i] { agent(*cb, i, &prog[i]); });
    }
    for (auto& t : th) t.join();
    if (cnt) *cnt = cb->counters();
    std::vector<std::pair<std::string, double>> st;
    cb->status(st);
    std::printf("       scheduler:");
    for (auto& [k, x] : st) std::printf(" %s=%g", k.c_str(), x);
    std::printf("\n");
    cb.reset();
    be.reset();
    e.reset();
    e.ms_release();
    return out;
}

int compare_agents(const std::vector<std::vector<std::vector<std::int32_t>>>& solo, const std::vector<std::vector<std::vector<std::int32_t>>>& conc, const char* what) {
    int bad = 0;
    for (std::size_t i = 0; i < solo.size(); ++i)
        for (std::size_t t = 0; t < solo[i].size(); ++t) {
            const bool ok = t < conc[i].size() && conc[i][t] == solo[i][t];
            std::printf("       %s agent %zu turn %zu: %zu tokens solo, %zu concurrent: %s\n", what, i, t, solo[i][t].size(), t < conc[i].size() ? conc[i][t].size() : 0, ok ? "equal" : "DIFFERENT");
            if (!ok) ++bad;
        }
    return bad;
}

} // namespace

MAAVO_TEST(sched_concurrent_exact) {
    Env v;
    if (!open_env(v)) return;
    const auto t0 = std::chrono::steady_clock::now();
    const std::string sys = text_of(7, 30);
    std::vector<AgentSpec> ag(2);
    ag[0].context = sys + "Agent A task:\n" + text_of(11, 40);
    ag[0].follow = {"\nTool result A:\n" + text_of(12, 9)};
    ag[1].context = sys + "Agent B task:\n" + text_of(21, 25);
    ag[1].follow = {"\nTool result B:\n" + text_of(22, 5)};
    for (auto& a : ag) a.max_tokens = 24;
    for (int mode = 0; mode < 3; ++mode) {
        // 0: greedy, adaptive speculation; 1: seeded sampled, plain decode; 2: agent 0 greedy, agent 1 seeded sampled, speculation with --spec-sampled-k 2 (the sampled agent
        // decodes in solo rounds between the shared passes)
        const bool spec = mode != 1;
        const unsigned mask = mode == 0 ? 0u : mode == 1 ? 3u : 2u;
        const int sk = mode == 2 ? 2 : 0;
        const char* what = mode == 0 ? "greedy+spec" : mode == 1 ? "sampled plain" : "mixed spec-sampled-k";
        const auto solo = run_agents(v, ag, spec, mask, sk, false, 0, 0, 512, nullptr, nullptr);
        server::ConcurrentBackend::Counters c;
        const auto conc = run_agents(v, ag, spec, mask, sk, true, 4, mode == 2 ? 40.0 : 0.0, 512, &c, nullptr);
        CHECK(compare_agents(solo, conc, what) == 0);
        std::printf("       %s: passes %ld (rows %ld), pieces %ld, yields %ld, vacates %ld, materializations %ld, catch-up rows %ld, ckpts lost %ld\n", what, c.passes, c.pass_rows, c.pieces,
                    c.yields, c.vacates, c.materializations, c.catchup_rows, c.ckpts_lost);
        if (mode != 2) CHECK(c.passes > 0);    // the agents shared passes (mode 2: the sampled agent never does; the greedy one alone may not)
        CHECK(c.ckpts_lost == 0);
    }
    // client disconnects: while agent A decodes, request B is cancelled after 5 of its tokens (in shared passes) and request C during its prefill; A's two turns still equal
    // A alone, and B / C end with Cancelled
    {
        std::vector<AgentSpec> one(1, ag[0]);
        const auto solo = run_agents(v, one, true, 0u, 0, false, 0, 0, 512, nullptr, nullptr);
        engine::Engine& e = *v.e;
        std::string err;
        e.reset();
        server::EngineBackendOptions bo;
        bo.ctx = 4096;
        bo.speculative = true;
        bo.spec_k = 3;
        bo.spec_adaptive = true;
        bo.prefix_reuse = true;
        bo.max_sessions = 5;
        bo.park_mib = 1024;
        bo.spill_gib = 0;
        auto be = server::EngineBackend::create(e, *v.tk, bo, err);
        CHECK(be != nullptr);
        server::ConcurrencyOptions co;
        co.max_active = 3;
        co.pool_mib = 512;
        co.chunk = 256;
        co.prefill_wait_ms = 0;
        auto cb = be ? server::ConcurrentBackend::create(*be, co, err) : nullptr;
        if (!cb) { std::printf("       ConcurrentBackend: %s\n", err.c_str()); CHECK(false); return; }
        std::atomic<int> a_tokens{0};
        std::vector<std::vector<std::int32_t>> a_out;
        std::thread ta([&] {
            std::vector<std::int32_t> prompt = v.tk->encode(ag[0].context, false, false);
            for (int turn = 0; turn < 2; ++turn) {
                if (turn > 0) {
                    const std::vector<std::int32_t> f = v.tk->encode(ag[0].follow[0], false, false);
                    prompt.insert(prompt.end(), f.begin(), f.end());
                }
                server::GenOptions go;
                go.max_tokens = ag[0].max_tokens;
                std::vector<std::int32_t> got;
                cb->generate(prompt, go, [&](std::int32_t x) { got.push_back(x); a_tokens.fetch_add(1); return true; }, nullptr);
                a_out.push_back(got);
                prompt.insert(prompt.end(), got.begin(), got.end());
            }
        });
        while (a_tokens.load() < 3) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::atomic<int> b_tokens{0};
        server::GenResult rb, rc;
        std::thread tb([&] {
            const std::vector<std::int32_t> p = v.tk->encode(ag[1].context, false, false);
            server::GenOptions go;
            go.max_tokens = 64;
            rb = cb->generate(p, go, [&](std::int32_t) { b_tokens.fetch_add(1); return true; }, [&] { return b_tokens.load() >= 5; });
        });
        std::thread tc([&] {
            const std::vector<std::int32_t> p = v.tk->encode(text_of(55, 40), false, false);
            server::GenOptions go;
            go.max_tokens = 64;
            int polls = 0;
            rc = cb->generate(p, go, [](std::int32_t) { return true; }, [&] { return ++polls > 2; });
        });
        ta.join();
        tb.join();
        tc.join();
        std::printf("       cancel: B stop %d after %d tokens (%d delivered), C stop %d after %d tokens; A %zu turns\n", int(rb.stop), rb.n_generated, b_tokens.load(), int(rc.stop), rc.n_generated,
                    a_out.size());
        CHECK(rb.stop == server::StopReason::Cancelled);
        CHECK(rc.stop == server::StopReason::Cancelled);
        CHECK(a_out.size() == 2 && a_out == solo[0]);
        const auto c = cb->counters();
        std::printf("       cancel scenario: passes %ld (rows %ld), pieces %ld\n", c.passes, c.pass_rows, c.pieces);
        cb.reset();
        be.reset();
        e.reset();
        e.ms_release();
    }
    std::printf("       sched_concurrent_exact: %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

// V1: the scheduler with the confidence gate (MAAVO_SPEC_GATE is read once per process, so this needs a process of its own: ctest entry gpu_gated_sessions).
//   0, 1  --spec-static-cost: a sampled agent never shares a pass, it decodes in gated solo rounds, in 0 interrupted after every round. Tokens equal the agent alone.
//   2     the default options: sampled agents alternate between shared passes (plain) and gated solo decoding. top_k 1 leaves one possible token, so every mixture must give greedy output.
//   3     the default options at T 0.8: the realization depends on the interleaving, so only completion and the use of both paths are checked.
MAAVO_TEST(gated_sessions_concurrent) {
    const char* g = std::getenv("MAAVO_SPEC_GATE");
    if (!g || !*g || std::string(g) == "0") { std::printf("       not run: needs MAAVO_SPEC_GATE=1 in the environment\n"); return; }
    Env v;
    if (!open_env(v)) return;
    const std::string sys = text_of(7, 30);
    std::vector<AgentSpec> ag(2);
    ag[0].context = sys + "Agent A task:\n" + text_of(11, 40);
    ag[0].follow = {"\nTool result A:\n" + text_of(12, 9), "\nWrite the numbers from one to fifty in words, separated by commas:"};
    ag[1].context = sys + "Agent B task:\n" + text_of(21, 25);
    ag[1].follow = {"\nTool result B:\n" + text_of(22, 5), "\nExplain in a few sentences why the sky is blue."};
    for (auto& a : ag) a.max_tokens = 48;
    const auto greedy = run_agents(v, ag, true, 0u, 0, false, 0, 0, 512, nullptr, nullptr);
    for (int mode = 0; mode < 4; ++mode) {
        const bool bound = mode < 2;
        const unsigned mask = mode == 0 ? 2u : 3u;
        const int top_k = mode == 2 ? 1 : 40;
        const char* what = mode == 0 ? "greedy + gated" : mode == 1 ? "two gated" : mode == 2 ? "shared + gated, top_k 1" : "shared + gated, T 0.8";
        std::vector<std::vector<server::GenResult>> rs(ag.size());
        const auto solo = run_agents(v, ag, true, mask, 0, false, 0, 0, 512, nullptr, &rs, bound, top_k);
        double steps = 0, verified = 0;
        for (std::size_t i = 0; i < rs.size(); ++i)
            if (mask >> i & 1u)
                for (const auto& r : rs[i])
                    for (const auto& [k, x] : r.timing) { if (k == "dec_draft_steps") steps += x; if (k == "dec_drafted") verified += x; }
        std::printf("       %s, alone: %g drafts computed, %g verified\n", what, steps, verified);
        if (top_k > 1) CHECK(steps > verified);   // only the gate computes a draft that it does not verify
        std::fprintf(stderr, "GATED concurrent phase begins: mode %d\n", mode);
        server::ConcurrentBackend::Counters c;
        const auto conc = run_agents(v, ag, true, mask, 0, true, 4, bound ? 40.0 : 0.0, 512, &c, nullptr, bound, top_k);
        std::fprintf(stderr, "GATED concurrent phase ends: mode %d\n", mode);
        std::printf("       %s: passes %ld (rows %ld), solo calls %ld, yields %ld, vacates %ld, materializations %ld, ckpts lost %ld\n", what, c.passes, c.pass_rows, c.solo_rounds_calls, c.yields,
                    c.vacates, c.materializations, c.ckpts_lost);
        if (mode < 3) CHECK(compare_agents(solo, conc, what) == 0);
        if (mode == 2) CHECK(compare_agents(greedy, conc, "greedy against the mixture") == 0);
        if (mode == 0) CHECK(c.yields > 4);        // interrupted after every round, for the shared passes of the greedy agent
        else if (mode == 1) CHECK(c.yields > 0);   // nobody shares: interrupted by arrivals only
        else CHECK(c.passes > 0 && c.pass_rows > c.passes && c.solo_rounds_calls > 0);
        for (const auto& a : conc) { CHECK(a.size() == 3); for (const auto& t : a) CHECK(!t.empty()); }
        CHECK(c.ckpts_lost == 0);
        if (v.e->round_opts() & engine::kRoundChain) {   // task V2, MAAVO_ROUND_OPTS=12: the gated solo rounds are fused rounds
            const engine::EngineStats& es = v.e->stats();
            std::printf("       %s: fused rounds so far %llu (%llu repeated on the ordinary path), sampled rounds on the ordinary path %llu\n", what, static_cast<unsigned long long>(es.round_fused),
                        static_cast<unsigned long long>(es.round_fallbacks), static_cast<unsigned long long>(es.round_ordinary));
            CHECK(es.round_fused > 0 && es.round_ordinary == 0);
        }
    }
}

MAAVO_TEST(sched_agents4_full) {
    Env v;
    if (!open_env(v)) return;
    const auto t0 = std::chrono::steady_clock::now();
    const std::string sys = text_of(7, 30);
    std::vector<AgentSpec> ag(4);
    ag[0].context = sys + "Agent A task:\n" + text_of(11, 40);
    ag[0].follow = {"\nTool result A1:\n" + text_of(12, 9), "\nTool result A2:\n" + text_of(13, 3)};
    ag[1].context = sys + "Agent B task:\n" + text_of(21, 150);   // the long prompt: prefilled in pieces while the others decode
    ag[1].follow = {"\nTool result B1:\n" + text_of(22, 5), "\nTool result B2:\n" + text_of(23, 40)};
    ag[2].context = sys + "Agent C task:\n" + text_of(31, 4);
    ag[2].follow = {"\nTool result C1:\n" + text_of(32, 2), "\nTool result C2:\n" + text_of(33, 2)};
    ag[3].context = text_of(41, 60);   // no shared prefix
    ag[3].follow = {"\nTool result D1:\n" + text_of(42, 7), "\nTool result D2:\n" + text_of(43, 1)};
    ag[0].max_tokens = 40;
    ag[1].max_tokens = 24;
    ag[2].max_tokens = 64;
    ag[3].max_tokens = 32;
    for (int mode = 0; mode < 4; ++mode) {
        // mode 2: agents 1 and 3 sampled with --spec-sampled-k 2, 0 and 2 greedy; mode 3: greedy with a page pool too small for every decoder (admissions wait, decoders stall)
        const bool spec = mode != 1;
        const unsigned mask = mode == 0 || mode == 3 ? 0u : mode == 1 ? 15u : 10u;
        const int sk = mode == 2 ? 2 : 0;
        const char* what = mode == 0 ? "greedy+spec" : mode == 1 ? "sampled plain" : mode == 2 ? "mixed spec-sampled-k" : "greedy, small page pool";
        const auto solo = run_agents(v, ag, spec, mask, sk, false, 0, 0, 512, nullptr, nullptr);
        server::ConcurrentBackend::Counters c;
        const auto conc = run_agents(v, ag, spec, mask, sk, true, 3, mode == 2 ? 40.0 : 0.0, mode == 3 ? 110 : 512, &c, nullptr);
        CHECK(compare_agents(solo, conc, what) == 0);
        std::printf("       %s: passes %ld (rows %ld, mean C %.2f), pieces %ld, yields %ld, vacates %ld, materializations %ld, catch-up rows %ld, ckpts lost %ld\n", what, c.passes, c.pass_rows,
                    c.passes ? double(c.pass_rows) / double(c.passes) : 0.0, c.pieces, c.yields, c.vacates, c.materializations, c.catchup_rows, c.ckpts_lost);
        std::printf("       %s: pages peak %ld, stalls %ld\n", what, c.pages_peak, c.stalls);
        if (mode != 3) CHECK(c.passes > 0);
        CHECK(c.ckpts_lost == 0);
    }
    std::printf("       sched_agents4_full: %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

MAAVO_TEST(sched_resource_boundaries) {
    Env v;
    if (!open_env(v)) return;
    auto& e = *v.e;
    std::string err;
    std::vector<std::vector<std::int32_t>> prompts;
    for (int i = 0; i < 3; ++i) {
        auto p = v.tk->encode(text_of(81 + i, 100), false, false);
        CHECK(p.size() >= 1024);
        p.resize(1024);
        prompts.push_back(std::move(p));
    }
    // Two stored sequences, 11 free pages. The two trunk appends need 20.
    e.reset();
    CHECK(e.ms_configure(2, 2, std::size_t(33) * 2424832, err));
    std::int32_t t = -1;
    CHECK(e.prefill(prompts[0].data(), 1024, &t) == 1024);
    CHECK(e.ms_store(1, err) && e.ms_store(2, err));
    CHECK(e.ms_info().pages_free == 11);
    engine::Engine::MsRun runs[] = {{1, &t, 1}, {2, &t, 1}};
    bool refused = false;
    try { e.eval_ms(runs, 2, nullptr); }
    catch (const std::runtime_error& ex) { refused = std::string(ex.what()).find("insufficient") != std::string::npos; }
    CHECK(refused && e.ms_info().pages_free == 11);
    CHECK(e.ms_n_past(1) == 1024 && e.ms_n_past(2) == 1024);
    e.eval_ms(runs, 1, nullptr);
    CHECK(e.ms_info().pages_free == 1);
    e.ms_drop(1);
    e.eval_ms(runs + 1, 1, nullptr);
    e.ms_drop(2);
    CHECK(e.ms_info().pages_free == 33);
    e.ms_release();

    server::EngineBackendOptions bo;
    bo.ctx = 4096;
    bo.speculative = true;
    bo.spec_k = 3;
    bo.prefix_reuse = true;
    bo.max_sessions = 4;
    bo.park_mib = 1024;
    bo.spill_gib = 0;
    std::vector<std::vector<std::int32_t>> reference(3);
    for (int i = 0; i < 3; ++i) {
        e.reset();
        auto be = server::EngineBackend::create(e, *v.tk, bo, err);
        CHECK(be);
        server::GenOptions go;
        go.max_tokens = 5;
        auto r = be->generate(prompts[i], go, [&](auto x) { reference[i].push_back(x); return true; }, nullptr);
        CHECK(r.stop == server::StopReason::MaxTokens);
    }
    for (int limit : {1, 2, 5}) {
        e.reset();
        auto be = server::EngineBackend::create(e, *v.tk, bo, err);
        CHECK(be);
        server::ConcurrencyOptions co;
        co.max_active = 3;
        co.prefill_wait_ms = 0;
        co.chunk = 1024;
        co.hidden_log_max = 1;
        co.pool_mib = 0;
        CHECK(!server::ConcurrentBackend::create(*be, co, err));
        CHECK(err.find("no page") != std::string::npos);
        co.pool_mib = 77;   // 33 F16 pages
        auto cb = server::ConcurrentBackend::create(*be, co, err);
        CHECK(cb);
        if (limit == 2) cb->debug_fail_catchup();
        // Hold the first cancellation poll until the two other requests are
        // queued. Each prefill fits one piece, so both vacated jobs reach
        // their first shared pass at exactly position 1024.
        std::atomic<bool> polling{false}, timeout{false};
        std::vector<server::GenResult> results(3);
        std::vector<std::vector<std::int32_t>> got(3);
        auto submit = [&](int i) {
            server::GenOptions go;
            go.max_tokens = limit;
            go.session = "boundary-" + std::to_string(i);
            results[i] = cb->generate(prompts[i], go, [&](auto x) { got[i].push_back(x); return true; }, [&] {
                if (i == 0 && !polling.exchange(true)) {
                    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                    while (cb->debug_arrivals() < 2) {
                        if (std::chrono::steady_clock::now() >= end) { timeout = true; break; }
                        std::this_thread::yield();
                    }
                }
                return false;
            });
        };
        std::thread a(submit, 0);
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!polling && std::chrono::steady_clock::now() < end) std::this_thread::yield();
        std::thread b(submit, 1), c(submit, 2);
        a.join(); b.join(); c.join();
        CHECK(polling && !timeout);
        auto counts = cb->counters();
        CHECK(counts.finished == 3 && counts.vacates == 2);
        if (limit == 1) CHECK(counts.passes == 0);
        if (limit == 5) CHECK(counts.stalls > 0 && counts.hidden_log_overflow == 0 && counts.catchup_rows > 1);
        int errors = 0;
        for (int i = 0; i < 3; ++i) {
            if (results[i].stop == server::StopReason::Error) {
                CHECK(results[i].error == "injected MTP catch-up failure");
                ++errors;
            } else {
                CHECK(results[i].stop == server::StopReason::MaxTokens);
                CHECK(static_cast<int>(got[i].size()) == limit);
                CHECK(std::equal(got[i].begin(), got[i].end(), reference[i].begin(), reference[i].begin() + limit));
            }
        }
        CHECK(limit == 2 ? errors > 0 : errors == 0);
        cb.reset();
        be.reset();
        e.ms_release();
    }
    e.reset();
}

MAAVO_TEST(sched_logical_context) {
    const auto path = gputest::find_iq2_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return; }
    auto eo = sched_options();
    eo.max_ctx = 1025;
    std::string err;
    auto* e = gputest::pool_engine(path, eo, err);
    CHECK(e);
    CHECK(e->ms_configure(2, 2, std::size_t(64) * 2424832, err));
    std::vector<std::int32_t> p(1025, 42);
    CHECK(e->prefill(p.data(), 1024, nullptr) == 1024);
    CHECK(e->ms_store(1, err));
    CHECK(e->prefill(p.data() + 1024, 1, nullptr) == 1);
    CHECK(e->ms_store(2, err));
    const auto before = e->ms_info().pages_free;
    engine::Engine::MsRun runs[] = {{1, p.data(), 1}, {2, p.data(), 1}};
    bool refused = false;
    try { e->eval_ms(runs, 2, nullptr); }
    catch (const std::runtime_error& ex) { refused = std::string(ex.what()).find("max_ctx") != std::string::npos; }
    CHECK(refused && e->ms_info().pages_free == before);
    CHECK(e->ms_n_past(1) == 1024 && e->ms_n_past(2) == 1025);
    e->ms_release();
    e->reset();
}

// Review of task V2 (vp26/r2): requests that end inside a fused round, followed at once by the next request on the live state, and two sessions that change places after every few rounds.
// Reference: the same requests with every round option off. Compared bit for bit: the tokens, the round statistics, what prefix_restore kept, and the whole engine state (trunk and MTP block).
namespace {
struct R2Turn {
    std::vector<std::int32_t> out;
    std::vector<long> at;            // tokens delivered when a round started
    engine::GenOutcome o;
    engine::SpecStats st;
    int kept = 0, np = 0, mtp = 0;
};
sampling::Params r2_params(int kind) {
    sampling::Params p;
    if (kind == 1) return p;   // greedy
    p.temperature = 1.f; p.top_k = 20; p.top_p = 0.95f;
    if (kind == 2) { p.repeat_penalty = 1.1f; p.penalty_last_n = 64; }
    if (kind == 3) p.top_k = 0;
    if (kind == 4) { p.temperature = 0.7f; p.top_k = 40; p.min_p = 0.02f; }
    return p;
}
std::int32_t r2_prefill(engine::Engine& e, const std::vector<std::int32_t>& ids, const sampling::Params& sp, std::uint64_t seed, int* kept) {
    const int n = static_cast<int>(ids.size()), start = e.prefix_restore(ids.data(), n);
    if (kept) *kept = start;
    std::vector<float> row;
    engine::Engine::PrefillLogits want;
    want.lo = n - 1;
    want.hi = n;
    want.fn = [&](int, const float* lg) { row.assign(lg, lg + e.n_vocab()); };
    CHECK(e.prefill(ids.data() + start, n - start, nullptr, &want) == n - start);
    std::vector<sampling::Entry> ent;
    sampling::build_entries(ids.data(), n, sp.penalty_last_n, e.n_vocab(), ent);
    const sampling::Dist d = sampling::process(row.data(), e.n_vocab(), sp, ent.data(), static_cast<int>(ent.size()));
    return d.sample(sampling::rng64(seed, 0, 0));
}
// stop_kind 0: runs to max_new; 1: the token callback stops at token n (a stop string); 2: cancelled once n tokens were delivered; 3: token `eog` ends the text
R2Turn r2_turn(engine::Engine& e, const std::vector<std::int32_t>& ids, const sampling::Params& sp, std::uint64_t seed, const engine::SpecConfig& sc, int stop_kind, long n, std::int32_t eog, int max_new) {
    R2Turn t;
    const std::int32_t first = r2_prefill(e, ids, sp, seed, &t.kept);
    engine::GenParams gp;
    gp.max_new = max_new;
    gp.sampling = sp;
    gp.seed = seed;
    gp.ctx_limit = 4096;
    long got = 0;
    engine::GenHooks h;
    h.on_token = [&](std::int32_t) { ++got; return !(stop_kind == 1 && got >= n); };
    h.cancel = [&] { t.at.push_back(got); return stop_kind == 2 && got >= n; };
    t.o = engine::decode(e, ids, first, gp, [&](std::int32_t x) { return stop_kind == 3 && x == eog; }, &sc, &t.st, h, &t.out);
    t.np = e.n_past();
    t.mtp = e.mtp_past();
    e.prefix_checkpoint();
    return t;
}
bool r2_same(const R2Turn& a, const R2Turn& b) {
    return a.out == b.out && a.at == b.at && a.o.stop == b.o.stop && a.kept == b.kept && a.np == b.np && a.mtp == b.mtp && a.st.rounds == b.st.rounds && a.st.draft_steps == b.st.draft_steps &&
           std::memcmp(a.st.accepted_hist, b.st.accepted_hist, sizeof a.st.accepted_hist) == 0;
}
engine::SpecConfig r2_spec(bool gate) {
    engine::SpecConfig sc;
    sc.adaptive = sc.static_cost = true;
    if (gate) sc.gate = {0.5, 0.25};
    return sc;
}
bool r2_open(Env& v) {
    const std::string path = gputest::find_iq2_model();
    if (path.empty()) { std::printf("SKIPPED: UD-IQ2_XXS model missing (set MAAVO_IQ2_MODEL)\n"); return false; }
    engine::EngineOptions eo = sched_options();
    eo.mtp_request_rows = 512;
    std::string err;
    v.e = gputest::pool_engine(path, eo, err);
    if (!v.e) std::printf("engine open failed: %s\n", err.c_str());
    CHECK(v.e != nullptr);
    v.tk = gputest::pool_tokenizer(err);
    CHECK(v.tk != nullptr);
    return true;
}
constexpr unsigned kR2Fused = engine::kRoundChain | engine::kRoundCutCatch;
} // namespace

MAAVO_TEST(r2_stop_in_round_next_request) {
    Env v;
    if (!r2_open(v)) return;
    engine::Engine& e = *v.e;
    struct Off { engine::Engine& e; ~Off() { e.debug_set_round_opts(0); } } off{e};
    const std::vector<std::int32_t> prompt = v.tk->encode(text_of(31, 12) + "Repeat the first three lines:\n", false, false), follow = v.tk->encode("\nNow continue with line 4:\n", false, false);
    int cases = 0, inside = 0, bad = 0, eogs = 0;
    const std::uint64_t f0 = e.stats().round_fused, b0 = e.stats().round_fallbacks;
    for (bool gate : {false, true}) {
        const engine::SpecConfig sc = r2_spec(gate);
        const std::uint64_t seed = 900 + gate;
        e.debug_set_round_opts(0);
        e.reset();
        const R2Turn full = r2_turn(e, prompt, r2_params(0), seed, sc, 0, 0, -1, 24);
        CHECK(full.out.size() == 24);
        for (int kind = 1; kind <= 3; ++kind)
            for (long n = 2; n <= 10; ++n) {
                std::int32_t eog = -1;
                if (kind == 3) {
                    eog = full.out[static_cast<std::size_t>(n)];
                    if (std::find(full.out.begin(), full.out.begin() + n, eog) != full.out.begin() + n) continue;   // it would end the text earlier
                    ++eogs;
                }
                const bool boundary = std::find(full.at.begin(), full.at.end(), n) != full.at.end();
                const bool snap = (n + kind) % 3 == 0;   // the snapshot synchronises: the other cases start the next request without it
                const int next_kind = static_cast<int>((n + kind) % 5);
                R2Turn r1, r2;
                std::vector<engine::Engine::StateTensor> s1, s2;
                for (unsigned mask : {0u, kR2Fused, kR2Fused | engine::kRoundDbgOverflow}) {
                    e.debug_set_round_opts(mask);
                    e.reset();
                    const R2Turn a = r2_turn(e, prompt, r2_params(0), seed, sc, kind, n, eog, 24);
                    std::vector<engine::Engine::StateTensor> sa, sb;
                    if (snap) sa = e.state_snapshot(true);
                    std::vector<std::int32_t> ids = prompt;
                    ids.insert(ids.end(), a.out.begin(), a.out.end());
                    ids.insert(ids.end(), follow.begin(), follow.end());
                    const R2Turn b = r2_turn(e, ids, r2_params(next_kind), seed + 50, sc, 0, 0, -1, 16);
                    sb = e.state_snapshot(true);
                    if (!mask) { r1 = a; r2 = b; s1 = std::move(sa); s2 = std::move(sb); continue; }
                    ++cases;
                    inside += !boundary;
                    int d = snap ? state_diff(s1, sa, "after the stop") : 0;
                    d += state_diff(s2, sb, "after the next request");
                    if (!r2_same(r1, a) || !r2_same(r2, b) || d) {
                        ++bad;
                        std::printf("MISMATCH gate %d stop kind %d n %ld mask %u: turn 1 %s, turn 2 (sampling %d) %s, %d tensors differ; kept %d / %d, n_past %d / %d\n", gate, kind, n, mask,
                                    r2_same(r1, a) ? "equal" : "DIFFERENT", next_kind, r2_same(r2, b) ? "equal" : "DIFFERENT", d, r2.kept, b.kept, r2.np, b.np);
                    }
                }
            }
    }
    std::printf("stop inside a round, then the next request: %d cases (%d end inside a round, %d with an end token), %llu fused rounds, %llu repeated, %d mismatching\n", cases, inside, eogs,
                static_cast<unsigned long long>(e.stats().round_fused - f0), static_cast<unsigned long long>(e.stats().round_fallbacks - b0), bad);
    CHECK(inside > 20 && eogs > 0);
    CHECK(e.stats().round_fused > f0 && e.stats().round_fallbacks > b0);
    CHECK(bad == 0);
}

// Two sessions that change places every `slice` rounds through the park pool; session B changes its sampling (fused, penalties, fused, no top-k) from slice to slice, so a conversation also moves
// between the two paths. The request rows of the draft head change at every switch.
MAAVO_TEST(r2_sessions_alternate) {
    Env v;
    if (!r2_open(v)) return;
    engine::Engine& e = *v.e;
    struct Off { engine::Engine& e; ~Off() { e.debug_set_round_opts(0); } } off{e};
    std::string err;
    CHECK(e.park_configure(std::size_t(1024) << 20, false, err));
    const std::vector<std::int32_t> ids[2] = {v.tk->encode(text_of(41, 14) + "Summary:\n", false, false), v.tk->encode("Write a short story about a lighthouse keeper and a storm.\n", false, false)};
    int bad = 0, runs = 0, switches = 0;
    const std::uint64_t f0 = e.stats().round_fused, b0 = e.stats().round_fallbacks, o0 = e.stats().round_ordinary;
    for (bool gate : {false, true})
        for (int slice : {1, 2, 3}) {
            std::vector<std::int32_t> ref[2];
            std::vector<engine::Engine::StateTensor> sref[2];
            for (unsigned mask : {0u, kR2Fused, kR2Fused | engine::kRoundDbgOverflow}) {
                e.debug_set_round_opts(mask);
                const engine::SpecConfig sc = r2_spec(gate);
                engine::DraftController ctl[2] = {engine::DraftController(sc), engine::DraftController(sc)};
                std::vector<std::int32_t> out[2];
                std::int32_t pend[2] = {-1, -1};
                bool done[2] = {false, false}, started[2] = {false, false};
                engine::Engine::ParkedPtr img[2];
                engine::Engine::ParkIo io;
                int turn[2] = {0, 0};
                std::vector<engine::Engine::StateTensor> send[2];
                e.reset();
                for (int s = 0; !done[0] || !done[1]; s ^= 1) {
                    if (done[s]) continue;
                    const std::uint64_t seed = 700 + s;
                    engine::GenParams gp;
                    gp.max_new = 40;
                    gp.sampling = r2_params(s == 0 ? 0 : (const int[4]){0, 2, 4, 3}[turn[s] % 4]);
                    gp.seed = seed;
                    gp.ctx_limit = 4096;
                    gp.ctl = &ctl[s];
                    std::vector<std::int32_t> hist = ids[s];
                    if (!started[s]) {
                        e.reset();
                        pend[s] = r2_prefill(e, ids[s], gp.sampling, seed, nullptr);
                        started[s] = true;
                    } else {
                        CHECK(e.unpark(*img[s], false, io, err));
                        img[s].reset();
                        gp.resume = true;
                        gp.resume_done = static_cast<long>(out[s].size());
                        hist.insert(hist.end(), out[s].begin(), out[s].end());
                    }
                    int polls = 0;
                    engine::GenHooks h;
                    h.yield = [&] { return polls++ >= slice; };
                    const auto o = engine::decode(e, hist, pend[s], gp, [](std::int32_t) { return false; }, &sc, nullptr, h, &out[s]);
                    ++turn[s];
                    if (o.stop == engine::GenStop::Yield) {
                        pend[s] = o.pending;
                        img[s] = e.park(false, 0, io, err);   // at once: no synchronisation of ours after the last round
                        if (!img[s]) std::printf("park: %s\n", err.c_str());
                        CHECK(img[s] != nullptr);
                        ++switches;
                    } else {
                        CHECK(o.stop == engine::GenStop::MaxTokens);
                        send[s] = e.state_snapshot(true);
                        done[s] = true;
                    }
                }
                for (int s = 0; s < 2; ++s) {
                    CHECK(out[s].size() == 40);
                    if (!mask) { ref[s] = out[s]; sref[s] = std::move(send[s]); continue; }
                    ++runs;
                    const int d = state_diff(sref[s], send[s], "end of the session");
                    if (out[s] != ref[s] || d) {
                        ++bad;
                        std::size_t i = 0;
                        while (i < out[s].size() && i < ref[s].size() && out[s][i] == ref[s][i]) ++i;
                        std::printf("MISMATCH gate %d slice %d mask %u session %d: first difference at token %zu, %d tensors differ\n", gate, slice, mask, s, i, d);
                    }
                }
            }
        }
    std::printf("two sessions in turn: %d compared, %d switches, %llu fused rounds, %llu repeated, %llu ordinary, %d mismatching\n", runs, switches,
                static_cast<unsigned long long>(e.stats().round_fused - f0), static_cast<unsigned long long>(e.stats().round_fallbacks - b0),
                static_cast<unsigned long long>(e.stats().round_ordinary - o0), bad);
    CHECK(e.mtp_rows_audit() == 0);
    CHECK(bad == 0);
    e.reset();
}
