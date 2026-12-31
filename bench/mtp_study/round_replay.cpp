// Task V2: paired A/B of sampled speculative decode rounds at agent-like depths (T = 1, top-k 20, top-p 0.95, adaptive draft length from the static cost table).
// One engine; the arms are settings that can change between runs (--arms: a list of <round_opts>[:<miss lanes>[:<streamers>[:<depth>[:<MiB ahead>[:<1: all logits, no screened head>]]]]]), so all arms see the same cache policy, clocks and page cache. A run restores the prefix
// checkpoint of its prompt's group, prefills the tail (as an agent turn does) and decodes N tokens with a fixed seed. Every arm must return the same tokens.
// Prompts: bench/mtp_study/round_prompts.py. Run from the project root (the draft vocabulary and the cache profile are relative paths).
// Output on stdout: one "R" line per round and one "S" line per run; scripts: bench/mtp_study/round_ab.py.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/sampling.h"
#include "models/qwen4/chat_template.h"
#include "core/tokenizer/tokenizer.h"
#include "models/qwen4/engine/spec.h"
#include "models/qwen4/kernels/decode_params.h"
using namespace maavo;

static std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> v;
    std::stringstream ss(s);
    for (std::string x; std::getline(ss, x, ',');) v.push_back(x);
    return v;
}

int main(int argc, char** argv) try {
    std::map<std::string, std::string> a = {{"model", ""}, {"mtp", ""}, {"prompts", ""}, {"arms", "0"}, {"reps", "4"}, {"n", "300"}, {"wgs", "60"}, {"reserve", "758"}, {"room", "0"}, {"slots", "0"}, {"mtp-slots", "0"},
                                            {"profile", "config/expert_profile_iq4xs.bin"}, {"k", "0"}, {"kmax", "3"}, {"seed", "9300"}, {"warm", "1"}, {"greedy", "0"}, {"prof", "0"}, {"ctx", "131344"}};
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string key = argv[i] + 2;
        if (std::strncmp(argv[i], "--", 2) != 0 || !a.count(key)) throw std::runtime_error(std::string("unknown argument ") + argv[i]);
        a[key] = argv[i + 1];
    }
    auto num = [&](const char* k) { return std::atoi(a[k].c_str()); };
    std::string err;
    auto file = gguf::GgufFile::open(a["model"], err);
    if (!file) throw std::runtime_error(err);
    auto tk = tok::Tokenizer::from_gguf(*file, err);
    if (!tk) throw std::runtime_error(err);
    struct Arm { int opts = 0, lanes = -1, full = 0; engine::Streamers streamers; };
    std::vector<Arm> arm_defs;
    std::vector<unsigned> arms;                 // their numbers
    for (const std::string& s : split(a["arms"])) {
        Arm d;
        if (std::sscanf(s.c_str(), "%i:%d:%d:%d:%d:%d", &d.opts, &d.lanes, &d.streamers.workgroups, &d.streamers.depth, &d.streamers.mib, &d.full) < 1) throw std::runtime_error("--arms: " + s);
        arm_defs.push_back(d);
        arms.push_back(static_cast<unsigned>(arms.size()));
        std::printf("A %u round_opts:lanes:streamers:depth:MiB:full_head %s\n", arms.back(), s.c_str());
    }
    const std::vector<std::string> files = split(a["prompts"]);
    std::vector<std::vector<std::int32_t>> prompts;
    for (const std::string& fn : files) {
        std::ifstream in(fn);
        if (!in) throw std::runtime_error("cannot open " + fn);
        tok::ChatRequest req;
        for (std::string line; std::getline(in, line);) {
            if (line.rfind("@@@ ", 0) == 0) {
                req.messages.emplace_back();
                req.messages.back().role = line.substr(4);
            } else if (!req.messages.empty()) req.messages.back().content += line + "\n";
        }
        req.add_generation_prompt = true;
        std::string text;
        if (!qwen4::render_chat(req, text, err)) throw std::runtime_error(err);
        prompts.push_back(tk->encode(text, true, false));
        std::printf("P %zu %s tokens %zu\n", prompts.size() - 1, fn.c_str(), prompts.back().size());
    }
    engine::EngineOptions o;   // the options of scripts/serve.sh
    o.exec = engine::ExecMode::Window;
    o.mtp = true;
    o.wgs = num("wgs");
    o.prof = num("prof") != 0;   // mean time per phase of the window passes ("V" lines); with --greedy 1 also of the MTP draft calls ("F" lines)
    o.mtp_file = a["mtp"];
    o.mtp_vocab_list = "config/draft_vocab_corpus.i32";
    o.experts = engine::ExpertMode::Cache;
    o.cache_profile = a["profile"];
    o.cache_reserve_mib = num("reserve");
    o.vram_room_mib = num("room");
    o.cache_slots = num("slots");
    o.mtp_slots = num("mtp-slots");
    o.max_ctx = num("ctx");
    o.prefix_cache_mib = 2048;
    auto e = engine::Engine::open(*file, o, err);
    if (!e) throw std::runtime_error(err);
    auto eog = [&](int t) { return tk->is_eog(t); };
    sampling::Params sp;
    if (!num("greedy")) { sp.temperature = 1.f; sp.top_k = 20; sp.top_p = 0.95f; }
    const std::size_t np = prompts.size(), na = arms.size();
    std::vector<std::vector<std::int32_t>> ref(np);
    int run = 0;
    auto one = [&](std::size_t p, unsigned arm, int rep) {
        const std::vector<std::int32_t>& pr = prompts[p];
        const int n = static_cast<int>(pr.size());
        e->debug_set_round_opts(static_cast<unsigned>(arm_defs[arm].opts));
        if (arm_defs[arm].lanes >= 0) e->debug_set_miss_lanes(arm_defs[arm].lanes);
        e->debug_set_streamers(arm_defs[arm].streamers);
        e->debug_full_head(arm_defs[arm].full != 0);
        const int kept = e->prefix_restore(pr.data(), n);
        const std::uint64_t seed = std::strtoull(a["seed"].c_str(), nullptr, 0) + p;
        std::vector<float> row;
        engine::Engine::PrefillLogits want;
        want.lo = n - 1;
        want.hi = n;
        want.fn = [&](int, const float* lg) { row.assign(lg, lg + e->n_vocab()); };
        if (e->prefill(pr.data() + kept, n - kept, nullptr, &want) < n - kept || row.empty()) throw std::runtime_error("prefill incomplete");
        const std::int32_t first = sampling::process(row.data(), e->n_vocab(), sp, nullptr, 0).sample(sampling::rng64(seed, 0, 0));
        engine::SpecConfig cfg;
        cfg.adaptive = num("k") == 0;
        cfg.static_cost = true;
        cfg.k = cfg.adaptive ? 3 : num("k");
        cfg.kmax = num("kmax");
        engine::GenParams gp;
        gp.max_new = num("n");
        gp.sampling = sp;
        gp.seed = seed;
        gp.ctx_limit = o.max_ctx;
        engine::SpecStats st;
        std::vector<std::int32_t> got;
        const engine::ExpertCacheStats c0 = e->cache_stats();
        const engine::EngineStats e0 = e->stats();
        std::fflush(stdout);
        std::fprintf(stderr, "RUN %d prompt %zu arm %u rep %d\n", run, p, arm, rep);
        std::map<std::pair<int, int>, std::pair<double, long>> phases;   // (step of the call, phase kind)
        std::map<int, double> window;                                    // phase kind -> sum over the passes
        long calls = 0;
        engine::GenHooks hooks;
        if (num("prof")) hooks.cancel = [&] {   // polled before every round: the phase times are those of the previous round
            ++calls;
            for (const auto& [kind, us] : e->stats().phase_us_last_eval) window[kind] += us;
            int step = -1;
            for (const auto& [kind, us] : e->stats().mtp_phase_us_last) {
                if (kind == maavo_pk::P_INPUT) ++step;   // the first phase of a step
                auto& v = phases[{step, kind}];
                v.first += us;
                ++v.second;
            }
            return false;
        };
        const engine::GenOutcome out = engine::decode(*e, pr, first, gp, eog, &cfg, &st, hooks, &got);
        for (const auto& [sk, v] : phases) std::printf("F %d %zu %u step %d kind %d us_per_call %.2f us_per_phase %.2f per_call %.2f\n", run, p, arm, sk.first, sk.second, v.first / calls, v.first / v.second, double(v.second) / calls);
        for (const auto& [kind, us] : window) std::printf("V %d %zu %u kind %d us_per_pass %.2f\n", run, p, arm, kind, us / calls);
        const engine::ExpertCacheStats c1 = e->cache_stats();
        const engine::EngineStats& e1 = e->stats();
        if (ref[p].empty()) ref[p] = got;
        const bool same = got == ref[p];
        for (std::size_t i = 0; i < st.round_ms.size(); ++i) std::printf("R %d %zu %u %d %zu %.4f\n", run, p, arm, rep, i, st.round_ms[i]);
        const std::size_t L = e->config().n_layer;
        std::printf("S run %d prompt %zu arm %u rep %d kept %d of %d tokens %zu same %d decode_s %.6f rounds %ld draft_ms %.4f verify_ms %.4f sample_ms %.4f gather_ms %.4f slots %d "
                    "mtp_sel %llu mtp_miss %llu sel %llu miss %llu zero_copy %llu\n",
                    run, p, arm, rep, kept, n, got.size(), int(same), out.decode_s, st.rounds, st.draft_ms, st.verify_ms, st.sample_ms, e1.win_gather_ms - e0.win_gather_ms, e1.cache_slots,
                    (unsigned long long)(c1.layer_sel[L] - c0.layer_sel[L]), (unsigned long long)(c1.layer_miss[L] - c0.layer_miss[L]), (unsigned long long)(c1.selections - c0.selections),
                    (unsigned long long)(c1.misses - c0.misses), (unsigned long long)(c1.zero_copy_bytes - c0.zero_copy_bytes));
        std::fflush(stdout);
        ++run;
        if (!same) {
            std::size_t d = 0;
            while (d < got.size() && d < ref[p].size() && got[d] == ref[p][d]) ++d;
            std::printf("MISMATCH prompt %zu arm %u rep %d first difference at token %zu\n", p, arm, rep, d);
            std::fflush(stdout);
        }
    };
    // prompts of one depth group (same file name up to '_') share the timeline: finish a group before the next one, so that only the tails are prefilled again
    for (std::size_t g0 = 0; g0 < np;) {
        std::size_t g1 = g0 + 1;
        auto group = [&](std::size_t i) { return files[i].substr(0, files[i].rfind('_')); };
        while (g1 < np && group(g1) == group(g0)) ++g1;
        for (int w = 0; w < num("warm"); ++w)
            for (std::size_t p = g0; p < g1; ++p) one(p, arms[0], -1);   // not counted: fills the caches and sets the reference tokens
        for (int rep = 0; rep < num("reps"); ++rep)
            for (std::size_t q = 0; q < na; ++q)                         // mirrored order: arms 0..n-1, then n-1..0; odd prompts start reversed
                for (std::size_t p = g0; p < g1; ++p) {
                    const std::size_t x = ((static_cast<std::size_t>(rep) + p) & 1) ? na - 1 - q : q;
                    one(p, arms[x], rep);
                }
        g0 = g1;
    }
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "unavailable: %s\n", ex.what());
    return 1;
}
