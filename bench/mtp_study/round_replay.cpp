// maavo-round-replay: paired A/B of sampled speculative rounds at the depths of agent work, with the settings of scripts/serve.sh and the model's sampling settings.
// One engine; the arms are settings that can change between runs, so all arms see the same cache policy, clocks and memory. Every run goes back to the checkpoint of its prompt's
// group, prefills the tail (as a turn of an agent does) and decodes N tokens with a fixed seed. Arms that draft alike must return the same tokens.
// Prompts: bench/mtp_study/round_prompts.py. Run from the project root (the draft vocabulary and the cache profile are relative paths).
// stdout: a "P" line per prompt, an "A" line per arm, an "R" line per round (ms), an "S" line per run. Evaluation: bench/mtp_study/round_ab.py.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/args.h"
#include "core/sampling.h"
#include "core/tokenizer/tokenizer.h"
#include "models/qwen4/chat_template.h"
#include "models/qwen4/engine/spec.h"
#include "models/qwen4/kernels/decode_params.h"
using namespace maavo;

namespace {

const char* const kUsage =
    "usage: maavo-round-replay --model GGUF --prompts FILE,FILE,.. [options]          (defaults in parentheses)\n"
    "  --arms \"ARM;ARM;..\"       each a list of settings that differ from the server's, separated by blanks; an empty one is the server's own. The settings:\n"
    "                            k=N (always N drafts)  kmax=N  gate=LEVELS (as --spec-gate)  copy=N (as --spec-copy)  rounds=fused|stepwise  lanes=N (as --miss-lanes)\n"
    "                            head=screened|full  streamers=WORKGROUPS[:DEPTH[:MiB]]\n"
    "  --reps N (4)  --n N (300) tokens of a run  --warm N (1) runs of every prompt before the ones that count  --seed S (9300)  --vary (another seed in every repeat)\n"
    "  --greedy  --prof (times of the phases: \"V\" lines, and \"F\" lines of the draft with --greedy)\n"
    "  --mtp GGUF  --mtp-list FILE  --mtp-request-rows N  --profile FILE  --wgs N  --room MiB  --reserve MiB (758)  --slots N  --mtp-slots N  --ctx N (131344)\n";

std::vector<std::string> split(const std::string& s, char by) {
    std::vector<std::string> v;
    std::stringstream ss(s);
    for (std::string x; std::getline(ss, x, by);) v.push_back(x);
    return v;
}

struct Arm {
    engine::SpecConfig spec = engine::SpecConfig::usual();
    engine::RoundMode rounds = engine::RoundMode::Fused;
    engine::Streamers streamers;
    int lanes = -1;   // -1: as the engine was opened
    bool full_head = false;
};
Arm parse_arm(const std::string& text) {
    Arm a;
    std::istringstream in(text);
    for (std::string item; in >> item;) {
        const std::size_t eq = item.find('=');
        const std::string key = item.substr(0, eq), v = eq == std::string::npos ? "" : item.substr(eq + 1);
        const int n = std::atoi(v.c_str());
        engine::SpecConfig& sc = a.spec;
        if (key == "k" && n > 0) { sc.adaptive = false; sc.k = sc.kmax = n; }
        else if (key == "kmax" && n > 0) sc.kmax = n;
        else if (key == "gate" && sampling::DraftGate::parse(v, sc.gate)) continue;
        else if (key == "copy") sc.copy_min = n;
        else if (key == "rounds" && (v == "fused" || v == "stepwise")) a.rounds = v == "fused" ? engine::RoundMode::Fused : engine::RoundMode::Stepwise;
        else if (key == "lanes") a.lanes = n;
        else if (key == "head" && (v == "screened" || v == "full")) a.full_head = v == "full";
        else if (key == "streamers" && std::sscanf(v.c_str(), "%d:%d:%d", &a.streamers.workgroups, &a.streamers.depth, &a.streamers.mib) >= 1) continue;
        else throw std::runtime_error("--arms: " + item);
    }
    if (const std::string why = a.spec.problem(); !why.empty()) throw std::runtime_error("--arms: " + why);
    return a;
}

std::vector<std::int32_t> read_prompt(const std::string& path, const tok::Tokenizer& tk) {   // messages, each behind a line "@@@ <role>"
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    tok::ChatRequest req;
    for (std::string line; std::getline(in, line);) {
        if (line.rfind("@@@ ", 0) == 0) {
            req.messages.emplace_back();
            req.messages.back().role = line.substr(4);
        } else if (!req.messages.empty()) req.messages.back().content += line + "\n";
    }
    req.add_generation_prompt = true;
    std::string text, err;
    if (!qwen4::render_chat(req, text, err)) throw std::runtime_error(err);
    return tk.encode(text, true, false);
}

} // namespace

int main(int argc, char** argv) try {
    std::string model, prompt_files, arm_text;
    int reps = 4, n_new = 300, warm = 1, seed0 = 9300;
    bool vary = false, greedy = false;
    engine::EngineOptions o;
    o.exec = engine::ExecMode::Window;
    o.mtp = true;
    o.mtp_vocab_list = "config/draft_vocab_agent.i32";
    o.mtp_request_rows = 2048;
    o.experts = engine::ExpertMode::Cache;
    o.cache_profile = "config/expert_profile_iq4xs.bin";
    o.cache_reserve_mib = 758;
    o.max_ctx = 131344;
    o.prefix_cache_mib = 2048;
    ArgReader r(argc, argv);
    while (r.next()) {
        const std::string& s = r.option;
        if (s == "--model") r.text(model);
        else if (s == "--prompts") r.text(prompt_files);
        else if (s == "--arms") r.text(arm_text);
        else if (s == "--reps") r.number(reps, 1);
        else if (s == "--n") r.number(n_new, 1);
        else if (s == "--warm") r.number(warm, 0);
        else if (s == "--seed") r.number(seed0, 0);
        else if (s == "--vary") vary = true;
        else if (s == "--greedy") greedy = true;
        else if (s == "--prof") o.prof = true;
        else if (s == "--mtp") r.text(o.mtp_file);
        else if (s == "--mtp-list") r.text(o.mtp_vocab_list);
        else if (s == "--mtp-request-rows") r.number(o.mtp_request_rows, 0);
        else if (s == "--profile") r.text(o.cache_profile);
        else if (s == "--wgs") r.number(o.wgs, 0);
        else if (s == "--room") r.number(o.vram_room_mib, 0);
        else if (s == "--reserve") r.number(o.cache_reserve_mib, 0);
        else if (s == "--slots") r.number(o.cache_slots, 0);
        else if (s == "--mtp-slots") r.number(o.mtp_slots, 0);
        else if (s == "--ctx") r.number(o.max_ctx, 1);
        else r.unknown();
    }
    if (r.error.empty() && (model.empty() || prompt_files.empty())) r.error = "needs --model and --prompts";
    if (!r.error.empty()) { std::fprintf(stderr, "%smaavo-round-replay: %s\n", kUsage, r.error.c_str()); return 2; }

    std::string err;
    const auto file = gguf::GgufFile::open(model, err);
    if (!file) throw std::runtime_error(err);
    const auto tk = tok::Tokenizer::from_gguf(*file, err);
    if (!tk) throw std::runtime_error(err);
    std::vector<Arm> arms;
    for (const std::string& s : split(arm_text + ";", ';')) {
        std::printf("A %zu %s\n", arms.size(), s.c_str());
        arms.push_back(parse_arm(s));
    }
    const std::vector<std::string> files = split(prompt_files, ',');
    std::vector<std::vector<std::int32_t>> prompts;
    for (const std::string& fn : files) {
        prompts.push_back(read_prompt(fn, *tk));
        std::printf("P %zu %s tokens %zu\n", prompts.size() - 1, fn.c_str(), prompts.back().size());
    }
    const auto e = engine::Engine::open(*file, o, err);
    if (!e) throw std::runtime_error(err);
    sampling::Params sp;
    if (!greedy) { sp.temperature = 1.f; sp.top_k = 20; sp.top_p = 0.95f; }
    std::vector<std::vector<std::int32_t>> reference(prompts.size());
    int run = 0;
    const auto one = [&](std::size_t p, std::size_t arm, int rep) {
        const std::vector<std::int32_t>& prompt = prompts[p];
        const Arm& a = arms[arm];
        const int n = static_cast<int>(prompt.size());
        e->debug_rounds(a.rounds);
        if (a.lanes >= 0) e->debug_set_miss_lanes(a.lanes);
        e->debug_set_streamers(a.streamers);
        e->debug_full_head(a.full_head);
        const int kept = e->prefix_restore(prompt.data(), n);
        engine::GenParams gp;
        gp.max_new = n_new;
        gp.sampling = sp;
        gp.seed = static_cast<std::uint64_t>(seed0) + p + (vary ? 1000 * static_cast<std::uint64_t>(rep + 1) : 0);
        gp.ctx_limit = o.max_ctx;
        std::vector<float> row;
        engine::Engine::PrefillLogits want;
        want.lo = n - 1;
        want.hi = n;
        want.fn = [&](int, const float* lg) { row.assign(lg, lg + e->n_vocab()); };
        if (e->prefill(prompt.data() + kept, n - kept, nullptr, &want) < n - kept || row.empty()) throw std::runtime_error("prefill incomplete");
        const std::int32_t first = sampling::process(row.data(), e->n_vocab(), sp, nullptr, 0).sample(sampling::rng64(gp.seed, 0, 0));
        engine::SpecStats st;
        std::vector<std::int32_t> got;
        const engine::ExpertCacheStats c0 = e->cache_stats();
        std::fflush(stdout);
        std::fprintf(stderr, "RUN %d prompt %zu arm %zu rep %d\n", run, p, arm, rep);
        std::map<std::pair<int, int>, std::pair<double, long>> phases;   // (step of the call, phase kind)
        std::map<int, double> window;                                    // phase kind -> sum over the passes
        long calls = 0;
        engine::GenHooks hooks;
        if (o.prof) hooks.cancel = [&] {   // polled before every round: the phase times are those of the previous round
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
        const engine::GenOutcome out = engine::decode(*e, prompt, first, gp, [&](int t) { return tk->is_eog(t); }, &a.spec, &st, hooks, &got);
        for (const auto& [sk, v] : phases)
            std::printf("F %d %zu %zu step %d kind %d us_per_call %.2f us_per_phase %.2f per_call %.2f\n", run, p, arm, sk.first, sk.second, v.first / calls, v.first / v.second, double(v.second) / calls);
        for (const auto& [kind, us] : window) std::printf("V %d %zu %zu kind %d us_per_pass %.2f\n", run, p, arm, kind, us / calls);
        for (std::size_t i = 0; i < st.round_ms.size(); ++i) std::printf("R %d %zu %zu %d %zu %.4f\n", run, p, arm, rep, i, st.round_ms[i]);
        std::vector<std::int32_t>& ref = reference[p];
        if (ref.empty() || vary) ref = got;
        const engine::ExpertCacheStats c1 = e->cache_stats();
        const std::size_t L = e->config().n_layer;
        std::printf("S run %d prompt %zu arm %zu rep %d kept %d of %d tokens %zu same %d decode_s %.6f rounds %ld draft_ms %.4f verify_ms %.4f sample_ms %.4f slots %d "
                    "mtp_sel %llu mtp_miss %llu sel %llu miss %llu zero_copy %llu\n",
                    run, p, arm, rep, kept, n, got.size(), int(got == ref), out.decode_s, st.rounds, st.draft_ms, st.verify_ms, st.sample_ms, e->stats().cache_slots,
                    (unsigned long long)(c1.layer_sel[L] - c0.layer_sel[L]), (unsigned long long)(c1.layer_miss[L] - c0.layer_miss[L]), (unsigned long long)(c1.selections - c0.selections),
                    (unsigned long long)(c1.misses - c0.misses), (unsigned long long)(c1.zero_copy_bytes - c0.zero_copy_bytes));
        ++run;
        if (got != ref) {
            std::size_t d = 0;
            while (d < got.size() && d < ref.size() && got[d] == ref[d]) ++d;
            std::printf("MISMATCH prompt %zu arm %zu rep %d first difference at token %zu\n", p, arm, rep, d);
        }
        std::fflush(stdout);
    };
    // Prompts of one depth (the same file name up to the last '_') share the timeline: a group is finished before the next one, so that only the tails are prefilled again.
    const auto group = [&](std::size_t i) { return files[i].substr(0, files[i].rfind('_')); };
    for (std::size_t g0 = 0, g1; g0 < prompts.size(); g0 = g1) {
        for (g1 = g0 + 1; g1 < prompts.size() && group(g1) == group(g0);) ++g1;
        for (int w = 0; w < warm; ++w)
            for (std::size_t p = g0; p < g1; ++p) one(p, 0, -1);   // fills the caches and sets the reference tokens
        for (int rep = 0; rep < reps; ++rep)
            for (std::size_t q = 0; q < arms.size(); ++q)          // mirrored order: arms 0..n-1, then n-1..0; odd prompts start reversed
                for (std::size_t p = g0; p < g1; ++p) one(p, (static_cast<std::size_t>(rep) + p) & 1 ? arms.size() - 1 - q : q, rep);
    }
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "unavailable: %s\n", ex.what());
    return 1;
}
