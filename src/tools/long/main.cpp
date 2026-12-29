// maavo-long (task M7.1): long-context and prefix-cache measurements on the real engine.
//   --mode depth    batched prefill of L corpus tokens, then plain and speculative decoding at that depth (tok/s, VRAM, cache hit rate)
//   --mode needle   needle-in-a-haystack: a fact hidden at a relative depth in L tokens of corpus text, asked after the text
//   --mode dump     teacher-forced logits of the last --dump-n positions of an L-token prompt to a file (parity F16 vs int8 KV); --dump-win W (1..4): those
//                   positions go through the decode window kernel in windows of W tokens instead of the batched prefill (M7.3)
//   --mode cmp      compares two dump files: mean KL, top-1 agreement, max |logit error|
//   --mode prefix   multi-turn agentic replay with and without prefix reuse
//   --save-state FILE / --load-state FILE (depth mode, one --lens value): after the prefill of the first run the engine state (KV, GDN / conv states, positions, first token) is written to FILE;
//                   with --load-state every run restores it instead of prefilling (M7.5; bit-exact, see --mode statecheck)
//   --mode spillcheck  M10.6a: spill / restore times at depth --lens L1,L2 (from VRAM, from the pool, restore through staging and into the pool) and exactness (logits of 32 steps)
//   --mode statecheck  prefill L tokens, save the state, decode 32 tokens and hash their logits; reset, load the state, decode again: the logits and tokens must be bit-identical
//   --mode passes   M7.7: ms per window pass at fixed N (--ns 1,2,3,4) at depth --lens L, replaying the greedy continuation (all drafts "accepted"), with cache counters and, with --prof,
//                   the per-phase profile; --fixk K (1..3) in depth mode runs fixed-k speculation and prints draft / verify ms per round
//   --mode ab       paired comparison of window kernels in one process: --ab FILE[,FILE..] names other builds of the N = 2..4 object. Every window of the
//                   replay runs once cold (its experts may be missing) and then once per object from the same state, in rotated order; prints the paired differences, with --prof per phase,
//                   and counts windows whose tokens (with --hash-logits: logits) differ from the engine's own object
//   --mode mspasses M10.3: ms per pass of the multi-session window (C=2 k=1, C=4 k=0) against the single-session window passes at depth --lens L (run_mspasses)
//   --mode quick    M7.5: the quick benchmark in ONE engine process (scripts/bench/quick.sh): plain and adaptive-spec decode on short prompts, prefill, plain and spec decode at depth
// Corpus: --text FILE (default bench/long/long_corpus.txt, multilingual text, specifications and technical reports).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "core/gguf/gguf.h"
#include "core/sampling.h"
#include "core/tokenizer/chat_template.h"
#include "core/tokenizer/tokenizer.h"
#include "engine/engine.h"
#include "engine/spec.h"
#include "platform/platform_spill.h"
#include "kernels/hip/persistent_params.h"
#include "kernels/hip/window_params.h"
#include <map>

using namespace maavo;

namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Args {
    std::string model, mode = "depth", text = "bench/long/long_corpus.txt", cache_profile, mtp_file, mtp_list = "config/draft_vocab_corpus.i32";
    std::string save_state, load_state, state_dir, qprompts = "bench/prompts/chat_1.txt,bench/prompts/code_1.txt,bench/prompts/math_1.txt", summary_file;
    std::string ns = "1,2,3,4", lens = "4096", out, in1, in2, vram_file, positions = "0.1,0.5,0.9", script, ab;
    double halflife = 125.0;
    int fixk = 0, warm = 32, n = 256, runs = 2, ctx = 0, cache_slots = 0, dump_n = 128, chunk = 4096, kv_int8 = -1, prefix_mib = 0, prefix_interval = 2048, reuse = 1, text_off = 0, cache_reserve = 512, dump_win = 0, wgs = 0, coop = 1, qprefill = 16384, qdepth = 32768;
    bool spec = true, plain = true, mtp = true, prof = false, hash_logits = false;
};

bool parse(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        auto nx = [&](std::string& v) { if (i + 1 >= argc) return false; v = argv[++i]; return true; };
        auto ni = [&](int& v) { if (i + 1 >= argc) return false; v = std::atoi(argv[++i]); return true; };
        if (s == "--model") { if (!nx(a.model)) return false; }
        else if (s == "--mode") { if (!nx(a.mode)) return false; }
        else if (s == "--text") { if (!nx(a.text)) return false; }
        else if (s == "--text-off") { if (!ni(a.text_off)) return false; }
        else if (s == "--cache-profile") { if (!nx(a.cache_profile)) return false; }
        else if (s == "--mtp-file") { if (!nx(a.mtp_file)) return false; }
        else if (s == "--mtp-list") { if (!nx(a.mtp_list)) return false; }
        else if (s == "--save-state") { if (!nx(a.save_state)) return false; }
        else if (s == "--load-state") { if (!nx(a.load_state)) return false; }
        else if (s == "--state-dir") { if (!nx(a.state_dir)) return false; }
        else if (s == "--qprompts") { if (!nx(a.qprompts)) return false; }
        else if (s == "--summary-file") { if (!nx(a.summary_file)) return false; }
        else if (s == "--qprefill") { if (!ni(a.qprefill)) return false; }
        else if (s == "--qdepth") { if (!ni(a.qdepth)) return false; }
        else if (s == "--cache-halflife") { std::string t; if (!nx(t)) return false; a.halflife = std::atof(t.c_str()); }
        else if (s == "--ns") { if (!nx(a.ns)) return false; }
        else if (s == "--ab") { if (!nx(a.ab)) return false; }
        else if (s == "--fixk") { if (!ni(a.fixk)) return false; }
        else if (s == "--warm") { if (!ni(a.warm)) return false; }
        else if (s == "--lens") { if (!nx(a.lens)) return false; }
        else if (s == "--out") { if (!nx(a.out)) return false; }
        else if (s == "--in1") { if (!nx(a.in1)) return false; }
        else if (s == "--in2") { if (!nx(a.in2)) return false; }
        else if (s == "--vram-file") { if (!nx(a.vram_file)) return false; }
        else if (s == "--positions") { if (!nx(a.positions)) return false; }
        else if (s == "--script") { if (!nx(a.script)) return false; }
        else if (s == "--n") { if (!ni(a.n)) return false; }
        else if (s == "--runs") { if (!ni(a.runs)) return false; }
        else if (s == "--ctx") { if (!ni(a.ctx)) return false; }
        else if (s == "--cache-slots") { if (!ni(a.cache_slots)) return false; }
        else if (s == "--wgs") { if (!ni(a.wgs)) return false; }     // workgroups of the persistent grid (0: the engine default)
        else if (s == "--coop") { if (!ni(a.coop)) return false; }   // 0: plain launches
        else if (s == "--cache-reserve") { if (!ni(a.cache_reserve)) return false; }
        else if (s == "--dump-n") { if (!ni(a.dump_n)) return false; }
        else if (s == "--dump-win") { if (!ni(a.dump_win)) return false; }
        else if (s == "--chunk") { if (!ni(a.chunk)) return false; }
        else if (s == "--kv-int8") { if (!ni(a.kv_int8)) return false; }
        else if (s == "--prefix-mib") { if (!ni(a.prefix_mib)) return false; }
        else if (s == "--prefix-interval") { if (!ni(a.prefix_interval)) return false; }
        else if (s == "--reuse") { if (!ni(a.reuse)) return false; }
        else if (s == "--no-spec") a.spec = false;
        else if (s == "--no-plain") a.plain = false;
        else if (s == "--no-mtp") a.mtp = false;
        else if (s == "--prof") a.prof = true;
        else if (s == "--hash-logits") a.hash_logits = true;   // mode passes: hash of the logits of all replayed positions (the same set for every N); the times then include the logits
        else return false;
    }
    return !a.model.empty() || a.mode == "cmp";
}

std::vector<int> split_ints(const std::string& s) {
    std::vector<int> v;
    for (std::size_t p0 = 0; p0 < s.size();) {
        const std::size_t p1 = s.find(',', p0);
        v.push_back(std::atoi(s.substr(p0, p1 == std::string::npos ? std::string::npos : p1 - p0).c_str()));
        p0 = p1 == std::string::npos ? s.size() : p1 + 1;
    }
    return v;
}
std::vector<double> split_doubles(const std::string& s) {
    std::vector<double> v;
    for (std::size_t p0 = 0; p0 < s.size();) {
        const std::size_t p1 = s.find(',', p0);
        v.push_back(std::atof(s.substr(p0, p1 == std::string::npos ? std::string::npos : p1 - p0).c_str()));
        p0 = p1 == std::string::npos ? s.size() : p1 + 1;
    }
    return v;
}

double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[v.size() / 2]; }

long vram_used_mib(const Args& a) {
    if (a.vram_file.empty()) return -1;
    std::ifstream f(a.vram_file);
    unsigned long long b = 0;
    if (!(f >> b)) return -1;
    return static_cast<long>(b >> 20);
}

std::string read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return std::string();
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void print_cache(engine::Engine& e, const char* label) {
    if (!e.has_expert_cache()) return;
    e.cache_sync();
    const engine::ExpertCacheStats c = e.cache_stats();
    const double ttok = c.trunk_records / 40.0;
    std::printf("  cache [%s]: %d slots/layer, trunk hit %.3f%%, %.3f misses per token-evaluation, PCIe zero-copy %.1f KiB per pass\n", label, e.stats().cache_slots,
                c.trunk_selections ? 100.0 * c.trunk_hits / c.trunk_selections : 0.0, ttok > 0 ? double(c.trunk_misses) / ttok : 0.0, c.passes ? c.zero_copy_bytes / 1024.0 / c.passes : 0.0);
    std::printf("  cache [%s] policy: %llu passes, %llu landed, %llu refill copies (%llu evictions), %llu rejected, %llu dropped; distinct missing experts per pass %.2f, per token-evaluation %.3f\n", label, (unsigned long long)c.passes, (unsigned long long)c.landed, (unsigned long long)c.refills,
                (unsigned long long)c.evictions, (unsigned long long)c.rejected, (unsigned long long)c.dropped, c.passes ? double(c.union_misses) / c.passes : 0.0, ttok > 0 ? double(c.union_misses) / ttok : 0.0);
}

struct Ctx {
    Args a;
    std::unique_ptr<gguf::GgufFile> file;
    std::unique_ptr<engine::Engine> eng;
    std::unique_ptr<tok::Tokenizer> tk;
    std::vector<std::int32_t> corpus;
};

bool open_all(Ctx& c, int max_ctx, bool want_mtp, std::string& err) {
    const Args& a = c.a;
    c.file = gguf::GgufFile::open(a.model, err);
    if (!c.file) { err = "cannot open model: " + err; return false; }
    c.tk = tok::Tokenizer::from_gguf(*c.file, err);
    if (!c.tk) { err = "tokenizer: " + err; return false; }
    const std::string text = read_file(a.text);
    if (text.empty()) { err = "cannot read " + a.text; return false; }
    c.corpus = c.tk->encode(text, true, false);
    engine::EngineOptions eo;
    eo.max_ctx = max_ctx;
    eo.experts = engine::ExpertMode::Cache;
    eo.exec = engine::ExecMode::Window;
    eo.persistent_coop = a.coop != 0;
    eo.persistent_wgs = a.wgs;
    eo.cache_slots = a.cache_slots;
    eo.cache_reserve_mib = a.cache_reserve;
    eo.cache_profile = a.cache_profile;
    eo.cache_halflife = a.halflife;
    eo.prefill_chunk = a.chunk;
    if (want_mtp) { eo.mtp = true; eo.mtp_vocab = 32768; eo.mtp_vocab_list = a.mtp_list; eo.mtp_file = a.mtp_file; }
    eo.kv_int8 = a.kv_int8;
    eo.persistent_prof = a.prof;
    eo.prefix_cache_mib = a.prefix_mib;
    eo.prefix_interval = a.prefix_interval;
    c.eng = engine::Engine::open(*c.file, eo, err);
    if (!c.eng) { err = "engine: " + err; return false; }
    return true;
}

// Chat prompt of exactly L tokens: the chat template (thinking off) around corpus tokens [from, from + L - overhead) and a question.
std::vector<std::int32_t> build_prompt(Ctx& c, int L, int from, const std::string& question, std::string& err) {
    tok::ChatRequest req;
    tok::ChatMessage m;
    m.role = "user";
    m.content = "@@DOC@@" + question;
    req.messages.push_back(m);
    req.add_generation_prompt = true;
    req.enable_thinking = tok::Tri::False;
    std::string text;
    if (!tok::render_chat(req, text, err)) return {};
    const std::size_t k = text.find("@@DOC@@");
    std::vector<std::int32_t> pre = c.tk->encode(text.substr(0, k), true, false), post = c.tk->encode(text.substr(k + 7), true, false);
    const int body = L - static_cast<int>(pre.size() + post.size());
    if (body < 1 || from + body > static_cast<int>(c.corpus.size())) { err = "prompt of " + std::to_string(L) + " tokens does not fit the corpus"; return {}; }
    std::vector<std::int32_t> out = pre;
    out.insert(out.end(), c.corpus.begin() + from, c.corpus.begin() + from + body);
    out.insert(out.end(), post.begin(), post.end());
    return out;
}

const char* kQuestion = "\n\nSummarise the text above in detail: list the main topics, the measured numbers it mentions and the decisions it records.";

// ---- depth ----------------------------------------------------------------------------------------------------------------------------------------------
int run_depth(Ctx& c) {
    const Args& a = c.a;
    const std::vector<int> lens = split_ints(a.lens);
    int maxlen = 0;
    for (int l : lens) maxlen = std::max(maxlen, l);
    std::string err;
    if (!open_all(c, a.ctx > 0 ? a.ctx : maxlen + a.n + 16, a.spec, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    engine::Engine& e = *c.eng;
    if (static_cast<int>(c.corpus.size()) < maxlen) { std::fprintf(stderr, "corpus has only %zu tokens (< %d)\n", c.corpus.size(), maxlen); return 1; }
    const auto& st = e.stats();
    std::printf("corpus %zu tokens; engine: max_ctx %d, state %.0f MiB, cache %d slots/layer (%.0f MiB arena), kv_int8 %d; VRAM used after open %ld MiB\n", c.corpus.size(),
                a.ctx > 0 ? a.ctx : maxlen + a.n + 16, st.vram_state_bytes / 1048576.0, st.cache_slots, st.vram_cache_bytes / 1048576.0, a.kv_int8, vram_used_mib(a));
    auto eog = [](std::int32_t) { return false; };
    // warm-up: module load and code cache
    e.reset();
    e.prefill(c.corpus.data(), 512, nullptr);
    for (int L : lens) {
        std::vector<std::int32_t> prompt = build_prompt(c, L, a.text_off, kQuestion, err);
        if (prompt.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        std::vector<double> pre_ms, plain_tps, spec_tps, spec_tpr;
        long vram_after = -1;
        for (int mode = 0; mode < 2; ++mode) {
            if ((mode == 0 && !a.plain) || (mode == 1 && !a.spec)) continue;
            for (int r = 0; r < a.runs; ++r) {
                std::int32_t am = -1;
                const double t0 = now_s();
                if (!a.load_state.empty()) {   // M7.5: restore the prefilled sequence instead of prefilling it
                    std::vector<std::int32_t> note;
                    if (!e.load_state(a.load_state, note, err)) { std::fprintf(stderr, "load-state: %s\n", err.c_str()); return 1; }
                    if (note.empty() || e.sequence() != prompt) { std::fprintf(stderr, "load-state: the state file does not hold this prompt (%d tokens, --lens %d, --text-off / corpus must match)\n", e.n_past(), L); return 1; }
                    am = note[0];
                } else {
                    e.reset();
                    e.prefill(prompt.data(), L, &am);
                }
                const double tp = (now_s() - t0) * 1000.0;
                if (!a.save_state.empty() && mode == 0 && r == 0) {
                    std::string e2;
                    if (!e.save_state(a.save_state, {am}, e2)) { std::fprintf(stderr, "save-state: %s\n", e2.c_str()); return 1; }
                    std::printf("  state saved to %s (%d tokens)\n", a.save_state.c_str(), L);
                }
                if (mode == 0) pre_ms.push_back(tp);
                if (vram_after < 0) vram_after = vram_used_mib(a);
                if (e.has_expert_cache()) { e.cache_sync(); e.cache_reset_stats(); }
                engine::GenParams gp;
                gp.max_new = a.n;
                gp.ctx_limit = e.n_past() + a.n + 8;
                std::vector<double> stamp;   // time of every delivered token
                engine::GenHooks hk;
                hk.on_token = [&](std::int32_t) { stamp.push_back(now_s()); return true; };
                engine::SpecConfig sc;
                sc.adaptive = a.fixk == 0;
                sc.kmax = 3;
                if (a.fixk > 0) sc.k = a.fixk;
                engine::SpecStats ss;
                std::vector<std::int32_t> out;
                const engine::GenOutcome o = engine::decode(e, prompt, am, gp, eog, mode == 1 ? &sc : nullptr, &ss, hk, &out);
                const double tps = (o.n_generated > 1 ? o.n_generated - 1 : 0) / o.decode_s;
                // windows of 128 generated tokens: tokens 1..128 (after the first), 129..256, ...
                std::string win;
                for (std::size_t w0 = 1; w0 + 128 <= stamp.size(); w0 += 128) { char b[32]; std::snprintf(b, sizeof b, "%.1f ", 128.0 / (stamp[w0 + 127] - stamp[w0 - 1])); win += b; }
                (mode == 0 ? plain_tps : spec_tps).push_back(tps);
                if (mode == 1) spec_tpr.push_back(ss.rounds ? double(ss.committed) / ss.rounds : 0.0);
                std::printf("  L=%d %s run %d: %s %.1f ms (%.1f tok/s), decode %.2f tok/s (%ld tokens in %.3f s; per 128 tokens: %s)%s", L, mode == 0 ? "plain" : "spec-adaptive", r + 1, a.load_state.empty() ? "prefill" : "state load", tp, L / (tp / 1000.0), tps,
                            o.n_generated, o.decode_s, win.c_str(), mode == 1 ? "" : "\n");
                if (mode == 1) std::printf(", %.3f committed/round over %ld rounds, rounds by k: %ld/%ld/%ld\n", ss.rounds ? double(ss.committed) / ss.rounds : 0.0, ss.rounds, ss.rounds_k[1], ss.rounds_k[2], ss.rounds_k[3]);
                if (mode == 1 && ss.rounds > 0) {   // M7.7: cost of a round split into the MTP draft and the verify window
                    std::printf("    rounds: %ld, mean %.3f ms per round = draft %.3f + verify %.3f + rollback %.3f ms; verify by N:", ss.rounds, (ss.draft_ms + ss.verify_ms + ss.rollback_ms) / ss.rounds, ss.draft_ms / ss.rounds, ss.verify_ms / ss.rounds, ss.rollback_ms / ss.rounds);
                    for (const auto& kv : ss.verify_by_n) std::printf(" N=%d %.3f ms (x%ld)", kv.first, kv.second.first / kv.second.second, kv.second.second);
                    std::printf("; draft by (catch-up, k):");
                    for (const auto& kv : ss.draft_by_shape) std::printf(" (%d,%d) %.3f ms (x%ld)", kv.first.first, kv.first.second, kv.second.first / kv.second.second, kv.second.second);
                    std::printf("\n");
                }
                if (r + 1 == a.runs) print_cache(e, mode == 0 ? "plain decode" : "spec decode");
                std::fflush(stdout);
            }
        }
        const std::size_t nq = 11;   // QSA layers incl. the MTP block
        const double kv_f16 = nq * (double(L) * (512 * 2 * 2 + 128 * 2) + double(L / 4) * 128 * 2) / 1048576.0;
        std::printf("DEPTH %d: prefill median %.1f ms = %.1f tok/s | plain tok/s median %.2f (%zu runs) | spec-adaptive tok/s median %.2f (%zu runs), committed/round %.3f | KV+indexer in use (F16 layout, %zu layers) %.0f MiB | VRAM used after prefill %ld MiB\n",
                    L, med(pre_ms), L / (med(pre_ms) / 1000.0), med(plain_tps), plain_tps.size(), med(spec_tps), spec_tps.size(), med(spec_tpr), nq, kv_f16, vram_after);
        std::fflush(stdout);
    }
    return 0;
}

// ---- needle ---------------------------------------------------------------------------------------------------------------------------------------------
std::string detok(Ctx& c, const std::vector<std::int32_t>& t) {
    std::string s;
    for (std::int32_t id : t) c.tk->append_piece(id, true, s);
    return s;
}

int run_needle(Ctx& c) {
    const Args& a = c.a;
    const std::vector<int> lens = split_ints(a.lens);
    const std::vector<double> pos = split_doubles(a.positions);
    int maxlen = 0;
    for (int l : lens) maxlen = std::max(maxlen, l);
    std::string err;
    if (!open_all(c, a.ctx > 0 ? a.ctx : maxlen + 64, false, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    engine::Engine& e = *c.eng;
    const char* words[] = {"amber-falcon", "cobalt-heron", "violet-marmot", "scarlet-otter", "ivory-lynx", "jade-condor"};
    int pass = 0, total = 0, idx = 0;
    for (int L : lens) {
        for (double d : pos) {
            const std::string pass_s = std::string(words[idx % 6]) + "-" + std::to_string(1000 + (idx * 7919 + L) % 9000);
            ++idx;
            tok::ChatRequest req;
            tok::ChatMessage m;
            m.role = "user";
            m.content = "@@DOC@@\n\nQuestion: what is the build tag of the release mentioned in the release note? Answer with the build tag only.";
            req.messages.push_back(m);
            req.add_generation_prompt = true;
            req.enable_thinking = tok::Tri::False;
            std::string text;
            if (!tok::render_chat(req, text, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            const std::size_t k = text.find("@@DOC@@");
            std::vector<std::int32_t> pre = c.tk->encode(text.substr(0, k), true, false), post = c.tk->encode(text.substr(k + 7), true, false);
            const std::vector<std::int32_t> needle = c.tk->encode("\n\nRelease note: the build tag of this release is " + pass_s + ".\n\n", true, false);
            const int body = L - static_cast<int>(pre.size() + post.size() + needle.size());
            if (body < 16 || body > static_cast<int>(c.corpus.size())) { std::fprintf(stderr, "L=%d does not fit the corpus\n", L); return 1; }
            const int at = static_cast<int>(d * body);
            std::vector<std::int32_t> prompt = pre;
            prompt.insert(prompt.end(), c.corpus.begin(), c.corpus.begin() + at);
            prompt.insert(prompt.end(), needle.begin(), needle.end());
            prompt.insert(prompt.end(), c.corpus.begin() + at, c.corpus.begin() + body);
            prompt.insert(prompt.end(), post.begin(), post.end());
            e.reset();
            std::int32_t first = -1;
            const double t0 = now_s();
            e.prefill(prompt.data(), static_cast<int>(prompt.size()), &first);
            const double tp = now_s() - t0;
            engine::GenParams gp;
            gp.max_new = a.n;   // 256 by default: the model may reason before it answers
            gp.ctx_limit = e.n_past() + a.n + 8;
            std::vector<std::int32_t> out;
            engine::decode(e, prompt, first, gp, [&](std::int32_t t) { return c.tk->is_eog(t); }, nullptr, nullptr, {}, &out);
            const std::string ans = detok(c, out);
            const bool ok = ans.find(pass_s) != std::string::npos;
            ++total;
            pass += ok;
            std::string a1 = ans;
            for (char& ch : a1) if (ch == '\n') ch = ' ';
            std::printf("NEEDLE L=%d depth %.2f (token %d of %zu) prefill %.1f s: %s  answer: \"%s\" expected \"%s\"\n", L, d, static_cast<int>(pre.size()) + at, prompt.size(), tp, ok ? "FOUND" : "MISSED", a1.c_str(), pass_s.c_str());
            std::fflush(stdout);
        }
    }
    std::printf("NEEDLE summary: %d of %d found (kv_int8 %d)\n", pass, total, a.kv_int8);
    return 0;
}

// ---- dump / cmp (parity of two engine configurations) -----------------------------------------------------------------------------------------------------
int run_dump(Ctx& c) {
    const Args& a = c.a;
    const int L = split_ints(a.lens).front();
    std::string err;
    if (!open_all(c, a.ctx > 0 ? a.ctx : L + 80, false, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    engine::Engine& e = *c.eng;
    std::vector<std::int32_t> prompt = build_prompt(c, L, a.text_off, kQuestion, err);
    if (prompt.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const int V = e.n_vocab();
    std::ofstream f(a.out, std::ios::binary);
    const int cnt = std::min(a.dump_n, L);
    f.write(reinterpret_cast<const char*>(&cnt), 4);
    f.write(reinterpret_cast<const char*>(&V), 4);
    e.reset();
    std::int32_t first = -1;
    const double t0 = now_s();
    if (a.dump_win > 0) {
        // M7.3: the last cnt positions teacher-forced through the decode (window) kernel in windows of dump_win tokens, logits of every position
        const int W = std::min(4, a.dump_win);
        if (L - cnt > 0) e.prefill(prompt.data(), L - cnt, &first);
        std::vector<float> lg(std::size_t(W) * V);
        std::int32_t am[4];
        for (int i = L - cnt; i < L; i += W) {
            const int nw = std::min(W, L - i);
            e.eval_window(prompt.data() + i, nw, i, am, lg.data());
            f.write(reinterpret_cast<const char*>(lg.data()), std::size_t(nw) * V * 4);
            first = am[nw - 1];
        }
    } else {
        engine::Engine::PrefillLogits want;
        want.lo = L - cnt;
        want.hi = L;
        want.fn = [&](int, const float* lg) { f.write(reinterpret_cast<const char*>(lg), std::size_t(V) * 4); };
        e.prefill(prompt.data(), L, &first, &want);
    }
    std::printf("dump: %d positions of %d tokens (%s), %.1f s, kv_int8 %d, state %.0f MiB\n", cnt, L, a.dump_win > 0 ? "decode kernel" : "prefill", now_s() - t0, a.kv_int8,
                e.stats().vram_state_bytes / 1048576.0);
    engine::GenParams gp;
    gp.max_new = a.n;
    gp.ctx_limit = e.n_past() + a.n + 8;
    std::vector<std::int32_t> out;
    engine::decode(e, prompt, first, gp, [&](std::int32_t t) { return c.tk->is_eog(t); }, nullptr, nullptr, {}, &out);
    std::ofstream g(a.out + ".tokens");
    for (std::int32_t t : out) g << t << "\n";
    std::printf("greedy continuation (%zu tokens): %s\n", out.size(), detok(c, out).substr(0, 200).c_str());
    return 0;
}

int run_cmp(Ctx& c) {
    std::ifstream f1(c.a.in1, std::ios::binary), f2(c.a.in2, std::ios::binary);
    int n1 = 0, v1 = 0, n2 = 0, v2 = 0;
    f1.read(reinterpret_cast<char*>(&n1), 4); f1.read(reinterpret_cast<char*>(&v1), 4);
    f2.read(reinterpret_cast<char*>(&n2), 4); f2.read(reinterpret_cast<char*>(&v2), 4);
    if (!f1 || !f2 || n1 != n2 || v1 != v2) { std::fprintf(stderr, "dump files missing or different shapes\n"); return 1; }
    std::vector<float> a(v1), b(v1);
    std::vector<double> kl;
    int top1 = 0;
    double maxd = 0, sumd2 = 0, sumr2 = 0;
    for (int i = 0; i < n1; ++i) {
        f1.read(reinterpret_cast<char*>(a.data()), std::size_t(v1) * 4);
        f2.read(reinterpret_cast<char*>(b.data()), std::size_t(v1) * 4);
        // KL(softmax(a) || softmax(b)), a = reference
        double ma = -1e30, mb = -1e30;
        int ia = 0, ib = 0;
        for (int k = 0; k < v1; ++k) { if (a[k] > ma) { ma = a[k]; ia = k; } if (b[k] > mb) { mb = b[k]; ib = k; } }
        double za = 0, zb = 0;
        for (int k = 0; k < v1; ++k) { za += std::exp(double(a[k]) - ma); zb += std::exp(double(b[k]) - mb); }
        double kd = 0;
        for (int k = 0; k < v1; ++k) {
            const double pa = std::exp(double(a[k]) - ma) / za;
            if (pa > 1e-12) kd += pa * ((double(a[k]) - ma - std::log(za)) - (double(b[k]) - mb - std::log(zb)));
            const double d = double(a[k]) - b[k];
            maxd = std::max(maxd, std::fabs(d));
            sumd2 += d * d;
            sumr2 += double(a[k]) * a[k];
        }
        kl.push_back(kd);
        top1 += ia == ib;
    }
    std::sort(kl.begin(), kl.end());
    double mean = 0;
    for (double k : kl) mean += k;
    mean /= kl.size();
    std::printf("CMP %d positions: mean KL %.6f, median %.6f, p99 %.6f, max %.6f, top-1 agreement %d/%d = %.3f%%, max |logit diff| %.4f, logit rel L2 %.3e\n", n1, mean, kl[kl.size() / 2],
                kl[std::min<std::size_t>(kl.size() - 1, kl.size() * 99 / 100)], kl.back(), top1, n1, 100.0 * top1 / n1, maxd, std::sqrt(sumd2 / sumr2));
    std::ifstream t1(c.a.in1 + ".tokens"), t2(c.a.in2 + ".tokens");
    std::vector<int> x, y;
    int v;
    while (t1 >> v) x.push_back(v);
    while (t2 >> v) y.push_back(v);
    std::size_t m = std::min(x.size(), y.size()), first = m;
    for (std::size_t i = 0; i < m; ++i) if (x[i] != y[i]) { first = i; break; }
    std::printf("greedy continuation: %zu vs %zu tokens, first difference at %s%zu\n", x.size(), y.size(), first == m ? "none (identical over " : "token ", first);
    return 0;
}

// ---- prefix: multi-turn agentic replay ----------------------------------------------------------------------------------------------------------------------
int run_prefix(Ctx& c) {
    const Args& a = c.a;
    int turns = 5, tool_chars = 12000, sys_chars = 6000;
    if (const char* v = std::getenv("TURNS")) turns = std::atoi(v);
    if (const char* v = std::getenv("TOOL_CHARS")) tool_chars = std::atoi(v);
    if (const char* v = std::getenv("SYS_CHARS")) sys_chars = std::atoi(v);
    const bool extend = std::getenv("EXTEND") != nullptr;   // next prompt = previous prompt + generated tokens + the new tool result (the template keeps the reply as generated)
    const std::string text = read_file(a.text);
    std::string err;
    const int est = (sys_chars + turns * tool_chars) / 3 + 4096;
    if (!open_all(c, a.ctx > 0 ? a.ctx : est + 256, a.mtp, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    engine::Engine& e = *c.eng;
    // transcript: system (project context), user task, then (assistant tool call, tool result) pairs; turn t sends everything up to the t-th tool result
    std::vector<tok::ChatMessage> msgs;
    auto msg = [&](const char* role, const std::string& content) { tok::ChatMessage m; m.role = role; m.content = content; return m; };
    msgs.push_back(msg("system", "You are a coding agent. Project context follows.\n\n" + text.substr(a.text_off, sys_chars)));
    msgs.push_back(msg("user", "Read the project notes file by file and report every measured number you find."));
    std::vector<std::vector<std::int32_t>> prompts;   // recorded in the first pass, replayed in the second
    struct Row { int n_prompt = 0, kept = 0; double ttft = 0, prefill = 0, restore = 0; std::vector<std::int32_t> gen; std::vector<float> last; const char* how = ""; };
    std::vector<Row> rows[2];
    auto eog = [](std::int32_t) { return false; };   // never stop early: every turn compares 48 generated tokens
    for (int pass = 0; pass < 2; ++pass) {   // pass 0: no reuse (the reference), pass 1: reuse
        const bool reuse = pass == 1;
        if (pass == 1 && !a.reuse) break;
        e.reset();
        std::vector<tok::ChatMessage> conv = msgs;
        for (int t = 0; t < turns; ++t) {
            std::vector<std::int32_t> prompt;
            if (pass == 0) {
                if (extend && t > 0) {
                    prompt = prompts.back();
                    const auto& g = rows[0].back().gen;
                    prompt.insert(prompt.end(), g.begin(), g.end());
                    const std::string tail = "<|im_end|>\n<|im_start|>user\n<tool_response>\n" + text.substr(a.text_off + sys_chars + (t - 1) * tool_chars, tool_chars) + "\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
                    const std::vector<std::int32_t> tt = c.tk->encode(tail, true, false);
                    prompt.insert(prompt.end(), tt.begin(), tt.end());
                } else {
                    if (t > 0) {
                        conv.push_back(msg("assistant", "I will read the next part of the notes."));
                        conv.push_back(msg("tool", text.substr(a.text_off + sys_chars + (t - 1) * tool_chars, tool_chars)));
                    }
                    tok::ChatRequest req;
                    req.messages = conv;
                    req.add_generation_prompt = true;
                    req.enable_thinking = tok::Tri::False;
                    std::string rendered;
                    if (!tok::render_chat(req, rendered, err)) { std::fprintf(stderr, "chat template: %s\n", err.c_str()); return 1; }
                    prompt = c.tk->encode(rendered, true, false);
                }
                prompts.push_back(prompt);
            } else {
                prompt = prompts[t];
            }
            Row r;
            r.n_prompt = static_cast<int>(prompt.size());
            std::int32_t first = -1;
            engine::Engine::PrefillLogits want;
            want.lo = r.n_prompt - 1;
            want.hi = r.n_prompt;
            want.fn = [&](int, const float* lg) { r.last.assign(lg, lg + e.n_vocab()); };
            const double t0 = now_s();
            int start = 0;
            if (reuse) { start = e.prefix_restore(prompt.data(), r.n_prompt); r.how = e.prefix_info().how; r.restore = e.prefix_info().restore_ms; }
            else e.reset();
            const double t1 = now_s();
            e.prefill(prompt.data() + start, r.n_prompt - start, &first, &want);
            const double t2 = now_s();
            r.kept = start;
            r.prefill = (t2 - t1) * 1000.0;
            r.ttft = (t2 - t0) * 1000.0;
            engine::GenParams gp;
            gp.max_new = 48;
            gp.ctx_limit = e.n_past() + 64;
            engine::SpecConfig sc;
            sc.adaptive = true;
            sc.kmax = 3;
            engine::decode(e, prompt, first, gp, eog, a.mtp && a.spec ? &sc : nullptr, nullptr, {}, &r.gen);
            if (reuse) e.prefix_checkpoint();
            std::printf("  pass %s turn %d: prompt %d tokens, kept %d (%s), restore %.1f ms, prefill %.1f ms, TTFT %.1f ms, generated %zu tokens\n", reuse ? "REUSE" : "FULL", t + 1, r.n_prompt, r.kept,
                        reuse ? r.how : "reset", r.restore, r.prefill, r.ttft, r.gen.size());
            std::fflush(stdout);
            rows[pass].push_back(std::move(r));
        }
        if (reuse) {
            const auto pi = e.prefix_info();
            std::printf("  checkpoints held %d (%.1f MiB each, %.1f MiB total) at positions:", pi.n_ckpt, pi.ckpt_bytes / 1048576.0, pi.bytes / 1048576.0);
            for (int p : pi.positions) std::printf(" %d", p);
            std::printf("; taken %ld, evicted %ld, snapshot time total %.1f ms (buffer allocation %.1f ms)\n", pi.taken, pi.evicted, pi.take_ms_total, pi.alloc_ms_total);
        }
    }
    if (rows[1].empty()) return 0;
    int same = 0;
    for (std::size_t t = 0; t < rows[0].size(); ++t) {
        const Row& A = rows[0][t];
        const Row& B = rows[1][t];
        double md = 0;
        int ia = 0, ib = 0;
        for (std::size_t k = 0; k < A.last.size() && k < B.last.size(); ++k) {
            md = std::max(md, double(std::fabs(A.last[k] - B.last[k])));
            if (A.last[k] > A.last[ia]) ia = static_cast<int>(k);
            if (B.last[k] > B.last[ib]) ib = static_cast<int>(k);
        }
        double g1 = -1e30;
        for (std::size_t k = 0; k < A.last.size(); ++k) if (static_cast<int>(k) != ia && A.last[k] > g1) g1 = A.last[k];
        double klv = 0;   // KL(softmax(full) || softmax(reuse)) of the first-token distribution
        {
            const std::size_t V = std::min(A.last.size(), B.last.size());
            double ma = -1e30, mb = -1e30, za = 0, zb = 0;
            for (std::size_t k = 0; k < V; ++k) { ma = std::max<double>(ma, A.last[k]); mb = std::max<double>(mb, B.last[k]); }
            for (std::size_t k = 0; k < V; ++k) { za += std::exp(A.last[k] - ma); zb += std::exp(B.last[k] - mb); }
            for (std::size_t k = 0; k < V; ++k) { const double pa = std::exp(A.last[k] - ma) / za; if (pa > 1e-12) klv += pa * ((A.last[k] - ma - std::log(za)) - (B.last[k] - mb - std::log(zb))); }
        }
        const bool eq = A.gen == B.gen;
        same += eq;
        std::printf("TURN %zu: prompt %d, kept %d (%s) | TTFT full %.1f ms vs reuse %.1f ms (%.2fx) | first-token logits max |diff| %.3e, KL %.3e, same top-1 %d, top-1 minus top-2 gap %.4f | generated %zu vs %zu tokens: %s\n", t + 1,
                    A.n_prompt, B.kept, B.how, A.ttft, B.ttft, A.ttft / std::max(B.ttft, 1e-9), md, klv, ia == ib, A.last[ia] - g1, A.gen.size(), B.gen.size(), eq ? "IDENTICAL" : "DIFFERENT");
        if (!eq) {
            std::size_t k = 0;
            while (k < A.gen.size() && k < B.gen.size() && A.gen[k] == B.gen[k]) ++k;
            std::printf("   first difference at generated token %zu\n", k);
        }
    }
    std::printf("PREFIX summary: %d of %zu turns identical\n", same, rows[0].size());
    return 0;
}

// ---- prof: phase profile of plain N = 1 window passes at a given depth ---------------------------------------------------------------------------------------
int run_prof(Ctx& c) {
    const Args& a = c.a;
    const std::vector<int> lens = split_ints(a.lens);
    int maxlen = 0;
    for (int l : lens) maxlen = std::max(maxlen, l);
    std::string err;
    if (!open_all(c, a.ctx > 0 ? a.ctx : maxlen + a.n + 16, false, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    engine::Engine& e = *c.eng;
    for (int L : lens) {
        std::vector<std::int32_t> prompt = build_prompt(c, L, a.text_off, kQuestion, err);
        if (prompt.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        e.reset();
        std::int32_t next = -1;
        e.prefill(prompt.data(), L, &next);
        // warm the expert cache with a few tokens, then profile
        std::map<int, double> sum;
        std::map<int, long> cnt;
        double span = 0, wall = 0, stamps[8] = {};
        int prof_tokens = 0;
        const int warm = 64;
        for (int i = 0; i < a.n + warm; ++i) {
            std::int32_t am = -1;
            const double t0 = now_s();
            e.eval_window(&next, 1, e.n_past(), &am);
            const double dt = now_s() - t0;
            next = am;
            if (i < warm) continue;
            wall += dt;
            ++prof_tokens;
            for (int k = 0; k < 8; ++k) stamps[k] += e.stats().stamp_us_last_eval[k];
            for (const auto& pr : e.stats().phase_us_last_eval) {
                if (pr.first >= maavo_pk::W_MARK0) continue;
                sum[pr.first] += pr.second;
                cnt[pr.first] += 1;
                span += pr.second;
            }
        }
        std::printf("PROF depth %d: %d tokens, wall %.3f ms/token (%.1f tok/s), sum of phases %.1f us/token\n", L, prof_tokens, 1000.0 * wall / prof_tokens, prof_tokens / wall, span / prof_tokens);
        std::vector<std::pair<double, int>> order;
        for (const auto& kv : sum) order.push_back({kv.second, kv.first});
        std::sort(order.rbegin(), order.rend());
        for (const auto& o : order) std::printf("  %-34s %9.1f us/token  x%.2f  %.2f us each\n", maavo_pk::phase_name_w(o.second), o.first / prof_tokens, double(cnt[o.second]) / prof_tokens, o.first / cnt[o.second]);
        if (stamps[1] > 0 || stamps[7] > 0) {   // in-kernel stamps of a -DM37_STAMP build (WG 0, last stamped layer), us after stamp 0
            std::printf("  in-kernel stamps (WG 0, us after stamp 0, mean):");
            for (int k = 1; k < 8; ++k) std::printf(" %.2f", stamps[k] / prof_tokens);
            std::printf("\n");
        }
        print_cache(e, "prof");
        std::fflush(stdout);
    }
    return 0;
}

// ---- kvstat: how well would per-row int8 round-trip the K / V rows of a real prompt? (F16 engine, host simulation of the quantizer) -----------------------------------
int run_kvstat(Ctx& c) {
    const Args& a = c.a;
    const int L = split_ints(a.lens).front();
    std::string err;
    if (!open_all(c, L + 64, false, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    engine::Engine& e = *c.eng;
    std::vector<std::int32_t> prompt = build_prompt(c, L, a.text_off, kQuestion, err);
    if (prompt.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    e.reset();
    e.prefill(prompt.data(), L, nullptr);
    for (const auto& t : e.state_snapshot()) {
        if (t.name != "K" && t.name != "V") continue;
        const std::size_t rows = t.data.size() / 256;   // (position, group) rows of 256 values
        double e2 = 0, r2 = 0, e32 = 0, e64 = 0;
        std::vector<double> ratio;
        for (std::size_t r = 0; r < rows; ++r) {
            const float* x = t.data.data() + r * 256;
            float amax = 0;
            double ss = 0;
            for (int i = 0; i < 256; ++i) { amax = std::max(amax, std::fabs(x[i])); ss += double(x[i]) * x[i]; }
            const float sc = amax / 127.f;
            double es = 0;
            for (int i = 0; i < 256; ++i) { const float q = sc > 0 ? std::nearbyint(x[i] / sc) : 0.f; const double d = x[i] - q * sc; es += d * d; }
            e2 += es; r2 += ss;
            for (int bs = 32; bs <= 64; bs *= 2)
                for (int b0 = 0; b0 < 256; b0 += bs) {
                    float am = 0;
                    for (int i = b0; i < b0 + bs; ++i) am = std::max(am, std::fabs(x[i]));
                    const float sc2 = am / 127.f;
                    double er = 0;
                    for (int i = b0; i < b0 + bs; ++i) { const float q = sc2 > 0 ? std::nearbyint(x[i] / sc2) : 0.f; const double d = x[i] - q * sc2; er += d * d; }
                    (bs == 32 ? e32 : e64) += er;
                }
            ratio.push_back(amax / (std::sqrt(ss / 256) + 1e-30));
        }
        std::sort(ratio.begin(), ratio.end());
        std::printf("KVSTAT layer %2d %s: int8 round-trip rel L2: one scale per 256 %.3e, per 64 %.3e, per 32 %.3e; amax/rms per row: median %.2f p99 %.2f max %.2f (%zu rows)\n", t.layer, t.name.c_str(), std::sqrt(e2 / r2), std::sqrt(e64 / r2), std::sqrt(e32 / r2), ratio[ratio.size() / 2],
                    ratio[ratio.size() * 99 / 100], ratio.back(), rows);
    }
    return 0;
}

// ---- quick: the M7.5 quick benchmark (one engine process) ---------------------------------------------------------------------------------------------------------
// Short prompts (chat template, thinking on, like maavo-run): plain and adaptive-spec decode, run 0 is a warm-up and is not counted, runs 1..R are; the spec output must equal the
// plain output. Then batched prefill at --qprefill tokens (R runs) and decode at depth --qdepth: the prompt is prefilled once up to its last token (prefix checkpoint), every later
// run restores that checkpoint (Engine::prefix_restore) and prefills only the last token, so a depth run costs the decode only. Every run's first token and, in plain mode, the
// whole output must equal the first run's (an exactness check of the restore).
// median that averages the two middle values of an even count (med() above takes the upper one)
double qmed(std::vector<double> v) { std::sort(v.begin(), v.end()); if (v.empty()) return 0.0; return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]); }

std::vector<std::int32_t> quick_prompt_ids(Ctx& c, const std::string& path, std::string& err) {
    const std::string body = read_file(path);
    if (body.empty()) { err = "cannot read " + path; return {}; }
    std::string t = body;
    while (!t.empty() && (t.back() == '\n' || t.back() == '\r')) t.pop_back();
    tok::ChatRequest req;
    tok::ChatMessage m;
    m.role = "user";
    m.content = t;
    req.messages.push_back(m);
    req.add_generation_prompt = true;
    std::string text;
    if (!tok::render_chat(req, text, err)) return {};
    return c.tk->encode(text, true, false);
}

// ---- passes (M7.7) --------------------------------------------------------------------------------------------------------------------------------------
// ms per window pass at fixed N at depth L. The continuation is generated once by plain greedy decoding (N=1) from the prefilled state; then, for every N, the state is restored and the
// same tokens are replayed in windows of N (so every window is a fully accepted verify window with realistic routing). Timing is the host wall time of eval_window.
int run_passes(Ctx& c) {
    const Args& a = c.a;
    const std::vector<int> lens = split_ints(a.lens), ns = split_ints(a.ns);
    int maxlen = 0;
    for (int l : lens) maxlen = std::max(maxlen, l);
    std::string err;
    if (!open_all(c, a.ctx > 0 ? a.ctx : maxlen + a.n + a.warm + 16, a.spec, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    engine::Engine& e = *c.eng;   // opened with the MTP draft engine: the same cache slots as the speculative runs
    std::printf("passes: max_ctx %d, cache %d slots/layer at open, kv_int8 %d, prof %d\n", a.ctx > 0 ? a.ctx : maxlen + a.n + a.warm + 16, e.stats().cache_slots, a.kv_int8, a.prof ? 1 : 0);
    e.reset();
    e.prefill(c.corpus.data(), 512, nullptr);
    for (int L : lens) {
        std::vector<std::int32_t> prompt = build_prompt(c, L, a.text_off, kQuestion, err);
        if (prompt.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        const std::string sf = a.save_state.empty() ? std::string() : a.save_state + "." + std::to_string(L);
        std::int32_t am = -1;
        bool loaded = false;
        if (!sf.empty()) {
            std::vector<std::int32_t> note;
            std::string e2;
            if (e.load_state(sf, note, e2) && !note.empty() && e.sequence() == prompt) { am = note[0]; loaded = true; }
        }
        if (!loaded) {
            e.reset();
            e.prefill(prompt.data(), L, &am);
            if (!sf.empty()) { std::string e2; if (!e.save_state(sf, {am}, e2)) { std::fprintf(stderr, "save-state: %s\n", e2.c_str()); return 1; } }
        }
        const int total = a.warm + a.n;
        std::vector<std::int32_t> seq;   // tokens fed to the model: seq[0] = the first generated token, seq[i + 1] = greedy successor of seq[i]
        {
            if (e.has_expert_cache()) e.cache_sync();
            std::int32_t cur = am;
            for (int i = 0; i < total + 8; ++i) {
                seq.push_back(cur);
                std::int32_t nx = -1;
                e.eval_window(&cur, 1, e.n_past(), &nx, nullptr);
                cur = nx;
            }
        }
        std::printf("PASSES L=%d: replay of %zu tokens, slots/layer now %d\n", L, seq.size(), e.stats().cache_slots);
        for (int N : ns) {
            std::vector<double> run_means;
            for (int r = 0; r < a.runs; ++r) {
                std::vector<std::int32_t> note;
                std::string e2;
                if (!sf.empty()) { if (!e.load_state(sf, note, e2)) { std::fprintf(stderr, "load-state: %s\n", e2.c_str()); return 1; } }
                else { e.reset(); e.prefill(prompt.data(), L, &am); }
                if (e.has_expert_cache()) e.cache_sync();
                std::vector<double> ms;
                std::map<int, double> psum;
                std::map<int, long> pcnt;
                struct WgAgg { double work_mean = 0, work_max = 0, work_min = 0, work_med = 0, lag = 0, lat = 0, spread = 0, first_lag = 0, n = 0, cs[4] = {0, 0, 0, 0}, cn[4] = {0, 0, 0, 0}; };   // M7.8 census: per-workgroup timeline per phase kind
                std::map<int, WgAgg> wgagg;
                const int wg79_kind = std::getenv("MAAVO_WG_KIND") ? std::atoi(std::getenv("MAAVO_WG_KIND")) : -1;
                std::vector<double> wg79_sum;
                int wg79_n = 0;
                double span = 0, stamps[8] = {};
                int measured = 0;
                int fed = 0;
                const int warm_passes = (a.warm + N - 1) / N;
                const int nhash = a.hash_logits ? total / 12 * 12 : 0;   // a multiple of every N
                std::vector<float> hl(nhash > 0 ? static_cast<std::size_t>(N) * e.config().n_vocab : 0);
                std::uint64_t lhash = 1469598103934665603ull;
                long mism = 0;
                for (int p = 0; fed + N <= total; ++p) {
                    if (p == warm_passes && e.has_expert_cache()) { e.cache_sync(); e.cache_reset_stats(); }
                    std::int32_t am4[4] = {};
                    const double t0 = now_s();
                    e.eval_window(seq.data() + fed, N, e.n_past(), am4, nhash > 0 ? hl.data() : nullptr);
                    const double dt = (now_s() - t0) * 1000.0;
                    if (fed + N <= nhash) {
                        const auto* b = reinterpret_cast<const std::uint8_t*>(hl.data());
                        for (std::size_t q = 0; q < hl.size() * sizeof(float); ++q) { lhash ^= b[q]; lhash *= 1099511628211ull; }
                        for (int i = 0; i < N; ++i) mism += am4[i] != seq[static_cast<std::size_t>(fed + i) + 1];
                    }
                    fed += N;
                    if (p < warm_passes) continue;
                    ms.push_back(dt);
                    ++measured;
                    if (a.prof) for (int q = 0; q < 8; ++q) stamps[q] += e.stats().stamp_us_last_eval[q];
                    if (a.prof) for (const auto& pr : e.stats().phase_us_last_eval) { if (pr.first >= maavo_pk::W_MARK0) continue; psum[pr.first] += pr.second; pcnt[pr.first] += 1; span += pr.second; }
                    if (a.prof && !e.stats().wg_timeline_us.empty()) {
                        const auto& st = e.stats();
                        std::vector<int> kinds;
                        for (const auto& pr : st.phase_us_last_eval) if (pr.first < maavo_pk::W_MARK0) kinds.push_back(pr.first);
                        {   // the split-K attention has one barrier inside the phase: the timeline then has one more entry after every attention phase (shown as "mark0")
                            const std::size_t nq5 = std::count(kinds.begin(), kinds.end(), (int)maavo_pk::W_Q5);
                            if (st.barriers_last_eval == kinds.size() + nq5 && nq5 > 0) {
                                std::vector<int> k2;
                                for (int kd : kinds) { if (kd == maavo_pk::W_Q5) k2.push_back((int)maavo_pk::W_MARK0); k2.push_back(kd); }
                                kinds.swap(k2);
                            }
                        }
                        const int nw = st.wg_timeline_wgs;
                        const std::size_t nb = std::min<std::size_t>(kinds.size(), st.wg_timeline_us.size() / (2 * nw));
                        auto T = [&](std::size_t b, int w, int k) { return st.wg_timeline_us[(b * nw + w) * 2 + k]; };
                        std::vector<double> prev_rel(nw, 0.0);
                        for (std::size_t b = 0; b < nb; ++b) {
                            double mean_end = 0, max_end = -1e30, min_end = 1e30, wmean = 0, wmax = 0, lat = 0, rmin = 1e30, rmax = -1e30;
                            std::vector<double> wk;
                            const std::vector<double> prev0 = prev_rel;
                            if (T(b, 0, 1) > 1e12 || T(b, 0, 1) <= 0.0) continue;   // barrier without a stamp (the in-phase barrier of the split-K attention)
                            for (int w = 0; w < nw; ++w) {
                                const double en = T(b, w, 0), r = T(b, w, 1), st0 = prev_rel[w];
                                wk.push_back(en - st0);
                                mean_end += en / nw; max_end = std::max(max_end, en); min_end = std::min(min_end, en);
                                wmean += (en - st0) / nw; wmax = std::max(wmax, en - st0);
                                rmin = std::min(rmin, r); rmax = std::max(rmax, r);
                            }
                            for (int w = 0; w < nw; ++w) { lat += (T(b, w, 1) - max_end) / nw; prev_rel[w] = T(b, w, 1); }
                            if (wg79_kind >= 0 && kinds[b] == wg79_kind) {   // M7.9 diagnostic (env MAAVO_WG_KIND=<phase kind number>): per-workgroup mean work time of that phase kind
                                if ((int)wg79_sum.size() != nw) wg79_sum.assign(nw, 0.0);
                                for (int w = 0; w < nw; ++w) wg79_sum[w] += wk[w];
                                wg79_n += 1;
                            }
                            std::sort(wk.begin(), wk.end());
                            WgAgg& g = wgagg[kinds[b]];
                            if (st.wg_stamp78_us.size() >= (b + 1) * nw * 4) {   // M7.8 stamps of the critical (slowest) workgroup, relative to its phase start
                                int cw = 0;
                                for (int w = 0; w < nw; ++w) if (T(b, w, 0) - prev0[w] > T(b, cw, 0) - prev0[cw]) cw = w;
                                for (int q = 0; q < 4; ++q) { const double v = st.wg_stamp78_us[(b * nw + cw) * 4 + q]; if (v >= 0) { g.cs[q] += v - prev0[cw]; g.cn[q] += 1; } }
                            }
                            g.work_min += wk.front(); g.work_med += wk[wk.size() / 2];
                            g.work_mean += wmean; g.work_max += wmax; g.lag += max_end - mean_end; g.first_lag += max_end - min_end; g.lat += lat; g.spread += rmax - rmin; g.n += 1;
                        }
                    }
                }
                double mean = 0;
                for (double x : ms) mean += x;
                mean /= ms.empty() ? 1 : ms.size();
                run_means.push_back(mean);
                std::vector<double> sorted = ms;
                std::sort(sorted.begin(), sorted.end());
                if (nhash > 0) std::printf("  HASH L=%d N=%d run %d: %016llx over %d positions, %ld argmax ids differ from the N=1 run\n", L, N, r + 1, static_cast<unsigned long long>(lhash), nhash, mism);
                std::printf("  L=%d N=%d run %d: %d passes, mean %.3f ms, median %.3f, p10 %.3f, p90 %.3f", L, N, r + 1, measured, mean, sorted.empty() ? 0.0 : sorted[sorted.size() / 2],
                            sorted.empty() ? 0.0 : sorted[sorted.size() / 10], sorted.empty() ? 0.0 : sorted[sorted.size() * 9 / 10]);
                if (e.has_expert_cache()) {
                    e.cache_sync();
                    const engine::ExpertCacheStats cs = e.cache_stats();
                    const double ttok = cs.trunk_records / 40.0;
                    std::printf(" | %d slots, %.3f misses per token-eval, zero-copy %.1f KiB/pass", e.stats().cache_slots, ttok > 0 ? double(cs.trunk_misses) / ttok : 0.0, cs.passes ? cs.zero_copy_bytes / 1024.0 / cs.passes : 0.0);
                }
                std::printf("\n");
                if (a.prof && r + 1 == a.runs && measured > 0) {
                    std::printf("  PROF L=%d N=%d: sum of phases %.1f us/pass (host mean %.1f us)\n", L, N, span / measured, mean * 1000.0);
                    if (stamps[1] > 0 || stamps[7] > 0) {   // -DM37_STAMP=5 builds: WG 0 stamps in the top-k of the last QSA layer, us after the top-k entry
                        std::printf("  STAMPS L=%d N=%d (us after the entry of the top-k phase, WG 0): top-k call %.2f | hist0 %.2f scan0 %.2f hist2 %.2f passes-done %.2f end %.2f | barrier released %.2f\n", L, N, stamps[1] / measured, stamps[2] / measured, stamps[3] / measured,
                                    stamps[4] / measured, stamps[5] / measured, stamps[6] / measured, stamps[7] / measured);
                    }
                    if (wg79_n > 0) {
                        std::printf("  WG79 kind %d (%s): per-workgroup mean work us over %d occurrences:", wg79_kind, maavo_pk::phase_name_w(wg79_kind), wg79_n);
                        for (std::size_t w = 0; w < wg79_sum.size(); ++w) std::printf(" %zu:%.1f", w, wg79_sum[w] / wg79_n);
                        std::printf("\n");
                    }
                    std::vector<std::pair<double, int>> order;
                    for (const auto& kv : psum) order.push_back({kv.second, kv.first});
                    std::sort(order.rbegin(), order.rend());
                    for (const auto& o : order) std::printf("    PH %-34s %9.1f us/pass  x%.2f  %.2f us each\n", maavo_pk::phase_name_w(o.second), o.first / measured, double(pcnt[o.second]) / measured, o.first / pcnt[o.second]);
                    if (!wgagg.empty()) {   // M7.8 census: per phase kind, mean per occurrence (us): work of a WG between two barriers (mean / slowest), last arrival - mean arrival, last - first arrival, release seen - last arrival, release spread
                        std::printf("  WGC L=%d N=%d: per-workgroup timeline per occurrence (us): work mean / work max / lag (last-mean arrival) / skew (last-first arrival) / barrier (release - last arrival) / spread; count per pass; fixed = skew-free barrier+lag per pass\n", L, N);
                        double tb = 0, tl = 0;
                        bool st78 = false;
                        for (const auto& kv : wgagg) for (int q = 0; q < 4; ++q) if (kv.second.cn[q] > 0) st78 = true;
                        for (const auto& kv : wgagg) {
                            const WgAgg& g = kv.second;
                            std::printf("    WGC %-34s work min %6.2f med %6.2f mean %6.2f max %6.2f  lag %6.2f  skew %6.2f  barrier %5.2f  spread %5.2f  x%.2f  barrier+lag per pass %7.1f us\n", maavo_pk::phase_name_w(kv.first), g.work_min / g.n, g.work_med / g.n, g.work_mean / g.n, g.work_max / g.n, g.lag / g.n, g.first_lag / g.n,
                                        g.lat / g.n, g.spread / g.n, g.n / measured, (g.lat + g.lag) / measured);
                            tb += g.lat / measured; tl += g.lag / measured;
                        }
                        if (st78) {
                            std::printf("  WG78 L=%d N=%d: critical (slowest) workgroup per phase kind, mean us after the phase start (previous release): slot0 end of the phase-specific code / run_jobs entry, slot1 job plan done, slot2 activations staged, slot3 MoE union built; n = occurrences stamped\n", L, N);
                            for (const auto& kv : wgagg) {
                                const WgAgg& g = kv.second;
                                std::printf("    WG78 %-34s work max %7.2f |", maavo_pk::phase_name_w(kv.first), g.work_max / g.n);
                                for (int q = 0; q < 4; ++q) { if (g.cn[q] > 0) std::printf(" slot%d %6.2f (n %.0f)", q, g.cs[q] / g.cn[q], g.cn[q]); else std::printf(" slot%d    -   ", q); }
                                std::printf("\n");
                            }
                        }
                        std::printf("    WGC total: barrier latency %.1f us/pass, arrival lag %.1f us/pass\n", tb, tl);
                    }
                }
                std::fflush(stdout);
            }
            std::printf("PASS L=%d N=%d: median of run means %.3f ms/pass\n", L, N, med(run_means));
            std::fflush(stdout);
        }
    }
    return 0;
}

int run_quick(Ctx& c) {
    Args& a = c.a;
    const int Lp = a.qprefill, Ld = a.qdepth;
    std::string err;
    if (a.prefix_mib <= 0) a.prefix_mib = 256;
    a.prefix_interval = 1 << 30;   // only the end-of-prefill checkpoints
    const int ctx = std::max(Lp, Ld) + a.n + 16;
    const double t_all = now_s();
    if (!open_all(c, a.ctx > 0 ? a.ctx : ctx, true, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const double open_s = now_s() - t_all;
    engine::Engine& e = *c.eng;
    if (static_cast<int>(c.corpus.size()) < std::max(Lp, Ld)) { std::fprintf(stderr, "corpus has only %zu tokens\n", c.corpus.size()); return 1; }
    std::printf("quick: max_ctx %d, cache %d slots/layer, kv_int8 %d, engine open %.1f s\n", a.ctx > 0 ? a.ctx : ctx, e.stats().cache_slots, e.stats().kv_int8_resolved ? 1 : 0, open_s);
    auto eog = [&](std::int32_t t) { return c.tk->is_eog(t); };
    std::vector<std::string> files;
    for (std::size_t p0 = 0; p0 < a.qprompts.size();) {
        const std::size_t p1 = a.qprompts.find(',', p0);
        files.push_back(a.qprompts.substr(p0, p1 == std::string::npos ? std::string::npos : p1 - p0));
        p0 = p1 == std::string::npos ? a.qprompts.size() : p1 + 1;
    }
    char b[512];
    std::string tbl;
    int exact_bad = 0;
    auto row = [&](const char* fmt, auto... v) { std::snprintf(b, sizeof b, fmt, v...); tbl += b; tbl += "\n"; };
    // warm-up: module load, code cache
    e.reset();
    e.prefill(c.corpus.data(), 512, nullptr);

    // ---- short prompts
    row("%-28s %12s %12s %8s %10s %7s", "short prompt decode", "plain tok/s", "spec tok/s", "speedup", "tok/round", "exact");
    std::vector<double> all_plain, all_spec;
    for (const std::string& f : files) {
        const std::vector<std::int32_t> ids = quick_prompt_ids(c, f, err);
        if (ids.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        std::vector<double> ptps, stps;
        std::vector<std::int32_t> ref;
        bool exact = true;
        engine::SpecStats st_all;
        for (int r = 0; r <= a.runs; ++r) {   // run 0: warm-up
            engine::GenParams gp;
            gp.max_new = a.n;
            std::vector<std::int32_t> out;
            const engine::GenOutcome o = engine::generate(e, ids, gp, eog, nullptr, nullptr, {}, &out);
            if (r == 0) { ref = out; if (e.has_expert_cache()) { e.cache_sync(); e.cache_reset_stats(); } continue; }
            if (out != ref) exact = false;
            ptps.push_back((o.n_generated > 1 ? o.n_generated - 1 : 0) / o.decode_s);
        }
        for (int r = 0; r <= a.runs; ++r) {
            engine::GenParams gp;
            gp.max_new = a.n;
            engine::SpecConfig sc;
            sc.adaptive = true;
            engine::SpecStats ss;
            std::vector<std::int32_t> out;
            const engine::GenOutcome o = engine::generate(e, ids, gp, eog, &sc, &ss, {}, &out);
            if (out != ref) exact = false;
            if (r == 0) { if (e.has_expert_cache()) { e.cache_sync(); e.cache_reset_stats(); } continue; }
            stps.push_back((o.n_generated > 1 ? o.n_generated - 1 : 0) / o.decode_s);
            st_all.rounds += ss.rounds; st_all.committed += ss.committed;
        }
        exact_bad += !exact;
        all_plain.push_back(qmed(ptps)); all_spec.push_back(qmed(stps));
        std::string nm = f.substr(f.rfind('/') == std::string::npos ? 0 : f.rfind('/') + 1);
        row("%-28s %12.2f %12.2f %7.3fx %10.3f %7s", (nm + " (" + std::to_string(ids.size()) + " tok)").c_str(), qmed(ptps), qmed(stps), qmed(stps) / qmed(ptps),
            st_all.rounds ? double(st_all.committed) / st_all.rounds : 0.0, exact ? "yes" : "NO");
        std::printf("  %s: plain runs", nm.c_str());
        for (double v : ptps) std::printf(" %.2f", v);
        std::printf("; spec runs");
        for (double v : stps) std::printf(" %.2f", v);
        std::printf("; %zu reference tokens\n", ref.size());
        std::fflush(stdout);
    }
    row("%-28s %12.2f %12.2f %7.3fx", "median over prompts", qmed(all_plain), qmed(all_spec), qmed(all_spec) / qmed(all_plain));

    // ---- prefill at Lp
    std::vector<double> pre_ms;
    {
        std::vector<std::int32_t> prompt = build_prompt(c, Lp, 0, kQuestion, err);
        if (prompt.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        std::int32_t first0 = -1;
        for (int r = 0; r < a.runs; ++r) {
            e.reset();
            std::int32_t am = -1;
            const double t0 = now_s();
            e.prefill(prompt.data(), Lp, &am);
            pre_ms.push_back((now_s() - t0) * 1000.0);
            if (r == 0) first0 = am; else if (am != first0) exact_bad++;
            std::printf("  prefill L=%d run %d: %.1f ms (%.1f tok/s)\n", Lp, r + 1, pre_ms.back(), Lp / (pre_ms.back() / 1000.0));
            std::fflush(stdout);
        }
    }

    // ---- depth
    double dpre_ms = 0;
    std::vector<double> d_plain, d_spec, d_tpr;
    bool d_exact = true;
    {
        std::vector<std::int32_t> prompt = build_prompt(c, Ld, 0, kQuestion, err);
        if (prompt.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        e.reset();
        std::int32_t first = -1;
        {
            const double t0 = now_s();
            e.prefill(prompt.data(), Ld - 2, nullptr);   // checkpoint at Ld - 2 (even: M6.3, the paired attention kernels need resumes at even positions)
            e.prefill(prompt.data() + Ld - 2, 2, &first);
            dpre_ms = (now_s() - t0) * 1000.0;
        }
        std::printf("  prefill L=%d: %.1f ms (%.1f tok/s, two calls: %d + 2 tokens, checkpoint at %d)\n", Ld, dpre_ms, Ld / (dpre_ms / 1000.0), Ld - 2, Ld - 2);
        std::vector<std::int32_t> plain_ref;
        bool first_run = true;
        for (int mode = 0; mode < 2; ++mode) {
            for (int r = 0; r < a.runs; ++r) {
                std::int32_t am = first;
                if (!first_run) {
                    const int kept = e.prefix_restore(prompt.data(), Ld);
                    if (kept != Ld - 2) { std::fprintf(stderr, "quick: prefix_restore kept %d of %d (expected %d)\n", kept, Ld, Ld - 2); return 1; }
                    e.prefill(prompt.data() + kept, Ld - kept, &am);
                    if (am != first) { d_exact = false; std::printf("  depth restore: first token %d != %d\n", am, first); }
                }
                first_run = false;
                if (e.has_expert_cache()) { e.cache_sync(); e.cache_reset_stats(); }
                engine::GenParams gp;
                gp.max_new = a.n;
                gp.ctx_limit = e.n_past() + a.n + 8;
                engine::SpecConfig sc;
                sc.adaptive = true;
                engine::SpecStats ss;
                std::vector<std::int32_t> out;
                const engine::GenOutcome o = engine::decode(e, prompt, am, gp, [](std::int32_t) { return false; }, mode == 1 ? &sc : nullptr, mode == 1 ? &ss : nullptr, {}, &out);
                const double tps = (o.n_generated > 1 ? o.n_generated - 1 : 0) / o.decode_s;
                if (mode == 0) { if (plain_ref.empty()) plain_ref = out; else if (out != plain_ref) d_exact = false; d_plain.push_back(tps); }
                else { if (out != plain_ref) d_exact = false; d_spec.push_back(tps); d_tpr.push_back(ss.rounds ? double(ss.committed) / ss.rounds : 0.0); }
                std::printf("  depth %d %s run %d: decode %.2f tok/s (%ld tokens)%s\n", Ld, mode == 0 ? "plain" : "spec-adaptive", r + 1, tps, o.n_generated, mode == 1 ? "" : "");
                std::fflush(stdout);
            }
        }
        exact_bad += !d_exact;
    }
    row("");
    row("%-28s %12s", "prefill", "tok/s");
    row("%-28s %12.1f   (median of %zu runs, %.1f ms)", ("L=" + std::to_string(Lp)).c_str(), Lp / (qmed(pre_ms) / 1000.0), pre_ms.size(), qmed(pre_ms));
    row("%-28s %12.1f   (1 run, %.1f ms)", ("L=" + std::to_string(Ld)).c_str(), Ld / (dpre_ms / 1000.0), dpre_ms);
    row("");
    row("%-28s %12s %12s %8s %10s %7s", ("decode at depth " + std::to_string(Ld)).c_str(), "plain tok/s", "spec tok/s", "speedup", "tok/round", "exact");
    row("%-28s %12.2f %12.2f %7.3fx %10.3f %7s", ("median of " + std::to_string(a.runs) + " runs").c_str(), qmed(d_plain), qmed(d_spec), qmed(d_spec) / qmed(d_plain), qmed(d_tpr), d_exact ? "yes" : "NO");
    const double total_s = now_s() - t_all;
    std::printf("\nQUICK SUMMARY (max_ctx %d, %d runs per cell, %d new tokens, engine open %.1f s, whole run %.1f s)\n%s", a.ctx > 0 ? a.ctx : ctx, a.runs, a.n, open_s, total_s, tbl.c_str());
    std::printf("exactness: %s\n", exact_bad == 0 ? "all checks passed (spec == plain, restored depth runs == first run)" : "MISMATCH (see the table)");
    if (!a.summary_file.empty()) {
        std::ofstream sf(a.summary_file);
        sf << "QUICK SUMMARY (max_ctx " << (a.ctx > 0 ? a.ctx : ctx) << ", " << a.runs << " runs per cell, " << a.n << " new tokens, engine open " << open_s << " s, whole run " << total_s << " s)\n" << tbl;
    }
    return exact_bad == 0 ? 0 : 3;
}

// ---- statecheck: Engine::save_state / load_state are exact (M7.5) ----------------------------------------------------------------------------------------------
int run_statecheck(Ctx& c) {
    const Args& a = c.a;
    const int L = split_ints(a.lens).front();
    const std::string file = a.save_state.empty() ? (a.out.empty() ? "statecheck.state" : a.out) : a.save_state;
    std::string err;
    if (!open_all(c, a.ctx > 0 ? a.ctx : L + 128, true, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    engine::Engine& e = *c.eng;
    std::vector<std::int32_t> prompt = build_prompt(c, L, a.text_off, kQuestion, err);
    if (prompt.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const int V = e.n_vocab();
    constexpr int kSteps = 32;
    auto fnv = [](const void* p, std::size_t n, std::uint64_t h) { const auto* b = static_cast<const std::uint8_t*>(p); for (std::size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; } return h; };
    struct Out { std::vector<std::int32_t> tok; std::vector<std::uint64_t> hash; std::vector<std::int32_t> spec; };
    // N plain steps with the full logits hashed, then (the state restored again by the caller) a speculative decode of 64 tokens
    auto steps = [&](std::int32_t first) {
        Out o;
        std::vector<float> lg(static_cast<std::size_t>(V));
        std::int32_t t = first;
        for (int i = 0; i < kSteps; ++i) {
            std::int32_t am = -1;
            e.eval(t, e.n_past(), lg.data(), &am);
            o.hash.push_back(fnv(lg.data(), lg.size() * 4, 1469598103934665603ull));
            o.tok.push_back(am);
            t = am;
        }
        return o;
    };
    auto spec_run = [&](std::int32_t first) {
        engine::GenParams gp;
        gp.max_new = 64;
        gp.ctx_limit = e.n_past() + 64 + 8;
        engine::SpecConfig sc;
        sc.adaptive = true;
        engine::SpecStats ss;
        std::vector<std::int32_t> out;
        engine::decode(e, prompt, first, gp, [](std::int32_t) { return false; }, &sc, &ss, {}, &out);
        return out;
    };
    e.reset();
    std::int32_t first = -1;
    double t0 = now_s();
    e.prefill(prompt.data(), L, &first);
    const double prefill_ms = (now_s() - t0) * 1000.0;
    std::printf("statecheck: prefill of %d tokens %.1f ms, first token %d\n", L, prefill_ms, first);
    t0 = now_s();
    if (!e.save_state(file, {first}, err)) { std::fprintf(stderr, "save-state: %s\n", err.c_str()); return 1; }
    const double save_ms = (now_s() - t0) * 1000.0;
    std::ifstream sz(file, std::ios::binary | std::ios::ate);
    const long long fbytes = sz ? static_cast<long long>(sz.tellg()) : -1;
    std::printf("saved %lld bytes to %s in %.1f ms\n", fbytes, file.c_str(), save_ms);
    const Out A = steps(first);
    e.reset();   // (the loader resets as well; this makes sure nothing of the first run survives except through the file)
    std::vector<std::int32_t> note;
    t0 = now_s();
    if (!e.load_state(file, note, err)) { std::fprintf(stderr, "load-state: %s\n", err.c_str()); return 1; }
    const double load_ms = (now_s() - t0) * 1000.0;
    const bool seq_ok = e.sequence() == prompt && !note.empty() && note[0] == first && e.n_past() == L;
    const Out B = steps(note.empty() ? -1 : note[0]);
    // speculative decode after a load must equal plain greedy decode after the same load
    e.reset();
    if (!e.load_state(file, note, err)) { std::fprintf(stderr, "load-state: %s\n", err.c_str()); return 1; }
    const std::vector<std::int32_t> S = spec_run(note[0]);
    // decode() delivers the first token (note[0]) as token 0, then the greedy continuation: S[i + 1] must equal the plain step i
    bool spec_ok = S.size() > static_cast<std::size_t>(kSteps) && S[0] == note[0];
    for (int i = 0; i < kSteps && spec_ok; ++i) spec_ok = S[static_cast<std::size_t>(i) + 1] == A.tok[static_cast<std::size_t>(i)];
    int bad_h = 0, bad_t = 0;
    for (int i = 0; i < kSteps; ++i) { bad_h += A.hash[static_cast<std::size_t>(i)] != B.hash[static_cast<std::size_t>(i)]; bad_t += A.tok[static_cast<std::size_t>(i)] != B.tok[static_cast<std::size_t>(i)]; }
    std::printf("load %.1f ms (prefill was %.1f ms); sequence/note/n_past match: %s; %d steps: logits bit-identical in %d of %d, tokens equal in %d of %d; speculative decode after load equals plain greedy: %s\n", load_ms,
                prefill_ms, seq_ok ? "yes" : "NO", kSteps, kSteps - bad_h, kSteps, kSteps - bad_t, kSteps, spec_ok ? "yes" : "NO");
    const bool ok = seq_ok && bad_h == 0 && bad_t == 0 && spec_ok;
    std::printf("STATECHECK %s\n", ok ? "PASS: restored state is exact" : "FAIL");
    if (a.save_state.empty()) std::remove(file.c_str());
    return ok ? 0 : 3;
}

// ---- spillcheck: M10.6a spill tier at production depth ----------------------------------------------------------------------------------------------------
// Per L in --lens: prefill L tokens (with the end-of-prompt checkpoint), then --runs times each: spill the live sequence from VRAM, park it and spill the image from the pool, restore
// through the staging slots, restore into the pool. Exactness: 32 plain decode steps after each kind of restore hash their full logits; they must equal those after the prefill.
// --out DIR: the spill directory (files are removed afterwards). Needs --prefix-mib > 0 (parking needs the prefix cache).
int run_spillcheck(Ctx& c) {
    const Args& a = c.a;
    if (a.out.empty() || a.prefix_mib <= 0) { std::fprintf(stderr, "spillcheck needs --out DIR and --prefix-mib N\n"); return 2; }
    std::string err, note;
    if (!platform::spill_prepare_dir(a.out, note, err)) { std::fprintf(stderr, "spill dir: %s\n", err.c_str()); return 1; }
    const std::vector<int> lens = split_ints(a.lens);
    const int maxL = *std::max_element(lens.begin(), lens.end());
    if (!open_all(c, a.ctx > 0 ? a.ctx : maxL + 256, true, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    engine::Engine& e = *c.eng;
    if (!e.park_configure(std::size_t(2048) << 20, true, err) || !e.spill_configure(4, err)) { std::fprintf(stderr, "park / spill: %s\n", err.c_str()); return 1; }
    std::printf("spillcheck: dir %s (%s), park pool 2048 MiB preallocated, 4 I/O threads, %d runs per cell\n", a.out.c_str(), note.c_str(), a.runs);
    const int V = e.n_vocab();
    auto fnv = [](const void* p, std::size_t n, std::uint64_t h) { const auto* b = static_cast<const std::uint8_t*>(p); for (std::size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; } return h; };
    auto steps = [&](std::int32_t t) {
        std::vector<std::uint64_t> o;
        std::vector<float> lg(static_cast<std::size_t>(V));
        for (int i = 0; i < 32; ++i) {
            std::int32_t am = -1;
            e.eval(t, e.n_past(), lg.data(), &am);
            o.push_back(fnv(lg.data(), lg.size() * 4, 1469598103934665603ull) ^ static_cast<std::uint64_t>(am));
            t = am;
        }
        return o;
    };
    bool all_ok = true;
    for (const int L : lens) {
        std::vector<std::int32_t> prompt = build_prompt(c, L, a.text_off, kQuestion, err);
        if (prompt.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        e.reset();
        std::int32_t first = -1;
        double t0 = now_s();
        e.prefill(prompt.data(), static_cast<int>(prompt.size()), &first);
        const int n = static_cast<int>(prompt.size());
        std::printf("L=%d: prefill %.1f ms, checkpoints at", n, (now_s() - t0) * 1000.0);
        for (int p : e.prefix_info().positions) std::printf(" %d", p);
        std::printf("\n");
        const std::string f = a.out + "/spillcheck.park";
        engine::Engine::SpillIo io;
        for (int r = 0; r < a.runs; ++r) {
            if (!e.spill_write(nullptr, f, 7, 1, io, err)) { std::fprintf(stderr, "spill_write: %s\n", err.c_str()); return 1; }
            std::printf("  L=%d spill from VRAM run %d: %.2f ms (io %.2f), file %.1f MiB (image %.1f MiB, %d checkpoint) = %.3f GB/s\n", n, r + 1, io.ms, io.io_ms, io.bytes / 1048576.0,
                        io.image_bytes / 1048576.0, io.n_ckpt, io.bytes / io.ms / 1e6);
        }
        const std::vector<std::uint64_t> ref = steps(first);
        for (int pool = 0; pool < 2; ++pool)
            for (int r = 0; r < a.runs; ++r) {
                e.reset();
                engine::Engine::ParkedPtr img;
                t0 = now_s();
                auto job = e.spill_restore_begin(f, 7, pool == 1, err);
                if (!job || !e.spill_restore_finish(std::move(job), img, io, err)) { std::fprintf(stderr, "restore: %s\n", err.c_str()); return 1; }
                const double ms = (now_s() - t0) * 1000.0;
                const bool exact = steps(first) == ref && e.n_past() == n + 32;
                all_ok = all_ok && exact && (img != nullptr) == (pool == 1);
                std::printf("  L=%d restore %s run %d: %.2f ms wall (kv %.2f, io %.2f, waited %.2f), %.1f MiB = %.3f GB/s; 32 steps after it bit-identical: %s\n", n, pool ? "into pool" : "staging", r + 1,
                            ms, io.kv_ms, io.io_ms, io.wait_ms, io.bytes / 1048576.0, io.bytes / ms / 1e6, exact ? "yes" : "NO");
            }
        // spill of a parked image from the pool (the pool eviction path)
        e.reset();
        {
            engine::Engine::ParkedPtr img;
            auto job = e.spill_restore_begin(f, 7, false, err);
            if (!job || !e.spill_restore_finish(std::move(job), img, io, err)) { std::fprintf(stderr, "restore: %s\n", err.c_str()); return 1; }
        }
        engine::Engine::ParkIo pio;
        auto im = e.park(false, 3, pio, err);
        if (!im) { std::fprintf(stderr, "park: %s\n", err.c_str()); return 1; }
        for (int r = 0; r < a.runs; ++r) {
            if (!e.spill_write(im.get(), f, 7, 1, io, err)) { std::fprintf(stderr, "spill_write: %s\n", err.c_str()); return 1; }
            std::printf("  L=%d spill from pool run %d: %.2f ms (io %.2f), file %.1f MiB = %.3f GB/s\n", n, r + 1, io.ms, io.io_ms, io.bytes / 1048576.0, io.bytes / io.ms / 1e6);
        }
        im.reset();
        e.reset();
        {
            engine::Engine::ParkedPtr img;
            auto job = e.spill_restore_begin(f, 7, false, err);
            if (!job || !e.spill_restore_finish(std::move(job), img, io, err)) { std::fprintf(stderr, "restore: %s\n", err.c_str()); return 1; }
            const bool exact = steps(first) == ref;
            all_ok = all_ok && exact;
            std::printf("  L=%d restore of the pool-written file: %.2f ms; 32 steps bit-identical: %s\n", n, io.ms, exact ? "yes" : "NO");
        }
        platform::spill_remove(f, err);
    }
    std::printf("SPILLCHECK %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 3;
}

// ---- ab: window kernels against each other in one process ---------------------------------------------------------------------------------------------------------------
// The replay of --mode passes, but every window runs 1 + K times from the same state (rollback in between): first cold by the objects in turn, then by all K objects in rotated order with
// every expert of the window resident. The warm runs are paired, so a few hundred windows resolve differences of some tens of microseconds.
int run_ab(Ctx& c) {
    const Args& a = c.a;
    std::vector<std::string> files;
    for (std::size_t p0 = 0; p0 < a.ab.size();) {
        const std::size_t p1 = std::min(a.ab.find(',', p0), a.ab.size());
        files.push_back(a.ab.substr(p0, p1 - p0));
        p0 = p1 + 1;
    }
    if (files.empty()) { std::fprintf(stderr, "--mode ab needs --ab FILE[,FILE..]\n"); return 1; }
    const int L = split_ints(a.lens).at(0), total = a.warm + a.n;
    std::string err;
    if (!open_all(c, a.ctx > 0 ? a.ctx : L + total + 16, a.spec, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    engine::Engine& e = *c.eng;
    for (const std::string& f : files) e.debug_add_window(f);
    const int K = static_cast<int>(files.size()) + 1;
    const std::vector<std::int32_t> prompt = build_prompt(c, L, a.text_off, kQuestion, err);
    if (prompt.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    std::int32_t first = -1;
    auto rewind = [&] {
        e.reset();
        e.prefill(prompt.data(), L, &first);
        if (e.has_expert_cache()) e.cache_sync();
    };
    rewind();
    std::vector<std::int32_t> seq{first};   // greedy continuation, one token per pass
    while (static_cast<int>(seq.size()) < total + 8) {
        std::int32_t nx = -1;
        e.eval_window(&seq.back(), 1, e.n_past(), &nx, nullptr);
        seq.push_back(nx);
    }
    std::printf("AB L=%d, %d slots/layer, %d workgroups; object 0: the engine's own", L, e.stats().cache_slots, e.stats().persistent_wgs);
    for (int k = 1; k < K; ++k) std::printf(", %d: %s", k, files[static_cast<std::size_t>(k) - 1].c_str());
    std::printf("\n");
    const std::size_t V = e.config().n_vocab;
    for (const int N : split_ints(a.ns)) {
        rewind();
        struct Arm { std::vector<double> warm, cold; std::map<int, double> phase; long token_diff = 0, logit_diff = 0; };
        std::vector<Arm> arms(static_cast<std::size_t>(K));
        std::vector<float> ref(a.hash_logits ? std::size_t(N) * V : 0), got(ref.size());
        int fed = 0;
        for (int p = 0; fed + N <= total; ++p, fed += N) {
            const int pos = e.n_past();
            const bool count = fed >= a.warm;
            std::int32_t am0[4] = {};
            for (int q = 0; q <= K; ++q) {
                const int k = q == 0 ? p % K : (p + q) % K;
                Arm& arm = arms[static_cast<std::size_t>(k)];
                e.debug_select_window(k);
                if (q > 0) e.rollback(pos);
                std::int32_t am[4] = {};
                const double t0 = now_s();
                e.eval_window(seq.data() + fed, N, pos, am, a.hash_logits ? got.data() : nullptr);
                const double ms = (now_s() - t0) * 1000.0;
                if (!count) continue;
                (q == 0 ? arm.cold : arm.warm).push_back(ms);
                if (q > 0 && a.prof) for (const auto& pr : e.stats().phase_us_last_eval) if (pr.first < maavo_pk::W_MARK0) arm.phase[pr.first] += pr.second;
                if (q == 0) { std::copy(am, am + 4, am0); ref.swap(got); continue; }   // the cold run is the reference of the group
                arm.token_diff += !std::equal(am, am + N, am0);
                if (a.hash_logits) arm.logit_diff += std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) != 0;
            }
        }
        e.debug_select_window(0);
        auto stat = [](const std::vector<double>& v, double& mean, double& ci) {   // 95% interval of the mean
            mean = ci = 0;
            for (double x : v) mean += x / static_cast<double>(v.size());
            for (double x : v) ci += (x - mean) * (x - mean);
            ci = v.size() > 1 ? 1.96 * std::sqrt(ci / static_cast<double>(v.size() - 1) / static_cast<double>(v.size())) : 0;
        };
        const std::size_t np = arms[0].warm.size();
        for (int k = 0; k < K; ++k) {
            const Arm& arm = arms[static_cast<std::size_t>(k)];
            std::vector<double> d(np);
            for (std::size_t i = 0; i < np; ++i) d[i] = arm.warm[i] - arms[0].warm[i];
            double m = 0, ci = 0, dm = 0, dci = 0, cm = 0, cci = 0;
            stat(arm.warm, m, ci); stat(d, dm, dci); stat(arm.cold, cm, cci);
            std::printf("AB N=%d object %d: %.3f ms resident, difference %+.3f [%+.3f, %+.3f], median %+.3f (%zu windows); cold %.3f +- %.3f; windows with other tokens %ld%s\n", N, k, m, dm, dm - dci, dm + dci, qmed(d), np,
                        cm, cci, arm.token_diff, a.hash_logits ? (", other logits " + std::to_string(arm.logit_diff)).c_str() : "");
        }
        if (a.prof) {
            std::vector<std::pair<double, int>> order;
            for (const auto& kv : arms[0].phase) order.push_back({kv.second, kv.first});
            std::sort(order.rbegin(), order.rend());
            for (const auto& o : order) {
                std::printf("  PH N=%d %-34s %8.1f us", N, maavo_pk::phase_name_w(o.second), o.first / static_cast<double>(np));
                for (int k = 1; k < K; ++k) std::printf(" %+8.1f", (arms[static_cast<std::size_t>(k)].phase[o.second] - o.first) / static_cast<double>(np));
                std::printf("\n");
            }
        }
        std::fflush(stdout);
    }
    return 0;
}

// ---- mspasses (M10.3) -----------------------------------------------------------------------------------------------------------------------------------
// ms per pass of the multi-session window (Engine::eval_ms, decode_window_ms.co) against the single-session window passes, at depth --lens L, in ONE engine process.
// Four sessions: chat prompts of exactly L tokens around different parts of the corpus (corpus offsets 0, 50000, 100000, 150000 + --text-off), each with its own
// request (summary, review, program, explanation: different answers, so the cross-session expert union is not that of one formulaic opening). Each session decodes
// kMsSkip greedy tokens after its prompt (the replay depth is L + kMsSkip), then its greedy continuation is generated once (N=1 passes); every measured block then restores all four sessions to their prompt state (save_state files under --state-dir,
// secondaries 1..3 via ms_store) and replays the continuations (all tokens "accepted", as in --mode passes). Configurations, interleaved in a rotated order in
// every round (--runs rounds, --warm warm-up and --n measured passes per block):
//   W1 / W2 / W4  eval_window of session 0 alone, N = 1 / 2 / 4 (decode_window.co: T(1), the C=1 k=1 pass, T(4))
//   M4            eval_ms of session 0 alone, N=4 (the multi-session code object without other sessions: its own overhead against W4)
//   C2k1          eval_ms, sessions 0 and 1, 2 tokens each (N=4)
//   C2k1s         eval_ms, secondaries 1 and 2, 2 tokens each (N=4, no live sequence)
//   C4k0          eval_ms, sessions 0..3, 1 token each (N=4)
// Timing is the host wall time around the call (as --mode passes and M7.8). Also printed: the mean expert union per MoE layer and the cache misses per pass.
const char* const kMsQuestion[4] = {
    kQuestion,
    "\n\nWrite a critical review of the text above: what is unclear, what is missing, and which claims would need evidence?",
    "\n\nWrite a C++ program that models the main process described in the text above, with comments explaining each step.",
    "\n\nExplain the text above to a twelve-year-old, using everyday examples, then ask three quiz questions about it.",
};
constexpr int kMsSkip = 48;
int run_mspasses(Ctx& c) {
    const Args& a = c.a;
    const std::vector<int> lens = split_ints(a.lens);
    int maxlen = 0;
    for (int l : lens) maxlen = std::max(maxlen, l);
    const int adv = (a.warm + a.n) * 4 + 16;   // positions a block can add to a session (W4: 4 per pass)
    const int ctx = a.ctx > 0 ? a.ctx : maxlen + kMsSkip + adv + 16;
    std::string err;
    if (!open_all(c, ctx, a.spec, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    engine::Engine& e = *c.eng;
    const bool i8 = e.stats().kv_int8_resolved;
    // pool: 3 secondaries x 11 QSA layers (10 trunk + the MTP block) x pages for maxlen + adv positions
    const std::size_t page = i8 ? 1376256 : 2424832;
    const int pages = 3 * 11 * ((maxlen + kMsSkip + adv + 1023) / 1024);
    if (!e.ms_configure(3, 3, std::size_t(pages) * page, err)) { std::fprintf(stderr, "ms_configure: %s\n", err.c_str()); return 1; }
    const engine::Engine::MsInfo mi = e.ms_info();
    std::printf("mspasses: max_ctx %d, kv_int8 %d, cache %d slots/layer at open; ms: %d secondaries, ring %d, %d pages of %zu B (%.1f MiB), rings %.1f MiB\n", ctx, i8 ? 1 : 0,
                e.stats().cache_slots, mi.sessions, mi.ring, mi.pages, mi.page_bytes, mi.pool_bytes / 1048576.0, mi.ring_bytes / 1048576.0);
    const std::string dir = a.state_dir.empty() ? std::string("bench/results/m10.3") : a.state_dir;
    e.reset();
    e.prefill(c.corpus.data(), 512, nullptr);
    struct Cfg { const char* name; int kind; std::vector<std::pair<int, int>> runs; };   // kind 0: eval_window of session 0 (runs[0].second tokens); 1: eval_ms
    const std::vector<Cfg> cfgs = {
        {"W1", 0, {{0, 1}}}, {"W2", 0, {{0, 2}}}, {"W4", 0, {{0, 4}}}, {"M4", 1, {{0, 4}}},
        {"C2k1", 1, {{0, 2}, {1, 2}}}, {"C2k1s", 1, {{1, 2}, {2, 2}}}, {"C4k0", 1, {{0, 1}, {1, 1}, {2, 1}, {3, 1}}},
    };
    for (int L : lens) {
        std::vector<std::string> sf(4);
        std::vector<std::vector<std::int32_t>> seq(4);
        const int total = adv;
        for (int s = 0; s < 4; ++s) {
            std::vector<std::int32_t> prompt = build_prompt(c, L, a.text_off + 50000 * s, kMsQuestion[s], err);
            if (prompt.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            std::int32_t am = -1;
            e.reset();
            const double tp0 = now_s();
            e.prefill(prompt.data(), L, &am);
            const double tp = (now_s() - tp0) * 1000.0;
            for (int i = 0; i < kMsSkip; ++i) {   // past the formulaic opening of the answer: the replay starts at depth L + kMsSkip
                std::int32_t nx = -1;
                e.eval_window(&am, 1, e.n_past(), &nx, nullptr);
                am = nx;
            }
            sf[s] = dir + "/mspasses_s" + std::to_string(s) + "_L" + std::to_string(L) + ".state";
            if (!e.save_state(sf[s], {am}, err)) { std::fprintf(stderr, "save-state %s: %s\n", sf[s].c_str(), err.c_str()); return 1; }
            if (e.has_expert_cache()) e.cache_sync();
            std::int32_t cur = am;
            for (int i = 0; i < total + 8; ++i) {
                seq[s].push_back(cur);
                std::int32_t nx = -1;
                e.eval_window(&cur, 1, e.n_past(), &nx, nullptr);
                cur = nx;
            }
            std::printf("MSPASSES L=%d session %d: prefill %.1f ms, continuation of %zu tokens\n", L, s, tp, seq[s].size());
        }
        auto restore = [&]() {
            std::vector<std::int32_t> note;
            for (int s = 3; s >= 1; --s) {
                if (!e.load_state(sf[s], note, err) || !e.ms_store(s, err)) { std::fprintf(stderr, "restore session %d: %s\n", s, err.c_str()); return false; }
            }
            if (!e.load_state(sf[0], note, err)) { std::fprintf(stderr, "restore session 0: %s\n", err.c_str()); return false; }
            return true;
        };
        std::vector<std::vector<double>> means(cfgs.size()), unions(cfgs.size()), misses(cfgs.size());
        for (int r = 0; r < a.runs; ++r) {
            for (std::size_t q = 0; q < cfgs.size(); ++q) {
                const std::size_t ci = (q + std::size_t(r) * 3) % cfgs.size();   // rotated order per round
                const Cfg& cf = cfgs[ci];
                if (!restore()) return 1;
                if (e.has_expert_cache()) e.cache_sync();
                int N = 0;
                for (const auto& x : cf.runs) N += x.second;
                std::vector<int> fed(4, 0);
                std::vector<double> ms;
                unsigned long long us0 = 0, uc0 = 0;
                for (int p = 0; p < a.warm + a.n; ++p) {
                    if (p == a.warm) {
                        if (e.has_expert_cache()) { e.cache_sync(); e.cache_reset_stats(); }
                        us0 = e.stats().moe_union_sum;
                        uc0 = e.stats().moe_union_cnt;
                    }
                    std::int32_t am4[4] = {};
                    double dt = 0;
                    if (cf.kind == 0) {
                        const double t0 = now_s();
                        e.eval_window(seq[0].data() + fed[0], N, e.n_past(), am4, nullptr);
                        dt = (now_s() - t0) * 1000.0;
                        fed[0] += N;
                    } else {
                        engine::Engine::MsRun mr[4];
                        for (std::size_t k = 0; k < cf.runs.size(); ++k) {
                            const int sid = cf.runs[k].first;
                            mr[k].sid = sid;
                            mr[k].tokens = seq[sid].data() + fed[sid];
                            mr[k].n = cf.runs[k].second;
                        }
                        const double t0 = now_s();
                        e.eval_ms(mr, static_cast<int>(cf.runs.size()), am4, nullptr);
                        dt = (now_s() - t0) * 1000.0;
                        for (const auto& x : cf.runs) fed[x.first] += x.second;
                    }
                    if (p >= a.warm) ms.push_back(dt);
                }
                double mean = 0;
                for (double x : ms) mean += x;
                mean /= ms.empty() ? 1 : double(ms.size());
                std::vector<double> sorted = ms;
                std::sort(sorted.begin(), sorted.end());
                const unsigned long long du = e.stats().moe_union_sum - us0, dc = e.stats().moe_union_cnt - uc0;
                const double uni = dc ? double(du) / double(dc) : 0.0;
                double mpp = 0;
                if (e.has_expert_cache()) {
                    e.cache_sync();
                    const engine::ExpertCacheStats cs = e.cache_stats();
                    mpp = cs.passes ? double(cs.trunk_misses) / double(cs.passes) : 0.0;
                }
                means[ci].push_back(mean);
                unions[ci].push_back(uni);
                misses[ci].push_back(mpp);
                std::printf("  L=%d %-6s N=%d round %d: %zu passes, mean %.3f ms, median %.3f, p10 %.3f, p90 %.3f | union %.3f experts per MoE layer | %.2f trunk misses per pass, %d slots\n", L, cf.name, N, r + 1,
                            ms.size(), mean, sorted.empty() ? 0.0 : sorted[sorted.size() / 2], sorted.empty() ? 0.0 : sorted[sorted.size() / 10], sorted.empty() ? 0.0 : sorted[sorted.size() * 9 / 10], uni, mpp,
                            e.stats().cache_slots);
                std::fflush(stdout);
            }
        }
        std::printf("MSPASSES L=%d summary (median over %d rounds of the per-round mean ms; min..max):\n", L, a.runs);
        for (std::size_t ci = 0; ci < cfgs.size(); ++ci) {
            std::vector<double> m = means[ci];
            std::sort(m.begin(), m.end());
            double u = 0, mm = 0;
            for (double x : unions[ci]) u += x;
            for (double x : misses[ci]) mm += x;
            std::printf("  L=%d %-6s %.3f ms (%.3f..%.3f)  union %.3f  misses/pass %.2f\n", L, cfgs[ci].name, m.empty() ? 0.0 : m[m.size() / 2], m.empty() ? 0.0 : m.front(), m.empty() ? 0.0 : m.back(),
                        unions[ci].empty() ? 0.0 : u / unions[ci].size(), misses[ci].empty() ? 0.0 : mm / misses[ci].size());
        }
        for (int s = 1; s <= 3; ++s) e.ms_drop(s);
        for (const std::string& f : sf) std::remove(f.c_str());
    }
    return 0;
}

}   // namespace

int main(int argc, char** argv) {
    Ctx c;
    if (!parse(argc, argv, c.a)) {
        std::fprintf(stderr, "usage: maavo-long --model GGUF --mode depth|needle|dump|cmp|prefix|passes|ab|quick [options]\n");
        return 2;
    }
    if (c.a.mode == "depth") return run_depth(c);
    if (c.a.mode == "statecheck") return run_statecheck(c);
    if (c.a.mode == "spillcheck") return run_spillcheck(c);
    if (c.a.mode == "quick") return run_quick(c);
    if (c.a.mode == "needle") return run_needle(c);
    if (c.a.mode == "kvstat") return run_kvstat(c);
    if (c.a.mode == "prof") return run_prof(c);
    if (c.a.mode == "passes") return run_passes(c);
    if (c.a.mode == "ab") return run_ab(c);
    if (c.a.mode == "mspasses") return run_mspasses(c);
    if (c.a.mode == "dump") return run_dump(c);
    if (c.a.mode == "cmp") return run_cmp(c);
    if (c.a.mode == "prefix") return run_prefix(c);
    std::fprintf(stderr, "unknown mode %s\n", c.a.mode.c_str());
    return 2;
}
