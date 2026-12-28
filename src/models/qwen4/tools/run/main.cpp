// maavo-run: greedy generation and KL parity on the GPU engine (M2.2).
//
//   maavo-run --model <gguf shard1> --prompt TEXT [--n 64] [--raw] [--no-think]   greedy generation (chat template by default)
//   maavo-run --model <gguf shard1> --tokens FILE [--n 64]                          prompt token ids (whitespace separated)
//   maavo-run --model <gguf shard1> --kl-base FILE [--chunks N] [--chunk-start K]   teacher-forced KL vs a llama-perplexity base
//             (the chunk goes through the batched prefill; with --exec window --prefill teacher [--kl-window N] through the decode kernels, N tokens per pass)
//
// Options: --experts auto|vram|host   --ctx N (KV capacity, default 4096; --kl-base needs the base's n_ctx)
//          --report FILE (JSON)   --kld-out FILE   --quiet   --ids (print generated ids)
//          --compare-ref TOKENS   per-layer comparison with the CPU reference over the tokens in the file (debug)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/gguf/gguf.h"
#include "models/qwen4/chat_template.h"
#include "core/tokenizer/tokenizer.h"
#include "cpu/ref/kld.h"
#include "models/qwen4/ref/model.h"
#include "models/qwen4/engine/engine.h"
#include "core/sampling.h"
#include "models/qwen4/engine/spec.h"
#include "models/qwen4/kernels/persistent_params.h"
#include "models/qwen4/kernels/mtp_params.h"
#include "models/qwen4/kernels/window_params.h"

using namespace maavo;

namespace {

void print_prefill_info(const engine::Engine& e) {
    const auto& pi = e.prefill_info();
    std::printf("prefill: %d chunk(s), %.1f ms, %llu launches, scratch %.0f MiB", pi.chunks, pi.ms, static_cast<unsigned long long>(pi.launches), pi.scratch_bytes / 1048576.0);
    if (pi.staged_experts || pi.zero_copy_experts)
        std::printf(", experts staged %llu, left zero-copy %llu (per layer and chunk)", static_cast<unsigned long long>(pi.staged_experts), static_cast<unsigned long long>(pi.zero_copy_experts));
    if (pi.lend_ms || pi.unlend_ms || pi.zero_ms) std::printf(", lend %.2f ms, scratch zero %.2f ms, unlend %.2f ms", pi.lend_ms, pi.zero_ms, pi.unlend_ms);
    std::printf("\n");
    double sum = 0;
    for (const auto& p : pi.phase_ms) sum += p.second;
    for (const auto& p : pi.phase_ms) std::printf("  %-22s %10.1f ms  %5.1f%%\n", p.first.c_str(), p.second, sum > 0 ? 100.0 * p.second / sum : 0.0);
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Args {
    std::string model, prompt, tokens, kl_base, report, kld_out, compare_ref, taps_in, taps_out, cmp_tap = "l_last", experts = "auto", exec = "ops";
    std::string spec, study, mtp_list = "config/draft_vocab_corpus.i32", mtp_file;
    std::string prefill = "batched";   // M6.2: batched (Engine::prefill, the default) | teacher (one token at a time through the decode kernel)
    int kv_int8 = -1;   // M7.2: 1 force int8 KV, 0 force F16, -1 auto (int8 iff --ctx > 65536)
    int kl_window = 1;                 // KL mode with --prefill teacher: tokens per decode pass (1..4)
    int prefill_lend = 1;              // M6.2: cache mode: lend cache slots for the prefill scratch (0: allocate it separately, costing slots for good)
    int prefill_chunk = 4096;
    int prefill_stage = 96;            // M6.1: experts per staging buffer in cache mode (0: zero-copy misses)
    bool cmp_state = false;            // M6.2: final state after the prompt, batched vs teacher-forced prefill, per layer; then --n greedy tokens from both with the top-2 logit gaps
    int cmp_prefill = 0;               // M6.1 debug: compare the residual after every layer of N corpus tokens, teacher-forced vs batched (ops exec)
    bool prefill_prof = false;
    std::string prefill_bench;         // M6.1: comma list of prompt lengths: batched prefill tok/s on that many corpus tokens (--tokens FILE, int32), no generation
    int prefill_incr = 0;              // M6.4: prefix length P: every timed run restores a prefilled P-token state (--incr-state FILE) and prefills the next N tokens (N from --prefill-bench)
    std::string incr_state;            // M6.4: state file of the P-token prefix (written if absent or for a different prefix)
    std::string prefill_ab;            // M6.4: VAR:A:B: paired in-process A/B, the environment variable VAR is set to A / B for alternating runs (order ABBA...), paired differences with a 95% CI
    std::string bench_text;            // M6.4: corpus text of --prefill-bench (default bench/corpus/parity_all.txt)
    int study_from = 0;
    int mtp_vocab = 32768, mtp_request_rows = 0, runs = 3;
    bool mtp_quant_emb = false;
    int bench_window = 0, bench_pre = 3;
    std::string phase_bench;   // M3.8: MODE,REPS,HOT,U,FLUSH_MB (ntok = --bench-window N, run after the replay)
    int cache_slots = 0, cache_reserve = 512;
    double cache_halflife = 125.0;
    std::string cache_profile;
    bool cache_thread = true, cache_dma = false, cache_dma_quiesce = false, cache_audit = false;
    int n = 64, ctx = 4096, chunks = -1, chunk_start = 0, wgs = 0, cmp_token = -1;
    // M5.3 sampling (with --spec: sampled plain vs sampled speculative instead of the greedy exactness comparison)
    float temp = 0.f, top_p = 1.f, min_p = 0.f, presence = 0.f, frequency = 0.f, repeat = 1.f;
    int top_k = 0, repeat_last_n = 64;
    unsigned long long seed = 1;
    bool raw = false, no_think = false, ids = false, quiet = false, prof = false, coop = false, hash_logits = false;
};

void usage() {
    std::fprintf(stderr,
                 "usage: maavo-run --model <gguf shard1> (--prompt TEXT | --tokens FILE | --kl-base FILE | --compare-ref FILE)\n"
                 "                 [--n N] [--raw] [--no-think] [--experts auto|vram|host|cache] [--ctx N] [--chunks N] [--chunk-start K]\n"
                 "                 [--report FILE] [--kld-out FILE] [--ids] [--quiet]\n"
                 "                 [--exec ops|persistent|window] [--wgs N] [--prof] [--coop]   (persistent decode kernel, M3.2 / window kernel M3.4)\n"
                 "                 [--spec 1,2,3,a] [--mtp-vocab V] [--mtp-request-rows N] [--mtp-quant-emb] [--mtp-list FILE] [--mtp-file GGUF] [--runs N]   (window mode: plain vs speculative with the MTP draft, exactness check, tok/s)\n"
                 "                 [--temp T --top-p P --top-k K --min-p P --presence X --frequency X --repeat X --repeat-last-n N --seed S]   (with --spec: sampled plain vs\n"
                 "                 sampled speculative, tok/s and acceptance; no exactness comparison, the outputs differ by design)\n"
                 "                 [--prefill teacher|batched] [--prefill-chunk N] [--prefill-prof] [--prefill-bench N1,N2,..] [--cmp-prefill N]   (M6.1 batched prefill)\n"
                 "                 [--bench-window N]   (window mode: after the generation, replay it in windows of N tokens: exactness check + time per pass)\n");
}

bool parse(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        auto next = [&](std::string& v) { if (i + 1 >= argc) return false; v = argv[++i]; return true; };
        auto next_int = [&](int& v) { std::string t; if (!next(t)) return false; v = std::atoi(t.c_str()); return true; };
        if (s == "--model") { if (!next(a.model)) return false; }
        else if (s == "--prompt") { if (!next(a.prompt)) return false; }
        else if (s == "--tokens") { if (!next(a.tokens)) return false; }
        else if (s == "--kl-base") { if (!next(a.kl_base)) return false; }
        else if (s == "--kl-window") { if (!next_int(a.kl_window)) return false; }
        else if (s == "--report") { if (!next(a.report)) return false; }
        else if (s == "--kld-out") { if (!next(a.kld_out)) return false; }
        else if (s == "--compare-ref") { if (!next(a.compare_ref)) return false; }
        else if (s == "--experts") { if (!next(a.experts)) return false; }
        else if (s == "--taps-in") { if (!next(a.taps_in)) return false; }
        else if (s == "--taps-out") { if (!next(a.taps_out)) return false; }
        else if (s == "--cmp-tap") { if (!next(a.cmp_tap)) return false; }
        else if (s == "--cmp-token") { if (!next_int(a.cmp_token)) return false; }
        else if (s == "--exec") { if (!next(a.exec)) return false; }
        else if (s == "--prefill") { if (!next(a.prefill)) return false; }
        else if (s == "--prefill-chunk") { if (!next_int(a.prefill_chunk)) return false; }
        else if (s == "--prefill-prof") a.prefill_prof = true;
        else if (s == "--kv-int8") { if (!next_int(a.kv_int8)) return false; }
        else if (s == "--prefill-lend") { if (!next_int(a.prefill_lend)) return false; }
        else if (s == "--prefill-stage") { if (!next_int(a.prefill_stage)) return false; }
        else if (s == "--cmp-state") a.cmp_state = true;
        else if (s == "--cmp-prefill") { if (!next_int(a.cmp_prefill)) return false; }
        else if (s == "--prefill-bench") { if (!next(a.prefill_bench)) return false; }
        else if (s == "--prefill-incr") { if (!next_int(a.prefill_incr)) return false; }
        else if (s == "--incr-state") { if (!next(a.incr_state)) return false; }
        else if (s == "--prefill-ab") { if (!next(a.prefill_ab)) return false; }
        else if (s == "--bench-text") { if (!next(a.bench_text)) return false; }
        else if (s == "--wgs") { if (!next_int(a.wgs)) return false; }
        else if (s == "--cache-slots") { if (!next_int(a.cache_slots)) return false; }       // M4.1: expert cache slots per layer (0: from the free VRAM)
        else if (s == "--cache-reserve") { if (!next_int(a.cache_reserve)) return false; }   // MiB of VRAM left free
        else if (s == "--cache-profile") { if (!next(a.cache_profile)) return false; }
        else if (s == "--cache-halflife") { std::string t; if (!next(t)) return false; a.cache_halflife = std::atof(t.c_str()); }
        else if (s == "--no-cache-thread") a.cache_thread = false;
        else if (s == "--cache-dma") a.cache_dma = true;
        else if (s == "--cache-dma-quiesce") { a.cache_dma = true; a.cache_dma_quiesce = true; }   // DMA table writes only while no pass runs (M4.1c A/B)
        else if (s == "--cache-audit") a.cache_audit = true;                                        // debug: compare the device tables with the policy's view after every pass
        else if (s == "--temp") { std::string t; if (!next(t)) return false; a.temp = static_cast<float>(std::atof(t.c_str())); }
        else if (s == "--top-p") { std::string t; if (!next(t)) return false; a.top_p = static_cast<float>(std::atof(t.c_str())); }
        else if (s == "--min-p") { std::string t; if (!next(t)) return false; a.min_p = static_cast<float>(std::atof(t.c_str())); }
        else if (s == "--top-k") { if (!next_int(a.top_k)) return false; }
        else if (s == "--presence") { std::string t; if (!next(t)) return false; a.presence = static_cast<float>(std::atof(t.c_str())); }
        else if (s == "--frequency") { std::string t; if (!next(t)) return false; a.frequency = static_cast<float>(std::atof(t.c_str())); }
        else if (s == "--repeat") { std::string t; if (!next(t)) return false; a.repeat = static_cast<float>(std::atof(t.c_str())); }
        else if (s == "--repeat-last-n") { if (!next_int(a.repeat_last_n)) return false; }
        else if (s == "--seed") { std::string t; if (!next(t)) return false; a.seed = std::strtoull(t.c_str(), nullptr, 10); }
        else if (s == "--spec") { if (!next(a.spec)) return false; }          // M5.2: comma list of fixed k (1..3) and "a" (adaptive), e.g. 1,2,3,a
        else if (s == "--mtp-study") { if (!next(a.study)) return false; }   // M5.2: teacher-forced MTP acceptance over a token file (int32 little endian), scored from --study-from
        else if (s == "--study-from") { if (!next_int(a.study_from)) return false; }
        else if (s == "--mtp-vocab") { if (!next_int(a.mtp_vocab)) return false; }
        else if (s == "--mtp-request-rows") { if (!next_int(a.mtp_request_rows)) return false; }
        else if (s == "--mtp-quant-emb") a.mtp_quant_emb = true;
        else if (s == "--mtp-list") { if (!next(a.mtp_list)) return false; }
        else if (s == "--mtp-file") { if (!next(a.mtp_file)) return false; }   // M5.4: block 40 from this GGUF
        else if (s == "--runs") { if (!next_int(a.runs)) return false; }
        else if (s == "--prof") a.prof = true;
        else if (s == "--coop") a.coop = true;
        else if (s == "--hash-logits") a.hash_logits = true;   // M3.5: with --bench-window, FNV-1a hash of the logits of replay positions 0..83 (same set for N = 1..4)
        else if (s == "--bench-window") { if (!next_int(a.bench_window)) return false; }
        else if (s == "--phase-bench") { if (!next(a.phase_bench)) return false; }
        else if (s == "--n") { if (!next_int(a.n)) return false; }
        else if (s == "--ctx") { if (!next_int(a.ctx)) return false; }
        else if (s == "--chunks") { if (!next_int(a.chunks)) return false; }
        else if (s == "--chunk-start") { if (!next_int(a.chunk_start)) return false; }
        else if (s == "--raw") a.raw = true;
        else if (s == "--no-think") a.no_think = true;
        else if (s == "--ids") a.ids = true;
        else if (s == "--quiet") a.quiet = true;
        else { std::fprintf(stderr, "unknown option %s\n", s.c_str()); return false; }
    }
    if (!a.mtp_file.empty() && a.spec.empty() && a.study.empty()) { std::fprintf(stderr, "--mtp-file needs --spec or --mtp-study (the MTP block is not loaded otherwise)\n"); return false; }
    return !a.model.empty() &&
           (!a.prompt.empty() || !a.tokens.empty() || !a.kl_base.empty() || !a.compare_ref.empty() || !a.study.empty() || !a.prefill_bench.empty() || a.cmp_prefill > 0);
}

bool read_tokens(const std::string& path, std::vector<std::int32_t>& out, std::string& err) {
    std::ifstream f(path);
    if (!f) { err = "cannot open " + path; return false; }
    std::stringstream ss;
    ss << f.rdbuf();
    std::string t = ss.str();
    for (char& c : t) if (c == ',' || c == '[' || c == ']') c = ' ';
    std::istringstream is(t);
    long long v;
    while (is >> v) out.push_back(static_cast<std::int32_t>(v));
    if (out.empty()) { err = "no token ids in " + path; return false; }
    return true;
}

engine::ExpertMode mode_of(const std::string& s, bool& ok) {
    ok = true;
    if (s == "auto") return engine::ExpertMode::Auto;
    if (s == "vram") return engine::ExpertMode::Vram;
    if (s == "host") return engine::ExpertMode::HostPinned;
    if (s == "cache") return engine::ExpertMode::Cache;
    ok = false;
    return engine::ExpertMode::Auto;
}

// M4.1: expert cache counters (nothing printed without the cache)
void print_cache_stats(engine::Engine& e, const char* label) {
    if (!e.has_expert_cache()) return;
    e.cache_sync();
    const engine::ExpertCacheStats c = e.cache_stats();
    const auto& st = e.stats();
    const double ttok = c.trunk_records / 40.0;   // trunk tokens evaluated (including tokens of rolled-back windows)
    std::printf("expert cache [%s]: %d slots per layer (%.0f MiB arena), %llu passes, %.0f trunk token-evaluations\n", label, st.cache_slots, st.vram_cache_bytes / 1048576.0,
                static_cast<unsigned long long>(c.passes), ttok);
    std::printf("  trunk selections %llu: hit %.3f%%, %.3f misses per token-evaluation; MTP block selections %llu: hit %.3f%%\n", static_cast<unsigned long long>(c.trunk_selections),
                c.trunk_selections ? 100.0 * c.trunk_hits / c.trunk_selections : 0.0, ttok > 0 ? double(c.trunk_misses) / ttok : 0.0,
                static_cast<unsigned long long>(c.selections - c.trunk_selections),
                c.selections > c.trunk_selections ? 100.0 * (c.hits - c.trunk_hits) / (c.selections - c.trunk_selections) : 0.0);
    std::printf("  distinct (pass, layer, expert): %llu hit, %llu miss (%.3f misses per pass); PCIe zero-copy reads %.1f MiB (%.1f KiB per pass), VRAM expert reads %.1f MiB; refills %llu (%.1f MiB), evictions %llu, table writes %llu, rejected %llu, dropped %llu\n",
                static_cast<unsigned long long>(c.union_hits), static_cast<unsigned long long>(c.union_misses), c.passes ? double(c.union_misses) / c.passes : 0.0,
                c.zero_copy_bytes / 1048576.0, c.passes ? c.zero_copy_bytes / 1024.0 / c.passes : 0.0, c.vram_expert_bytes / 1048576.0,
                static_cast<unsigned long long>(c.refills), c.refill_bytes / 1048576.0, static_cast<unsigned long long>(c.evictions), static_cast<unsigned long long>(c.table_writes),
                static_cast<unsigned long long>(c.rejected), static_cast<unsigned long long>(c.dropped));
    std::printf("  table audits %llu (%llu mismatching pointers), device range check: %llu bad pointers\n", static_cast<unsigned long long>(c.audit_runs), static_cast<unsigned long long>(c.audit_bad), static_cast<unsigned long long>(c.device_bad_ptr));
    std::printf("  refill operations %llu, mean %.2f ms max %.2f ms (start to published), epoch wait %.2f ms total; seeding %.0f MiB in %.0f ms\n", static_cast<unsigned long long>(c.ops_done),
                c.ops_done ? c.op_ms_sum / c.ops_done : 0.0, c.op_ms_max, c.epoch_wait_ms, c.seed_bytes / 1048576.0, c.seed_ms);
}

} // namespace

// "a" = adaptive with the defaults; "a:<ucb>:<decay>:<explore_every>:<kmax>" overrides the controller parameters (M5.5 tuning, bench only).
static void parse_adaptive_item(const std::string& item, maavo::engine::SpecConfig& sc) {
    sc.adaptive = true;
    std::vector<std::string> f;
    std::stringstream ss(item);
    std::string t;
    while (std::getline(ss, t, ':')) f.push_back(t);
    if (f.size() > 1) sc.ucb = std::atof(f[1].c_str());
    if (f.size() > 2) sc.decay = std::atof(f[2].c_str());
    if (f.size() > 3) sc.explore_every = std::atoi(f[3].c_str());
    if (f.size() > 4) sc.kmax = std::atoi(f[4].c_str());
    if (f.size() > 5) sc.mode_w = std::atof(f[5].c_str());
}

int main(int argc, char** argv) {
    Args a;
    if (!parse(argc, argv, a)) { usage(); return 2; }
    bool ok = false;
    const engine::ExpertMode em = mode_of(a.experts, ok);
    if (!ok) { usage(); return 2; }
    std::string err;
    auto file = gguf::GgufFile::open(a.model, err);
    if (!file) { std::fprintf(stderr, "cannot open model: %s\n", err.c_str()); return 1; }
    engine::EngineOptions eo;
    eo.max_ctx = a.ctx;
    eo.experts = em;
    if (a.exec == "ops") eo.exec = engine::ExecMode::Ops;
    else if (a.exec == "persistent") eo.exec = engine::ExecMode::Persistent;
    else if (a.exec == "window") eo.exec = engine::ExecMode::Window;
    else { std::fprintf(stderr, "unknown --exec %s (ops, persistent or window)\n", a.exec.c_str()); return 2; }
    eo.persistent_wgs = a.wgs;
    eo.persistent_prof = a.prof;
    eo.persistent_coop = a.coop;
    eo.kv_int8 = a.kv_int8;
    eo.cache_slots = a.cache_slots;
    eo.cache_reserve_mib = a.cache_reserve;
    eo.cache_halflife = a.cache_halflife;
    eo.cache_profile = a.cache_profile;
    eo.cache_thread = a.cache_thread;
    eo.cache_dma = a.cache_dma;
    eo.cache_dma_quiesce = a.cache_dma_quiesce;
    eo.cache_audit = a.cache_audit;
    if (a.prefill == "batched") { eo.prefill_chunk = a.prefill_chunk; eo.prefill_prof = a.prefill_prof; eo.prefill_stage_experts = a.prefill_stage; eo.prefill_lend = a.prefill_lend != 0; }
    else if (a.prefill == "teacher") eo.prefill_chunk = 0;
    else { std::fprintf(stderr, "unknown --prefill %s (teacher or batched)\n", a.prefill.c_str()); return 2; }
    const bool batched = a.prefill == "batched";

    // ---- KL mode ---------------------------------------------------------------------------------
    if (!a.kl_base.empty()) {
        using namespace maavo::cpu::ref;
        if (a.kl_window > 1 && (batched || a.exec != "window" || a.kl_window > 4)) { std::fprintf(stderr, "--kl-window 2..4 needs --exec window --prefill teacher\n"); return 2; }
        auto base = KldBase::open(a.kl_base, err);
        if (!base) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        eo.max_ctx = std::max(eo.max_ctx, base->n_ctx());
        auto eng = engine::Engine::open(*file, eo, err);
        if (!eng) { std::fprintf(stderr, "engine: %s\n", err.c_str()); return 1; }
        const auto& cfg = eng->config();
        if (base->n_vocab() != static_cast<int>(cfg.n_vocab)) { std::fprintf(stderr, "vocabulary mismatch\n"); return 1; }
        auto tk = tok::Tokenizer::from_gguf(*file, err);
        if (!tk) { std::fprintf(stderr, "tokenizer: %s\n", err.c_str()); return 1; }
        if (tk->add_bos()) { std::fprintf(stderr, "unsupported: this model adds a BOS token, the KL mode does not handle it\n"); return 1; }
        const int n_ctx = base->n_ctx(), first = base->first();
        int c0 = std::min(std::max(a.chunk_start, 0), base->n_chunk()), c1 = base->n_chunk();
        if (a.chunks >= 0) c1 = std::min(c1, c0 + a.chunks);
        std::printf("kl-base: n_ctx=%d n_vocab=%d chunks %d..%d of %d, scored positions %d..%d per chunk\n", n_ctx, base->n_vocab(), c0, c1 - 1,
                    base->n_chunk(), first, n_ctx - 2);
        KldStats total;
        std::vector<std::uint16_t> rows;
        std::vector<float> logits(cfg.n_vocab);
        std::ofstream kld_out;
        if (!a.kld_out.empty()) {
            kld_out.open(a.kld_out);
            kld_out << "chunk\tposition\ttarget\tkld\tsame_top1\tnll_ours\tnll_base\n";
            kld_out.precision(9);
        }
        std::string chunk_json;
        std::uint64_t launches = 0;
        const double t_all0 = now_s();
        std::printf("%5s %12s %12s %12s %10s %10s %10s\n", "chunk", "mean KLD", "p99 KLD", "max KLD", "top1 %", "tok/s", "s");
        for (int ci = c0; ci < c1; ++ci) {
            eng->reset();
            if (!base->read_chunk(ci, rows, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            const std::int32_t* toks = base->chunk_tokens(ci);
            KldStats cs;
            const double t0 = now_s();
            auto score_pos = [&](int pos, const float* lg) {
                const std::uint16_t* row = rows.data() + static_cast<std::size_t>(pos - first) * base->nv();
                const PosMetrics m = kld_position(base->n_vocab(), lg, row, toks[pos + 1]);
                cs.add(m);
                total.add(m);
                if (kld_out.is_open())
                    kld_out << ci << '\t' << pos << '\t' << toks[pos + 1] << '\t' << m.kld << '\t' << (m.same_top ? 1 : 0) << '\t' << m.nll << '\t' << m.nll_base << '\n';
            };
            if (batched) {   // M6.1: the whole chunk through Engine::prefill, logits of the scored positions through the callback
                engine::Engine::PrefillLogits want;
                want.lo = first;
                want.hi = n_ctx - 1;
                want.fn = score_pos;
                eng->prefill(toks, n_ctx - 1, nullptr, &want);
            } else if (a.kl_window > 1) {   // the same positions in verify windows of kl_window tokens (the N = 2..4 kernels)
                std::vector<float> wl(static_cast<std::size_t>(a.kl_window) * cfg.n_vocab);
                std::int32_t am[4];
                for (int pos = 0, n = 0; pos <= n_ctx - 2; pos += n) {
                    n = std::min(a.kl_window, n_ctx - 1 - pos);
                    const bool scored = pos + n > first;
                    eng->eval_window(toks + pos, n, pos, am, scored ? wl.data() : nullptr);
                    launches = eng->stats().launches_last_eval;
                    for (int i = 0; i < n; ++i)
                        if (pos + i >= first) score_pos(pos + i, wl.data() + static_cast<std::size_t>(i) * cfg.n_vocab);
                }
            } else {
                for (int pos = 0; pos <= n_ctx - 2; ++pos) {
                    const bool scored = pos >= first;
                    eng->eval(toks[pos], pos, scored ? logits.data() : nullptr, nullptr);
                    launches = eng->stats().launches_last_eval;
                    if (scored) score_pos(pos, logits.data());
                }
            }
            const double dt = now_s() - t0;
            std::printf("%5d %12.6f %12.6f %12.6f %9.3f%% %10.2f %10.1f\n", ci + 1, cs.mean_kld(), cs.percentile(0.99f), cs.max_kld(), 100.0 * cs.top1_agreement(),
                        (n_ctx - 1) / dt, dt);
            std::fflush(stdout);
            char buf[256];
            std::snprintf(buf, sizeof buf, "%s{\"chunk\":%d,\"mean_kld\":%.8f,\"p99_kld\":%.6f,\"max_kld\":%.6f,\"top1\":%.6f,\"seconds\":%.2f}", chunk_json.empty() ? "" : ",", ci + 1,
                          cs.mean_kld(), cs.percentile(0.99f), cs.max_kld(), cs.top1_agreement(), dt);
            chunk_json += buf;
        }
        const double t_all = now_s() - t_all0;
        std::printf("\nOVERALL over %zu positions: mean KLD %.6f  median %.6f  p99 %.6f  p99.9 %.6f  max %.6f  top-1 %.4f%%  mean nll ours %.5f base %.5f\n", total.count,
                    total.mean_kld(), total.percentile(0.5f), total.percentile(0.99f), total.percentile(0.999f), total.max_kld(), 100.0 * total.top1_agreement(),
                    total.mean_nll(), total.mean_nll_base());
        std::printf("experts: %s, launches per token %llu, %.1f s total\n", eng->expert_mode() == engine::ExpertMode::Vram ? "VRAM" : eng->expert_mode() == engine::ExpertMode::Cache ? "cache" : "host-pinned",
                    static_cast<unsigned long long>(launches), t_all);
        print_cache_stats(*eng, "kl");
        if (!a.report.empty()) {
            std::ofstream r(a.report);
            char buf[1024];
            std::snprintf(buf, sizeof buf,
                          "{\"mode\":\"kl\",\"model\":\"%s\",\"kl_base\":\"%s\",\"experts\":\"%s\",\"positions\":%zu,\"mean_kld\":%.8f,\"median_kld\":%.8f,\"p99_kld\":%.6f,"
                          "\"p999_kld\":%.6f,\"max_kld\":%.6f,\"top1\":%.8f,\"mean_nll\":%.6f,\"mean_nll_base\":%.6f,\"launches_per_token\":%llu,\"seconds\":%.2f,\"chunks\":[",
                          a.model.c_str(), a.kl_base.c_str(), eng->expert_mode() == engine::ExpertMode::Vram ? "vram" : "host-pinned", total.count, total.mean_kld(),
                          total.percentile(0.5f), total.percentile(0.99f), total.percentile(0.999f), total.max_kld(), total.top1_agreement(), total.mean_nll(),
                          total.mean_nll_base(), static_cast<unsigned long long>(launches), t_all);
            r << buf << chunk_json << "]}\n";
        }
        return 0;
    }

    auto tk = tok::Tokenizer::from_gguf(*file, err);
    if (!tk) { std::fprintf(stderr, "tokenizer: %s\n", err.c_str()); return 1; }

    // ---- batched prefill speed (M6.1): --prefill batched --prefill-bench 512,4096,16384,32768 [--tokens FILE | default: bench/corpus/parity_all.txt] [--runs N] ----------------------
    if (!a.prefill_bench.empty()) {
        if (!batched) { std::fprintf(stderr, "--prefill-bench needs --prefill batched\n"); return 2; }
        std::vector<int> lens;
        for (std::size_t p0 = 0; p0 < a.prefill_bench.size();) {
            const std::size_t p1 = a.prefill_bench.find(',', p0);
            lens.push_back(std::atoi(a.prefill_bench.substr(p0, p1 == std::string::npos ? std::string::npos : p1 - p0).c_str()));
            p0 = p1 == std::string::npos ? a.prefill_bench.size() : p1 + 1;
        }
        std::vector<std::int32_t> corpus;
        if (!a.tokens.empty()) {
            if (!read_tokens(a.tokens, corpus, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        } else {
            const std::string tp = a.bench_text.empty() ? std::string("bench/corpus/parity_all.txt") : a.bench_text;
            std::ifstream f(tp);
            if (!f) { std::fprintf(stderr, "%s not found (run from the repository root or pass --tokens)\n", tp.c_str()); return 1; }
            std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            corpus = tk->encode(text, true, false);
        }
        int maxlen = 0;
        for (int l : lens) maxlen = std::max(maxlen, l);
        const int P = std::max(0, a.prefill_incr);
        if (static_cast<int>(corpus.size()) < P + maxlen) {   // M6.2: longer prompts than the corpus (64K, 128K): the corpus is repeated (speed only; the text is not natural)
            const std::size_t n0 = corpus.size();
            std::printf("note: the corpus has %zu tokens, repeated cyclically up to %d\n", n0, P + maxlen);
            for (std::size_t i = n0; static_cast<int>(corpus.size()) < P + maxlen; ++i) corpus.push_back(corpus[i % n0]);
        }
        eo.max_ctx = std::max(eo.max_ctx, P + maxlen + 8);
        // M6.4 paired A/B: VAR:A:B
        std::string ab_var, ab_val[2];
        if (!a.prefill_ab.empty()) {
            const std::size_t c1 = a.prefill_ab.find(':'), c2 = c1 == std::string::npos ? std::string::npos : a.prefill_ab.find(':', c1 + 1);
            if (c2 == std::string::npos) { std::fprintf(stderr, "--prefill-ab needs VAR:A:B\n"); return 2; }
            ab_var = a.prefill_ab.substr(0, c1);
            ab_val[0] = a.prefill_ab.substr(c1 + 1, c2 - c1 - 1);
            ab_val[1] = a.prefill_ab.substr(c2 + 1);
        }
        auto eng = engine::Engine::open(*file, eo, err);
        if (!eng) { std::fprintf(stderr, "engine: %s\n", err.c_str()); return 1; }
        std::printf("prefill bench: chunk %d, experts %s, %zu corpus tokens%s\n", a.prefill_chunk,
                    eng->expert_mode() == engine::ExpertMode::Vram ? "VRAM" : eng->expert_mode() == engine::ExpertMode::Cache ? "cache" : "host-pinned", corpus.size(),
                    P > 0 ? (", incremental on a prefix of " + std::to_string(P) + " tokens").c_str() : "");
        if (!ab_var.empty()) std::printf("paired A/B: %s = '%s' (A) vs '%s' (B), order ABBA..., diff = B - A\n", ab_var.c_str(), ab_val[0].c_str(), ab_val[1].c_str());
        if (const char* dp = std::getenv("MAAVO_BENCH_DUMP")) {   // M6.2 debug: the corpus as whitespace separated token ids (for --tokens)
            std::ofstream df(dp);
            for (int i = 0; i < maxlen && i < static_cast<int>(corpus.size()); ++i) df << corpus[i] << (i + 1 < maxlen ? ' ' : '\n');
        }
        eng->reset();
        const bool nowarm = std::getenv("MAAVO_BENCH_NOWARM") != nullptr;   // M6.2: measure the cold first call
        if (!nowarm) eng->prefill(corpus.data(), std::min(512, maxlen), nullptr);   // warm-up: module load, code cache
        if (const char* cc = std::getenv("MAAVO_BENCH_CANCEL_CHUNKS")) {   // M6.2: cancellation check between chunks: stop after K chunks of the first length, then a full run must still work
            const int k = std::atoi(cc);
            int calls = 0;
            eng->set_prefill_cancel([&] { return ++calls > k; });
            eng->reset();
            std::int32_t am = -1;
            const double t0 = now_s();
            const int done = eng->prefill(corpus.data(), lens.front(), &am);
            const auto& pi = eng->prefill_info();
            std::printf("cancel test: asked %d tokens, cancel after %d chunk(s): prefill returned %d tokens in %.1f ms, n_past %d, cancelled %d, chunks %d\n", lens.front(), k, done, (now_s() - t0) * 1000.0, eng->n_past(), pi.cancelled ? 1 : 0, pi.chunks);
            eng->set_prefill_cancel(nullptr);
        }
        if (P > 0) {   // M6.4: the prefix state, prefilled once (untimed for the table) and restored before every timed run
            const std::string sp = a.incr_state.empty() ? std::string("incr_prefix.state") : a.incr_state;
            bool have = false;
            {
                std::vector<std::int32_t> note;
                std::string e2;
                if (std::ifstream(sp).good() && eng->load_state(sp, note, e2)) {
                    const std::vector<std::int32_t> sq = eng->sequence();
                    have = static_cast<int>(sq.size()) == P && std::equal(sq.begin(), sq.end(), corpus.begin());
                }
            }
            if (!have) {
                eng->reset();
                const double t0 = now_s();
                eng->prefill(corpus.data(), P, nullptr);
                std::printf("prefix: %d tokens prefilled in %.1f ms (cold run, not part of the table)\n", P, (now_s() - t0) * 1000.0);
                std::string e2;
                if (!eng->save_state(sp, {0}, e2)) { std::fprintf(stderr, "save-state: %s\n", e2.c_str()); return 1; }
                std::printf("prefix state saved to %s\n", sp.c_str());
            } else {
                std::printf("prefix state loaded from %s (%d tokens)\n", sp.c_str(), P);
            }
            a.incr_state = sp;
        }
        auto prepare = [&](void) {
            if (P > 0) {
                std::vector<std::int32_t> note;
                std::string e2;
                if (!eng->load_state(a.incr_state, note, e2)) throw std::runtime_error("load-state: " + e2);
            } else {
                eng->reset();
            }
        };
        auto t95 = [](int df) {   // two-sided 95% quantile of Student's t
            static const double tq[] = {0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
                                        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042};
            return df < 1 ? 0.0 : df <= 30 ? tq[df] : 1.96;
        };
        for (int len : lens) {
            const int nvar = ab_var.empty() ? 1 : 2;
            std::vector<double> ms[2];
            std::vector<std::pair<std::string, double>> last_phase[2];
            double last_prep[2] = {0, 0};
            const int runs = std::max(1, a.runs);
            if (nvar == 2) {   // one untimed warm-up run per variant: the first run of a process is slower (page-in, first launches) and would sit in pair 1
                for (int v = 0; v < 2; ++v) {
                    setenv(ab_var.c_str(), ab_val[v].c_str(), 1);
                    prepare();
                    std::int32_t am = -1;
                    const double t0 = now_s();
                    eng->prefill(corpus.data() + P, len, &am);
                    std::printf("  warm-up %s: %d tokens at %d, %.1f ms (not counted), next token %d\n", v == 0 ? "A" : "B", len, P, (now_s() - t0) * 1000.0, am);
                }
            }
            for (int r = 0; r < runs; ++r) {
                for (int k = 0; k < nvar; ++k) {
                    const int v = nvar == 1 ? 0 : ((r & 1) ? 1 - k : k);   // ABBA ordering
                    if (nvar == 2) setenv(ab_var.c_str(), ab_val[v].c_str(), 1);
                    prepare();
                    std::int32_t am = -1;
                    const double t0 = now_s();
                    eng->prefill(corpus.data() + P, len, &am);
                    ms[v].push_back((now_s() - t0) * 1000.0);
                    const auto& pi = eng->prefill_info();
                    std::printf("  run %d%s: %d tokens at %d, %.1f ms, next token %d (lend %.2f of which policy sync %.2f, scratch zero %.2f, unlend %.2f, host embed/engram gathers %.1f ms, next-chunk page-in %.1f ms)\n", r + 1,
                                nvar == 2 ? (v == 0 ? " A" : " B") : "", len, P, ms[v].back(), am, pi.lend_ms, pi.lend_sync_ms, pi.zero_ms, pi.unlend_ms, pi.prep_ms, pi.touch_ms);
                    last_phase[v] = pi.phase_ms;
                    last_prep[v] = pi.prep_ms;
                    if (r + 1 == runs && a.prefill_prof) {
                        if (nvar == 2) std::printf("phases of the last %s run:\n", v == 0 ? "A" : "B");
                        print_prefill_info(*eng);
                    }
                }
            }
            for (int v = 0; v < nvar; ++v) {
                std::vector<double> s = ms[v];
                if (s.empty()) { std::fprintf(stderr, "unavailable: no runs\n"); return 1; }
                std::sort(s.begin(), s.end());
                std::printf("%6d tokens%s%s: median %.1f ms = %.1f tok/s (min %.1f ms = %.1f tok/s, max %.1f ms, %d runs)\n", len, P > 0 ? (" at " + std::to_string(P)).c_str() : "",
                            nvar == 2 ? (v == 0 ? " [A]" : " [B]") : "", s[s.size() / 2], len / (s[s.size() / 2] / 1000.0), s.front(), len / (s.front() / 1000.0), s.back(), static_cast<int>(s.size()));
            }
            std::printf("median convention: upper middle for even counts\n");
            (void)last_prep;
            if (nvar == 2) {
                const int n = static_cast<int>(ms[0].size());
                if (n < 2) {
                    std::printf("AB %d tokens: unavailable: paired CI and verdict require at least 2 pairs (got %d)\n", len, n);
                    continue;
                }
                double mean = 0, m2 = 0;
                for (int i = 0; i < n; ++i) mean += ms[1][i] - ms[0][i];
                mean /= n;
                for (int i = 0; i < n; ++i) { const double d = ms[1][i] - ms[0][i] - mean; m2 += d * d; }
                const double sd = n > 1 ? std::sqrt(m2 / (n - 1)) : 0.0, hw = n > 1 ? t95(n - 1) * sd / std::sqrt(double(n)) : 0.0;
                double ma = 0;
                for (double x : ms[0]) ma += x;
                ma /= n;
                std::printf("AB %6d tokens%s: mean B - A = %.2f ms (%.3f%% of mean A %.1f ms), 95%% CI [%.2f, %.2f] ms, sd %.2f, n %d pairs%s\n", len, P > 0 ? (" at " + std::to_string(P)).c_str() : "", mean,
                            100.0 * mean / ma, ma, mean - hw, mean + hw, sd, n, (mean + hw < 0 || mean - hw > 0) ? " (CI excludes 0)" : " (CI includes 0)");
            }
        }
        print_cache_stats(*eng, "prefill-bench");
        return 0;
    }

    // ---- teacher-forced vs batched prefill: residual after every layer, then the logits and a few greedy tokens after the prompt (M6.1 debug) ----------------------------------
    if (a.cmp_prefill > 0) {
        std::vector<std::int32_t> corpus;
        if (!a.tokens.empty()) {
            if (!read_tokens(a.tokens, corpus, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        } else {
            std::ifstream f("bench/corpus/parity_all.txt");
            if (!f) { std::fprintf(stderr, "bench/corpus/parity_all.txt not found\n"); return 1; }
            std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            corpus = tk->encode(text, true, false);
        }
        const int N = a.cmp_prefill;
        if (static_cast<int>(corpus.size()) < N) { std::fprintf(stderr, "the corpus has %zu tokens\n", corpus.size()); return 1; }
        eo.max_ctx = std::max(eo.max_ctx, N + 64);
        eo.prefill_chunk = a.prefill_chunk;
        eo.prefill_stage_experts = a.prefill_stage;
        eo.prefill_lend = a.prefill_lend != 0;
        if (!a.spec.empty()) { eo.mtp = true; eo.mtp_vocab = a.mtp_vocab; eo.mtp_request_rows = a.mtp_request_rows; eo.mtp_quant_emb = a.mtp_quant_emb; eo.mtp_vocab_list = a.mtp_list; eo.mtp_file = a.mtp_file; }
        auto eng = engine::Engine::open(*file, eo, err);
        if (!eng) { std::fprintf(stderr, "engine: %s\n", err.c_str()); return 1; }
        if (!a.spec.empty()) {   // MTP cache fill: windowed prefill + mtp_draft catch-up (what spec.cpp does) vs Engine::prefill, then three drafts from each state
            if (eng->exec_mode() != engine::ExecMode::Window) { std::fprintf(stderr, "--cmp-prefill with --spec needs --exec window\n"); return 2; }
            int bad = 0;
            for (std::size_t off : {std::size_t(0), std::size_t(997), std::size_t(5003)}) {
                if (off + N > corpus.size()) continue;
                const std::int32_t* pr = corpus.data() + off;
                eng->reset();
                std::int32_t am[4] = {}, first_a = -1, first_b = -1, dA[3] = {}, dB[3] = {};
                for (int p = 0; p < N; p += 4) {
                    const int w = std::min(4, N - p);
                    eng->eval_window(pr + p, w, p, am, nullptr);
                    int hsel[4];
                    for (int i = 0; i < w; ++i) hsel[i] = i - 1;
                    eng->mtp_draft(p, pr + p, hsel, w, 0, nullptr);
                    eng->mtp_keep_hidden(w - 1);
                    first_a = am[w - 1];
                }
                int hm1 = -1;
                eng->mtp_draft(N, &first_a, &hm1, 1, 3, dA);
                eng->reset();
                eng->prefill(pr, N, &first_b);
                eng->mtp_draft(N, &first_b, &hm1, 1, 3, dB);
                const bool eq = first_a == first_b && dA[0] == dB[0] && dA[1] == dB[1] && dA[2] == dB[2];
                std::printf("corpus offset %5zu, %d tokens: next token windows %d batched %d; drafts windows %d %d %d, batched %d %d %d  %s\n", off, N, first_a, first_b, dA[0], dA[1], dA[2], dB[0], dB[1], dB[2],
                            eq ? "EQUAL" : "DIFFERENT");
                bad += !eq;
            }
            return bad ? 3 : 0;
        }
        const int NL = static_cast<int>(eng->config().n_layer);
        std::vector<std::vector<float>> ref(NL, std::vector<float>(std::size_t(N) * 8192));
        std::vector<std::vector<float>> got(NL, std::vector<float>(std::size_t(N) * 8192));
        int cur_tok = 0;
        eng->reset();
        eng->set_debug_hook([&](const char* name, int il, const float* d, int n) {
            if (std::string(name) == "l_last" && il >= 0 && il < NL) std::memcpy(ref[il].data() + std::size_t(cur_tok) * 8192, d, sizeof(float) * n);
        });
        std::vector<float> lg_t(eng->config().n_vocab), lg_b(eng->config().n_vocab);
        for (cur_tok = 0; cur_tok < N; ++cur_tok) eng->eval(corpus[cur_tok], cur_tok, cur_tok + 1 == N ? lg_t.data() : nullptr, nullptr);
        eng->set_debug_hook(nullptr);
        std::vector<std::int32_t> cont_t, cont_b;
        {
            std::int32_t t = static_cast<std::int32_t>(std::max_element(lg_t.begin(), lg_t.end()) - lg_t.begin());
            for (int i = 0; i < 16; ++i) { cont_t.push_back(t); std::int32_t nx = -1; eng->eval(t, N + i, nullptr, &nx); t = nx; }
        }
        eng->reset();
        eng->set_prefill_tap([&](int il, int T, int pos0, const float* Hh) { std::memcpy(got[il].data() + std::size_t(pos0) * 8192, Hh, sizeof(float) * std::size_t(T) * 8192); });
        std::int32_t am = -1;
        engine::Engine::PrefillLogits want;
        want.lo = N - 1;
        want.hi = N;
        want.fn = [&](int, const float* l) { std::memcpy(lg_b.data(), l, sizeof(float) * lg_b.size()); };
        eng->prefill(corpus.data(), N, &am, &want);
        {
            std::int32_t t = static_cast<std::int32_t>(std::max_element(lg_b.begin(), lg_b.end()) - lg_b.begin());
            for (int i = 0; i < 16; ++i) { cont_b.push_back(t); std::int32_t nx = -1; eng->eval(t, N + i, nullptr, &nx); t = nx; }
        }
        std::printf("residual after each layer, batched vs teacher-forced, %d tokens (rms relative error over all tokens; max over tokens of the per-token rms relative error)\n", N);
        for (int il = 0; il < NL; ++il) {
            double d2 = 0, r2 = 0, worst = 0;
            for (int t = 0; t < N; ++t) {
                double td = 0, tr = 0;
                for (int i = 0; i < 8192; ++i) {
                    const double r = ref[il][std::size_t(t) * 8192 + i], g = got[il][std::size_t(t) * 8192 + i];
                    td += (r - g) * (r - g);
                    tr += r * r;
                }
                d2 += td;
                r2 += tr;
                worst = std::max(worst, std::sqrt(td / (tr + 1e-30)));
            }
            std::printf("  layer %2d: rel rms %.3e  worst token %.3e\n", il, std::sqrt(d2 / (r2 + 1e-30)), worst);
        }
        double d2 = 0, r2 = 0;
        for (std::size_t i = 0; i < lg_t.size(); ++i) { d2 += double(lg_t[i] - lg_b[i]) * (lg_t[i] - lg_b[i]); r2 += double(lg_t[i]) * lg_t[i]; }
        std::printf("logits of the last prompt position: rel rms %.3e, argmax teacher %d batched %d (prefill argmax %d)\n", std::sqrt(d2 / r2),
                    static_cast<int>(std::max_element(lg_t.begin(), lg_t.end()) - lg_t.begin()), static_cast<int>(std::max_element(lg_b.begin(), lg_b.end()) - lg_b.begin()), am);
        int same = 0;
        for (int i = 0; i < 16; ++i) same += cont_t[i] == cont_b[i];
        std::printf("greedy continuation after the prompt: %d / 16 tokens equal\n", same);
        return same == 16 ? 0 : 3;
    }

    // ---- per-layer comparison with the CPU reference (debug) --------------------------------------
    if (!a.compare_ref.empty()) {
        std::vector<std::int32_t> toks;
        if (!read_tokens(a.compare_ref, toks, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        eo.max_ctx = std::max<int>(eo.max_ctx, static_cast<int>(toks.size()) + 8);
        std::map<std::pair<std::string, int>, std::vector<float>> rt;
        std::vector<float> ref_logits;
        const bool use_ref = a.taps_in.empty() && a.taps_out.empty();
        if (!a.taps_in.empty()) {
            // l_last taps of an earlier run of the per-op engine (--taps-out): int32 ntok, int32 nlayer, floats [tok][layer][8192]
            std::ifstream f(a.taps_in, std::ios::binary);
            std::int32_t nt = 0, nl = 0;
            f.read(reinterpret_cast<char*>(&nt), 4);
            f.read(reinterpret_cast<char*>(&nl), 4);
            if (!f || nt != static_cast<int>(toks.size())) { std::fprintf(stderr, "taps-in: %s does not match the token list\n", a.taps_in.c_str()); return 1; }
            for (int il = 0; il < nl; ++il) {
                rt[{"l_last", il}].resize(std::size_t(nt) * 8192);
                rt[{"mixer_out", il}].resize(std::size_t(nt) * 2048);
                rt[{"ffn_out", il}].resize(std::size_t(nt) * 2048);
                rt[{"a_attn", il}].resize(std::size_t(nt) * 2048);
                rt[{"a_ffn", il}].resize(std::size_t(nt) * 2048);
                rt[{"z_attn", il}].resize(std::size_t(nt) * 272);
                rt[{"z_ffn", il}].resize(std::size_t(nt) * 272);
                rt[{"xq_attn", il}].resize(std::size_t(nt) * 4096);
                rt[{"xm_attn", il}].resize(std::size_t(nt) * 1024);
            }
            for (int t = 0; t < nt; ++t)
                for (int il = 0; il < nl; ++il) {
                    f.read(reinterpret_cast<char*>(rt[{"l_last", il}].data() + std::size_t(t) * 8192), 8192 * 4);
                    f.read(reinterpret_cast<char*>(rt[{"mixer_out", il}].data() + std::size_t(t) * 2048), 2048 * 4);
                    f.read(reinterpret_cast<char*>(rt[{"ffn_out", il}].data() + std::size_t(t) * 2048), 2048 * 4);
                    f.read(reinterpret_cast<char*>(rt[{"a_attn", il}].data() + std::size_t(t) * 2048), 2048 * 4);
                    f.read(reinterpret_cast<char*>(rt[{"a_ffn", il}].data() + std::size_t(t) * 2048), 2048 * 4);
                    f.read(reinterpret_cast<char*>(rt[{"z_attn", il}].data() + std::size_t(t) * 272), 272 * 4);
                    f.read(reinterpret_cast<char*>(rt[{"z_ffn", il}].data() + std::size_t(t) * 272), 272 * 4);
                    f.read(reinterpret_cast<char*>(rt[{"xq_attn", il}].data() + std::size_t(t) * 4096), 4096 * 4);
                    f.read(reinterpret_cast<char*>(rt[{"xm_attn", il}].data() + std::size_t(t) * 1024), 1024 * 4);
                }
            if (!f) { std::fprintf(stderr, "taps-in: short file\n"); return 1; }
        }
        if (use_ref) {
            cpu::ref::RefOptions ro;
            auto ref = cpu::ref::RefModel::open(*file, ro, err);
            if (!ref) { std::fprintf(stderr, "ref: %s\n", err.c_str()); return 1; }
            cpu::ref::Hooks hooks;
            hooks.tensor = [&](const char* name, int il, int, int n, int width, const float* data) {
                const std::string nm = name;
                if (nm == "mixer_out" || nm == "ffn_out" || nm == "l_last" || nm == "result_norm" || nm == "inp_hc") {
                    auto& v = rt[{nm, il}];
                    v.insert(v.end(), data, data + static_cast<std::size_t>(n) * width);
                }
            };
            ref->set_hooks(hooks);
            std::vector<std::int32_t> pos(toks.size());
            for (std::size_t i = 0; i < toks.size(); ++i) pos[i] = static_cast<std::int32_t>(i);
            std::vector<std::uint8_t> want(toks.size(), 1);
            std::printf("running the CPU reference on %zu tokens...\n", toks.size());
            ref->eval(toks.data(), pos.data(), static_cast<int>(toks.size()), want.data(), &ref_logits);
        }
        auto eng = engine::Engine::open(*file, eo, err);
        if (!eng) { std::fprintf(stderr, "engine: %s\n", err.c_str()); return 1; }
        const auto& cfg = eng->config();
        if (eng->exec_mode() == engine::ExecMode::Persistent) {
            // The persistent kernel has no per-layer taps. For each layer L: reset, replay the prefix, then run the last
            // token up to layer L and compare H after that layer with the reference "l_last" tap.
            const int last = a.cmp_token >= 0 ? a.cmp_token : static_cast<int>(toks.size()) - 1;
            const bool a1h = a.cmp_tap == "h_a1";   // H written by A1 of layer il vs ops l_last of layer il - 1
            const bool zt = a.cmp_tap == "z_attn" || a.cmp_tap == "z_ffn";
            const bool half = a.cmp_tap != "l_last" && !a1h;
            const int width = zt ? 272 : half ? 2048 : 8192;
            std::vector<float> h(8192);
            std::printf("persistent: %s vs %s, token %d (prefix replayed per layer)\n  il  rel-rms   max|diff|  elements differing (of %d)\n", a.cmp_tap.c_str(),
                        use_ref ? "the CPU reference" : "the per-op taps", last, width);
            if (a.cmp_tap == "scale") {   // rms scales of the attention-half hc mix: persistent vs a host emulation of rmsnorm_rows on the per-op H
                std::printf("  il  stream  persistent scale  emulated(ops H) scale  bits equal\n");
                for (int il = 1; il < static_cast<int>(cfg.n_layer); ++il) {
                    eng->reset();
                    for (int i = 0; i < last; ++i) eng->eval(toks[i], i, nullptr, nullptr);
                    eng->eval_debug_layer(toks[last], last, il, h.data(), 300 + static_cast<int>(maavo_pk::K_A1A));
                    const float* H = rt[{"l_last", il - 1}].data() + std::size_t(last) * 8192;
                    for (int s2 = 0; s2 < 4; ++s2) {
                        float partf[256], partu[256];
                        for (int t2 = 0; t2 < 256; ++t2) {
                            float acc = 0.f, accu = 0.f;
                            for (int m2 = 0; m2 < 8; ++m2) { const float x = H[s2 * 2048 + t2 + 256 * m2]; acc = std::fmaf(x, x, acc); const volatile float pr = x * x; accu = accu + pr; }
                            partf[t2] = acc; partu[t2] = accu;
                        }
                        float emu[2];
                        for (int v2 = 0; v2 < 2; ++v2) {
                            float* part = v2 ? partu : partf;
                            float wsum[8];
                            for (int w2 = 0; w2 < 8; ++w2) {
                                float lane[32];
                                for (int l2 = 0; l2 < 32; ++l2) lane[l2] = part[w2 * 32 + l2];
                                for (int m2 = 16; m2 > 0; m2 >>= 1) { float nl[32]; for (int l2 = 0; l2 < 32; ++l2) nl[l2] = lane[l2] + lane[l2 ^ m2]; for (int l2 = 0; l2 < 32; ++l2) lane[l2] = nl[l2]; }
                                wsum[w2] = lane[0];
                            }
                            float tot = 0.f;
                            for (int w2 = 0; w2 < 8; ++w2) tot += wsum[w2];
                            emu[v2] = 1.0f / std::sqrt(tot / 2048.0f + 9.99999997e-07f);
                        }
                        std::printf("      unfused-emulation scale %.9g\n", emu[1]);
                        float part[256];
                        for (int t2 = 0; t2 < 256; ++t2) part[t2] = partf[t2];
                        float wsum[8];
                        for (int w2 = 0; w2 < 8; ++w2) {   // xor-butterfly over the 32 lanes of the wave, every lane ends with the total (lane 0 kept)
                            float lane[32];
                            for (int l2 = 0; l2 < 32; ++l2) lane[l2] = part[w2 * 32 + l2];
                            for (int m2 = 16; m2 > 0; m2 >>= 1) { float nl[32]; for (int l2 = 0; l2 < 32; ++l2) nl[l2] = lane[l2] + lane[l2 ^ m2]; for (int l2 = 0; l2 < 32; ++l2) lane[l2] = nl[l2]; }
                            wsum[w2] = lane[0];
                        }
                        float tot = 0.f;
                        for (int w2 = 0; w2 < 8; ++w2) tot += wsum[w2];
                        const float em = 1.0f / std::sqrt(tot / 2048.0f + 9.99999997e-07f);
                        std::uint32_t bp, be;
                        std::memcpy(&bp, &h[s2], 4); std::memcpy(&be, &em, 4);
                        std::printf(" %3d  %d  %.9g  %.9g  %s\n", il, s2, h[s2], em, bp == be ? "yes" : "NO");
                    }
                    if (il >= 4) break;
                }
                return 0;
            }
            if (a.cmp_tap == "xq_attn") {   // quantized hc input of the attention half: bytes of xq [2][8192] and xm [2][256] x 8 B
                std::printf("  il  differing xq bytes (of 16384)  differing xm bytes (of 4096)  first xq mismatch (term, element)\n");
                for (int il = 0; il < static_cast<int>(cfg.n_layer); ++il) {
                    eng->reset();
                    for (int i = 0; i < last; ++i) eng->eval(toks[i], i, nullptr, nullptr);
                    eng->eval_debug_layer(toks[last], last, il, h.data(), 200 + static_cast<int>(maavo_pk::K_A1A));
                    const auto* pq = reinterpret_cast<const unsigned char*>(h.data());
                    const auto* rq = reinterpret_cast<const unsigned char*>(rt[{"xq_attn", il}].data() + std::size_t(last) * 4096);
                    const auto* pm = reinterpret_cast<const unsigned char*>(h.data() + 4096);
                    const auto* rm = reinterpret_cast<const unsigned char*>(rt[{"xm_attn", il}].data() + std::size_t(last) * 1024);
                    int dq = 0, dm = 0, first = -1;
                    for (int i = 0; i < 16384; ++i) if (pq[i] != rq[i]) { ++dq; if (first < 0) first = i; }
                    for (int i = 0; i < 4096; ++i) dm += pm[i] != rm[i];
                    if (il == 2) {   // debug: list the differing meta fields of layer 2
                        for (int b = 0; b < 512; ++b) {
                            float dp, dr;
                            std::memcpy(&dp, pm + b * 8, 4); std::memcpy(&dr, rm + b * 8, 4);
                            int16_t sp0, sp1, sr0, sr1;
                            std::memcpy(&sp0, pm + b * 8 + 4, 2); std::memcpy(&sp1, pm + b * 8 + 6, 2);
                            std::memcpy(&sr0, rm + b * 8 + 4, 2); std::memcpy(&sr1, rm + b * 8 + 6, 2);
                            if (std::memcmp(pm + b * 8, rm + b * 8, 8) != 0)
                                std::printf("    meta %3d (term %d block %3d): d persistent %.9g ops %.9g  s0 %d/%d  s1 %d/%d\n", b, b / 256, b % 256, dp, dr, sp0, sr0, sp1, sr1);
                        }
                    }
                    std::printf(" %3d  %d  %d  %d\n", il, dq, dm, first);
                }
                return 0;
            }
            for (int il = 0; il < static_cast<int>(cfg.n_layer); ++il) {
                eng->reset();
                for (int i = 0; i < last; ++i) eng->eval(toks[i], i, nullptr, nullptr);
                int stop = -1;
                if (a1h) stop = static_cast<int>(maavo_pk::K_A1A);
                if (zt) stop = 100 + (a.cmp_tap == "z_attn" ? static_cast<int>(maavo_pk::K_A1A) : static_cast<int>(maavo_pk::K_A1F));
                if (half && !zt) stop = a.cmp_tap == "ffn_out" ? static_cast<int>(maavo_pk::K_DN) : a.cmp_tap == "a_attn" ? static_cast<int>(maavo_pk::K_A2A) : a.cmp_tap == "a_ffn" ? static_cast<int>(maavo_pk::K_A2F) : (cfg.is_recurrent(il) ? static_cast<int>(maavo_pk::K_G3) : static_cast<int>(maavo_pk::K_Q6));
                eng->eval_debug_layer(toks[last], last, il, h.data(), stop);
                auto it = rt.find({a1h ? std::string("l_last") : a.cmp_tap, a1h ? il - 1 : il});
                if (it == rt.end()) { std::printf(" %3d  (no reference tap)\n", il); continue; }
                const float* r = it->second.data() + static_cast<std::size_t>(last) * width;
                double d2 = 0, r2 = 0, mx = 0;
                int ndiff = 0;
                for (int i = 0; i < width; ++i) {
                    const double df = h[i] - r[i];
                    d2 += df * df; r2 += double(r[i]) * r[i];
                    mx = std::max(mx, std::fabs(df));
                    ndiff += h[i] != r[i];
                }
                std::printf(" %3d  %.6f  %.3e  %d  %s\n", il, std::sqrt(d2 / r2), mx, ndiff, cfg.is_recurrent(il) ? "GDN" : "QSA");
            }
            return 0;
        }
        // per tap: sum of squared diff and ref squared over tokens, reported per token index too for the first token that deviates
        struct Acc { double d2 = 0, r2 = 0; };
        std::map<std::pair<std::string, int>, std::vector<Acc>> acc;
        int cur = 0;
        std::map<std::pair<std::string, int>, std::vector<float>> tap_store;
        eng->set_debug_hook([&](const char* name, int il, const float* d, int n) {
            if (std::string(name) == "router_logits") {   // debug aid: routing margin 8th/9th expert (softmax probabilities)
                std::vector<std::pair<float, int>> v(n);
                float mx = d[0];
                for (int i = 0; i < n; ++i) mx = std::max(mx, d[i]);
                double sum = 0;
                for (int i = 0; i < n; ++i) sum += std::exp(double(d[i]) - mx);
                for (int i = 0; i < n; ++i) v[i] = {float(std::exp(double(d[i]) - mx) / sum), i};
                std::sort(v.begin(), v.end(), [](auto& x, auto& y) { return x.first > y.first; });
                const double gap = double(v[7].first - v[8].first) / v[7].first;
                if (gap < 2e-3) std::printf("  router near-tie: token %d layer %d  p8=%.9g (expert %d)  p9=%.9g (expert %d)  relative gap %.3e\n", cur, il, v[7].first, v[7].second, v[8].first, v[8].second, gap);
                return;
            }
            if (!a.taps_out.empty()) {
                const std::string nm = name;
                const int w = nm == "l_last" ? 8192 : (nm == "mixer_out" || nm == "ffn_out" || nm == "a_attn" || nm == "a_ffn") ? 2048 : (nm == "z_attn" || nm == "z_ffn") ? 272 : nm == "xq_attn" ? 4096 : nm == "xm_attn" ? 1024 : 0;
                if (w) {
                    auto& v = tap_store[{nm, il}];
                    v.resize(toks.size() * w);
                    std::copy(d, d + n, v.begin() + static_cast<std::size_t>(cur) * w);
                }
                return;
            }
            auto it = rt.find({name, il});
            if (it == rt.end()) return;
            const float* r = it->second.data() + static_cast<std::size_t>(cur) * n;
            Acc x;
            for (int i = 0; i < n; ++i) { const double df = d[i] - r[i]; x.d2 += df * df; x.r2 += double(r[i]) * r[i]; }
            auto& v = acc[{name, il}];
            v.resize(toks.size());
            v[cur] = x;
        });
        std::vector<float> g_logits(cfg.n_vocab);
        std::vector<std::int32_t> gpu_arg(toks.size(), -1);
        for (std::size_t i = 0; i < toks.size(); ++i) {
            cur = static_cast<int>(i);
            eng->eval(toks[i], static_cast<int>(i), g_logits.data(), nullptr);
            if (!use_ref) continue;
            double kl_num = 0, d2 = 0, r2 = 0;
            const float* rl = ref_logits.data() + i * cfg.n_vocab;
            int ia = 0, ib = 0;
            for (std::uint32_t k = 0; k < cfg.n_vocab; ++k) {
                const double df = g_logits[k] - rl[k]; d2 += df * df; r2 += double(rl[k]) * rl[k];
                if (g_logits[k] > g_logits[ia]) ia = static_cast<int>(k);
                if (rl[k] > rl[ib]) ib = static_cast<int>(k);
            }
            (void)kl_num;
            std::printf("token %3zu logits rel-rms %.4f  argmax gpu %d ref %d %s\n", i, std::sqrt(d2 / r2), ia, ib, ia == ib ? "" : "<-- differs");
        }
        if (!a.taps_out.empty()) {
            std::ofstream f(a.taps_out, std::ios::binary);
            const std::int32_t nt = static_cast<std::int32_t>(toks.size()), nl = static_cast<std::int32_t>(cfg.n_layer);
            f.write(reinterpret_cast<const char*>(&nt), 4);
            f.write(reinterpret_cast<const char*>(&nl), 4);
            for (int t = 0; t < nt; ++t)
                for (int il = 0; il < nl; ++il) {
                    f.write(reinterpret_cast<const char*>(tap_store[{"l_last", il}].data() + std::size_t(t) * 8192), 8192 * 4);
                    f.write(reinterpret_cast<const char*>(tap_store[{"mixer_out", il}].data() + std::size_t(t) * 2048), 2048 * 4);
                    f.write(reinterpret_cast<const char*>(tap_store[{"ffn_out", il}].data() + std::size_t(t) * 2048), 2048 * 4);
                    f.write(reinterpret_cast<const char*>(tap_store[{"a_attn", il}].data() + std::size_t(t) * 2048), 2048 * 4);
                    f.write(reinterpret_cast<const char*>(tap_store[{"a_ffn", il}].data() + std::size_t(t) * 2048), 2048 * 4);
                    f.write(reinterpret_cast<const char*>(tap_store[{"z_attn", il}].data() + std::size_t(t) * 272), 272 * 4);
                    f.write(reinterpret_cast<const char*>(tap_store[{"z_ffn", il}].data() + std::size_t(t) * 272), 272 * 4);
                    f.write(reinterpret_cast<const char*>(tap_store[{"xq_attn", il}].data() + std::size_t(t) * 4096), 4096 * 4);
                    f.write(reinterpret_cast<const char*>(tap_store[{"xm_attn", il}].data() + std::size_t(t) * 1024), 1024 * 4);
                }
            std::printf("wrote %s (%d tokens, %d layers)\n", a.taps_out.c_str(), nt, nl);
            return 0;
        }
        std::printf("\nper-tap relative rms difference (sqrt(sum diff^2 / sum ref^2) over all tokens):\n  il   mixer_out    ffn_out     l_last\n");
        for (int il = 0; il < static_cast<int>(cfg.n_layer); ++il) {
            auto rel = [&](const char* nm) {
                auto it = acc.find({nm, il});
                if (it == acc.end()) return -1.0;
                double d = 0, r = 0;
                for (auto& x : it->second) { d += x.d2; r += x.r2; }
                return std::sqrt(d / r);
            };
            auto rel_last = [&](const char* nm) {
                auto it = acc.find({nm, il});
                if (it == acc.end() || it->second.empty()) return -1.0;
                const auto& x = it->second.back();
                return std::sqrt(x.d2 / x.r2);
            };
            std::printf(" %3d  %10.5f %10.5f %10.5f  l_last at the last token %10.6f  %s\n", il, rel("mixer_out"), rel("ffn_out"), rel("l_last"), rel_last("l_last"),
                        cfg.is_recurrent(il) ? "GDN" : "QSA");
        }
        // per-token detail for the layers where the aggregate jumps (debug aid)
        for (int il : {5, 6, 20, 30}) {
            std::printf("per-token rel-rms, layer %d (mixer_out, ffn_out):\n", il);
            for (std::size_t i = 0; i < toks.size(); ++i) {
                auto g = [&](const char* nm) {
                    auto it = acc.find({nm, il});
                    if (it == acc.end() || it->second.size() <= i || it->second[i].r2 == 0) return -1.0;
                    return std::sqrt(it->second[i].d2 / it->second[i].r2);
                };
                if (g("ffn_out") > 5e-3 || g("mixer_out") > 5e-3) std::printf("  token %2zu  %.5f  %.5f\n", i, g("mixer_out"), g("ffn_out"));
            }
        }
        return 0;
    }

    // ---- MTP study mode (M5.2): teacher-forced acceptance of the GPU draft, the counterpart of the M5.1 CPU study --------------------------
    if (!a.study.empty()) {
        std::ifstream f(a.study, std::ios::binary);
        std::vector<std::int32_t> ids;
        if (f) { f.seekg(0, std::ios::end); const std::size_t nb = static_cast<std::size_t>(f.tellg()); f.seekg(0); ids.resize(nb / 4); f.read(reinterpret_cast<char*>(ids.data()), ids.size() * 4); }
        if (ids.size() < 16) { std::fprintf(stderr, "cannot read token file %s\n", a.study.c_str()); return 1; }
        eo.exec = engine::ExecMode::Window;
        eo.mtp = true;
        eo.mtp_vocab = a.mtp_vocab; eo.mtp_request_rows = a.mtp_request_rows; eo.mtp_quant_emb = a.mtp_quant_emb;
        eo.mtp_vocab_list = a.mtp_list; eo.mtp_file = a.mtp_file;
        eo.max_ctx = std::max<int>(eo.max_ctx, static_cast<int>(ids.size()) + 8);
        auto eng = engine::Engine::open(*file, eo, err);
        if (!eng) { std::fprintf(stderr, "engine: %s\n", err.c_str()); return 1; }
        eng->reset();
        const int n = static_cast<int>(ids.size());
        long cnt[4] = {}, scored = 0, trunk_agree = 0, trunk_n = 0;
        double draft_ms = 0;
        for (int p = 0; p < n; ++p) {
            const bool score = p >= a.study_from && p + 4 < n;   // M5.1 scores a position when four drafts fit in the sequence
            const int hs = -1;
            std::int32_t d[4] = {};
            eng->mtp_draft(p, &ids[p], &hs, 1, score ? 3 : 0, d);
            if (score) {
                int L = 0;
                while (L < 3 && d[L] == ids[p + 1 + L]) ++L;
                ++cnt[L];
                ++scored;
                draft_ms += eng->stats().mtp_ms_last;
            }
            std::int32_t am = -1;
            eng->eval_window(&ids[p], 1, p, &am, nullptr);
            if (p + 1 < n && p >= a.study_from) { ++trunk_n; if (am == ids[p + 1]) ++trunk_agree; }
            eng->mtp_keep_hidden(0);
        }
        std::printf("MTP study (GPU, head rows %d): %ld scored positions from position %d of %d; accepted-prefix length L (of 3 drafts): L=0 %ld  L=1 %ld  L=2 %ld  L=3 %ld\n", eng->mtp_head_rows(), scored,
                    a.study_from, n, cnt[0], cnt[1], cnt[2], cnt[3]);
        double e = 1;
        for (int k = 1; k <= 3; ++k) {
            double acc = 0;
            for (int l = 0; l <= 3; ++l) acc += std::min(l, k) * double(cnt[l]);
            e = 1 + acc / scored;
            std::printf("  k=%d: E[accepted+1] = %.3f\n", k, e);
        }
        std::printf("  GPU trunk argmax equals the sequence's next token at %ld of %ld positions; draft call (ncatch 1, 3 drafts) %.3f ms mean\n", trunk_agree, trunk_n, draft_ms / scored);
        return 0;
    }

    // ---- generation ------------------------------------------------------------------------------
    std::vector<std::int32_t> prompt_ids;
    std::string prompt_text;
    if (!a.tokens.empty()) {
        if (!read_tokens(a.tokens, prompt_ids, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    } else if (a.raw) {
        prompt_text = a.prompt;
        prompt_ids = tk->encode(prompt_text, true, false);
    } else {
        tok::ChatRequest req;
        tok::ChatMessage m;
        m.role = "user";
        m.content = a.prompt;
        req.messages.push_back(m);
        req.add_generation_prompt = true;
        if (a.no_think) req.enable_thinking = tok::Tri::False;
        if (!qwen4::render_chat(req, prompt_text, err)) { std::fprintf(stderr, "chat template: %s\n", err.c_str()); return 1; }
        prompt_ids = tk->encode(prompt_text, true, false);
    }
    eo.max_ctx = std::max<int>(eo.max_ctx, static_cast<int>(prompt_ids.size()) + a.n + 8);
    if (!a.spec.empty()) {
        eo.mtp = true;
        eo.mtp_vocab = a.mtp_vocab; eo.mtp_request_rows = a.mtp_request_rows; eo.mtp_quant_emb = a.mtp_quant_emb;
        eo.mtp_vocab_list = a.mtp_list; eo.mtp_file = a.mtp_file;
    }
    auto eng = engine::Engine::open(*file, eo, err);
    if (!eng) { std::fprintf(stderr, "engine: %s\n", err.c_str()); return 1; }
    if (!a.quiet) std::fprintf(stderr, "prompt: %zu tokens\n", prompt_ids.size());

    // ---- M6.2: teacher-forced vs batched prefill of the prompt: final state per layer, logits, then greedy tokens from both states with the top-2 logit gaps ----------------------
    if (a.cmp_state) {
        if (!eng->prefill_available()) { std::fprintf(stderr, "--cmp-state needs --prefill batched\n"); return 2; }
        const int N = static_cast<int>(prompt_ids.size());
        const std::size_t V = eng->config().n_vocab;
        auto top2 = [&](const std::vector<float>& l, std::int32_t& arg, float& gap) {
            int i1 = 0;
            for (std::size_t i = 1; i < V; ++i) if (l[i] > l[i1]) i1 = static_cast<int>(i);
            int i2 = i1 == 0 ? 1 : 0;
            for (std::size_t i = 0; i < V; ++i) if (static_cast<int>(i) != i1 && l[i] > l[i2]) i2 = static_cast<int>(i);
            arg = i1;
            gap = l[i1] - l[i2];
        };
        struct Run { std::vector<std::int32_t> tok; std::vector<float> gap; std::vector<engine::Engine::StateTensor> st; std::vector<float> last_logits; };
        auto cont = [&](Run& r, std::vector<float>& lg) {
            std::int32_t t = 0;
            float gp = 0;
            top2(lg, t, gp);
            for (int i = 0; i < a.n; ++i) {
                r.tok.push_back(t);
                r.gap.push_back(gp);
                if (tk->is_eog(t)) break;
                eng->eval(t, N + i, lg.data(), nullptr);
                top2(lg, t, gp);
            }
        };
        Run rt, rb;
        std::vector<float> lg(V);
        eng->reset();
        for (int i = 0; i < N; ++i) eng->eval(prompt_ids[i], i, i + 1 == N ? lg.data() : nullptr, nullptr);
        rt.st = eng->state_snapshot();
        rt.last_logits = lg;
        cont(rt, lg);
        eng->reset();
        engine::Engine::PrefillLogits want;
        want.lo = N - 1;
        want.hi = N;
        want.fn = [&](int, const float* l) { std::memcpy(lg.data(), l, sizeof(float) * V); };
        eng->prefill(prompt_ids.data(), N, nullptr, &want);
        rb.st = eng->state_snapshot();
        rb.last_logits = lg;
        cont(rb, lg);
        std::printf("final state after %d prompt tokens, batched vs teacher-forced (relative L2 error per layer; rows: GDN state S, conv state, then K, V, indexer raw keys, pooled keys)\n", N);
        for (std::size_t k = 0; k < rt.st.size() && k < rb.st.size(); ++k) {
            const auto& x = rt.st[k];
            const auto& y = rb.st[k];
            if (x.data.size() != y.data.size()) { std::printf("  %s layer %d: size mismatch\n", x.name.c_str(), x.layer); continue; }
            double d2 = 0, r2 = 0;
            for (std::size_t i = 0; i < x.data.size(); ++i) { const double d = double(x.data[i]) - y.data[i]; d2 += d * d; r2 += double(x.data[i]) * x.data[i]; }
            std::printf("  %-8s layer %2d: rel L2 %.3e  (|ref| rms %.3e, %zu values)\n", x.name.c_str(), x.layer, std::sqrt(d2 / (r2 + 1e-30)), std::sqrt(r2 / x.data.size()), x.data.size());
        }
        double d2 = 0, r2 = 0;
        for (std::size_t i = 0; i < V; ++i) { const double d = double(rt.last_logits[i]) - rb.last_logits[i]; d2 += d * d; r2 += double(rt.last_logits[i]) * rt.last_logits[i]; }
        std::printf("logits of the last prompt position: rel L2 %.3e\n", std::sqrt(d2 / r2));
        int first = -1;
        const std::size_t m = std::min(rt.tok.size(), rb.tok.size());
        for (std::size_t i = 0; i < m; ++i) if (rt.tok[i] != rb.tok[i]) { first = static_cast<int>(i); break; }
        if (first < 0 && rt.tok.size() != rb.tok.size()) first = static_cast<int>(m);
        std::printf("greedy: %zu tokens teacher, %zu batched, ", rt.tok.size(), rb.tok.size());
        if (first < 0) std::printf("identical\n");
        else {
            std::printf("first difference at generated token %d: teacher %d (top-1 minus top-2 logit %.4f), batched %d (%.4f)\n", first, first < static_cast<int>(rt.tok.size()) ? rt.tok[first] : -1,
                        first < static_cast<int>(rt.gap.size()) ? rt.gap[first] : -1.f, first < static_cast<int>(rb.tok.size()) ? rb.tok[first] : -1, first < static_cast<int>(rb.gap.size()) ? rb.gap[first] : -1.f);
        }
        float mn = 1e30f;
        for (float g : rt.gap) mn = std::min(mn, g);
        std::printf("smallest top-1 minus top-2 logit gap over the teacher-forced continuation: %.4f\n", mn);
        return 0;
    }

    if (!a.spec.empty()) {
        if (eng->exec_mode() != engine::ExecMode::Window) { std::fprintf(stderr, "--spec needs --exec window\n"); return 2; }
        auto eog = [&](std::int32_t t) { return tk->is_eog(t); };
        std::printf("MTP draft head: %d rows, MTP VRAM %.1f MiB\n", eng->mtp_head_rows(), eng->stats().vram_mtp_bytes / 1048576.0);
        sampling::Params sp;
        sp.temperature = a.temp; sp.top_p = a.top_p; sp.top_k = a.top_k; sp.min_p = a.min_p; sp.presence_penalty = a.presence;
        sp.frequency_penalty = a.frequency; sp.repeat_penalty = a.repeat; sp.penalty_last_n = a.repeat_last_n;
        if (sp.needs_sampler()) {
            // M5.3: sampled decoding. Run r (0 = warm-up) uses seed a.seed + r in both modes; the outputs differ by design (exactness is a distribution
            // property, tested in tests/test_gpu_spec_sampling.cpp), so only speed and acceptance are measured.
            auto medv = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[v.size() / 2]; };
            std::printf("sampling: temperature %g top_p %g top_k %d min_p %g presence %g frequency %g repeat %g (last %d) seed %llu\n", sp.temperature, sp.top_p, sp.top_k, sp.min_p, sp.presence_penalty,
                        sp.frequency_penalty, sp.repeat_penalty, sp.penalty_last_n, a.seed);
            std::stringstream lst(std::string("plain,") + a.spec);
            std::string item;
            double plain_med = 0;
            while (std::getline(lst, item, ',')) {
                engine::SpecConfig sc;
                const bool is_plain = item == "plain";
                if (item[0] == 'a') parse_adaptive_item(item, sc);
                else if (!is_plain) sc.k = std::atoi(item.c_str());
                std::vector<double> tps;
                engine::SpecStats st_all;
                long n_tok = 0;
                for (int r = 0; r < a.runs + 1; ++r) {
                    engine::GenParams gp;
                    gp.max_new = a.n;
                    gp.sampling = sp;
                    gp.seed = a.seed + static_cast<unsigned long long>(r);
                    engine::SpecStats one;
                    const engine::GenOutcome oc = engine::generate(*eng, prompt_ids, gp, eog, is_plain ? nullptr : &sc, &one, {}, nullptr);
                    if (r == 0) { if (eng->has_expert_cache()) { eng->cache_sync(); eng->cache_reset_stats(); } continue; }
                    tps.push_back((oc.n_generated > 1 ? oc.n_generated - 1 : 0) / oc.decode_s);
                    n_tok += oc.n_generated;
                    st_all.rounds += one.rounds; st_all.committed += one.committed; st_all.sample_ms += one.sample_ms;
                    st_all.draft_ms += one.draft_ms; st_all.verify_ms += one.verify_ms; st_all.rollback_ms += one.rollback_ms;
                    for (int j = 0; j < 4; ++j) { st_all.reached[j] += one.reached[j]; st_all.accepted[j] += one.accepted[j]; st_all.rounds_k[j] += one.rounds_k[j]; }
                }
                const double med_tps = medv(tps);
                if (is_plain) plain_med = med_tps;
                std::printf("%-5s: decode tok/s median %.2f (min %.2f max %.2f over %zu runs), %ld tokens generated in the timed runs", is_plain ? "plain" : item.c_str(), med_tps,
                            *std::min_element(tps.begin(), tps.end()), *std::max_element(tps.begin(), tps.end()), tps.size(), n_tok);
                if (!is_plain) {
                    long acc = 0, reach = 0;
                    for (int j = 1; j <= 3; ++j) { acc += st_all.accepted[j]; reach += st_all.reached[j]; }
                    std::printf(", speed-up %.3f; rounds %ld, tokens/round %.3f, draft %.3f ms + verify %.3f ms (of which sampler %.3f ms) + rollback %.3f ms per round\n", plain_med > 0 ? med_tps / plain_med : 0.0,
                                st_all.rounds, st_all.rounds ? double(st_all.committed) / st_all.rounds : 0.0, st_all.rounds ? st_all.draft_ms / st_all.rounds : 0.0,
                                st_all.rounds ? st_all.verify_ms / st_all.rounds : 0.0, st_all.rounds ? st_all.sample_ms / st_all.rounds : 0.0, st_all.rounds ? st_all.rollback_ms / st_all.rounds : 0.0);
                    std::printf("        acceptance of draft position j given 1..j-1 accepted:");
                    for (int j = 1; j <= 3; ++j) std::printf("  j=%d %ld/%ld", j, st_all.accepted[j], st_all.reached[j]);
                    std::printf("   all positions %ld/%ld = %.4f   rounds per k: k1 %ld k2 %ld k3 %ld\n", acc, reach, reach ? double(acc) / reach : 0.0, st_all.rounds_k[1], st_all.rounds_k[2], st_all.rounds_k[3]);
                } else std::printf("\n");
                print_cache_stats(*eng, (std::string(is_plain ? "plain" : "spec ") + (is_plain ? "" : item) + ", timed runs").c_str());
            }
            return 0;
        }
        std::vector<std::int32_t> ref;
        std::vector<double> plain_tps;
        for (int r = 0; r < a.runs + 1; ++r) {
            double ds = 0;
            ref = engine::generate_plain(*eng, prompt_ids, a.n, eog, &ds);
            if (r > 0) plain_tps.push_back((ref.size() > 1 ? ref.size() - 1 : 0) / ds);   // run 0 is the warm-up
            if (r == 0 && eng->has_expert_cache()) { eng->cache_sync(); eng->cache_reset_stats(); }   // counters cover the timed runs only
        }
        print_cache_stats(*eng, "plain, timed runs");
        auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[v.size() / 2]; };
        std::printf("plain  : %zu tokens, decode tok/s median %.2f over %zu runs (min %.2f max %.2f)\n", ref.size(), med(plain_tps), plain_tps.size(),
                    *std::min_element(plain_tps.begin(), plain_tps.end()), *std::max_element(plain_tps.begin(), plain_tps.end()));
        int bad = 0;
        std::stringstream lst(a.spec);
        std::string item;
        while (std::getline(lst, item, ',')) {
            engine::SpecConfig sc;
            if (item[0] == 'a') parse_adaptive_item(item, sc);
            else sc.k = std::atoi(item.c_str());
            std::vector<double> tps;
            engine::SpecStats st, st_all;
            for (int r = 0; r < a.runs + 1; ++r) {
                engine::SpecStats one;
                double ds = 0;
                const std::vector<std::int32_t> out = engine::generate_spec(*eng, prompt_ids, a.n, eog, sc, one, &ds);
                if (out != ref) {
                    ++bad;
                    std::size_t i = 0;
                    while (i < out.size() && i < ref.size() && out[i] == ref[i]) ++i;
                    std::printf("spec %s: MISMATCH run %d: first difference at generated token %zu (spec %d, plain %d), lengths %zu vs %zu\n", item.c_str(), r, i, i < out.size() ? out[i] : -1, i < ref.size() ? ref[i] : -1, out.size(), ref.size());
                }
                if (r == 0) { if (eng->has_expert_cache()) { eng->cache_sync(); eng->cache_reset_stats(); } continue; }
                st_all.round_ms.insert(st_all.round_ms.end(), one.round_ms.begin(), one.round_ms.end());
                tps.push_back((out.size() > 1 ? out.size() - 1 : 0) / ds);
                st_all.rounds += one.rounds; st_all.committed += one.committed;
                for (int j = 0; j < 4; ++j) { st_all.reached[j] += one.reached[j]; st_all.accepted[j] += one.accepted[j]; st_all.rounds_k[j] += one.rounds_k[j]; }
                st_all.draft_ms += one.draft_ms; st_all.verify_ms += one.verify_ms; st_all.rollback_ms += one.rollback_ms;
                for (const auto& kv : one.draft_by_shape) { auto& d = st_all.draft_by_shape[kv.first]; d.first += kv.second.first; d.second += kv.second.second; }
                for (const auto& kv : one.verify_by_n) { auto& d = st_all.verify_by_n[kv.first]; d.first += kv.second.first; d.second += kv.second.second; }
            }
            std::printf("spec %-2s: decode tok/s median %.2f (min %.2f max %.2f over %zu runs), speed-up %.3f; rounds %ld, tokens/round %.3f (+1 prefill token per run), draft %.3f ms + verify %.3f ms + rollback %.3f ms per round\n",
                        item.c_str(), med(tps), *std::min_element(tps.begin(), tps.end()), *std::max_element(tps.begin(), tps.end()), tps.size(), med(tps) / med(plain_tps), st_all.rounds,
                        st_all.rounds ? double(st_all.committed) / st_all.rounds : 0.0, st_all.rounds ? st_all.draft_ms / st_all.rounds : 0.0, st_all.rounds ? st_all.verify_ms / st_all.rounds : 0.0,
                        st_all.rounds ? st_all.rollback_ms / st_all.rounds : 0.0);
            std::printf("        acceptance of draft position j given 1..j-1 accepted:");
            for (int j = 1; j <= 3; ++j) std::printf("  j=%d %ld/%ld", j, st_all.accepted[j], st_all.reached[j]);
            std::printf("   rounds per k: k1 %ld k2 %ld k3 %ld\n", st_all.rounds_k[1], st_all.rounds_k[2], st_all.rounds_k[3]);
            for (const auto& kv : st_all.draft_by_shape) std::printf("        draft ncatch=%d nd=%d: %.3f ms mean over %ld calls\n", kv.first.first, kv.first.second, kv.second.first / kv.second.second, kv.second.second);
            for (const auto& kv : st_all.verify_by_n) std::printf("        verify N=%d: %.3f ms mean over %ld passes\n", kv.first, kv.second.first / kv.second.second, kv.second.second);
            if (!st_all.round_ms.empty()) {
                std::vector<float> v = st_all.round_ms;
                std::sort(v.begin(), v.end());
                auto pc = [&](double q) { return v[std::min(v.size() - 1, static_cast<std::size_t>(v.size() * q))]; };
                std::printf("        round latency (draft + verify + rollback, %zu rounds): min %.3f  p50 %.3f  p90 %.3f  p99 %.3f  p99.9 %.3f  max %.3f ms\n", v.size(), v.front(), pc(0.5), pc(0.9), pc(0.99), pc(0.999), v.back());
            }
            print_cache_stats(*eng, (std::string("spec ") + item + ", timed runs").c_str());
        }
        if (a.prof) {
            // draft kernel profile: repeat one MTP call (1 catch-up token, 3 drafts) at the end of the prompt; positions >= pos0 are recomputed, so this is repeatable
            engine::SpecStats dummy;
            engine::SpecConfig sc;
            sc.k = 3;
            std::vector<std::int32_t> tmp = engine::generate_spec(*eng, prompt_ids, 8, eog, sc, dummy);
            const int P = eng->mtp_past();
            const std::int32_t ct = tmp.empty() ? prompt_ids.back() : tmp.back();
            std::map<int, std::pair<double, int>> agg;
            double total_ms = 0;
            int calls = 0, steps = 0;
            unsigned bars = 0;
            for (int it = 0; it < 40; ++it) {
                std::int32_t d[4];
                const int hs = -1;
                eng->mtp_draft(P - 1, &ct, &hs, 1, 3, d);
                if (it < 4) continue;   // warm-up
                total_ms += eng->stats().mtp_ms_last;
                steps = eng->stats().mtp_steps_last;
                bars = eng->stats().mtp_barriers_last;
                ++calls;
                std::map<int, int> occ;
                for (const auto& pr : eng->stats().mtp_phase_us_last) { auto& g = agg[pr.first]; g.first += pr.second; g.second += 1; }
            }
            std::printf("MTP draft kernel profile (ncatch=1, nd=3: %d steps, %u barriers per call, host wall %.3f ms per call, mean of %d calls); per phase: us per call, count per call, us each\n", steps, bars, total_ms / calls, calls);
            double sum = 0;
            for (const auto& kv : agg) {
                std::printf("  %-40s %9.1f %7.2f %8.2f\n", maavo_pk::phase_name_m(kv.first), kv.second.first / calls, double(kv.second.second) / calls, kv.second.first / kv.second.second);
                sum += kv.second.first / calls;
            }
            std::printf("  total phase time %.1f us per call\n", sum);
        }
        std::printf("exactness: %s\n", bad == 0 ? "all speculative outputs equal the plain greedy output" : "MISMATCH (see above)");
        return bad == 0 ? 0 : 3;
    }
    std::int32_t next = -1;
    const double tp0 = now_s();
    std::uint64_t launches = 0;
    if (batched) {
        eng->prefill(prompt_ids.data(), static_cast<int>(prompt_ids.size()), &next);
    } else {
        for (std::size_t i = 0; i < prompt_ids.size(); ++i) {
            const bool last = i + 1 == prompt_ids.size();
            eng->eval(prompt_ids[i], static_cast<int>(i), nullptr, last ? &next : nullptr);
            launches = eng->stats().launches_last_eval;
        }
    }
    const double t_prefill = now_s() - tp0;
    std::vector<std::int32_t> gen;
    const double td0 = now_s();
    std::vector<double> tok_ms;
    int pos = static_cast<int>(prompt_ids.size());
    std::string text;
    const bool wmode = eng->exec_mode() == engine::ExecMode::Window;
    std::map<int, double> phase_sum, phase_cnt, phase_wait;
    int prof_tokens = 0;
    unsigned prof_barriers = 0;
    // per-workgroup timeline aggregates per phase kind (all decode tokens): mean own-work time, max own-work time, imbalance (last arrival minus mean arrival),
    // barrier latency (release seen minus last arrival, mean over workgroups), release spread (last minus first workgroup released)
    struct WgAgg { double work_mean = 0, work_max = 0, lag = 0, lat = 0, spread = 0, n = 0; };
    std::map<int, WgAgg> wg_agg;
    // accumulates the per-workgroup timeline of the last evaluation (window kernel) into agg (M3.6: also used by the --bench-window replay profile)
    auto wg_accumulate = [&](const engine::EngineStats& st, std::map<int, WgAgg>& agg, int mk0, int mk3) {
        if (st.wg_timeline_us.empty()) return;
        std::vector<int> kinds;
        for (const auto& pr : st.phase_us_last_eval)
            if (pr.first < mk0 && pr.first != mk3) kinds.push_back(pr.first);
        const int nw = st.wg_timeline_wgs;
        const std::size_t nb = std::min<std::size_t>(kinds.size(), st.wg_timeline_us.size() / (2 * nw));
        auto T = [&](std::size_t b, int w, int k) { return st.wg_timeline_us[(b * nw + w) * 2 + k]; };
        for (std::size_t b = 0; b < nb; ++b) {
            double mean_end = 0, max_end = -1e30, wmean = 0, wmax = 0, lat = 0, rmin = 1e30, rmax = -1e30;
            for (int w = 0; w < nw; ++w) {
                const double e = T(b, w, 0), r = T(b, w, 1);
                const double st0 = b == 0 ? 0.0 : T(b - 1, w, 1);
                mean_end += e / nw;
                max_end = std::max(max_end, e);
                wmean += (e - st0) / nw;
                wmax = std::max(wmax, e - st0);
                rmin = std::min(rmin, r);
                rmax = std::max(rmax, r);
            }
            for (int w = 0; w < nw; ++w) lat += (T(b, w, 1) - max_end) / nw;
            WgAgg& a = agg[kinds[b]];
            a.work_mean += wmean; a.work_max += wmax; a.lag += max_end - mean_end; a.lat += lat; a.spread += rmax - rmin; a.n += 1;
        }
    };
    double prof_span = 0;
    for (int i = 0; i < a.n; ++i) {
        if (tk->is_eog(next)) break;
        gen.push_back(next);
        const std::string piece = tk->decode(&next, 1, true);
        text += piece;
        if (!a.quiet) { std::fputs(piece.c_str(), stdout); std::fflush(stdout); }
        if (i + 1 == a.n) break;
        const double te0 = now_s();
        eng->eval(next, pos++, nullptr, &next);
        tok_ms.push_back((now_s() - te0) * 1e3);
        launches = eng->stats().launches_last_eval;
        if (a.prof && (eng->exec_mode() == engine::ExecMode::Persistent || eng->exec_mode() == engine::ExecMode::Window)) {
            const auto& st = eng->stats();
            const int mk0 = wmode ? static_cast<int>(maavo_pk::W_MARK0) : static_cast<int>(maavo_pk::K_MARK0);
            const int mk3 = wmode ? static_cast<int>(maavo_pk::W_MARK3) : static_cast<int>(maavo_pk::K_MARK3);
            // entries: [K_MARKn ...] kind. A K_MARK3 entry is "WG 0 finished its work"; the kind entry after it is the barrier wait.
            double held = 0;
            for (const auto& pr : st.phase_us_last_eval) {
                prof_span += pr.second;
                if (pr.first == mk3) { held = pr.second; continue; }
                if (pr.first >= mk0) { phase_sum[pr.first] += pr.second; phase_cnt[pr.first] += 1; continue; }
                phase_sum[pr.first] += pr.second + held;   // total of the phase = work + barrier wait (+ marks inside it)
                phase_wait[pr.first] += pr.second;
                phase_cnt[pr.first] += 1;
                held = 0;
            }
            if (!st.wg_timeline_us.empty()) {
                std::vector<int> kinds;
                for (const auto& pr : st.phase_us_last_eval)
                    if (pr.first < mk0 && pr.first != mk3) kinds.push_back(pr.first);
                const int nw = st.wg_timeline_wgs;
                const std::size_t nb = std::min<std::size_t>(kinds.size(), st.wg_timeline_us.size() / (2 * nw));
                auto T = [&](std::size_t b, int w, int k) { return st.wg_timeline_us[(b * nw + w) * 2 + k]; };
                for (std::size_t b = 0; b < nb; ++b) {
                    double mean_end = 0, max_end = -1e30, wmean = 0, wmax = 0, lat = 0, rmin = 1e30, rmax = -1e30;
                    for (int w = 0; w < nw; ++w) {
                        const double e = T(b, w, 0), r = T(b, w, 1);
                        const double st0 = b == 0 ? 0.0 : T(b - 1, w, 1);
                        mean_end += e / nw;
                        max_end = std::max(max_end, e);
                        wmean += (e - st0) / nw;
                        wmax = std::max(wmax, e - st0);
                        rmin = std::min(rmin, r);
                        rmax = std::max(rmax, r);
                    }
                    for (int w = 0; w < nw; ++w) lat += (T(b, w, 1) - max_end) / nw;
                    WgAgg& a = wg_agg[kinds[b]];
                    a.work_mean += wmean; a.work_max += wmax; a.lag += max_end - mean_end; a.lat += lat; a.spread += rmax - rmin; a.n += 1;
                }
            }
            prof_tokens += 1;
            prof_barriers = st.barriers_last_eval;
        }
    }
    const double t_dec = now_s() - td0;
    const int n_dec = std::max<int>(0, static_cast<int>(gen.size()) - 1);   // the first generated token comes from the prefill
    std::printf("\n---\n");
    if (a.ids) {
        std::printf("prompt ids:");
        for (std::int32_t t : prompt_ids) std::printf(" %d", t);
        std::printf("\nids:");
        for (std::int32_t t : gen) std::printf(" %d", t);
        std::printf("\n");
    }
    std::printf("prefill (%s): %zu tokens in %.2f s = %.2f tok/s\n", batched ? "batched, Engine::prefill" : "teacher-forced, 1 token at a time", prompt_ids.size(), t_prefill,
                prompt_ids.size() / t_prefill);
    if (batched) print_prefill_info(*eng);
    std::printf("decode: %d tokens in %.2f s = %.2f tok/s   (%s experts, %llu kernel launches per token)\n", n_dec, t_dec, n_dec / t_dec,
                eng->expert_mode() == engine::ExpertMode::Vram ? "VRAM" : eng->expert_mode() == engine::ExpertMode::Cache ? "cache" : "host-pinned", static_cast<unsigned long long>(launches));
    print_cache_stats(*eng, "generation");
    if (!tok_ms.empty()) {
        std::vector<double> v = tok_ms;
        std::sort(v.begin(), v.end());
        std::printf("per-token decode latency (host wall around eval, %zu tokens): min %.3f  median %.3f  p99 %.3f  max %.3f ms\n", v.size(), v.front(), v[v.size() / 2],
                    v[std::min(v.size() - 1, static_cast<std::size_t>(v.size() * 0.99))], v.back());
    }
    if (prof_tokens > 0) {
        std::printf("persistent phase profile (mean over %d decode tokens; barriers per token %u; phase time = wall time between consecutive barriers seen by WG0):\n", prof_tokens, prof_barriers);
        std::printf("  %-34s %9s %9s %9s %9s\n", "phase", "us/token", "count/tok", "us/each", "wait/each");
        for (const auto& kv : phase_sum)
            std::printf("  %-34s %9.1f %9.2f %9.2f %9.2f\n", (wmode ? maavo_pk::phase_name_w(kv.first) : maavo_pk::phase_name(kv.first)), kv.second / prof_tokens, phase_cnt[kv.first] / prof_tokens, kv.second / phase_cnt[kv.first], phase_wait[kv.first] / phase_cnt[kv.first]);
        std::printf("  total phase time %.1f us/token (sum of the phases above)\n", prof_span / prof_tokens);
        if (!wg_agg.empty()) {
            std::printf("per-workgroup timeline (mean per occurrence, us): work = a workgroup's own work between two barriers (mean / slowest), lag = last arrival - mean arrival, barrier = release seen - last arrival, spread = release skew\n");
            std::printf("  %-34s %9s %9s %9s %9s %9s %9s %9s\n", "phase", "us/token", "work mean", "work max", "lag", "barrier", "spread", "count");
            for (const auto& kv : wg_agg) {
                const WgAgg& a = kv.second;
                std::printf("  %-34s %9.1f %9.2f %9.2f %9.2f %9.2f %9.2f %9.2f\n", (wmode ? maavo_pk::phase_name_w(kv.first) : maavo_pk::phase_name(kv.first)), (a.work_max + a.lat) / prof_tokens, a.work_mean / a.n, a.work_max / a.n, a.lag / a.n,
                            a.lat / a.n, a.spread / a.n, a.n / prof_tokens);
            }
        }
    }
    if (a.bench_window > 0) {
        if (eng->exec_mode() != engine::ExecMode::Window) { std::fprintf(stderr, "--bench-window needs --exec window\n"); return 2; }
        const int N = a.bench_window;
        // replay the generated sequence (teacher forced) in windows of N tokens; the window argmax after token gen[j + i] must equal gen[j + i + 1]
        eng->reset();
        std::int32_t nx = -1;
        for (std::size_t i = 0; i < prompt_ids.size(); ++i) eng->eval(prompt_ids[i], static_cast<int>(i), nullptr, i + 1 == prompt_ids.size() ? &nx : nullptr);
        std::vector<double> ms, kms;
        std::map<int, double> bprof, bprof_c;
        std::map<int, WgAgg> bwg;
        double bstamp[8] = {};
        int bprof_n = 0;
        unsigned bprof_bar = 0;
        int mism = 0, checked = 0;
        std::uint64_t lhash = 1469598103934665603ull;
        std::vector<float> hl(a.hash_logits ? std::size_t(N) * eng->config().n_vocab : 0);
        std::size_t j = 0;
        int p0 = static_cast<int>(prompt_ids.size());
        const unsigned long long u_sum0 = eng->stats().moe_union_sum, u_cnt0 = eng->stats().moe_union_cnt;
        while (j + N < gen.size()) {
            std::int32_t am[4] = {-1, -1, -1, -1};
            const double t0 = now_s();
            eng->eval_window(gen.data() + j, N, p0, am, a.hash_logits ? hl.data() : nullptr);
            if (a.hash_logits) {
                for (int i = 0; i < N && j + i < 84; ++i) {
                    const unsigned char* b = reinterpret_cast<const unsigned char*>(hl.data() + std::size_t(i) * eng->config().n_vocab);
                    for (std::size_t q = 0; q < eng->config().n_vocab * sizeof(float); ++q) { lhash ^= b[q]; lhash *= 1099511628211ull; }
                }
            }
            ms.push_back((now_s() - t0) * 1e3);
            if (a.prof && ms.size() > static_cast<std::size_t>(a.bench_pre)) {
                ++bprof_n;
                for (const auto& pr : eng->stats().phase_us_last_eval) { bprof[pr.first] += pr.second; bprof_c[pr.first] += 1; }
                bprof_bar = eng->stats().barriers_last_eval;
                for (int i = 0; i < 8; ++i) bstamp[i] += eng->stats().stamp_us_last_eval[i];
                wg_accumulate(eng->stats(), bwg, maavo_pk::W_MARK0, maavo_pk::W_MARK3);
                if (const char* dk = std::getenv("MAAVO_WGDUMP")) {   // M3.6 debug: per-workgroup own-work time (us) of the first barrier of phase kind `dk` in every profiled pass
                    const auto& st = eng->stats();
                    const int want = std::atoi(dk);
                    std::vector<int> kinds;
                    for (const auto& pr : st.phase_us_last_eval) if (pr.first < maavo_pk::W_MARK0) kinds.push_back(pr.first);
                    const int nw = st.wg_timeline_wgs;
                    for (std::size_t b = 0; b < kinds.size() && (b + 1) * nw * 2 <= st.wg_timeline_us.size(); ++b) {
                        if (kinds[b] != want) continue;
                        std::printf("WGDUMP kind %d barrier %zu:", want, b);
                        for (int w = 0; w < nw; ++w) std::printf(" %.1f", st.wg_timeline_us[(b * nw + w) * 2] - (b == 0 ? 0.0 : st.wg_timeline_us[((b - 1) * nw + w) * 2 + 1]));
                        std::printf("\n");
                        break;
                    }
                }
            }
            for (int i = 0; i < N; ++i) { ++checked; mism += am[i] != gen[j + i + 1]; }
            j += N;
            p0 += N;
        }
        std::vector<double> v;
        for (std::size_t i = std::min<std::size_t>(a.bench_pre, ms.size() / 2); i < ms.size(); ++i) v.push_back(ms[i]);
        std::sort(v.begin(), v.end());
        double sum = 0;
        for (double x : v) sum += x;
        std::printf("window N=%d: %zu passes (first %d excluded as warm-up), %d/%d argmax ids equal to the sequential run (%d mismatches)\n", N, ms.size(), std::min<int>(a.bench_pre, static_cast<int>(ms.size() / 2)), checked - mism, checked, mism);
        if (eng->stats().moe_union_cnt > u_cnt0) std::printf("window N=%d mean expert union per MoE layer (replay passes): %.3f over %llu layers\n", N, double(eng->stats().moe_union_sum - u_sum0) / double(eng->stats().moe_union_cnt - u_cnt0), static_cast<unsigned long long>(eng->stats().moe_union_cnt - u_cnt0));
        if (a.hash_logits) std::printf("window N=%d logit hash (replay positions 0..83): %016llx\n", N, static_cast<unsigned long long>(lhash));
        if (!v.empty())
            std::printf("window N=%d ms per pass (host wall around eval_window, n=%zu): min %.4f  median %.4f  mean %.4f  p90 %.4f  max %.4f\n", N, v.size(), v.front(), v[v.size() / 2], sum / v.size(),
                        v[std::min(v.size() - 1, static_cast<std::size_t>(v.size() * 0.9))], v.back());
        if (bprof_n > 0) {
            std::printf("window N=%d phase profile (mean over %d passes, %u barriers per pass; time = wall time between consecutive barriers seen by WG0, attributed to the phase that ended):\n", N, bprof_n, bprof_bar);
            std::printf("  %-34s %9s %9s %9s\n", "phase", "us/pass", "count", "us/each");
            double tot = 0;
            for (const auto& kv : bprof) {
                tot += kv.second;
                if (kv.first >= maavo_pk::W_MARK0) continue;
                std::printf("  %-34s %9.1f %9.2f %9.2f\n", maavo_pk::phase_name_w(kv.first), kv.second / bprof_n, bprof_c[kv.first] / bprof_n, kv.second / bprof_c[kv.first]);
            }
            std::printf("  total %.1f us/pass\n", tot / bprof_n);
            if (!bwg.empty()) {
                std::printf("  per-workgroup timeline of the replay passes (mean per occurrence, us): work = own work between two barriers (mean / slowest), lag = last - mean arrival, barrier = release - last arrival\n");
                std::printf("  %-34s %9s %9s %9s %9s %9s %9s\n", "phase", "us/pass", "work mean", "work max", "lag", "barrier", "count");
                for (const auto& kv : bwg) {
                    const WgAgg& g = kv.second;
                    std::printf("  %-34s %9.1f %9.2f %9.2f %9.2f %9.2f %9.2f\n", maavo_pk::phase_name_w(kv.first), (g.work_max + g.lat) / bprof_n, g.work_mean / g.n, g.work_max / g.n, g.lag / g.n, g.lat / g.n, g.n / bprof_n);
                }
            }
            if (bstamp[1] > 0) {
                std::printf("  in-kernel stamps (WG 0, last stamped layer, us after stamp 0, mean over passes):");
                for (int i = 1; i < 8; ++i) std::printf(" %.2f", bstamp[i] / bprof_n);
                std::printf("\n");
            }
        }
    }
    if (!a.phase_bench.empty()) {   // M3.8 attribution harness: list of MODE,REPS,HOT,U,FLUSH_MB separated by ';' ; ntok = --bench-window N (the replay above has just run, so the buffers hold real data)
        const int N = a.bench_window > 0 ? a.bench_window : 1;
        std::size_t spos = 0;
        while (spos < a.phase_bench.size()) {
            const std::size_t se = a.phase_bench.find(';', spos);
            const std::string spec = a.phase_bench.substr(spos, se == std::string::npos ? std::string::npos : se - spos);
            spos = se == std::string::npos ? a.phase_bench.size() : se + 1;
            int f[5] = {0, 400, 0, 8, 0};
            std::size_t pos = 0;
            for (int k = 0; k < 5 && pos <= spec.size(); ++k) {
                const std::size_t e = spec.find(',', pos);
                f[k] = std::atoi(spec.substr(pos, e == std::string::npos ? std::string::npos : e - pos).c_str());
                if (e == std::string::npos) break;
                pos = e + 1;
            }
            const std::vector<double> us = eng->phase_bench(f[0], N, f[1], f[2] != 0, f[3], f[4]);
            std::vector<double> v(us.begin() + std::min<std::size_t>(8, us.size() / 2), us.end());   // the first repetitions include the start skew of the grid
            std::sort(v.begin(), v.end());
            double sum = 0;
            for (double x : v) sum += x;
            std::printf("phase_bench mode=%d N=%d reps=%d hot=%d U=%d flush_mb=%d: n=%zu us per repetition: min %.3f p25 %.3f median %.3f mean %.3f p75 %.3f max %.3f\n", f[0], N, f[1], f[2], f[3], f[4], v.size(), v.front(),
                        v[v.size() / 4], v[v.size() / 2], sum / v.size(), v[v.size() * 3 / 4], v.back());
        }
    }
    if (!a.report.empty()) {
        std::ofstream r(a.report);
        r << "{\"prompt_tokens\":" << prompt_ids.size() << ",\"generated\":" << gen.size() << ",\"prefill_tok_s\":" << prompt_ids.size() / t_prefill << ",\"decode_tok_s\":"
          << n_dec / t_dec << ",\"launches_per_token\":" << launches << ",\"ids\":[";
        for (std::size_t i = 0; i < gen.size(); ++i) r << (i ? "," : "") << gen[i];
        r << "]}\n";
    }
    return 0;
}
