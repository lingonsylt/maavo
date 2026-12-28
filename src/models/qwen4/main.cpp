// maavo-server: OpenAI / Anthropic compatible HTTP server (task M9.1). See docs/RUNBOOK_server.md.
//
//   maavo-server --fake [--port 8081]                      scripted backend, no model, no GPU (protocol checks)
//   maavo-server --model <gguf shard1> [engine options]   the real engine (GPU build only)
#include <atomic>
#include <csignal>
#include <cstdio>
#include <fstream>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>

#include "platform/platform.h"
#include "platform/platform_net.h"
#include "server/api.h"
#include "server/fake_backend.h"
#include "server/http.h"

#ifdef MAAVO_SERVER_WITH_ENGINE
#include "core/gguf/gguf.h"
#include "core/tokenizer/tokenizer.h"
#include "models/qwen4/engine/engine.h"
#include "models/qwen4/server/engine_backend.h"
#include "models/qwen4/server/scheduler.h"
#endif

using namespace maavo;

namespace {

std::atomic<bool> g_stop{false};
extern "C" void on_signal(int) { g_stop = true; }

struct Args {
    std::string host = "127.0.0.1";
    int port = 8081;
    std::string api_key, model_id, profile, model;
    bool fake = false;
    bool fake_images = false; // M11.3a: --fake that accepts images
    bool fake_slow = false;   // M13.1: --fake that takes its time (for trying out maavo-dashboard)
    bool allow_greedy_fallback = false;
    bool default_thinking = true;
    int max_tokens_cap = 0;
    bool quiet = false;
    // engine
    int ctx = 4096;
    std::string experts = "auto", exec = "window";
    int spec = 0;                     // 0 = off, 1..3 = MTP draft length (the maximum with --spec-adaptive)
    int spec_sampled_k = 0;           // M9.5
    bool spec_static_cost = false;    // M9.5b
    bool spec_clock_cost = false;     // M7.21b
    bool spec_adaptive = false;
    int mtp_vocab = 32768;
    int mtp_request_rows = 0;         // V7
    bool mtp_quant_emb = false;       // V7
    std::string mtp_list, mtp_file;
    std::string mmproj;                // M11.3b: vision encoder; empty: requests with images are refused
    bool spec_set = false, no_spec = false;   // M5.5: speculative decoding is on by default (adaptive k <= 3, --exec window); --spec K sets it explicitly, --no-spec / --spec 0 turn it off
    bool no_mtp_file = false;          // M5.5: do not look for the default updated MTP file
    std::string prefill = "batched";   // M9.2: batched (Engine::prefill) | teacher
    int prefill_chunk = 4096, prefill_stage = 96, prefill_stage_min = 1;
    bool no_default_sampling = false;
    bool prefix_reuse = false;
    int prefix_cache_mib = 1536;   // M7.1: host RAM for the engine's prefix-cache checkpoints (--prefix-reuse)
    int prefix_interval = 2048;
    int sessions = 1;              // M10.2: max sessions (1 = off); park pool budget and checkpoints per parked session
    int park_mib = 4096, park_ckpts = 3;
    bool park_prealloc = false, evict_lru = false, park_full = false;
    int spill_gib = 16, spill_ckpts = -1, spill_threads = 4;   // M10.6a NVMe tier of parked sessions (0 GiB = off)
    std::string spill_dir;
    bool spill_explicit = false;
    bool coop = false;
    int wgs = 0;
    int kv_int8 = -1;   // M7.2: 1 force int8 KV, 0 force F16, -1 auto (int8 iff --ctx > 65536)
    int cache_slots = 0, cache_reserve = 512;
    std::string cache_profile;
    double cache_halflife = 125.0;
    // M9.3
    std::string engram_advice = "normal";   // random | normal | keep
    bool evict_engram_cache = true;
    bool engram_prestage = false, engram_prefetch = true;
    std::string engram_read = "map";        // map | pread
    std::string hip_sched = "default";      // default | spin | yield | blocking | auto
    // M10.4 concurrent scheduler (0 = off: one request at a time, the M10.2 behaviour)
    int concurrent = 0;
    int conc_pool_mib = 2048, conc_chunk = 1024;
    double conc_phi = 0.5, conc_prefill_wait_ms = 1000;
    bool conc_batched_sampler = true;
};

void usage() {
    std::fprintf(stderr,
        "usage: maavo-server (--fake | --model <gguf shard1>) [options]\n"
        "  --host ADDR (127.0.0.1)   --port N (8081)   --api-key KEY   --model-id NAME   --quiet\n"
        "  --profile NAME            name of the settings it was started with (scripts/maavo.sh: monitors, headless); only reported in /metrics and the log, changes nothing\n"
        "  --fake-slow               --fake with a longer reply, a delay per token and a chunked prefill (to try out maavo-dashboard)\n"
        "  --fake-images             --fake that accepts images: they are checked, decoded and counted, but nothing looks at them\n"
        "  --allow-greedy-fallback   only matters when the engine cannot sample (not --exec window): run requests that ask for temperature > 0 / penalties\n"
        "                            greedily and flag them in X-Maavo-Notes (default: refuse them with 400)\n"
        "  --thinking on|off         thinking default for OpenAI-style requests that do not say (default on)\n"
        "  --max-tokens-cap N        upper limit for max_tokens (0: only the context limits)\n"
        "engine options (real backend):\n"
        "  --ctx N (4096)  --experts auto|vram|host|cache  --exec ops|persistent|window (window)\n"
        "  --coop  --wgs N   persistent-kernel launch options (as maavo-run; the M5.2 benchmarks used --exec window --coop)\n"
        "  --spec K          speculative decoding with the MTP draft, K = 1..3 fixed (0: off); sampled requests use exact\n"
        "                    DEFAULT (M5.5, --exec window): adaptive k <= 3 with --mtp-list config/draft_vocab_corpus.i32 (relative to the working directory); --no-spec turns it off\n"
        "                    speculative rejection sampling (needs the reduced draft head, --mtp-vocab 32768)\n"
        "  --spec-static-cost  reproducible sampled output: a sampled request never shares its passes with other requests\n"
        "  --spec-clock-cost  adaptive draft length from measured round times instead of the static cost table (the default before M7.21b)\n"
        "  --spec-sampled-k N  sampled requests use a fixed draft length N (1..K) instead of the adaptive one; makes sampled output reproducible (a sampled request then never shares its passes). Greedy requests are unaffected\n"
        "  --spec-adaptive   choose the draft length per round, 1..K (engine::DraftController)\n"
        "  --mmproj FILE     accept images: the vision encoder of the model (mmproj-BF16.gguf); it uses no memory before the first image. Not with --concurrent\n"
        "  --mtp-vocab V (32768)  --mtp-list FILE  --mtp-file GGUF (block 40 from this file instead of the model)\n"
        "  --mtp-request-rows N (0)  this many of the V draft rows follow the request: they go to tokens of its prompt that the list leaves out\n"
        "  --mtp-quant-emb           keep the draft vocabulary's embedding rows quantized (Q5_K, Q8_0): less VRAM, same values\n"
        "  --no-mtp-file     with --spec and no --mtp-file: do not use ~/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf (the updated MTP block, M5.4) even\n"
        "                    when it exists; by default it is used when it exists and the model's own block 40 is not already Q4_K (logged at start)\n"
        "  --cache-slots N  --cache-reserve MiB  --cache-profile FILE  --cache-halflife X     (expert cache, --experts cache)\n"
        "  --prefill batched|teacher (batched)  --prefill-chunk N (4096)  --prefill-stage N (96)  --prefill-stage-min N (1)   batched prefill (Engine::prefill) or teacher-forced windows\n"
        "  --no-default-sampling     requests without sampling parameters decode greedily (default: the GGUF's general.sampling.* values)\n"
        "  --prefix-reuse    keep the engine state between requests: the longest common token prefix is reused, recurrent state from host checkpoints (M7.1)\n"
        "  --prefix-cache-mib N  host RAM for the checkpoints (default 1536; one is about 66 MiB); --prefix-interval N positions between grid checkpoints (default 2048)\n"
        "  --sessions N      M10.2: up to N conversation histories (default 1 = off; needs --prefix-reuse). The live one runs in the engine, the others are parked in pinned host RAM;\n"
        "                    requests are routed by longest prefix match or the X-Maavo-Session header\n"
        "  --park-full       every park copies the whole image (the M10.2 behaviour); default: incremental park of a session that was parked before\n"
        "  --evict-policy P  session eviction when the park pool or the session count is full: predict (default; next use from the request gaps) or lru\n"
        "  --park-mib N      pinned budget of the park pool (default 4096; allocated in 256 MiB blocks when first needed, --park-prealloc: at startup)\n"
        "  --park-ckpts N    prefix checkpoints a parked session keeps (minimum 2, default 3, about 63 MiB each, pageable)\n"
        "  --park-spill-gib N   M10.6a: a session evicted from the park pool is written to a spill file (O_DIRECT) and read back when its next request comes; N GiB of disk at most\n"
        "                    (default 16; 0 = off: evicted sessions are dropped and re-prefill). With --sessions > 1 only.\n"
        "  --park-spill-dir D   directory of the spill files (default $XDG_CACHE_HOME/maavo/park, else ~/.cache/maavo/park; each run uses a subdirectory, removed at exit)\n"
        "  --park-spill-ckpts N must match --park-ckpts (inherited by default); --park-spill-threads N requests in flight (default 4)\n"
        "  --keep-engram-cache    M10.2b: do not drop the page cache of the engram shard at open (default drops it, as M7.5; no measured prefill gain)\n"
        "  --engram-advice random|normal|keep   read advice for the 11.5 GB engram table mapping (default normal; random makes the kernel evict its pages first)\n"
        "  --engram-prestage     decode: gather the next window's first-token rows on a host thread during the MTP draft (M9.3; default off, no measured gain)\n"
        "  --engram-read pread|map  host reads of engram rows: copies from the model file mapping (default) or positional reads without read-ahead (M9.3: the kernel evicts pread pages first)\n"
        "  --no-engram-prefetch  decode and prefill: do not start the reads of a gather's engram rows together before copying them (M9.3)\n"
        "  --hip-sched default|spin|yield|blocking|auto   HIP device schedule flag (hipSetDeviceFlags) at open; default: not set\n"
        "  --concurrent N    M10.4: serve up to N (2..4) requests at once: their decode tokens share one window pass (continuous batching), prompts are prefilled in pieces\n"
        "                    between the passes. Needs --sessions >= N (N + 2 recommended), --prefix-reuse, --spec or --no-spec as usual. Default off (one request at a time).\n"
        "  --conc-pool-mib N    VRAM page pool of the decoding secondaries (default 2048; a 32K secondary takes 363 pages: 838 MiB F16, 476 MiB int8). The engine's\n"
        "                    --cache-reserve is raised by this pool + the secondaries' rings N x 2 x 63.1 MiB + 64 MiB, which the expert cache gives up.\n"
        "  --conc-chunk N    prefill piece while other requests decode (default 1024, even)\n"
        "  --conc-phi X      share of GPU time a prefill gets while others decode (default 0.5)\n"
        "  --conc-prefill-wait-ms X   a new prompt waits up to X ms while others decode (default 1000, the design's W_max;\n"
        "                    a lone decoder keeps its speculative decode meanwhile)\n");
}

bool parse(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        auto next = [&](std::string& v) { if (i + 1 >= argc) return false; v = argv[++i]; return true; };
        auto next_int = [&](int& v) { std::string t; if (!next(t)) return false; v = std::atoi(t.c_str()); return true; };
        if (s == "--host") { if (!next(a.host)) return false; }
        else if (s == "--port") { if (!next_int(a.port)) return false; }
        else if (s == "--api-key") { if (!next(a.api_key)) return false; }
        else if (s == "--model-id") { if (!next(a.model_id)) return false; }
        else if (s == "--profile") { if (!next(a.profile)) return false; }
        else if (s == "--model") { if (!next(a.model)) return false; }
        else if (s == "--fake") a.fake = true;
        else if (s == "--fake-slow") a.fake = a.fake_slow = true;
        else if (s == "--fake-images") a.fake = a.fake_images = true;
        else if (s == "--quiet") a.quiet = true;
        else if (s == "--allow-greedy-fallback") a.allow_greedy_fallback = true;
        else if (s == "--thinking") { std::string t; if (!next(t) || (t != "on" && t != "off")) return false; a.default_thinking = t == "on"; }
        else if (s == "--max-tokens-cap") { if (!next_int(a.max_tokens_cap)) return false; }
        else if (s == "--ctx") { if (!next_int(a.ctx)) return false; }
        else if (s == "--experts") { if (!next(a.experts)) return false; }
        else if (s == "--exec") { if (!next(a.exec)) return false; }
        else if (s == "--spec") { if (!next_int(a.spec)) return false; a.spec_set = true; }
        else if (s == "--no-spec") a.no_spec = true;
        else if (s == "--spec-adaptive") a.spec_adaptive = true;
        else if (s == "--spec-static-cost") a.spec_static_cost = true;
        else if (s == "--spec-clock-cost") a.spec_clock_cost = true;
        else if (s == "--spec-sampled-k") { if (!next_int(a.spec_sampled_k)) return false; }
        else if (s == "--mtp-vocab") { if (!next_int(a.mtp_vocab)) return false; }
        else if (s == "--mtp-request-rows") { if (!next_int(a.mtp_request_rows)) return false; }
        else if (s == "--mtp-quant-emb") a.mtp_quant_emb = true;
        else if (s == "--mtp-list") { if (!next(a.mtp_list)) return false; }
        else if (s == "--mtp-file") { if (!next(a.mtp_file)) return false; }
        else if (s == "--no-mtp-file") a.no_mtp_file = true;
        else if (s == "--mmproj") { if (!next(a.mmproj)) return false; }
        else if (s == "--no-default-sampling") a.no_default_sampling = true;
        else if (s == "--prefill") { if (!next(a.prefill)) return false; }
        else if (s == "--prefill-chunk") { if (!next_int(a.prefill_chunk)) return false; }
        else if (s == "--prefill-stage") { if (!next_int(a.prefill_stage)) return false; }
        else if (s == "--prefill-stage-min") { if (!next_int(a.prefill_stage_min) || a.prefill_stage_min < 1) return false; }
        else if (s == "--prefix-reuse") a.prefix_reuse = true;
        else if (s == "--prefix-cache-mib" && i + 1 < argc) a.prefix_cache_mib = std::atoi(argv[++i]);
        else if (s == "--prefix-interval" && i + 1 < argc) a.prefix_interval = std::atoi(argv[++i]);
        else if (s == "--sessions") { if (!next_int(a.sessions) || a.sessions < 1) return false; }
        else if (s == "--park-mib") { if (!next_int(a.park_mib) || a.park_mib < 256) return false; }
        else if (s == "--park-ckpts") { if (!next_int(a.park_ckpts) || a.park_ckpts < 0) return false; }
        else if (s == "--park-prealloc") a.park_prealloc = true;
        else if (s == "--park-spill-gib") { if (!next_int(a.spill_gib) || a.spill_gib < 0) return false; a.spill_explicit = true; }
        else if (s == "--park-spill-dir") { if (!next(a.spill_dir) || a.spill_dir.empty()) return false; a.spill_explicit = true; }
        else if (s == "--park-spill-ckpts") { if (!next_int(a.spill_ckpts) || a.spill_ckpts < 0) return false; }
        else if (s == "--park-spill-threads") { if (!next_int(a.spill_threads) || a.spill_threads < 1 || a.spill_threads > 16) return false; }
        else if (s == "--park-full") a.park_full = true;
        else if (s == "--evict-policy") { std::string v; if (!next(v) || (v != "lru" && v != "predict")) return false; a.evict_lru = v == "lru"; }
        else if (s == "--coop") a.coop = true;
        else if (s == "--wgs") { if (!next_int(a.wgs)) return false; }
        else if (s == "--kv-int8") { if (!next_int(a.kv_int8)) return false; }
        else if (s == "--cache-slots") { if (!next_int(a.cache_slots)) return false; }
        else if (s == "--cache-reserve") { if (!next_int(a.cache_reserve)) return false; }
        else if (s == "--cache-profile") { if (!next(a.cache_profile)) return false; }
        else if (s == "--cache-halflife") { std::string t; if (!next(t)) return false; a.cache_halflife = std::atof(t.c_str()); }
        else if (s == "--engram-advice") { if (!next(a.engram_advice) || (a.engram_advice != "random" && a.engram_advice != "normal" && a.engram_advice != "keep")) return false; }
        else if (s == "--no-engram-prestage") a.engram_prestage = false;
        else if (s == "--engram-prestage") a.engram_prestage = true;
        else if (s == "--keep-engram-cache") a.evict_engram_cache = false;
        else if (s == "--no-engram-prefetch") a.engram_prefetch = false;
        else if (s == "--engram-read") { if (!next(a.engram_read) || (a.engram_read != "pread" && a.engram_read != "map")) return false; }
        else if (s == "--concurrent") { if (!next_int(a.concurrent) || a.concurrent < 0 || a.concurrent == 1 || a.concurrent > 4) return false; }
        else if (s == "--conc-pool-mib") { if (!next_int(a.conc_pool_mib) || a.conc_pool_mib < 64) return false; }
        else if (s == "--conc-chunk") { if (!next_int(a.conc_chunk) || a.conc_chunk < 2 || (a.conc_chunk & 1)) return false; }
        else if (s == "--conc-phi") { std::string t; if (!next(t)) return false; a.conc_phi = std::atof(t.c_str()); if (!(a.conc_phi > 0 && a.conc_phi <= 1)) return false; }
        else if (s == "--conc-prefill-wait-ms") { std::string t; if (!next(t)) return false; a.conc_prefill_wait_ms = std::atof(t.c_str()); if (a.conc_prefill_wait_ms < 0) return false; }
        else if (s == "--conc-no-batched-sampler") a.conc_batched_sampler = false;
        else if (s == "--hip-sched") {
            if (!next(a.hip_sched) || (a.hip_sched != "default" && a.hip_sched != "spin" && a.hip_sched != "yield" && a.hip_sched != "blocking" && a.hip_sched != "auto")) return false;
        }
        else return false;
    }
    return a.fake != !a.model.empty();   // exactly one of --fake / --model
}

} // namespace

int main(int argc, char** argv) {
    Args a;
    if (!parse(argc, argv, a)) { usage(); return 2; }
    if (a.fake && (a.spec > 0 || a.prefix_reuse || a.sessions > 1 || a.concurrent > 1 || a.coop || a.experts != "auto" || a.exec != "window" || !a.mtp_list.empty() || !a.mtp_file.empty() || !a.mmproj.empty())) {
        std::fprintf(stderr, "engine options (--spec, --prefix-reuse, --coop, --experts, --exec, --mtp-list, --mtp-file, --mmproj) do nothing with --fake: refusing to ignore them\n");
        return 2;
    }
    if (a.spec_clock_cost && a.spec_static_cost) { std::fprintf(stderr, "--spec-clock-cost contradicts --spec-static-cost\n"); return 2; }
    if (a.spec_clock_cost && (a.fake || a.no_spec || (a.spec_set && !a.spec_adaptive))) { std::fprintf(stderr, "--spec-clock-cost needs the adaptive draft length (--spec-adaptive): refusing to ignore it\n"); return 2; }
    if (a.fake && a.no_spec) { std::fprintf(stderr, "--no-spec does nothing with --fake: refusing to ignore it\n"); return 2; }
    if (!a.fake && a.no_spec && a.spec_set && a.spec > 0) { std::fprintf(stderr, "--no-spec contradicts --spec %d\n", a.spec); return 2; }
    if (!a.fake && !a.spec_set && !a.no_spec && a.exec == "window") {
        // M5.5 default: adaptive speculative decoding (measured: docs/reports/task_m5.5_report.md). Explicit and logged; every precondition that fails is an error, not a silent fallback.
        a.spec = 3;
        a.spec_adaptive = true;
        if (a.mtp_list.empty()) a.mtp_list = "config/draft_vocab_corpus.i32";
        if (!std::ifstream(a.mtp_list).good()) {
            std::fprintf(stderr, "default speculative decoding needs the draft vocabulary list %s (run from the repository root, pass --mtp-list, or turn it off with --no-spec)\n", a.mtp_list.c_str());
            return 2;
        }
        std::fprintf(stderr, "speculative decoding: default on (adaptive k <= 3, --mtp-list %s, --mtp-vocab %d); --no-spec turns it off\n", a.mtp_list.c_str(), a.mtp_vocab);
    }
    if (!a.fake && a.no_spec && a.spec_set == false) a.spec = 0;
    std::string reason;
    if (!platform::net_available(reason)) { std::fprintf(stderr, "sockets %s\n", reason.c_str()); return 1; }

    std::unique_ptr<server::GenerateBackend> backend;
    std::unique_ptr<server::GenerateBackend> conc;   // M10.4: wraps *backend (destroyed first)
#ifdef MAAVO_SERVER_WITH_ENGINE
    std::unique_ptr<gguf::GgufFile> file;
    std::unique_ptr<tok::Tokenizer> tokenizer;
    std::unique_ptr<engine::Engine> eng;
#endif
    if (a.fake) {
        // Echoes a short canned reply so that clients can be pointed at it; a tool-capable client gets a plain answer.
        const bool slow = a.fake_slow;
        auto fb = std::make_unique<server::FakeBackend>([slow](const std::string&) {
            const std::string line = "This is the maavo fake backend: no model is loaded.";
            std::string out = line;
            for (int i = 1; slow && i < 20; ++i) out += " " + line;
            return out;
        }, a.ctx);
        fb->set_supports_images(a.fake_images);
        if (slow) { fb->set_token_delay_ms(10); fb->set_prefill_delay(512, 300); }
        backend = std::move(fb);
    } else {
#ifdef MAAVO_SERVER_WITH_ENGINE
        std::string err;
        file = gguf::GgufFile::open(a.model, err);
        if (!file) { std::fprintf(stderr, "cannot open model: %s\n", err.c_str()); return 1; }
        tokenizer = tok::Tokenizer::from_gguf(*file, err);
        if (!tokenizer) { std::fprintf(stderr, "tokenizer: %s\n", err.c_str()); return 1; }
        engine::EngineOptions eo;
        eo.max_ctx = a.ctx;
        if (a.experts == "auto") eo.experts = engine::ExpertMode::Auto;
        else if (a.experts == "vram") eo.experts = engine::ExpertMode::Vram;
        else if (a.experts == "host") eo.experts = engine::ExpertMode::HostPinned;
        else if (a.experts == "cache") eo.experts = engine::ExpertMode::Cache;
        else { std::fprintf(stderr, "unknown --experts %s\n", a.experts.c_str()); return 2; }
        if (a.exec == "ops") eo.exec = engine::ExecMode::Ops;
        else if (a.exec == "persistent") eo.exec = engine::ExecMode::Persistent;
        else if (a.exec == "window") eo.exec = engine::ExecMode::Window;
        else { std::fprintf(stderr, "unknown --exec %s\n", a.exec.c_str()); return 2; }
        if (a.spec == 0 && !a.mtp_file.empty()) { std::fprintf(stderr, "--mtp-file needs --spec\n"); return 2; }
        if (a.spec > 0) {
            if (a.spec > 3) { std::fprintf(stderr, "--spec must be 1..3\n"); return 2; }
            if (a.mtp_list.empty()) { std::fprintf(stderr, "--spec needs --mtp-list (config/draft_vocab_*.i32)\n"); return 2; }
            if (a.mtp_file.empty() && !a.no_mtp_file) {
                // M5.5: explicit lookup of the updated MTP block (M5.4). Only for a model whose own block 40 has other experts than Q4_K (the IQ2_XXS file already has the updated block).
                const char* home = std::getenv("HOME");
                const std::string def = std::string(home ? home : "") + "/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf";
                const gguf::TensorInfo* up = file->find_tensor("blk.40.ffn_up_exps.weight");
                if (!home) std::fprintf(stderr, "mtp-file lookup: HOME is not set, no default MTP file\n");
                else if (!std::ifstream(def).good()) std::fprintf(stderr, "mtp-file lookup: %s not present: using the MTP block of the model\n", def.c_str());
                else if (!up || !up->type) std::fprintf(stderr, "mtp-file lookup: the model has no blk.40.ffn_up_exps.weight: not using %s\n", def.c_str());
                else if (std::string(up->type->name) == "Q4_K") std::fprintf(stderr, "mtp-file lookup: the model's own MTP block is already Q4_K: not using %s\n", def.c_str());
                else { a.mtp_file = def; std::fprintf(stderr, "mtp-file lookup: using the updated MTP block %s (model's own block 40 experts: %s; --no-mtp-file disables)\n", def.c_str(), up->type->name); }
            } else if (!a.mtp_file.empty()) std::fprintf(stderr, "mtp-file: %s (--mtp-file)\n", a.mtp_file.c_str());
            else std::fprintf(stderr, "mtp-file lookup disabled (--no-mtp-file): using the MTP block of the model\n");
            eo.mtp = true;
            eo.mtp_vocab = a.mtp_vocab;
            eo.mtp_request_rows = a.mtp_request_rows;
            eo.mtp_quant_emb = a.mtp_quant_emb;
            eo.mtp_vocab_list = a.mtp_list; eo.mtp_file = a.mtp_file;
        }
        if (a.prefill == "batched") { eo.prefill_chunk = a.prefill_chunk; eo.prefill_stage_experts = a.prefill_stage; eo.prefill_stage_min = a.prefill_stage_min; }
        else if (a.prefill == "teacher") eo.prefill_chunk = 0;   // M6.2: the engine default is now batched (chunk 4096 since M6.3)
        else if (a.prefill != "teacher") { std::fprintf(stderr, "unknown --prefill %s (batched or teacher)\n", a.prefill.c_str()); return 2; }
        if (!a.mmproj.empty() && a.concurrent > 1) { std::fprintf(stderr, "--mmproj does not work with --concurrent: the concurrent scheduler has no images. Leave one of them out\n"); return 2; }
        eo.mmproj = a.mmproj;
        eo.persistent_coop = a.coop;
        eo.persistent_wgs = a.wgs;
        eo.kv_int8 = a.kv_int8;
        eo.cache_slots = a.cache_slots;
        eo.cache_reserve_mib = a.cache_reserve;
        if (a.concurrent > 1) {   // M10.4: the secondaries' rings and page pool are allocated after the open, from the VRAM the expert cache leaves free
            const int extra = a.conc_pool_mib + a.concurrent * 2 * 64 + 64;
            eo.cache_reserve_mib = a.cache_reserve + extra;
            std::fprintf(stderr, "concurrent: --cache-reserve raised from %d to %d MiB (page pool %d MiB, rings of %d secondaries, 64 MiB headroom)\n", a.cache_reserve, eo.cache_reserve_mib,
                         a.conc_pool_mib, a.concurrent);
        }
        eo.cache_profile = a.cache_profile;
        eo.cache_halflife = a.cache_halflife;
        if (a.prefix_reuse) { eo.prefix_cache_mib = a.prefix_cache_mib; eo.prefix_interval = a.prefix_interval; }
        eo.engram_advice = a.engram_advice == "random" ? 2 : a.engram_advice == "normal" ? 1 : 0;
        eo.engram_prestage = a.engram_prestage;
        eo.engram_prefetch = a.engram_prefetch;
        eo.evict_engram_cache = a.evict_engram_cache;
        eo.engram_read = a.engram_read == "pread" ? 1 : 0;
        eo.hip_sched = a.hip_sched == "spin" ? 1 : a.hip_sched == "yield" ? 2 : a.hip_sched == "blocking" ? 3 : a.hip_sched == "auto" ? 4 : 0;
        eng = engine::Engine::open(*file, eo, err);
        if (!eng) { std::fprintf(stderr, "engine: %s\n", err.c_str()); return 1; }
        server::EngineBackendOptions bo;
        bo.ctx = a.ctx;
        bo.speculative = a.spec > 0;
        bo.spec_k = a.spec > 0 ? a.spec : 3;
        bo.spec_adaptive = a.spec_adaptive;
        bo.spec_sampled_k = a.spec_sampled_k;
        bo.spec_static_cost = a.spec_static_cost;
        bo.spec_table_cost = !a.spec_clock_cost;
        bo.prefix_reuse = a.prefix_reuse;
        bo.max_sessions = a.sessions;
        bo.park_mib = static_cast<std::size_t>(a.park_mib);
        bo.park_ckpts = a.park_ckpts;
        bo.park_prealloc = a.park_prealloc;
        bo.evict_lru = a.evict_lru;
        bo.park_incremental = !a.park_full;
        bo.spill_gib = static_cast<std::size_t>(a.spill_gib);
        bo.spill_dir = a.spill_dir;
        bo.spill_required = a.spill_explicit && a.spill_gib > 0;
        if (a.spill_ckpts >= 0 && a.spill_ckpts != a.park_ckpts) {
            std::fprintf(stderr, "--park-spill-ckpts must match --park-ckpts for exact session restore\n");
            return 1;
        }
        bo.spill_threads = a.spill_threads;
        bo.batched_prefill = a.prefill == "batched";
        if (!a.model_id.empty()) bo.model_name = a.model_id;
        backend = server::EngineBackend::create(*eng, *tokenizer, bo, err);
        if (!backend) { std::fprintf(stderr, "backend: %s\n", err.c_str()); return 2; }
        if (a.sessions > 1) {   // M10.2
            const engine::Engine::ParkPoolInfo pi = eng->park_pool_info();
            std::fprintf(stderr, "sessions: up to %d, park pool budget %zu MiB, %zu MiB pinned at start (%.0f ms), %d checkpoints per parked session\n", a.sessions, pi.budget >> 20, pi.allocated >> 20,
                         pi.alloc_ms_total, a.park_ckpts);
            const auto* eb = static_cast<const server::EngineBackend*>(backend.get());
            if (a.spill_gib <= 0) std::fprintf(stderr, "park spill: off (--park-spill-gib 0): evicted sessions are dropped\n");
            else if (eb->spill_dir().empty()) std::fprintf(stderr, "park spill: %s; evicted sessions are dropped\n", eb->spill_note().c_str());
            else std::fprintf(stderr, "park spill: up to %d GiB in %s (%s), %d checkpoint(s) per session, %d threads\n", a.spill_gib, eb->spill_dir().c_str(), eb->spill_note().c_str(), a.park_ckpts,
                              a.spill_threads);
        }
        if (a.concurrent > 1) {   // M10.4
            server::ConcurrencyOptions co;
            co.max_active = a.concurrent;
            co.pool_mib = static_cast<std::size_t>(a.conc_pool_mib);
            co.chunk = a.conc_chunk;
            co.phi = a.conc_phi;
            co.prefill_wait_ms = a.conc_prefill_wait_ms;
            co.batched_sampler = a.conc_batched_sampler;
            conc = server::ConcurrentBackend::create(*static_cast<server::EngineBackend*>(backend.get()), co, err);
            if (!conc) { std::fprintf(stderr, "backend: %s\n", err.c_str()); return 2; }
        }
#else
        std::fprintf(stderr, "this maavo-server was built without the engine (MAAVO_GPU off): only --fake is available\n");
        return 2;
#endif
    }

    server::ServerOptions so;
#ifdef MAAVO_SERVER_WITH_ENGINE
    if (!a.fake && !a.no_default_sampling && backend->supports_sampling()) {
        // M9.2: the model's recommended sampling settings, from the GGUF metadata (general.sampling.temp / top_k / top_p). A missing key is an error, not a guess.
        auto kvf = [&](const char* k, double& out) { const gguf::Kv* kv = file->kv(k); if (!kv) return false; auto v = kv->as_f64(); if (!v) return false; out = *v; return true; };
        double t = 0, tk = 0, tp = 0;
        if (!kvf("general.sampling.temp", t) || !kvf("general.sampling.top_k", tk) || !kvf("general.sampling.top_p", tp)) {
            std::fprintf(stderr, "the GGUF has no general.sampling.temp/top_k/top_p: default sampling unavailable (use --no-default-sampling for greedy defaults)\n");
            return 1;
        }
        so.use_default_sampling = true;
        so.default_sampling.temperature = static_cast<float>(t);
        so.default_sampling.top_k = static_cast<int>(tk);
        so.default_sampling.top_p = static_cast<float>(tp);
        so.default_sampling_source = "GGUF general.sampling.*: temp " + std::to_string(t) + ", top_k " + std::to_string(static_cast<int>(tk)) + ", top_p " + std::to_string(tp);
        std::fprintf(stderr, "default sampling (requests without parameters): %s\n", so.default_sampling_source.c_str());
    }
#endif
    so.api_key = a.api_key;
    so.model_id = a.model_id;
    so.profile = a.profile;
    so.default_thinking = a.default_thinking;
    so.allow_greedy_fallback = a.allow_greedy_fallback;
    so.max_tokens_cap = a.max_tokens_cap;
    so.log_requests = !a.quiet;
    server::GenerateBackend& serving = conc ? *conc : *backend;
    server::ApiServer api(serving, so);
    server::HttpServer http([&api](const server::HttpRequest& req, server::ResponseWriter& w) { api.handle(req, w); });
    std::string err;
    if (!http.listen(a.host, a.port, err)) { std::fprintf(stderr, "listen %s:%d: %s\n", a.host.c_str(), a.port, err.c_str()); return 1; }
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::fprintf(stderr, "maavo-server: listening on http://%s:%d  (%s)\n", a.host.c_str(), http.port(), serving.describe().c_str());
    std::fprintf(stderr, "maavo-server: profile %s\n", a.profile.empty() ? "custom" : a.profile.c_str());   // read by maavo-dashboard --import-log
    std::fprintf(stderr, "  OpenAI: /v1/models /v1/chat/completions /v1/completions   Anthropic: /v1/messages   health: /health\n");
    std::fprintf(stderr, "  sampling: %s; thinking default %s%s\n",
                 backend->supports_sampling() ? "temperature / top_p / top_k / min_p / penalties / seed (absent parameters: GGUF defaults unless --no-default-sampling, then greedy)"
                                              : (a.allow_greedy_fallback ? "greedy only (requests for temperature > 0 run greedy, flagged in X-Maavo-Notes)" : "greedy only (requests for temperature > 0 are refused)"),
                 a.default_thinking ? "on" : "off", a.api_key.empty() ? "; no API key" : "; API key required");
    std::thread watcher([&] {
        while (!g_stop) platform::sleep_ms(100);
        api.shutdown();
        http.stop();
    });
    http.run(err);
    g_stop = true;
    watcher.join();
    if (!err.empty()) { std::fprintf(stderr, "server error: %s\n", err.c_str()); return 1; }
    std::fprintf(stderr, "maavo-server: stopped\n");
    return 0;
}
