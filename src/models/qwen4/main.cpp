// maavo-server: the server program of the Qwen4 engine, with the interfaces of OpenAI and Anthropic. See docs/RUNBOOK_server.md.
//
//   maavo-server --model <gguf shard1> [options]   the engine (GPU build only)
//   maavo-server --fake [--port 8081]              a scripted backend, no model, no GPU (to check the protocol)
#include <cstdio>
#include <memory>
#include <string>

#include "core/args.h"
#include "core/gguf/gguf.h"
#include "core/tokenizer/tokenizer.h"
#include "models/qwen4/chat_format.h"
#include "models/qwen4/engine/engine.h"
#include "models/qwen4/server/engine_backend.h"
#include "models/qwen4/server/scheduler.h"
#include "platform/platform_net.h"
#include "server/fake_backend.h"
#include "server/serve.h"

using namespace maavo;

namespace {

struct Args {
    server::ServeOptions serve;
    std::string model;
    bool fake = false;
    bool fake_images = false;           // it accepts images
    bool fake_slow = false;             // it takes its time
    std::string for_engine;             // an option was given that only the engine has
    int drafts = -1;                    // --spec; -1: not given, 0: no drafts
    bool adaptive = false;              // --spec-adaptive
    std::string gate;                   // --spec-gate
    int copy_min = -1;                  // --spec-copy; -1: not given
    engine::EngineOptions eo;
    server::EngineBackendOptions bo;
    server::ConcurrencyOptions co;      // max_active 0: one request at a time

    Args() {
        eo.exec = engine::ExecMode::Window;
        eo.mtp_vocab_list = "config/draft_vocab_agent.i32";
        eo.mtp_request_rows = 2048;
        eo.prefix_cache_mib = 1536;
        bo.speculative = true;
        bo.spec = engine::SpecConfig::usual();
        bo.spill_gib = 16;
        co.max_active = 0;
    }
};

const char* const kUsage =
    "usage: maavo-server (--model <gguf shard1> | --fake) [options]          (defaults in parentheses)\n%s"
    "  --fake-slow               --fake with a longer reply, a delay per token and a prefill in chunks (to try out maavo-dashboard)\n"
    "  --fake-images             --fake that accepts images: they are checked, decoded and counted, but nothing looks at them\n"
    "engine:\n"
    "  --ctx N (4096)            positions of the context\n"
    "  --kv-int8 0|1             keys and values as F16 or int8 (int8 above 65536 positions)\n"
    "  --wgs N                   workgroups of the decode kernels, 24 to 128 (60, one per compute unit)\n"
    "  --exec window|ops         (window)  ops: one launch per operation, the slow reference, greedy only\n"
    "  --prefill batched|teacher (batched)  teacher: prompts go through the decode kernels\n"
    "  --prefill-chunk N (4096)  tokens of a prefill chunk\n"
    "  --head screened|full      (screened)  compute only the logits that a sketch of the output matrix (194 MiB) cannot rule out, or all of them\n"
    "  --mmproj FILE             accept images: the vision encoder of the model (mmproj-BF16.gguf). It takes no memory before the first image. Not with --concurrent\n"
    "experts:\n"
    "  --experts auto|vram|host|cache   (auto)  all in VRAM, all in host memory, or the most used ones in VRAM\n"
    "  --vram-room MiB           the cache takes all VRAM but this much, whoever holds the rest: it gives memory back when other programs need it and takes it again when they are done\n"
    "  --cache-reserve MiB (512) without --vram-room, or when the driver does not count the VRAM in use: left free at the start, the size stays\n"
    "  --cache-slots N           a fixed number of experts per layer instead\n"
    "  --cache-profile FILE      how often the experts are used: the first ones to load      --cache-halflife X (125)  tokens after which a use counts half\n"
    "  --miss-lanes N (8)        this many workgroups compute the missing experts and keep them; 0: all read them, and copies refill the cache\n"
    "speculative decoding with the model's MTP block (up to 3 drafts per round, as many as pay):\n"
    "  --no-spec                 one token per pass\n"
    "  --spec K                  always K drafts, 1 to 4; with --spec-adaptive: up to K\n"
    "  --spec-gate 0|1|LEVELS    (1)  how sure the drafts of a sampled request must be to be computed and to be verified: c2,c3[,c4],v2,v3[,v4]. 0: the measured acceptance alone\n"
    "                            decides how many there are\n"
    "  --spec-copy N (24)        when the last N tokens occurred before, propose those that followed them there; 0: never\n"
    "  --mtp-file GGUF           take the MTP block from this file instead of the model\n"
    "  --mtp-vocab V (32768)     tokens that can be drafted: the first ones of --mtp-list FILE (config/draft_vocab_agent.i32), and as the last\n"
    "  --mtp-request-rows N (2048)   of them tokens of the prompt that are not in the list\n"
    "conversations:\n"
    "  --prefix-reuse            keep the state of the engine between requests: a request only evaluates what its prompt does not share with the last one\n"
    "  --prefix-cache-mib N (1536)   host memory for states inside a prompt (about 66 MiB each), one every --prefix-interval N (2048) positions\n"
    "  --sessions N (1)          conversations to keep (with --prefix-reuse). One lives in the engine, the others are parked in pinned host memory. A request belongs to the one with\n"
    "                            the longest common prefix, or to that of its X-Maavo-Session header\n"
    "  --park-mib N (4096)       memory for parked ones, taken when it is needed; --park-prealloc: at the start\n"
    "  --park-ckpts N (3)        states inside the prompt that a parked one keeps, at least 2 (about 63 MiB each, not pinned)\n"
    "  --park-full               copy all of a conversation every time it is parked, not only what is new\n"
    "  --evict-policy predict|lru   (predict)  which one goes when there is no room: the one whose next request is expected last, or the least recently used\n"
    "  --park-spill-gib N (16)   it goes to a file, up to N GiB in all, and is read back with its next request; 0: it is lost\n"
    "  --park-spill-dir DIR      ($XDG_CACHE_HOME/maavo/park or ~/.cache/maavo/park)      --park-spill-threads N (4)   reads and writes at once\n"
    "requests side by side:\n"
    "  --concurrent N (0)        decode up to N (2 to 4) requests in shared passes, with prefills in pieces between them. Needs --prefix-reuse and --sessions N or more (N + 2 is better)\n"
    "  --conc-pool-mib N (2048)  VRAM for the keys and values of the others (32K positions: 838 MiB as F16, 476 MiB as int8); the expert cache gives it up\n"
    "  --conc-chunk N (1024)     tokens of a piece, even      --conc-phi X (0.5)   share of the time that a prefill gets while others decode\n"
    "  --conc-prefill-wait-ms X (1000)   a new prompt waits up to this long while others decode\n"
    "  --sampled-alone           a sampled request never shares a pass, so that its reply depends on nothing but the request and its seed\n";

bool fake_option(ArgReader& r, Args& a) {
    if (r.option == "--fake") a.fake = true;
    else if (r.option == "--fake-slow") a.fake = a.fake_slow = true;
    else if (r.option == "--fake-images") a.fake = a.fake_images = true;
    else if (r.option == "--ctx") r.number(a.eo.max_ctx, 1);
    else return false;
    return true;
}

bool engine_option(ArgReader& r, Args& a) {
    using namespace engine;
    const std::string& s = r.option;
    EngineOptions& eo = a.eo;
    server::EngineBackendOptions& bo = a.bo;
    int n = 0;
    if (s == "--model") r.text(a.model);
    else if (s == "--kv-int8") r.number(eo.kv_int8, 0, 1);
    else if (s == "--wgs") r.number(eo.wgs, 0);
    else if (s == "--exec") r.choice<ExecMode>(eo.exec, {{"window", ExecMode::Window}, {"ops", ExecMode::Ops}});
    else if (s == "--prefill") r.choice<bool>(bo.batched_prefill, {{"batched", true}, {"teacher", false}});
    else if (s == "--prefill-chunk") r.number(eo.prefill_chunk, 1);
    else if (s == "--head") r.choice<bool>(eo.screened_head, {{"screened", true}, {"full", false}});
    else if (s == "--mmproj") r.text(eo.mmproj);
    else if (s == "--experts") r.choice<ExpertMode>(eo.experts, {{"auto", ExpertMode::Auto}, {"vram", ExpertMode::Vram}, {"host", ExpertMode::HostPinned}, {"cache", ExpertMode::Cache}});
    else if (s == "--vram-room") r.number(eo.vram_room_mib, 0);
    else if (s == "--cache-reserve") r.number(eo.cache_reserve_mib, 0);
    else if (s == "--cache-slots") r.number(eo.cache_slots, 0);
    else if (s == "--cache-profile") r.text(eo.cache_profile);
    else if (s == "--cache-halflife") r.number(eo.cache_halflife, 1, 1e9);
    else if (s == "--miss-lanes") r.number(eo.miss_lanes, 0);
    else if (s == "--no-spec") a.drafts = 0;
    else if (s == "--spec") r.number(a.drafts, 0, kMaxDrafts);
    else if (s == "--spec-adaptive") a.adaptive = true;
    else if (s == "--spec-gate") r.text(a.gate);
    else if (s == "--spec-copy") r.number(a.copy_min, 0);
    else if (s == "--mtp-file") r.text(eo.mtp_file);
    else if (s == "--mtp-vocab") r.number(eo.mtp_vocab, 1);
    else if (s == "--mtp-list") r.text(eo.mtp_vocab_list);
    else if (s == "--mtp-request-rows") r.number(eo.mtp_request_rows, 0);
    else if (s == "--prefix-reuse") bo.prefix_reuse = true;
    else if (s == "--prefix-cache-mib") r.number(eo.prefix_cache_mib, 1);
    else if (s == "--prefix-interval") r.number(eo.prefix_interval, 1);
    else if (s == "--sessions") r.number(bo.max_sessions, 1);
    else if (s == "--park-mib") { if (r.number(n, 256)) bo.park_mib = static_cast<std::size_t>(n); }
    else if (s == "--park-prealloc") bo.park_prealloc = true;
    else if (s == "--park-ckpts") r.number(bo.park_ckpts, 2);
    else if (s == "--park-full") bo.park_incremental = false;
    else if (s == "--evict-policy") r.choice<bool>(bo.evict_lru, {{"predict", false}, {"lru", true}});
    else if (s == "--park-spill-gib") { if (r.number(n, 0)) { bo.spill_gib = static_cast<std::size_t>(n); bo.spill_required = n > 0; } }
    else if (s == "--park-spill-dir") { r.text(bo.spill_dir); bo.spill_required = true; }
    else if (s == "--park-spill-threads") r.number(bo.spill_threads, 1, 16);
    else if (s == "--concurrent") { if (r.number(a.co.max_active, 0, 4) && a.co.max_active == 1) r.fail("--concurrent needs 2 to 4 requests, or 0 for one at a time"); }
    else if (s == "--conc-pool-mib") { if (r.number(n, 64)) a.co.pool_mib = static_cast<std::size_t>(n); }
    else if (s == "--conc-chunk") { if (r.number(a.co.chunk, 2) && a.co.chunk % 2) r.fail("--conc-chunk must be even"); }
    else if (s == "--conc-phi") r.number(a.co.phi, 0.01, 1);
    else if (s == "--conc-prefill-wait-ms") r.number(a.co.prefill_wait_ms, 0, 1e9);
    else if (s == "--sampled-alone") bo.sampled_alone = true;
    else return false;
    a.for_engine = s;
    return true;
}

// What the options mean together; returns what is wrong with them, or nothing.
std::string settle(Args& a) {
    if (a.fake) return a.for_engine.empty() ? "" : a.for_engine + " does nothing with --fake";
    if (a.model.empty()) return "needs --model or --fake";
    engine::EngineOptions& eo = a.eo;
    server::EngineBackendOptions& bo = a.bo;
    bo.ctx = eo.max_ctx;
    if (!a.serve.model_id.empty()) bo.model_name = a.serve.model_id;
    if (!bo.batched_prefill) eo.prefill_chunk = 0;
    if (!bo.prefix_reuse) eo.prefix_cache_mib = 0;
    if (!bo.spill_gib) bo.spill_required = false;
    if (eo.exec == engine::ExecMode::Ops && a.drafts > 0) return "--spec needs --exec window";
    bo.speculative = a.drafts != 0 && eo.exec == engine::ExecMode::Window;
    engine::SpecConfig& sc = bo.spec;
    if (a.drafts > 0) sc.k = sc.kmax = a.drafts;
    if (a.drafts > 0 && !a.adaptive) {   // this many, whatever the drafts are worth
        if (!a.gate.empty() && a.gate != "0") return "--spec-gate decides how many drafts there are: with --spec it needs --spec-adaptive";
        sc.adaptive = false;
        sc.gate = {};
        sc.copy_min = 0;
    }
    if (!a.gate.empty() && !sampling::DraftGate::parse(a.gate, sc.gate)) return "--spec-gate must be 0, 1 or levels from 0 to 1 (c2,c3,v2,v3 or c2,c3,c4,v2,v3,v4), not " + a.gate;
    if (a.copy_min >= 0) sc.copy_min = a.copy_min;
    eo.mtp = bo.speculative;
    if (!eo.mtp) eo.mtp_file.clear();
    if (a.co.max_active) {
        if (!eo.mmproj.empty()) return "--mmproj does not work with --concurrent: its scheduler has no images";
        eo.cache_reserve_mib += static_cast<int>(a.co.pool_mib) + a.co.max_active * 80 + 64;   // what the scheduler allocates after the engine is open: the page pool, a recurrent state of 78 MiB per request
    }
    return "";
}

std::unique_ptr<server::GenerateBackend> fake_backend(const Args& a) {
    const std::string line = "This is the maavo fake backend: no model is loaded.";
    std::string reply = line;
    for (int i = 1; a.fake_slow && i < 20; ++i) reply += " " + line;
    auto b = std::make_unique<server::FakeBackend>(qwen4::chat_format(), [reply](const std::string&) { return reply; }, a.eo.max_ctx);
    b->set_supports_images(a.fake_images);
    if (a.fake_slow) { b->set_token_delay_ms(10); b->set_prefill_delay(512, 300); }
    return b;
}

#ifdef MAAVO_SERVER_WITH_ENGINE
int run_engine(const Args& a) {
    std::string error;
    const auto failed = [&](const char* what) { std::fprintf(stderr, "%s: %s\n", what, error.c_str()); return 1; };
    const auto file = gguf::GgufFile::open(a.model, error);
    if (!file) return failed("cannot open model");
    const auto tokenizer = tok::Tokenizer::from_gguf(*file, error);
    if (!tokenizer) return failed("tokenizer");
    server::ServerOptions so;
    if (a.eo.exec == engine::ExecMode::Window && !a.serve.no_default_sampling && !server::default_sampling_from_gguf(*file, so, error)) return failed("default sampling");
    const auto eng = engine::Engine::open(*file, a.eo, error);
    if (!eng) return failed("engine");
    const auto backend = server::EngineBackend::create(*eng, *tokenizer, a.bo, error);
    if (!backend) return failed("backend");
    if (!a.co.max_active) return server::serve(*backend, a.serve, so);
    const auto concurrent = server::ConcurrentBackend::create(*backend, a.co, error);
    if (!concurrent) return failed("backend");
    return server::serve(*concurrent, a.serve, so);
}
#else
int run_engine(const Args&) {
    std::fprintf(stderr, "this maavo-server was built without the engine (MAAVO_GPU off): only --fake is available\n");
    return 2;
}
#endif

} // namespace

int main(int argc, char** argv) {
    Args a;
    ArgReader r(argc, argv);
    while (r.next()) {
        if (r.option == "--help") { std::printf(kUsage, server::kServeUsage); return 0; }
        if (!server::serve_option(r, a.serve) && !fake_option(r, a) && !engine_option(r, a)) r.unknown();
    }
    if (r.error.empty()) r.error = settle(a);
    if (!r.error.empty()) {
        std::fprintf(stderr, "maavo-server: %s (--help lists the options)\n", r.error.c_str());
        return 2;
    }
    if (std::string reason; !platform::net_available(reason)) { std::fprintf(stderr, "sockets %s\n", reason.c_str()); return 1; }
    return a.fake ? server::serve(*fake_backend(a), a.serve) : run_engine(a);
}
