#pragma once
// One open engine shared by the subtests of a maavo_gpu_tests process.
//
// Opening an engine costs 35 to 123 s (pinned expert store, expert-cache seeding, module loads), so subtests that use the same model and the same options must not open
// their own. pool_engine() keeps ONE engine (and its GgufFile) alive; a request with the same model and options returns it after Engine::reset(), a request with other
// model or options closes it first (two engines never coexist: the cache takes the free VRAM, and two mapped models make this 32 GB host swap).
//
// Order independence: Engine::reset() restores the sequence state exactly (bit-identical to a fresh engine); what survives is the expert-cache residency and policy
// history, which only change timing and hit counters, never results (cache_miss_lane_bit_exact). A subtest that reads cache or prefix counters calls
// cache_reset_stats() itself. The pool also clears the debug hook, the prefill tap and the cancel callback, so a subtest cannot leak those into the next one.
// A subtest that needs a fresh engine (open / close behaviour, VMM cycles) simply opens its own and must call pool_close() first so that two engines never coexist.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "core/gguf/gguf.h"
#include "core/tokenizer/tokenizer.h"
#include "models/qwen4/engine/engine.h"
#include "gpu_room.h"

namespace gputest {

inline std::string find_iq2_model() {
    if (const char* e = std::getenv("MAAVO_IQ2_MODEL")) return e;
    const char* home = std::getenv("HOME");
    if (!home) return {};
    const std::filesystem::path c = std::filesystem::path(home) / "ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf";
    std::error_code ec;
    return std::filesystem::exists(c, ec) ? c.string() : std::string();
}

inline std::string find_iq4xs_model() {
    if (const char* e = std::getenv("MAAVO_IQ4XS_MODEL")) return e;
    const char* home = std::getenv("HOME");
    if (!home) return {};
    std::error_code ec;
    const std::filesystem::path snaps = std::filesystem::path(home) / ".cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots";
    if (!std::filesystem::is_directory(snaps, ec)) return {};
    for (const auto& d : std::filesystem::directory_iterator(snaps, ec)) {
        const std::filesystem::path c = d.path() / "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
        if (std::filesystem::exists(c, ec)) return c.string();
    }
    return {};
}

// The canonical UD-IQ2_XXS window-mode engine with the MTP block: every subtest that does not need anything special uses exactly these options, so they all share one open engine.
// (Window tests, spec_ exactness, spec-sampling tests, the quick tier.)
// MAAVO_TEST_REQUEST_ROWS=N runs the speculation, session, scheduler, image and variant tests with N draft rows that follow the request.
inline void draft_head_env(maavo::engine::EngineOptions& eo) {
    if (const char* e = std::getenv("MAAVO_TEST_REQUEST_ROWS")) eo.mtp_request_rows = std::atoi(e);
}

inline maavo::engine::EngineOptions iq2w_options(int mtp_vocab = 8192) {
    maavo::engine::EngineOptions eo;
    eo.prefill_chunk = 0;   // batched prefill (default) is not under test here
    eo.max_ctx = 2304;      // the long-context window test needs this; the other tests only use short sequences (KV is addressed by position, the capacity changes nothing they compute)
    eo.verbose = false;
    eo.exec = maavo::engine::ExecMode::Window;
    eo.mtp = true;
    eo.mtp_vocab = mtp_vocab;
    eo.mtp_vocab_list = "config/draft_vocab_corpus.i32";
    draft_head_env(eo);
    return eo;
}

// The ways a sampled speculative round can run. The first one is the reference of the others; an engine runs the second one unless a test says otherwise, which a RoundModes undoes at its end.
struct RoundModes {
    static constexpr maavo::engine::RoundMode all[] = {maavo::engine::RoundMode::Stepwise, maavo::engine::RoundMode::Fused, maavo::engine::RoundMode::FusedOverflow};
    static const char* name(maavo::engine::RoundMode m) { return m == all[0] ? "stepwise" : m == all[1] ? "fused" : "fused with overflows"; }
    maavo::engine::Engine& e;
    ~RoundModes() { e.debug_rounds(maavo::engine::RoundMode::Fused); }
};

struct Pool {
    std::string model, key;
    std::unique_ptr<maavo::gguf::GgufFile> file;
    std::unique_ptr<maavo::tok::Tokenizer> tk;
    std::unique_ptr<maavo::engine::Engine> eng;
    int opens = 0, reuses = 0;
    std::shared_ptr<void> store;    // the pinned expert store (cache mode) of the last engine: kept across engine lifetimes so that the next engine of the same model skips the 9 to 15 s of pinning
    std::string store_model;        // model (first shard path) the store belongs to; a store of another model is released before the next one is pinned (two do not fit the host memory)
};
inline Pool& pool() { static Pool p; return p; }

// Every field a test may vary (the string is compared, so a field missing here would make two different engines look equal: add new EngineOptions fields).
inline std::string options_key(const maavo::engine::EngineOptions& o) {
    std::ostringstream s;
    s << o.max_ctx << '|' << static_cast<int>(o.experts) << '|' << static_cast<int>(o.exec) << '|' << o.wgs << o.prof << o.miss_lanes << '|' << o.streamers.workgroups << '|' << o.streamers.depth << '|' << o.streamers.mib << '|' << o.mtp << '|' << o.mtp_vocab << '|' << o.mtp_request_rows << '|'
      << o.mtp_file << '|' << o.mtp_vocab_list << '|' << o.cache_slots << '|' << o.mtp_slots << '|' << o.cache_reserve_mib << '|' << o.vram_room_mib << '|' << o.cache_halflife << '|' << o.cache_profile << '|'
      << o.cache_audit << '|' << o.cache_admit_margin << '|' << o.prefill_chunk << '|' << o.prefill_prof << '|' << o.kv_int8 << '|' << o.kv_int8_auto_ctx << '|'
      << o.kv_initial_positions << '|' << o.kv_grow_step << '|' << o.prefix_cache_mib << '|' << o.prefix_interval << '|' << o.mmproj;
    return s.str();
}

// Drops the held pinned expert store (frees the pinned host memory once no engine uses it). Called at the end of main, and by tests that need the host memory (the CPU reference model).
inline void pool_release_store() {
    Pool& p = pool();
    p.store.reset();
    p.store_model.clear();
}

// Closes the pooled engine, its tokenizer and the model file (call before a test opens an engine of its own, and at the end of main). The pinned store stays (pool_release_store).
inline void pool_close() {
    Pool& p = pool();
    p.eng.reset();
    p.tk.reset();
    if (p.file) p.file->evict_cache();   // the next engine pins up to 17 GB: clean page cache of this model in the way makes that slow (engine.cpp, allocate)
    p.file.reset();
    p.model.clear();
    p.key.clear();
}

// The model file of the pool (kept open while the same path is asked for). nullptr and err on failure.
inline maavo::gguf::GgufFile* pool_file(const std::string& path, std::string& err) {
    Pool& p = pool();
    if (p.file && p.model == path) return p.file.get();
    pool_close();
    p.file = maavo::gguf::GgufFile::open(path, err);
    if (!p.file) return nullptr;
    p.model = path;
    return p.file.get();
}

// Opens an engine on `file` for a test that manages its own engine (open / close behaviour, several options in a row). Closes the pooled engine first (two engines never coexist), and takes part in the
// sharing of the pinned expert store: an engine of the same model as the previous one reuses its store (EngineStats::shared_store_reused), another model releases it first.
inline std::unique_ptr<maavo::engine::Engine> open_engine(const maavo::gguf::GgufFile& file, maavo::engine::EngineOptions eo, std::string& err) {
    eo.cache_reserve_mib = std::max(eo.cache_reserve_mib, reserve_mib());
    if (eo.wgs == 0) eo.wgs = workgroups();
    Pool& p = pool();
    const std::string model = file.shards().front().path;
    if (p.eng) { p.eng.reset(); p.key.clear(); }
    const char* sh = std::getenv("MAAVO_STORE_SHARE");   // store sharing is opt-in (engine.cpp, find_pinned_store): without it two stores would coexist (2 x 17 GB on a 30 GB machine)
    const bool share = sh && *sh && *sh != '0';
    if (!share || p.store_model != model) { p.store.reset(); p.store_model = model; }
    auto e = maavo::engine::Engine::open(file, eo, err);
    if (e) { auto h = e->expert_store_handle(); if (h) p.store = h; }
    return e;
}

// An open engine for (path, options), reset to the start of a sequence. nullptr and err when the engine does not open (the caller reports it, as before).
inline maavo::engine::Engine* pool_engine(const std::string& path, const maavo::engine::EngineOptions& eo, std::string& err) {
    Pool& p = pool();
    const std::string key = options_key(eo);
    if (p.eng && p.model == path && p.key == key) {
        ++p.reuses;
        p.eng->set_debug_hook(nullptr);
        if (p.eng->prefill_available()) p.eng->set_prefill_tap(nullptr);
        p.eng->set_prefill_cancel(nullptr);
        p.eng->reset();
        return p.eng.get();
    }
    p.eng.reset();
    p.key.clear();
    maavo::gguf::GgufFile* f = pool_file(path, err);
    if (!f) return nullptr;
    p.eng = open_engine(*f, eo, err);
    if (!p.eng) return nullptr;
    p.key = key;
    ++p.opens;
    return p.eng.get();
}

// Tokenizer of the pooled model file.
inline maavo::tok::Tokenizer* pool_tokenizer(std::string& err) {
    Pool& p = pool();
    if (!p.file) { err = "pool_tokenizer: no model file open"; return nullptr; }
    if (!p.tk) p.tk = maavo::tok::Tokenizer::from_gguf(*p.file, err);
    return p.tk.get();
}

// Tensors of two Engine::state_snapshot()s that differ in any bit; prints the first five
inline int state_diff(const std::vector<maavo::engine::Engine::StateTensor>& a, const std::vector<maavo::engine::Engine::StateTensor>& b, const char* what = "snapshots") {
    if (a.size() != b.size()) { std::printf("       %s: %zu and %zu state tensors\n", what, a.size(), b.size()); return 1 << 20; }
    int d = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].name != b[i].name || a[i].layer != b[i].layer || a[i].data.size() != b[i].data.size() || (!a[i].data.empty() && std::memcmp(a[i].data.data(), b[i].data.data(), a[i].data.size() * 4) != 0))
            if (d++ < 5) std::printf("       %s: state differs: %s layer %d\n", what, a[i].name.c_str(), a[i].layer);
    return d;
}

}   // namespace gputest
