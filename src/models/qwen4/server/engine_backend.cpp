#include "models/qwen4/server/engine_backend.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>

#include "core/image_ids.h"
#include "models/qwen4/ref/vision.h"
#include "models/qwen4/engine/spec.h"
#include "platform/platform.h"
#include "platform/platform_spill.h"
#include "server/image_input.h"
#include "models/qwen4/server/prefix_plan.h"

namespace maavo::server {

namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
}

std::unique_ptr<EngineBackend> EngineBackend::create(engine::Engine& engine, const tok::Tokenizer& tokenizer, const EngineBackendOptions& opt, std::string& error) {
    if (opt.speculative) {
        if (engine.exec_mode() != engine::ExecMode::Window) { error = "speculative decoding needs --exec window"; return nullptr; }
        if (!engine.mtp_enabled()) { error = "speculative decoding needs the engine to be opened with the MTP draft"; return nullptr; }
        if (opt.spec_k < 1 || opt.spec_k > 3) { error = "spec_k must be 1..3"; return nullptr; }
        if (opt.spec_sampled_k < 0 || opt.spec_sampled_k > 3) { error = "spec_sampled_k must be 0..3"; return nullptr; }
        if (opt.prefix_reuse && !engine.prefix_cache_enabled()) { error = "prefix reuse together with the MTP draft needs the engine's prefix cache (EngineOptions::prefix_cache_mib)"; return nullptr; }
    }
    if (const cpu::ref::VisionConfig* vc = engine.vision_config()) {   // M11.3b: the server preprocesses images without the vision file: both must mean the same picture
        const cpu::ref::VisionConfig& ip = image_preprocessing();
        if (vc->patch != ip.patch || vc->merge != ip.merge || vc->mean != ip.mean || vc->std != ip.std) { error = "the vision file (--mmproj) needs another image preprocessing than this server does"; return nullptr; }
        if (tokenizer.encode("<|image_pad|>", true, false) != std::vector<std::int32_t>{kImagePadId}) { error = "the model's vocabulary has no <|image_pad|> with id " + std::to_string(kImagePadId) + ": it does not take images"; return nullptr; }
        if (!opt.batched_prefill) { error = "images (--mmproj) need the batched prefill"; return nullptr; }
    }
    // prefix reuse without window mode is allowed: Continue works in every mode, Rollback is only planned in window mode (window_start()).
    if (opt.speculative && opt.spec_adaptive) {   // a bad MAAVO_SPEC_GATE stops the start instead of failing every sampled request
        try { (void)engine::env_draft_gate(); }
        catch (const std::exception& e) { error = e.what(); return nullptr; }
    }
    std::unique_ptr<EngineBackend> be(new EngineBackend(engine, tokenizer, opt));
    if (opt.max_sessions > 1) {   // M10.2: refused with the reason when the engine cannot park (no silent single-session fallback)
        if (!opt.prefix_reuse || !engine.prefix_cache_enabled()) { error = "sessions (max_sessions > 1) need prefix reuse with the engine's prefix cache (--prefix-reuse)"; return nullptr; }
        if (opt.park_ckpts < 2) { error = "park_ckpts must be >= 2 for prompt and settled decode"; return nullptr; }
        if (!engine.park_configure(opt.park_mib << 20, opt.park_prealloc, error)) { error = "sessions: " + error; return nullptr; }
        be->park_ok_ = true;
        if (opt.spill_gib > 0) {   // M10.6a
            std::string why;
            if (!be->spill_setup(why)) {
                if (opt.spill_required) { error = "park spill: " + why; return nullptr; }
                be->spill_note_ = why;   // reported by describe() and the startup line; sessions run without the NVMe tier
            }
        }
    }
    return be;
}

// M10.6a: the spill directory of this run, after removing the run directories of processes that no longer run
bool EngineBackend::spill_setup(std::string& why) {
    std::string base = opt_.spill_dir;
    if (base.empty()) {
        const std::string c = platform::user_cache_dir(why);
        if (c.empty()) return false;
        base = c + "/maavo/park";
    }
    std::string note;
    if (!platform::spill_prepare_dir(base, note, why)) return false;
    std::vector<std::string> names;
    int stale = 0;
    if (platform::spill_list_dir(base, names, why)) {
        for (const std::string& n : names) {
            if (n.rfind("run-", 0) != 0) continue;
            const long pid = std::strtol(n.c_str() + 4, nullptr, 10);
            if (pid <= 0 || pid == platform::spill_process_id() || platform::spill_process_alive(pid)) continue;
            std::vector<std::string> files;
            std::string e;
            const std::string d = base + "/" + n;
            if (platform::spill_list_dir(d, files, e))
                for (const std::string& fn : files) platform::spill_remove(d + "/" + fn, e);
            if (platform::spill_remove_dir(d, e)) ++stale;
        }
    }
    spill_nonce_ = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^ (static_cast<std::uint64_t>(platform::spill_process_id()) << 40);
    spill_run_dir_ = base + "/run-" + std::to_string(platform::spill_process_id()) + "-" + std::to_string(spill_nonce_ & 0xFFFFFFFFu);
    if (!platform::make_directories(spill_run_dir_)) { why = "cannot create " + spill_run_dir_; spill_run_dir_.clear(); return false; }
    if (!e_.spill_configure(opt_.spill_threads, why)) { std::string e; platform::spill_remove_dir(spill_run_dir_, e); spill_run_dir_.clear(); return false; }
    spill_note_ = note + (stale ? ", removed " + std::to_string(stale) + " stale run dir(s)" : "");
    spill_on_ = true;
    return true;
}

EngineBackend::~EngineBackend() {
    if (spill_run_dir_.empty()) return;
    for (auto& [id, s] : sessions_) if (s.spill) spill_drop_file(s);
    std::string e;
    platform::spill_remove_dir(spill_run_dir_, e);
}

namespace {
int lcp_of(const std::vector<std::int32_t>& a, const std::vector<std::int32_t>& b) {
    const std::size_t n = std::min(a.size(), b.size());
    std::size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return static_cast<int>(i);
}
double mib(std::size_t b) { return static_cast<double>(b) / 1048576.0; }
}   // namespace

std::string EngineBackend::pick_victim(const std::string& protect, bool include_active, int kind) const {
    const double now = now_ms();
    auto size_of = [&](const Session& s) -> std::size_t { return s.park ? engine::Engine::parked_pinned_bytes(*s.park) : 0; };
    std::string best;
    // kind 1: a pool eviction frees pool pages, so only sessions that hold some (a spilled session, or the live one without an image unless it is a candidate itself); kind 2: spilled only
    auto eligible = [&](const std::string& id, const Session& s) {
        if (id == protect || (id == active_ && !include_active)) return false;
        if (kind == 1) return id == active_ || s.park != nullptr;
        if (kind == 2) return s.spill != nullptr;
        return true;
    };
    if (opt_.evict_lru) {
        for (const auto& [id, s] : sessions_)
            if (eligible(id, s) && (best.empty() || s.last_used < sessions_.at(best).last_used)) best = id;
        return best;
    }
    // Predicted next use: last arrival + the session's own mean inter-arrival gap (the mean over all sessions when it has none yet). The session expected furthest away goes first; under
    // round robin that is the one that just ran, which LRU would keep and then evict the next agent in turn. With no estimate at all, the largest image goes first.
    double best_t = 0;
    bool best_known = false;
    for (const auto& [id, s] : sessions_) {
        if (!eligible(id, s)) continue;
        double gap = s.gaps > 0 ? s.gap : (global_gaps_ > 0 ? global_gap_ : -1);
        const bool known = gap >= 0 && s.last_t >= 0;
        const double t = known ? s.last_t + gap : 0;
        bool take;
        if (best.empty()) take = true;
        else if (known != best_known) take = !known;                         // an unpredictable session goes before a predictable one
        else if (known) take = t > best_t || (t == best_t && s.last_used < sessions_.at(best).last_used);
        else take = size_of(s) > size_of(sessions_.at(best)) || (size_of(s) == size_of(sessions_.at(best)) && s.last_used < sessions_.at(best).last_used);
        if (take) { best = id; best_t = t; best_known = known; }
    }
    (void)now;
    return best;
}

bool EngineBackend::evict_lru(GenResult& r, const char* why, const std::string& protect) {
    const std::string vid = pick_victim(protect, false, std::strcmp(why, "count") == 0 ? 0 : 1);
    if (vid.empty()) return false;
    evict_session(r, why, vid, protect);
    return true;
}

namespace {
void add_timing(GenResult& r, const char* k, double v) {   // summed when one request records it more than once (several spills)
    for (auto& kv : r.timing) if (kv.first == k) { kv.second += v; return; }
    r.timing.emplace_back(k, v);
}
}   // namespace

void EngineBackend::spill_drop_file(Session& s) {
    if (!s.spill) return;
    std::string e;
    if (!platform::spill_remove(s.spill->path, e)) std::fprintf(stderr, "park spill: %s\n", e.c_str());
    spill_used_ -= std::min(spill_used_, s.spill->bytes);
    s.spill.reset();
}

bool EngineBackend::spill_session(GenResult& r, Session& s, const engine::Engine::ParkedState* img, const std::string& protect) {
    const std::vector<std::int32_t> hist = img ? engine::Engine::parked_history(*img) : e_.sequence();
    const std::size_t est = (img ? engine::Engine::parked_pinned_bytes(*img) : e_.park_need(nullptr)) + static_cast<std::size_t>(img ? engine::Engine::parked_ckpts(*img) : std::min(opt_.park_ckpts, e_.prefix_info().n_ckpt)) * e_.prefix_info().ckpt_bytes +
                            hist.size() * 4 + (std::size_t(4) << 20);
    const std::size_t budget = debug_spill_budget_ ? std::max(debug_spill_budget_, est) : opt_.spill_gib << 30;
    std::string err;
    auto fail = [&](const std::string& why) {
        ++spill_fail_n_;
        r.tags.emplace_back("spill_error", "\"" + why + "\"");
        std::fprintf(stderr, "park spill: session %s (%zu tokens) not spilled: %s\n", s.id.c_str(), hist.size(), why.c_str());
        return false;
    };
    if (hist.empty()) return fail("nothing to spill");
    if (est > budget) return fail("the image (about " + std::to_string(est >> 20) + " MiB) is larger than the spill budget (" + std::to_string(budget >> 20) + " MiB)");
    while (spill_used_ + est > budget) {   // older spilled sessions make room (the policy's choice among them)
        const std::string vid = pick_victim(protect, false, 2);
        if (vid.empty()) break;
        Session& v = sessions_[vid];
        r.tags.emplace_back("evicted", vid + "(spill budget," + std::to_string(v.spill->history.size()) + "tok," + std::to_string(v.spill->bytes >> 20) + "MiB)");
        ++spill_evict_n_;
        spill_drop_file(v);
        sessions_.erase(vid);
    }
    if (spill_used_ + est > budget) return fail("spill budget full (" + std::to_string(spill_used_ >> 20) + " of " + std::to_string(budget >> 20) + " MiB used)");
    std::uint64_t free_b = 0;
    if (!platform::spill_free_bytes(spill_run_dir_, free_b, err)) return fail(err);
    if (free_b < est + (std::size_t(1) << 30)) return fail("disk nearly full: " + std::to_string(free_b >> 20) + " MiB free, the image needs about " + std::to_string(est >> 20) + " MiB plus 1 GiB kept free");
    ++spill_seq_;
    const std::string path = spill_run_dir_ + "/" + s.id + "-" + std::to_string(spill_seq_) + ".park";
    const std::uint64_t tag = spill_nonce_ * 0x9E3779B97F4A7C15ull + spill_seq_;
    engine::Engine::SpillIo io;
    if (!e_.spill_write(img, path, tag, opt_.park_ckpts, io, err)) return fail(err);
    auto sp = std::make_shared<Session::Spilled>();
    sp->path = path;
    sp->history = hist;
    sp->tag = tag;
    sp->bytes = io.bytes;
    s.spill = std::move(sp);
    spill_used_ += io.bytes;
    ++spill_n_;
    r.tags.emplace_back("spilled", s.id + "(" + std::to_string(io.n_past) + "tok," + std::to_string(io.bytes >> 20) + "MiB," + (io.from_device ? "vram" : "pool") + ")");
    add_timing(r, "spill_ms", io.ms);
    add_timing(r, "spill_io_ms", io.io_ms);
    add_timing(r, "spill_mib", mib(io.bytes));
    add_timing(r, "spill_tok", io.n_past);
    return true;
}

void EngineBackend::evict_session(GenResult& r, const char* why, const std::string& vid, const std::string& protect) {
    auto v = sessions_.find(vid);
    if (v->second.spill) {   // a spilled session (only a count eviction picks one): it goes with its file
        r.tags.emplace_back("evicted", v->first + "(" + why + "," + std::to_string(v->second.spill->history.size()) + "tok,spilled " + std::to_string(v->second.spill->bytes >> 20) + "MiB)");
        spill_drop_file(v->second);
        sessions_.erase(v);
        return;
    }
    // M10.6a: a pool eviction writes the image to the spill tier; the session stays (spilled) and its pool pages go back
    if (spill_on_ && std::strcmp(why, "count") != 0 && v->second.park && spill_session(r, v->second, v->second.park.get(), protect)) {
        v->second.park.reset();
        return;
    }
    const std::size_t pinned = v->second.park ? engine::Engine::parked_pinned_bytes(*v->second.park) : 0;
    const int np = v->second.park ? static_cast<int>(engine::Engine::parked_history(*v->second.park).size()) : 0;
    r.tags.emplace_back("evicted", v->first + "(" + why + "," + std::to_string(np) + "tok," + std::to_string(pinned >> 20) + "MiB)");
    sessions_.erase(v);   // its pages go back to the pool, its checkpoints are freed: the next request of that agent prefills from scratch
}

void EngineBackend::park_active(GenResult& r, bool keep_live, const std::string& protect) {
    if (active_.empty()) return;
    auto it = sessions_.find(active_);
    if (it == sessions_.end()) { active_.clear(); return; }
    // the live session may still hold the image it was unparked from: an incremental park (M10.2b) tops it up with the rows written since
    engine::Engine::ParkedPtr prev = std::move(it->second.park);
    const std::size_t need = e_.park_need(prev.get());
    // nothing evaluated (a reset after an error, or a cancelled first prefill): nothing to keep. M10.6a fix: an incremental park whose new rows fit in the image's last page also
    // needs 0 extra bytes; before, such a session was dropped as "empty".
    if (need == 0 && !e_.park_is_incremental(prev.get())) {
        r.tags.emplace_back("dropped", active_ + "(empty)");
        sessions_.erase(it);
        active_.clear();
        if (!keep_live) e_.reset();
        return;
    }
    // A fork must leave the live state usable by the new session. No pool eviction can
    // help when even an otherwise empty pool cannot hold the outgoing image.
    const auto budget = e_.park_pool_info().budget;
    const auto total = need + (prev && e_.park_is_incremental(prev.get()) ? engine::Engine::parked_pinned_bytes(*prev) : 0);
    if (total > budget) {
        if (!spill_on_ || !spill_session(r, it->second, nullptr, protect)) {
            r.tags.emplace_back("park_error", "\"park image needs " + std::to_string(total) + " bytes, pool budget " + std::to_string(budget) + "\"");
            r.tags.emplace_back("dropped", active_ + "(oversized park)");
            sessions_.erase(it);
        }
        active_.clear();
        if (!keep_live) e_.reset();
        return;
    }
    // a full park gives the old image back first, so its pages count as free
    const std::size_t returned = (prev && !e_.park_is_incremental(prev.get())) ? engine::Engine::parked_pinned_bytes(*prev) : 0;
    it->second.park = prev;   // while sessions are compared and evicted the image stays attached to its session
    for (;;) {
        const engine::Engine::ParkPoolInfo pi = e_.park_pool_info();
        if (pi.budget - pi.used + returned >= need) break;
        // the live session is itself a candidate when it is going away (not a fork): if it is the one expected furthest away, it is dropped instead of a session that runs sooner
        const std::string vid = pick_victim(protect, !keep_live);
        if (vid.empty()) break;
        if (vid == active_) {
            if (spill_on_ && spill_session(r, it->second, nullptr, protect)) {   // M10.6a: written from VRAM; its old pool image goes back
                it->second.park.reset();
                prev.reset();
                active_.clear();
                if (!keep_live) e_.reset();
                return;
            }
            r.tags.emplace_back("dropped", active_ + "(policy)");
            sessions_.erase(it);
            active_.clear();
            if (!keep_live) e_.reset();
            return;
        }
        evict_session(r, "pool", vid, protect);
    }
    it->second.park.reset();
    engine::Engine::ParkIo io;
    std::string err;
    engine::Engine::ParkedPtr p = e_.park(keep_live, opt_.park_ckpts, io, err, std::move(prev));
    if (!p) {
        r.tags.emplace_back("park_error", "\"" + err + "\"");
        r.tags.emplace_back("dropped", active_ + "(park failed)");
        sessions_.erase(it);
        active_.clear();
        if (!keep_live) e_.reset();
        return;
    }
    it->second.park = std::move(p);
    r.tags.emplace_back("parked", active_);
    r.timing.emplace_back("park_ms", io.ms);
    r.timing.emplace_back("park_copy_ms", io.copy_ms);
    r.timing.emplace_back("park_alloc_ms", io.alloc_ms);
    r.timing.emplace_back("park_mib", mib(io.bytes));
    r.timing.emplace_back("park_tok", io.n_past);
    r.timing.emplace_back("park_ckpts", io.n_ckpt);
    r.timing.emplace_back("park_incr", io.incremental ? 1 : 0);
    active_.clear();
}

void EngineBackend::route(const std::vector<std::int32_t>& prompt, const std::string& hint, GenResult& r) {
    const double t0 = now_ms();
    const std::vector<std::int32_t> live = active_.empty() ? std::vector<std::int32_t>() : e_.sequence();
    auto hist = [&](const std::string& id, const Session& s) -> const std::vector<std::int32_t>& {
        if (s.spill) return s.spill->history;
        return (id != active_ && s.park) ? engine::Engine::parked_history(*s.park) : live;
    };
    std::string target, how;
    int target_lcp = 0;
    if (!hint.empty()) {
        if (sessions_.count(hint)) { target = hint; how = "header"; target_lcp = lcp_of(prompt, hist(hint, sessions_[hint])); }
    } else {
        // a prompt that keeps the whole prompt of a session's last request continues that session (the normal agent turn); the longest such match wins, ties go to the most recent
        int best = -1;
        std::uint64_t best_used = 0;
        for (auto& [id, s] : sessions_) {
            const std::vector<std::int32_t>& h = hist(id, s);
            if (h.empty() || s.anchor <= 0) continue;
            const int L = lcp_of(prompt, h);
            if (L < s.anchor) continue;
            if (L > best || (L == best && s.last_used > best_used)) { best = L; best_used = s.last_used; target = id; }
        }
        if (!target.empty()) { how = "prefix"; target_lcp = best; }
    }
    std::string route;
    if (!target.empty()) {
        const auto spill = sessions_.at(target).spill;
        if (target == active_) {
            // Only a continuation must match the parked candidate set. A new fork can use older live checkpoints.
            e_.limit_session_checkpoints(opt_.park_ckpts);
            route = "live";
        } else if (spill) {
            // M10.6a: restore from the spill file. The reads start before the live session is parked (they overlap the park); into the pool when it has room for this image and
            // the live session's park, so that the session keeps an image for an incremental park
            const engine::Engine::ParkPoolInfo pi = e_.park_pool_info();
            const engine::Engine::ParkedState* live_prev = active_.empty() || !sessions_.count(active_) ? nullptr : sessions_[active_].park.get();
            const std::size_t live_need = active_.empty() ? 0 : e_.park_need(live_prev);
            const bool into_pool = opt_.park_incremental && pi.budget - pi.used >= spill->bytes + live_need;
            std::string err;
            engine::Engine::SpillRestorePtr job = e_.spill_restore_begin(spill->path, spill->tag, into_pool, err);
            park_active(r, false, target);
            Session& S = sessions_.at(target);
            engine::Engine::SpillIo io;
            engine::Engine::ParkedPtr img;
            if (job && e_.spill_restore_finish(std::move(job), img, io, err)) {
                route = "spill-restore";
                ++restore_n_;
                S.park = std::move(img);
                r.timing.emplace_back("spill_restore_ms", io.ms);
                r.timing.emplace_back("spill_restore_begin_ms", io.begin_ms);
                r.timing.emplace_back("spill_restore_io_ms", io.io_ms);
                r.timing.emplace_back("spill_restore_wait_ms", io.wait_ms);
                r.timing.emplace_back("spill_restore_kv_ms", io.kv_ms);
                r.timing.emplace_back("spill_restore_mib", mib(io.bytes));
                r.timing.emplace_back("spill_restore_tok", io.n_past);
                r.timing.emplace_back("spill_restore_pool", io.into_pool ? 1 : 0);
            } else {   // the engine is reset: the session continues with a full prefill
                if (!job) e_.reset();
                route = "spill-restore-failed";
                ++restore_fail_n_;
                r.tags.emplace_back("spill_restore_error", "\"" + err + "\"");
                std::fprintf(stderr, "park spill: session %s not restored, it re-prefills: %s\n", target.c_str(), err.c_str());
            }
            spill_drop_file(S);
            active_ = target;
        } else {
            park_active(r, false, target);
            Session& S = sessions_.at(target);
            engine::Engine::ParkIo io;
            std::string err;
            if (!e_.unpark(*S.park, false, io, err, opt_.park_incremental)) {   // the engine is reset; the session continues from scratch; the image stays linked for an incremental park
                r.tags.emplace_back("unpark_error", "\"" + err + "\"");
                route = "unpark-failed";
            } else {
                route = "unpark";
                r.timing.emplace_back("unpark_ms", io.ms);
                r.timing.emplace_back("unpark_kv_ms", io.kv_ms);
                r.timing.emplace_back("unpark_copy_ms", io.copy_ms);
                r.timing.emplace_back("unpark_mib", mib(io.bytes));
                r.timing.emplace_back("unpark_tok", io.n_past);
            }
            if (route != "unpark" || !opt_.park_incremental) S.park.reset();   // a failed unpark leaves nothing to link to; otherwise the image stays (its checkpoints moved into the engine)
            active_ = target;
        }
    } else {
        // a new session (no session owns the prompt, or a new X-Maavo-Session name). It starts from the session that can give it the longest reusable prefix (a fork): the live one
        // (its state is copied out and the new session goes on with it), a parked one (unparked, its image kept), or nothing.
        std::string src;
        int best_k = 0;
        for (auto& [id, s] : sessions_) {
            if (s.spill) continue;   // M10.6a: a spilled session is not a fork source (it would need a restore first)
            const int k = (id != active_ && s.park) ? e_.park_probe(*s.park, prompt.data(), static_cast<int>(prompt.size())) : e_.prefix_probe(prompt.data(), static_cast<int>(prompt.size()));
            if (k > best_k) { best_k = k; src = id; }
        }
        const std::string id = hint.empty() ? "s" + std::to_string(next_id_++) : hint;
        if (!src.empty() && src == active_) {
            park_active(r, true, src);
            route = "fork-live";   // a failed park is in the park_error / dropped fields; the new session goes on with the live state either way
        } else if (!src.empty()) {
            park_active(r, false, src);
            engine::Engine::ParkIo io;
            std::string err;
            if (!e_.unpark(*sessions_.at(src).park, true, io, err)) {
                r.tags.emplace_back("unpark_error", "\"" + err + "\"");
                route = "fork-parked-failed";
            } else {
                route = "fork-parked";
                r.timing.emplace_back("unpark_ms", io.ms);
                r.timing.emplace_back("unpark_kv_ms", io.kv_ms);
                r.timing.emplace_back("unpark_copy_ms", io.copy_ms);
                r.timing.emplace_back("unpark_mib", mib(io.bytes));
                r.timing.emplace_back("unpark_tok", io.n_past);
            }
        } else {
            park_active(r, false, "");
            route = "new";
        }
        if (!src.empty()) r.tags.emplace_back("fork_from", src);
        while (static_cast<int>(sessions_.size()) + 1 > opt_.max_sessions)
            if (!evict_lru(r, "count", src)) break;
        Session s;
        s.id = id;
        sessions_[id] = std::move(s);
        active_ = id;
        target_lcp = best_k;
        how = hint.empty() ? "none" : "header";
    }
    Session& S = sessions_[active_];
    S.last_used = ++use_clock_;
    if (S.last_t >= 0) {   // inter-arrival history for the eviction prediction (moving average, weight 1/2 on the newest gap)
        const double gap = t0 - S.last_t;
        S.gap = S.gaps > 0 ? 0.5 * S.gap + 0.5 * gap : gap;
        ++S.gaps;
        global_gap_ = global_gaps_ > 0 ? 0.75 * global_gap_ + 0.25 * gap : gap;
        ++global_gaps_;
    }
    S.last_t = t0;
    ++S.requests;
    const engine::Engine::ParkPoolInfo pi = e_.park_pool_info();
    r.tags.emplace_back("session", active_);
    r.tags.emplace_back("route", route);
    r.tags.emplace_back("match", how);
    r.timing.emplace_back("route_lcp", target_lcp);
    r.timing.emplace_back("sessions", static_cast<double>(sessions_.size()));
    r.timing.emplace_back("pool_used_mib", mib(pi.used));
    r.timing.emplace_back("pool_alloc_mib", mib(pi.allocated));
    if (spill_on_) {   // M10.6a counters since start
        int spilled = 0;
        for (const auto& kv : sessions_) spilled += kv.second.spill != nullptr;
        r.timing.emplace_back("spilled", spilled);
        r.timing.emplace_back("spill_used_mib", mib(spill_used_));
        r.timing.emplace_back("spill_n", static_cast<double>(spill_n_));
        r.timing.emplace_back("spill_fail_n", static_cast<double>(spill_fail_n_));
        r.timing.emplace_back("spill_restore_n", static_cast<double>(restore_n_));
        r.timing.emplace_back("spill_restore_fail_n", static_cast<double>(restore_fail_n_));
        r.timing.emplace_back("spill_evict_n", static_cast<double>(spill_evict_n_));
    }
    r.timing.emplace_back("route_ms", now_ms() - t0);
}

std::string EngineBackend::piece(std::int32_t id) const {
    std::string s;
    tk_.append_piece(id, true, s);
    return s;
}

std::string EngineBackend::describe() const {
    std::string d = opt_.model_name + ", ctx " + std::to_string(opt_.ctx);
    d += opt_.speculative ? ", speculative (MTP k=" + std::to_string(opt_.spec_k) + (opt_.spec_adaptive ? (opt_.spec_static_cost ? " adaptive, static cost table, sampled requests alone" : opt_.spec_table_cost ? " adaptive, static cost table" : " adaptive, measured cost") : "") + (opt_.spec_sampled_k > 0 ? ", sampled requests fixed k=" + std::to_string(std::min(opt_.spec_sampled_k, opt_.spec_k)) : "") + ")" : ", plain";
    d += supports_sampling() ? ", sampling on" : ", greedy only (sampling needs --exec window)";
    if (supports_images()) d += ", images on";
    d += opt_.prefix_reuse ? (e_.prefix_cache_enabled() ? ", prefix reuse ON (engine checkpoints)" : ", prefix reuse ON (experimental, live state only)") : ", prefix reuse off";
    if (sessions_on()) d += ", sessions " + std::to_string(opt_.max_sessions) + " (park pool " + std::to_string(opt_.park_mib) + " MiB" + (opt_.park_prealloc ? " preallocated" : " on demand") +
                            ", " + std::to_string(opt_.park_ckpts) + " checkpoints per parked session)";
    else d += ", sessions off";
    if (sessions_on() && opt_.spill_gib > 0)
        d += spill_on_ ? ", park spill " + std::to_string(opt_.spill_gib) + " GiB in " + spill_run_dir_ + " (" + spill_note_ + ")" : ", park spill " + spill_note_;
    return d;
}

std::int32_t EngineBackend::prefill(const std::vector<std::int32_t>& prompt, int start, const GenOptions& opt, const CancelFn& cancel, bool& cancelled) {
    cancelled = false;
    const int n = static_cast<int>(prompt.size());
    std::int32_t last = -1;
    if (opt_.batched_prefill) {
        std::vector<engine::Engine::ImageInput> images;
        for (const PromptImage& im : opt.images) images.push_back({im.image, {im.first, im.nx, im.ny, im.hash}});
        // M9.2: one batched call for prompt[start..). Greedy: the engine returns the argmax after the last position. Sampled: the logits of the last position come
        // back on the host and the first token is a draw with RNG index 0 (what prefill_window does on the GPU).
        const std::int32_t* toks = prompt.data() + start;
        const int cnt = n - start;
        // M5.5: the engine polls the cancel function between chunks (about 0.8 s at 16K context); a cancelled prefill returns fewer tokens than asked
        struct CancelGuard {
            engine::Engine& e;
            ~CancelGuard() { e.set_prefill_cancel(nullptr); e.set_prefill_progress(nullptr); }
        } guard{e_};
        if (cancel) e_.set_prefill_cancel(cancel);
        if (GenProgress* pr = opt.progress) e_.set_prefill_progress([pr](int pos) { pr->prefilled.store(pos, std::memory_order_relaxed); });
        if (opt.sampling.needs_sampler()) {
            std::vector<float> row;
            engine::Engine::PrefillLogits want;
            want.lo = n - 1;
            want.hi = n;
            want.fn = [&row, this](int, const float* lg) { row.assign(lg, lg + e_.n_vocab()); };
            if (e_.prefill(toks, cnt, nullptr, &want, &images) < cnt) { cancelled = true; return -1; }
            if (row.empty()) throw std::runtime_error("batched prefill returned no logits for the last position");
            std::vector<sampling::Entry> ent;
            sampling::build_entries(prompt.data(), n, opt.sampling.penalty_last_n, e_.n_vocab(), ent);
            const sampling::Dist d = sampling::process(row.data(), e_.n_vocab(), opt.sampling, ent.data(), static_cast<int>(ent.size()));
            last = d.sample(sampling::rng64(opt.seed, 0, 0));
        } else {
            if (e_.prefill(toks, cnt, &last, nullptr, &images) < cnt) { cancelled = true; return -1; }
        }
    } else if (e_.exec_mode() == engine::ExecMode::Window) {
        // windows of 4 positions; with the MTP draft the MTP cache is caught up per window (start must be 0 then: prefix reuse is refused with MTP)
        last = engine::prefill_window(e_, prompt, opt_.speculative, &opt.sampling, opt.seed, start);
    } else {
        for (int p = start; p < n; ++p) {
            std::int32_t am = -1;
            e_.eval(prompt[static_cast<std::size_t>(p)], p, nullptr, p == n - 1 ? &am : nullptr);
            last = am;
        }
    }
    fed_.assign(prompt.begin(), prompt.end());
    return last;
}

GenResult EngineBackend::generate(const std::vector<std::int32_t>& prompt, const GenOptions& opt, const TokenCallback& on_token, const CancelFn& cancel) {
    const double tg = now_ms();
    GenResult r;
    // M9.3: per-phase accounting. Faults are the whole process's (every thread: the gathers run on helper threads).
    auto T = [&r](const char* k, double v) { r.timing.emplace_back(k, v); };
    platform::FaultCounts fprev = platform::process_faults();
    auto faults = [&](const char* phase) {
        const platform::FaultCounts f = platform::process_faults();
        if (!f.ok || !fprev.ok) { if (r.timing_note.empty()) r.timing_note = "page faults " + (f.ok ? fprev.error : f.error); fprev = f; return; }
        r.timing.emplace_back(std::string(phase) + "_majflt", static_cast<double>(f.major - fprev.major));
        r.timing.emplace_back(std::string(phase) + "_minflt", static_cast<double>(f.minor - fprev.minor));
        fprev = f;
    };
    const engine::EngineStats st0 = e_.stats();
    r.n_prompt = static_cast<int>(prompt.size());
    if (opt.sampling.needs_sampler() && !supports_sampling()) { r.stop = StopReason::Error; r.error = "sampling needs the engine in window mode (--exec window)"; return r; }
    if (prompt.empty()) { r.stop = StopReason::Error; r.error = "empty prompt"; return r; }
    if (r.n_prompt >= opt_.ctx) {
        r.stop = StopReason::Error;
        r.error = "prompt (" + std::to_string(r.n_prompt) + " tokens) does not fit the engine context (" + std::to_string(opt_.ctx) + ")";
        return r;
    }
    try {
        if (opt_.batched_prefill && !e_.prefill_available()) throw std::runtime_error("batched prefill requested but the engine was opened without a prefill scratch");
        int start = 0;
        if (sessions_on()) route(prompt, opt.session, r);   // M10.2: the request's session is live in the engine afterwards
        if (opt_.prefix_reuse && e_.prefix_cache_enabled()) {
            // M7.1: the engine finds the longest usable common prefix (live state or a host checkpoint of the recurrent state) and resets itself when there is none
            start = e_.prefix_restore(prompt.data(), r.n_prompt);
            fed_.assign(prompt.begin(), prompt.begin() + start);
            const engine::Engine::PrefixInfo pi = e_.prefix_info();
            r.restore = pi.how;
            T("restore_ms", pi.restore_ms);
            T("restore_lcp", pi.lcp);
            T("restore_kept", pi.kept);
            T("ckpts", pi.n_ckpt);
        } else if (opt_.prefix_reuse && !opt_.speculative && static_cast<int>(fed_.size()) == e_.n_past()) {
            const bool window = e_.exec_mode() == engine::ExecMode::Window;
            const PrefixPlan plan = plan_prefix(fed_, window ? e_.window_start() : -1, prompt);
            if (plan.action == PrefixPlan::Action::Rollback) {
                e_.rollback(plan.keep);
                fed_.resize(static_cast<std::size_t>(plan.keep));
                start = plan.keep;
            } else if (plan.action == PrefixPlan::Action::Continue) {
                start = plan.keep;
            }
        }
        if (start == 0) {
            const double tr = now_ms();
            if (!(opt_.prefix_reuse && e_.prefix_cache_enabled())) e_.reset();
            fed_.clear();
            T("reset_ms", now_ms() - tr);
        }
        r.n_prompt_reused = start;
        if (opt.progress) { opt.progress->reused = start; opt.progress->prefilled = start; }
        const double t0 = now_ms();
        r.setup_ms = t0 - tg;
        faults("setup");
        const engine::Engine::PrefixInfo px0 = e_.prefix_info();
        bool cancelled = false;
        const std::int32_t first = prefill(prompt, start, opt, cancel, cancelled);
        const double t1 = now_ms();
        r.prefill_ms = t1 - t0;
        if (opt_.batched_prefill) {
            const engine::Engine::PrefillInfo& pf = e_.prefill_info();
            const engine::Engine::PrefixInfo px1 = e_.prefix_info();
            T("pf_engine_ms", pf.ms);
            T("pf_chunks", pf.chunks);
            T("pf_scratch_bytes", static_cast<double>(pf.scratch_bytes));
            T("pf_staged", static_cast<double>(pf.staged_experts));
            T("pf_zero_copy", static_cast<double>(pf.zero_copy_experts));
            T("pf_resume_inexact", pf.resume_inexact ? 1 : 0);
            T("pf_lend_ms", pf.lend_ms);
            T("pf_lend_sync_ms", pf.lend_sync_ms);
            T("pf_zero_ms", pf.zero_ms);
            T("pf_prep_ms", pf.prep_ms);
            T("pf_enqueue_ms", pf.enqueue_ms);
            T("pf_touch_ms", pf.touch_ms);
            T("pf_head_ms", pf.head_ms);
            T("pf_sync_ms", pf.sync_ms);
            T("pf_hook_ms", pf.hook_ms);
            T("pf_unlend_ms", pf.unlend_ms);
            T("pf_end_ckpt_ms", pf.end_ckpt_ms);
            T("pf_ckpt_taken", static_cast<double>(px1.taken - px0.taken));
            T("pf_ckpt_take_ms", px1.take_ms_total - px0.take_ms_total);
            T("pf_ckpt_alloc_ms", px1.alloc_ms_total - px0.alloc_ms_total);
            T("pf_prep_majflt", static_cast<double>(pf.prep_major));
            T("pf_touch_majflt", static_cast<double>(pf.touch_major));
            if (!opt.images.empty()) {   // M11.3b: of this request, without the images that were known already
                T("pf_encode_ms", pf.encode_ms);
                T("pf_images_encoded", pf.images_encoded);
                T("pf_image_tokens_encoded", pf.image_tokens_encoded);
            }
            T("pf_outside_engine_ms", r.prefill_ms - pf.ms);   // host sampling of the first token, the call overhead
        }
        faults("prefill");
        if (cancelled) {   // aborted between prefill chunks: the engine holds a partial sequence, the next request starts from a reset
            r.stop = StopReason::Cancelled;
            fed_.clear();
            if (sessions_on() && sessions_.count(active_)) sessions_[active_].anchor = std::min(r.n_prompt, e_.n_past());   // M10.2: the prefix evaluated so far
            return r;
        }
        if (first < 0) throw std::runtime_error("prefill produced no token");
        if (opt.max_tokens <= 0) { r.stop = StopReason::MaxTokens; return r; }
        engine::GenParams gp;
        gp.max_new = opt.max_tokens;
        gp.sampling = opt.sampling;
        gp.seed = opt.seed;
        gp.ctx_limit = opt_.ctx;
        engine::GenHooks hooks;
        hooks.on_token = on_token;
        hooks.cancel = cancel;
        const bool sampled_now = opt.sampling.needs_sampler();
        engine::SpecConfig sc;
        sc.k = opt_.spec_k;
        sc.kmax = opt_.spec_k;
        sc.adaptive = opt_.spec_adaptive;
        sc.static_cost = opt_.spec_static_cost || opt_.spec_table_cost;
        if (sampled_now && opt_.spec_sampled_k > 0) { sc.adaptive = false; sc.k = sc.kmax = std::min(opt_.spec_sampled_k, opt_.spec_k); }   // M9.5: reproducible sampled output
        std::vector<std::int32_t> gen;
        engine::SpecStats ss;
        const engine::EngineStats sd0 = e_.stats();
        const bool cached = e_.expert_mode() == engine::ExpertMode::Cache;
        const engine::ExpertCacheStats ec0 = cached ? e_.cache_stats() : engine::ExpertCacheStats{};
        const engine::GenOutcome o = engine::decode(e_, prompt, first, gp, [this](std::int32_t id) { return tk_.is_eog(id); }, opt_.speculative ? &sc : nullptr, &ss, hooks, &gen);
        {
            const engine::EngineStats& sd1 = e_.stats();
            T("dec_callback_ms", o.callback_ms);
            T("dec_rounds", static_cast<double>(ss.rounds));
            T("dec_draft_ms", ss.draft_ms);
            T("dec_verify_ms", ss.verify_ms);
            if (sd1.mtp_rows_calls > sd0.mtp_rows_calls) {   // V7: request rows of the draft head, only when this request set them
                T("dec_draft_rows_ms", sd1.mtp_rows_ms);
                T("dec_draft_rows_prompt", sd1.mtp_rows_prompt);
                T("dec_draft_rows_changed", sd1.mtp_rows_changed);
            }
            T("dec_rollback_ms", ss.rollback_ms);
            T("dec_windows", static_cast<double>(sd1.win_calls - sd0.win_calls));
            T("dec_win_ms", sd1.win_total_ms - sd0.win_total_ms);
            T("dec_win_wait_ms", sd1.win_wait_ms - sd0.win_wait_ms);
            T("dec_win_post_ms", sd1.win_post_ms - sd0.win_post_ms);
            T("dec_gather_ms", sd1.win_gather_ms - sd0.win_gather_ms);
            T("dec_gather_rows", static_cast<double>(sd1.win_rows - sd0.win_rows));
            T("dec_gather_majflt", static_cast<double>(sd1.win_gather_major - sd0.win_gather_major));
            T("dec_gather_minflt", static_cast<double>(sd1.win_gather_minor - sd0.win_gather_minor));
            T("dec_prestage_jobs", static_cast<double>(sd1.prestage_jobs - sd0.prestage_jobs));
            T("dec_prestage_hits", static_cast<double>(sd1.prestage_hits - sd0.prestage_hits));
            T("dec_prestage_ms", sd1.prestage_ms - sd0.prestage_ms);
            T("dec_prestage_wait_ms", sd1.prestage_wait_ms - sd0.prestage_wait_ms);
            T("dec_prestage_majflt", static_cast<double>(sd1.prestage_major - sd0.prestage_major));
            // M13.1: draft acceptance and expert cache hits of this decode. The cache's policy thread counts a pass shortly after it ran, so the last passes of a request may be counted in the next one.
            if (opt_.speculative) {
                long drafted = 0, accepted = 0;
                for (int j = 1; j <= 3; ++j) { drafted += j * ss.rounds_k[j]; accepted += ss.accepted[j]; }
                T("dec_drafted", static_cast<double>(drafted));
                T("dec_accepted", static_cast<double>(accepted));
                T("dec_draft_steps", static_cast<double>(ss.draft_steps));
                if (e_.round_opts() & engine::kRoundChain) {   // task V2
                    T("dec_rounds_fused", static_cast<double>(sd1.round_fused - sd0.round_fused));
                    T("dec_rounds_fused_repeated", static_cast<double>(sd1.round_fallbacks - sd0.round_fallbacks));
                    T("dec_rounds_not_fused", static_cast<double>(sd1.round_ordinary - sd0.round_ordinary));
                }
            }
            if (cached) {
                const engine::ExpertCacheStats ec1 = e_.cache_stats();
                T("dec_expert_selections", static_cast<double>(ec1.trunk_selections - ec0.trunk_selections));
                T("dec_expert_hits", static_cast<double>(ec1.trunk_hits - ec0.trunk_hits));
                T("cache_slots", sd1.cache_slots);
            }
            if (const char* sv = std::getenv("MAAVO_M101_SPECSTATS"); sv && *sv == '1') {   // M10.1 debug: acceptance counts (reached / accepted per draft position, accepted-drafts histogram per draft length)
                T("spec_committed", static_cast<double>(ss.committed));
                for (int j = 1; j <= 3; ++j) { T(("spec_reached" + std::to_string(j)).c_str(), static_cast<double>(ss.reached[j])); T(("spec_accepted" + std::to_string(j)).c_str(), static_cast<double>(ss.accepted[j])); }
                for (int kk = 1; kk <= 3; ++kk)
                    for (int m = 0; m <= kk; ++m) T(("spec_h" + std::to_string(kk) + "_" + std::to_string(m)).c_str(), static_cast<double>(ss.accepted_hist[kk][m]));
            }
        }
        r.n_generated = static_cast<int>(o.n_generated);
        r.context_limited = o.context_limited;
        switch (o.stop) {
            case engine::GenStop::Eog: r.stop = StopReason::Eog; break;
            case engine::GenStop::MaxTokens: r.stop = StopReason::MaxTokens; break;
            case engine::GenStop::Callback: r.stop = StopReason::Callback; break;
            case engine::GenStop::Cancelled: r.stop = StopReason::Cancelled; break;
            case engine::GenStop::Yield: r.stop = StopReason::Cancelled; break;   // M10.4: not reached (generate() sets no yield hook; the scheduler does)
        }
        // tokens the engine has evaluated: the prompt, then the generated tokens up to the engine's position (the last delivered token is not evaluated yet)
        if (opt_.speculative) fed_.clear();
        else {
            const std::size_t extra = static_cast<std::size_t>(std::max(0, e_.n_past() - static_cast<int>(prompt.size())));
            fed_.insert(fed_.end(), gen.begin(), gen.begin() + static_cast<std::ptrdiff_t>(std::min(extra, gen.size())));
        }
        r.decode_ms = now_ms() - t1;
        faults("decode");
        const double t2 = now_ms();
        if (opt_.prefix_reuse && e_.prefix_cache_enabled()) {
            const bool took = e_.prefix_checkpoint();   // end of the turn (declined when the MTP cache lags behind: the prompt-end checkpoint stays)
            T("end_ckpt", took ? 1 : 0);
        }
        r.end_ms = now_ms() - t2;
        faults("end");
        if (sessions_on() && sessions_.count(active_)) sessions_[active_].anchor = std::min(r.n_prompt, e_.n_past());
    } catch (const std::exception& ex) {
        r.stop = StopReason::Error;
        r.error = ex.what();
        fed_.clear();   // the engine state is unknown after a failure: the next request starts from a reset
        if (opt_.prefix_reuse && e_.prefix_cache_enabled()) { try { e_.reset(); } catch (...) {} }
    }
    return r;
}

} // namespace maavo::server
