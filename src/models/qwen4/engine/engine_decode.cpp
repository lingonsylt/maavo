// The window pass: 1 to kWMax tokens of the trunk in one launch.
#include "models/qwen4/engine/engine_impl.h"

#include <fstream>

#include "models/qwen4/ref/layers.h"

namespace maavo::engine {

void Engine::Impl::set_streamers(const Streamers& s) {
    constexpr int kMost = 8, kGrid = 40;
    static_assert(kGrid - kMost >= maavo_pk::kMinWg);
    if (s.workgroups < -1 || s.workgroups > kMost || (s.workgroups > 0 && wgs < kGrid))
        throw std::invalid_argument("unsupported: " + std::to_string(s.workgroups) + " streamers on a grid of " + std::to_string(wgs) + " workgroups (at most " + std::to_string(kMost) + ", and none below " + std::to_string(kGrid) + ")");
    if ((s.depth != 4 && s.depth != 8) || s.mib < 1 || s.mib > 64)
        throw std::invalid_argument("unsupported: streamers with a depth of " + std::to_string(s.depth) + " pages, " + std::to_string(s.mib) + " MiB ahead (4 or 8 pages, 1 to 64 MiB)");
    trunk.split_grid(wgs, s.workgroups >= 0 ? s.workgroups : wgs >= kGrid && wgs <= 56 ? 2 : 0, s.depth, s.mib);
    st.workers = trunk.g.n_wg;
}

void Engine::Impl::engram_prefetch_rows(const std::int64_t* rows, int n) const {
    const void* from[16 * maavo_pk::kWMax];
    n = std::min(n, 16 * maavo_pk::kWMax);
    for (int i = 0; i < n; ++i) from[i] = engram->data + std::size_t(rows[i]) * engram_row_bytes;
    platform::prefetch_mapped(*engram_map, from, n, engram_row_bytes);
}

// ---- decode kernels -----------------------------------------------------------------------------------------------------------------------------
// K, V and indexer rows of the live sequence: row = position

maavo_pk::PLayer Engine::Impl::decode_layer(int il) const {
    const LayerW& L = layers[il];
    maavo_pk::PLayer o{};
    o.hc_attn = table_of(L.hc_attn);
    o.hc_ffn = table_of(L.hc_ffn);
    o.gdn = L.gdn;
    o.has_ple = L.has_ple;
    o.moe_kind = il == static_cast<int>(cfg.n_layer) ? mtp.expert_kind : static_cast<int>(L.moe_kind);
    o.blk = il;
    if (L.gdn) {
        o.qkvz = table_of(L.qkvz);
        o.beta_alpha = table_of(L.beta_alpha);
        o.ssm_out = table_of(L.ssm_out);
        o.conv1d = L.conv1d; o.dt = L.dt; o.A = L.A; o.ssm_norm = L.ssm_norm;
        o.st = rec.of_block(L.gdn_index);
    } else {
        o.q = table_of(L.q);
        o.k = table_of(L.k);
        o.v = table_of(L.v);
        o.o = table_of(L.o);
        o.idx_q = table_of(L.idx_q);
        o.idx_k = table_of(L.idx_k);
        o.q_norm = L.q_norm; o.k_norm = L.k_norm; o.idx_q_norm = L.idx_q_norm; o.idx_k_norm = L.idx_k_norm;
        o.st.kv = flat_kv(L);
        o.kv_i8 = opt.kv_int8 ? 1 : 0;
    }
    o.router = table_of(L.router);
    o.sh_gate = table_of(L.sh_gate);
    o.sh_up = table_of(L.sh_up);
    o.sh_down = table_of(L.sh_down);
    o.shexp_gate = L.shexp_gate;
    o.experts = reinterpret_cast<const maavo_pk::PExpert*>(L.experts);
    if (mode == ExpertMode::Cache) o.xrng = cache_rng.as<maavo_pk::PCacheRng>() + il;
    if (L.has_ple) {
        o.ple_key = table_of(L.ple_key);
        o.ple_value = table_of(L.ple_value);
        o.ple_nk = L.ple_nk; o.ple_nq = L.ple_nq; o.ple_nc = L.ple_nc; o.ple_conv = L.ple_conv;
    }
    return o;
}

// What the window pass and the draft chain have in common
void Engine::Impl::decode_dimensions(maavo_pk::PGlobalW& g) const {
    g.rms_eps = cfg.rms_eps;
    g.theta_scale = theta_scale;
    g.n_rot = static_cast<int>(cfg.n_rot);
    g.idx_top_blocks = static_cast<int>(cfg.idx_top_k) / 4;   // ModelConfig: the indexer pools four positions
    g.score_stride = opt.max_ctx / 4 + 16;
}

void Engine::Impl::setup_decode() {
    using namespace maavo_pk;
    if (opt.max_ctx / 4 > kMaxBlocks) throw std::runtime_error("unavailable: max_ctx " + std::to_string(opt.max_ctx) + " exceeds the " + std::to_string(4 * kMaxBlocks) + " positions of the decode kernels");
    int dev = 0;
    MAAVO_HIP(hipGetDevice(&dev));
    MAAVO_HIP(hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, dev));
    if (wgs < kMinWg || wgs > 2 * kWgps)   // more would wait for workgroups that the card has no room for
        throw std::runtime_error("unsupported: decode kernels on " + std::to_string(wgs) + " workgroups (" + std::to_string(kMinWg) + " to " + std::to_string(2 * kWgps) + ")");

    std::vector<PLayer> table;
    int flips = 1;   // of the residual's two buffers: one per hyper-connection, one per PLE block
    for (int il = 0; il < static_cast<int>(cfg.n_layer); ++il) {
        table.push_back(decode_layer(il));
        flips += layers[il].has_ple ? 3 : 2;
    }
    win_hcur = flips & 1;
    trunk_layers.alloc(table.size() * sizeof(PLayer));
    trunk_layers.upload(table.data(), trunk_layers.size());
    PGlobalW& g = trunk.g;
    decode_dimensions(g);
    set_streamers(opt.streamers);
    g.layers = trunk_layers.as<PLayer>();
    g.n_layer = static_cast<int>(cfg.n_layer);
    g.head_hc = table_of(head_hc);
    g.output = table_of(output);
    g.sketch = head_sketch;
    g.fine = head_fine;
    g.n_vocab = static_cast<int>(cfg.n_vocab);
    g.engram_row_bytes = static_cast<int>(engram_row_bytes);
    g.engram_type = static_cast<int>(engram->type_id);
    g.ple_hist = rec.history();
    if (16 * engram_row_bytes > static_cast<std::size_t>(kEngramBytes)) throw std::runtime_error("unsupported: engram rows of " + std::to_string(engram_row_bytes) + " bytes");
    in.alloc(1, hipHostMallocCoherent);
    std::memset(static_cast<void*>(in), 0, sizeof(PInputs));
    g.in = in;
    if (mode == ExpertMode::Cache) {
        h_sched = &in->sched;
        h_sched->lanes = g.n_wg < kLaneMinWg ? 0 : std::clamp(opt.miss_lanes, 0, g.n_wg / 4);
    }
    kernels.emplace_back();
    if (opt.mtp) {
        setup_mtp();
        g.mtp = mtp.table.as<PMtp>();   // a pass takes the embeddings of its drafts from there
    }
    if (head_far) {
        g.far = 1;
        g.held = mtp.on ? mtp.head_rows.as<std::uint8_t>() : head_sketch;   // without held rows any place will do
        g.held_at = mtp.on ? sampler().draft_buffers().inv : nullptr;
    }
    trunk.open(table.data(), nullptr, mode == ExpertMode::Cache, opt.prof);
    for (int n = 1; n <= kWMax; ++n) kernels[0].window[n - 1] = std::make_unique<DecodeObject>("decode_window_n" + std::to_string(n), "decode_window", g);
    if (mtp.on) setup_round();
    st.wgs = wgs;
    st.stream_pages_pass = trunk.static_pages();
    if (opt.verbose)
        std::fprintf(stderr, "engine: decode kernels for 1..%d tokens per pass, %d workgroups, %d of them read weights ahead, %.1f MiB of working memory\n", kWMax, wgs, g.streamers, trunk.bytes() / 1048576.0);
}

void Engine::Impl::check_bad_ptr(const maavo_pk::Ctl& c) {
    if (!cache || c.bad_ptr == 0) return;
    char b[160];
    std::snprintf(b, sizeof b, "last: block %u expert %u %s pointer 0x%llx", c.bad_blk, c.bad_id, c.bad_k == 0 ? "gate" : c.bad_k == 1 ? "up" : "down", static_cast<unsigned long long>(c.bad_val));
    cache->device_errors(c.bad_ptr, b);
}

// Copies the engram rows of n tokens to their places in `in`, from `slot` on
void Engine::Impl::put_engram(int slot, const Position* t, int n) {
    const auto t0 = std::chrono::steady_clock::now();
    if (rnd.fail(1)) throw std::runtime_error("injected failure of a read of engram rows");
    const platform::FaultCounts f0 = platform::thread_faults();
    std::int64_t rows[maavo_pk::kWMax][16];
    for (int i = 0; i < n; ++i) {
        cpu::ref::ple_rows(cfg, t[i].tok, t[i].p1, t[i].p2, rows[i]);
        for (std::int64_t r : rows[i])
            if (r < 0 || static_cast<std::uint64_t>(r) >= engram->ne[1]) throw std::runtime_error("engram row out of range");
    }
    engram_prefetch_rows(rows[0], n * 16);   // starts all reads together: the copies wait for one read time, not one per row
    for (int i = 0; i < n; ++i)
        for (int r = 0; r < 16; ++r) engram_row(rows[i][r], reinterpret_cast<std::uint8_t*>(in->engram[slot + i]) + std::size_t(r) * engram_row_bytes);
    const platform::FaultCounts f1 = platform::thread_faults();
    if (f0.ok && f1.ok) { st.win_gather_major += f1.major - f0.major; st.win_gather_minor += f1.minor - f0.minor; }
    st.win_gather_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st.win_rows += static_cast<std::uint64_t>(n) * 16;
}

// The pass has ended and its reply is on the host: the routes go to the cache, and errors of the kernel are thrown
void Engine::Impl::end_window(int n, ExpertCache::PassGuard& pg, const char* who) {
    const DecodeReply& r = *trunk.reply;
    if (r.ctl.abort) {
        pg.end();   // nothing it landed counts
        trunk.clear_control();
        missed_before = 0;
        throw std::runtime_error(std::string(who) + ": a grid barrier of the window kernel timed out");
    }
    if (cache) {
        pg.end({r.routes, n, 0, static_cast<int>(cfg.n_layer), maavo_pk::kLogLayers, pass_sched() ? static_cast<int>(r.ctl.missed - missed_before) : -1});
        missed_before = r.ctl.missed;
        if (opt.cache_audit) cache->audit();
        check_bad_ptr(r.ctl);
    }
    kvg_poll(who);
    st.launches_last_eval = 1;
    st.barriers_last_eval = r.ctl.barriers;
    st.moe_union_sum = r.ctl.usum;
    st.moe_union_cnt = r.ctl.ucnt;
    st.stream_pages = r.ctl.streamed;
    if (opt.prof) {
        st.phase_us_last_eval = trunk.phase_times(wall_khz);
        st.wg_timeline_us = trunk.workgroup_times(wall_khz);
    }
}

// An error on the host's side while a kernel of `p` runs, or a kernel that gave up at a barrier: waits for the kernels, clears their control blocks and closes the cache's pass without routing records,
// as end_window does before it throws. The next request can then run after reset(). When the stream itself fails the pass stays open, and its guard poisons the cache.
void Engine::Impl::abandon(ExpertCache::PassGuard& pg, const DecodeProgram& p) noexcept {
    if (hipStreamSynchronize(stream) != hipSuccess || hipMemset(p.g.ctl, 0, sizeof(maavo_pk::Ctl)) != hipSuccess) return;
    if (rnd.mail && hipMemset(rnd.lists.data(), 0, rnd.lists.size()) != hipSuccess) return;
    if (&p == &trunk) missed_before = 0;
    try { pg.end(); } catch (...) {}   // it throws only when the cache has already failed, and every later use reports that
}

// Launches a window pass, gives it its engram rows, which may have to come from the disk, while it works on the first block, and waits for the end. t: its n tokens; the rows of the first `staged` ones
// are in place, and so are all embeddings. logits: receives those of all rows (null: nobody wants them). more: the argument of a pass over several sequences.
void Engine::Impl::run_window(const char* who, const DecodeObject& kernel, maavo_pk::PTokenW& tk, const Position* t, int n, int staged, float* logits, const maavo_pk::PTokMs* sessions) {
    ++st.win_calls;
    place_matrix(tk);
    if (cache) cache->check();
    ExpertCache::Updates table;
    ExpertCache::PassGuard pg(cache.get(), table, pass_sched());
    tk.table = table.list;
    tk.ntable = table.n;
    tk.sched = pass_sched() != nullptr;
    tk.prof = opt.prof;
    if (rnd.fail(4)) MAAVO_HIP(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(&trunk.g.ctl->abort), 1, 1, stream));   // test: the workgroups give up at the first barrier at which one of them waits
    give_engram(0);
    const auto start = std::chrono::steady_clock::now();
    const auto ms_since_start = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(); };
    if (sessions) launch(kernel, trunk, tk, *sessions);
    else launch(kernel, trunk, tk);
    win_logits = kNoLogits;
    const bool mailed = tk.verify.mail != nullptr;
    const int rows = cache ? n * maavo_pk::kLogLayers : 0;
    if (!mailed || opt.prof) trunk.read(stream, tk.want_head ? n : 0, rows);
    double wait = 0;
    try {
        if (staged < n) put_engram(staged, t + staged, n - staged);
        give_engram(tk.seq);
        if (cache) cache->poll();   // the pass before this one
        wait = ms_since_start();
        if (logits) MAAVO_HIP(hipMemcpyAsync(logits, trunk.g.logits, std::size_t(n) * cfg.n_vocab * 4, hipMemcpyDeviceToHost, stream));   // not before the rows: to memory that is not pinned it can block
        if (mailed) {
            // Sleep through the first part of the wait. The estimate must not learn from its own sleep: a wait that overslept says nothing about the window's time, so it only halves the estimate.
            // It follows a faster window at once and a slower one slowly, and no sleep is longer than 8 ms, so one long round (the first after a prefill) cannot slow the rounds after it.
            double& est = rnd.wait_ms[n];
            const bool in_time = round_wait(&rnd.mail->verify_tag, 0, "window", std::min(0.6 * est, 8.0) - wait);
            const double w = ms_since_start();
            est = !in_time ? 0.5 * est : est <= 0 || w < est ? w : est + 0.1 * (w - est);
        }
        if (!mailed || opt.prof) MAAVO_HIP(hipStreamSynchronize(stream));
    } catch (...) {
        give_engram(maavo_pk::kNoEngram);   // the kernel gives up instead of waiting for them
        abandon(pg, trunk);
        throw;
    }
    if (mailed) {
        trunk.reply->ctl = rnd.mail->ctl;
        std::copy_n(rnd.mail->routes, std::size_t(rows) * 8, trunk.reply->routes);
    }
    const double ended = ms_since_start();
    end_window(n, pg, who);
    st.win_wait_ms += ended - wait;
    st.win_post_ms += ms_since_start() - ended;
}

void Engine::Impl::eval_window(const WindowJob& w) {
    using namespace maavo_pk;
    const int n = w.n, start_pos = w.start_pos;
    if (n < 1 || n > kWMax) throw std::runtime_error("eval_window: window of " + std::to_string(n) + " tokens (1.." + std::to_string(kWMax) + " supported)");
    if (start_pos != n_past)
        throw std::runtime_error("eval_window: position " + std::to_string(start_pos) + " does not continue the sequence (expected " + std::to_string(n_past) + ")");
    try { kv_ensure(start_pos + n); } catch (const std::runtime_error& e) { throw std::runtime_error("eval_window: " + std::string(e.what())); }
    kv_check(start_pos, n, "eval_window");
    for (int i = 0; i < n; ++i)
        if (w.tokens[i] < 0 || static_cast<std::uint32_t>(w.tokens[i]) >= cfg.n_vocab) throw std::runtime_error("eval_window: token id outside the vocabulary");
    PTokenW tk{};
    tk.pos0 = start_pos;
    head_args(tk, w.argmax != nullptr, w.logits ? kAllLogits : w.keep);
    tk.img = image_pos(start_pos, "eval_window");
    tk.fold = rec.pass(start_pos, n);
    tk.drafts = w.drafts;
    tk.verify = w.verify;
    const auto t0 = std::chrono::steady_clock::now();
    Position t[kWMax], at = before(history, start_pos);
    for (int i = 0; i < n; ++i) t[i] = at = behind(at, w.tokens[i]);
    for (int i = w.staged; i < n - w.drafts; ++i) put_embedding(i, w.tokens[i]);
    rec.begin(tk.fold);
    run_window("eval_window", window_kernel(n), tk, t, n, w.staged, w.logits);
    if (w.argmax) std::copy_n(trunk.reply->tokens, n, w.argmax);
    rec.end(tk.fold, start_pos);
    note_write(start_pos);
    history.resize(static_cast<std::size_t>(start_pos));
    history.insert(history.end(), w.tokens, w.tokens + n);
    n_past = start_pos + n;
    win_start = start_pos;
    win_n = win_rows = n;
    prefill_end = false;
    win_head_valid = tk.want_head != 0;
    win_logits = tk.want_logits ? tk.top : kNoLogits;
    win_was_ms = false;
    st.ms_last_eval = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st.win_total_ms += st.ms_last_eval;
}

void Engine::eval_window(const std::int32_t* tokens, int n, int start_pos, std::int32_t* argmax, float* logits) {
    if (impl_->opt.exec != ExecMode::Window) throw std::runtime_error("eval_window needs the window exec mode");
    impl_->eval_window({.tokens = tokens, .n = n, .start_pos = start_pos, .argmax = argmax, .logits = logits});
}

int Engine::window_start() const { return std::max(impl_->win_start, impl_->rec.base()); }

void Engine::rollback(int to_pos) {
    Impl& I = *impl_;
    if (I.opt.exec != ExecMode::Window) throw std::runtime_error("rollback needs the window exec mode");
    (void)I.rec.behind(I.n_past);   // throws when the state is lost
    if (to_pos < window_start() || to_pos > I.n_past)
        throw std::runtime_error("rollback: position " + std::to_string(to_pos) + " is outside the last window [" + std::to_string(window_start()) + ", " +
                                 std::to_string(I.n_past) + "]; older recurrent-state snapshots are gone");
    // The short states after position p live in ring slot p mod kRing, and the window just evaluated overwrote only the slots of its own positions, so every position in [win_start - 1, n_past - 1]
    // still has an intact snapshot. S stands in front of that window or earlier. KV entries >= to_pos are rewritten by the next evaluation (and are never read before: attention is bounded by the
    // position).
    I.note_write(to_pos);
    I.n_past = to_pos;
    I.history.resize(to_pos);
    trim_images(I.images, to_pos);
    I.win_n = I.win_rows = to_pos - I.win_start;
    I.ckpt_drop_after(to_pos);
}

int Engine::miss_lanes() const { return impl_->h_sched ? impl_->h_sched->lanes : 0; }
void Engine::debug_set_miss_lanes(int lanes) {
    Impl& I = *impl_;
    if (!I.h_sched) throw std::runtime_error("debug_set_miss_lanes: the engine has no expert cache");
    const int most = I.trunk.g.n_wg < maavo_pk::kLaneMinWg ? 0 : I.trunk.g.n_wg / 4;
    if (lanes < 0 || lanes > most) throw std::invalid_argument("debug_set_miss_lanes: expected 0 to " + std::to_string(most));
    I.h_sched->lanes = lanes;
}
void Engine::debug_set_streamers(const Streamers& s) {
    Impl& I = *impl_;
    if (I.opt.exec != ExecMode::Window) throw std::runtime_error("debug_set_streamers needs the window exec mode");
    MAAVO_HIP(hipStreamSynchronize(I.stream));
    I.set_streamers(s);
}
int Engine::debug_add_kernels(const std::string& dir) {
    Impl& I = *impl_;
    if (I.kernels.empty()) throw std::runtime_error("debug_add_kernels needs the window exec mode");
    Impl::Kernels k;
    bool any = false;
    const auto load = [&](const std::string& name, const char* kernel, const maavo_pk::PGlobalW& g) -> std::unique_ptr<DecodeObject> {
        const std::string file = dir + "/" + name + ".co";
        if (!std::ifstream(file)) return nullptr;
        any = true;
        return std::make_unique<DecodeObject>(name, kernel, g, file);
    };
    for (int n = 1; n <= maavo_pk::kWMax; ++n) k.window[n - 1] = load("decode_window_n" + std::to_string(n), "decode_window", I.trunk.g);
    if (I.mtp.on) k.draft = load("decode_mtp", "decode_mtp", I.mtp.chain.g);
    if (!any) throw std::runtime_error("debug_add_kernels: " + dir + " has no decode_window_n1.co .. n4.co or decode_mtp.co");
    I.kernels.push_back(std::move(k));
    I.kvg_push();
    return static_cast<int>(I.kernels.size()) - 1;
}
void Engine::debug_select_kernels(int build) {
    if (build < 0 || static_cast<std::size_t>(build) >= std::max<std::size_t>(impl_->kernels.size(), 1)) throw std::invalid_argument("debug_select_kernels: no build " + std::to_string(build));
    impl_->kernels_used = static_cast<std::size_t>(build);
}

} // namespace maavo::engine
