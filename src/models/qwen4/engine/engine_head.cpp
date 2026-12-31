// The output head and the sampling of its rows.
#include "models/qwen4/engine/engine_impl.h"

namespace maavo::engine {

// ---- sampling -----------------------------------------------------------------------------------------------------------------------------
GpuSampler& Engine::Impl::sampler() {
    if (smp) return *smp;
    if (opt.exec != ExecMode::Window) throw std::runtime_error("unavailable: the GPU sampler needs the window exec mode");
    GpuSampler::Config c;
    c.n_vocab = static_cast<int>(cfg.n_vocab);
    c.max_ctx = opt.max_ctx;
    c.wgs = std::min(wgs, maavo_smp::kMaxWg);
    c.stream = stream;
    if (mtp.on) {
        c.d_tok = mtp.d_tok;
        c.d_row = mtp.d_row;
        c.draft_rows = mtp.rows;
        c.idmap = mtp.idmap_h.data();
        c.idmap_dev = mtp.idmap.as<std::int32_t>();
    }
    smp = std::make_unique<GpuSampler>(c);
    return *smp;
}

// ---- the output head -----------------------------------------------------------------------------------------------------------------------------
// Why the decode kernels cannot look for the best logits of a head in a sketch of its matrix (decode_head.h); null: they can
const char* Engine::Impl::sketch_blocker(std::size_t rows) const {
    using namespace maavo_pk;
    if (opt.exec != ExecMode::Window) return "it is a part of the window kernel";
    if (rows % kSketchRows) return "the number of its rows is not a multiple of 8";
    if (rows / kSketchRows < 8 * static_cast<std::size_t>(wgs)) return "it has fewer than 64 rows per workgroup";
    return nullptr;
}
// How many of the best logits of a row a draw with these parameters depends on; kAllLogits: on all of them. Penalties that only lower logits take no more tokens away from the best than their window
// holds.
int Engine::Impl::best_needed(const sampling::Params& sp) {
    const int k = sp.greedy() ? 1 : sp.top_k;
    if (k <= 0) return kAllLogits;
    if (!sp.has_penalties()) return k;
    if (sp.penalty_last_n < 0 || sp.repeat_penalty < 1.f || sp.presence_penalty < 0.f || sp.frequency_penalty < 0.f) return kAllLogits;
    return static_cast<int>(std::min<std::int64_t>(std::int64_t(k) + sp.penalty_last_n, 1 << 30));
}
// For a caller who needs `keep` of the best logits of a head: how many of them the kernel looks for in the sketch. 0: it computes all logits
int Engine::Impl::screened(const std::uint8_t* sketch, int keep) const {
    return sketch && !full_head && keep != kAllLogits && keep <= maavo_pk::kScreenTop ? std::max(keep, 1) : 0;
}
void Engine::Impl::head_args(maavo_pk::PTokenW& tk, bool argmax, int keep) const {
    const int top = screened(trunk.g.sketch, keep);
    tk.want_head = argmax || keep != kNoLogits;
    tk.want_logits = tk.want_head && (top || keep != kNoLogits);
    tk.top = tk.want_head ? top : 0;
}
// Before a pass. One that computes all logits reads the whole output matrix, which takes longer over PCIe than all the rest. So if the matrix is in host memory, the first such pass gets a copy of it in
// the place of a few rows of experts, for the passes after it too, until something else needs the rows. A cache that cannot lend so many leaves the pass to read the host's.
void Engine::Impl::place_matrix(maavo_pk::PTokenW& tk) {
    if (!head_far || !tk.want_head || tk.top) return;
    const std::size_t bytes = find("output.weight")->n_bytes;
    if (!matrix_copy && bytes <= static_cast<std::size_t>(cache_lend) * cache_pitch) {
        matrix_copy = cache->lend_copy(output.w, bytes);
        ++st.head_copies;
    }
    tk.matrix = matrix_copy;
}
void Engine::Impl::drop_matrix() {
    if (std::exchange(matrix_copy, nullptr)) cache->unlend();
}
void Engine::Impl::check_logits(const char* who, int row, const sampling::Params& sp) const {
    if (win_logits == kNoLogits || row < 0 || row >= win_rows)
        throw std::runtime_error(std::string(who) + ": window position " + std::to_string(row) + " has no stored logits (eval_window_keep or eval_ms_keep first)");
    const int need = best_needed(sp);
    if (win_logits != kAllLogits && (need == kAllLogits || need > win_logits))
        throw std::runtime_error(std::string(who) + ": the last pass has kept the " + std::to_string(win_logits) + " best logits of a row, these sampling parameters need " +
                                 (need == kAllLogits ? "all" : std::to_string(need)));
}
// The output head for the last position of a prefill: a window pass without its blocks. Leaves the logits in row 0
void Engine::Impl::head_pass(std::int32_t* argmax, int keep) {
    if (!prefill_end) throw std::runtime_error("unavailable: the sequence does not end where a prefill has ended");
    maavo_pk::PTokenW tk{};
    tk.behind = end_hidden;
    tk.img = maavo_pk::kNoImages;
    tk.prof = opt.prof;
    head_args(tk, argmax != nullptr, keep);
    place_matrix(tk);
    launch(window_kernel(1), trunk, tk);
    trunk.read(stream, 1, 0);
    MAAVO_HIP(hipStreamSynchronize(stream));
    if (trunk.reply->ctl.abort) {
        trunk.clear_control();
        missed_before = 0;
        throw std::runtime_error("a grid barrier of the window kernel timed out in the output head behind a prefill");
    }
    if (argmax) *argmax = trunk.reply->tokens[0];
    win_logits = tk.want_logits ? tk.top : kNoLogits;
    win_rows = 1;
}
std::int32_t Engine::first_token(const sampling::Params& sp, const std::int32_t* hist, int n_hist, std::uint64_t seed, std::uint64_t index) {
    impl_->head_pass(nullptr, Impl::best_needed(sp));
    return sample_row(0, sp, hist, n_hist, seed, index);
}
void Engine::eval_window_keep(const std::int32_t* tokens, int n, int start_pos, const sampling::Params& sp, std::int32_t* argmax) {
    Impl& I = *impl_;
    if (I.opt.exec != ExecMode::Window) throw std::runtime_error("eval_window_keep needs the window exec mode");
    I.eval_window({.tokens = tokens, .n = n, .start_pos = start_pos, .argmax = argmax, .keep = Impl::best_needed(sp)});
}
int Engine::debug_window_logits(int row, float* z) {
    Impl& I = *impl_;
    if (I.win_logits == Impl::kNoLogits || row < 0 || row >= I.win_rows) throw std::runtime_error("debug_window_logits: window position " + std::to_string(row) + " has no stored logits");
    MAAVO_HIP(hipMemcpyAsync(z, I.trunk.g.logits + std::size_t(row) * I.cfg.n_vocab, std::size_t(I.cfg.n_vocab) * 4, hipMemcpyDeviceToHost, I.stream));
    MAAVO_HIP(hipStreamSynchronize(I.stream));
    return I.win_logits;
}
void Engine::debug_full_head(bool on) { impl_->full_head = on; }
void Engine::debug_routes(int row, int* experts) const {
    const Impl& I = *impl_;
    if (!I.trunk.g.route_log || row < 0 || row >= I.win_n) throw std::runtime_error("debug_routes: window position " + std::to_string(row) + " has no list of experts");
    for (int il = 0; il < static_cast<int>(I.cfg.n_layer); ++il) std::copy_n(I.trunk.reply->routes + (std::size_t(row) * maavo_pk::kLogLayers + il) * 8, 8, experts + std::size_t(il) * 8);
}
void Engine::debug_set_routes(RouteHook choose) {
    if (impl_->opt.exec != ExecMode::Ops) throw std::runtime_error("debug_set_routes needs the ops exec mode");
    impl_->chooser = std::move(choose);
}

std::int32_t Engine::sample_row(int row, const sampling::Params& sp, const std::int32_t* hist, int n_hist, std::uint64_t seed, std::uint64_t index) {
    Impl& I = *impl_;
    I.check_logits("sample_row", row, sp);
    return I.sampler().sample_row(I.trunk.g.logits + std::size_t(row) * I.cfg.n_vocab, sp, hist, n_hist, seed, index);
}
void Engine::sample_rows(const int* rows, int n, const sampling::Params* const* sp, const std::int32_t* const* hist, const int* n_hist, const std::uint64_t* seed,
                         const std::uint64_t* index, std::int32_t* out) {
    Impl& I = *impl_;
    if (n < 1 || n > 4) throw std::runtime_error("sample_rows: 1..4 rows");
    GpuSampler::Row r[4];
    for (int i = 0; i < n; ++i) {
        I.check_logits("sample_rows", rows[i], *sp[i]);
        for (int j = 0; j < i; ++j)
            if (rows[j] == rows[i]) throw std::runtime_error("sample_rows: a row may appear once (the penalties are applied to it in place)");
        r[i].z = I.trunk.g.logits + std::size_t(rows[i]) * I.cfg.n_vocab;
        r[i].p = sp[i];
        r[i].hist = hist[i];
        r[i].n_hist = n_hist[i];
        r[i].seed = seed[i];
        r[i].index = index[i];
    }
    I.sampler().sample_rows(r, n, out);
}

int Engine::mtp_draft_gated(int pos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int nd, const sampling::Params& sp, const std::int32_t* hist, int n_hist, std::uint64_t seed,
                            std::uint64_t index0, const sampling::DraftGate& gate, std::int32_t* drafts, int* steps) {
    return impl_->mtp_draft_sampled(pos0, ctoks, hsel, ncatch, nd, sp, hist, n_hist, seed, index0, drafts, &gate, steps);
}
Engine::VerifyResult Engine::spec_verify(int k, const sampling::Params& sp, const std::int32_t* hist, int n_hist, const std::int32_t* drafts, std::uint64_t seed, std::uint64_t index0) {
    Impl& I = *impl_;
    if (I.win_n != k + 1) throw std::runtime_error("spec_verify: the last window pass must be an eval_window_keep of " + std::to_string(k + 1) + " positions");
    I.check_logits("spec_verify", k, sp);
    if (k > 0 && I.mtp.draft_epoch != I.mtp.rows_epoch) throw std::runtime_error("spec_verify: the rows of the draft head changed after the drafts were drawn (mtp_request_rows)");
    if (I.win_was_ms) throw std::runtime_error("spec_verify: the last window pass was a multi-session pass (eval_ms); verification of its rows is not implemented");
    const GpuSampler::Verify v = I.sampler().verify(k, I.trunk.g.logits, sp, hist, n_hist, drafts, seed, index0);
    return {v.accepted, v.token, v.residual_empty};
}

} // namespace maavo::engine
