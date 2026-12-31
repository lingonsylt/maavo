// The MTP block: its draft chain and the rows of its head.
#include "models/qwen4/engine/engine_impl.h"

#include <fstream>

#include "gpu/sampler_history.h"
#include "models/qwen4/kernels/draft_rows_params.h"

namespace maavo::engine {

// ---- MTP draft ---------------------------------------------------------------------------------------------------------------------------------
void Engine::Impl::setup_mtp() {
    using namespace maavo_pk;
    Mtp& M = mtp;
    M.on = true;
    const std::size_t V = cfg.n_vocab;
    if (opt.mtp_vocab < 4 || opt.mtp_vocab % 4 || static_cast<std::size_t>(opt.mtp_vocab) > V)
        throw std::runtime_error("mtp_vocab must be a multiple of 4, at most " + std::to_string(V) + " (it is " + std::to_string(opt.mtp_vocab) + ")");
    M.rows = opt.mtp_vocab;
    if (opt.mtp_request_rows < 0 || opt.mtp_request_rows > M.rows) throw std::runtime_error("mtp_request_rows must be 0.." + std::to_string(M.rows));
    M.req_rows = opt.mtp_request_rows;
    if (tok_embd->type_id != quant::GGML_Q5_K && tok_embd->type_id != quant::GGML_Q8_0 && tok_embd->type_id != quant::GGML_IQ4_NL)
        throw std::runtime_error("unsupported: the draft kernel reads token embeddings in Q5_K, Q8_0 or IQ4_NL, this model has " + quant::type_name(tok_embd->type_id));
    // the draft vocabulary: the first tokens of the list. In ascending order, so that of two equal logits the lower row is the lower token, as with the full head
    if (opt.mtp_vocab_list.empty()) throw std::runtime_error("unavailable: the draft head needs a token frequency list (EngineOptions::mtp_vocab_list)");
    std::ifstream f(opt.mtp_vocab_list, std::ios::binary);
    if (!f) throw std::runtime_error("unavailable: cannot open the draft vocabulary list " + opt.mtp_vocab_list);
    std::vector<std::int32_t> ids(M.rows);
    f.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(ids.size() * 4));
    if (static_cast<std::size_t>(f.gcount()) != ids.size() * 4)
        throw std::runtime_error("unavailable: the draft vocabulary list " + opt.mtp_vocab_list + " has fewer than " + std::to_string(M.rows) + " entries");
    M.fixed.assign(V, 0);
    for (std::int32_t t : ids) {
        if (t < 0 || static_cast<std::size_t>(t) >= V || M.fixed[static_cast<std::size_t>(t)])
            throw std::runtime_error("unavailable: the draft vocabulary list has an out-of-range or duplicate token id");
        M.fixed[static_cast<std::size_t>(t)] = 1;
    }
    M.fill.assign(ids.end() - M.req_rows, ids.end());
    for (std::int32_t t : M.fill) M.fixed[static_cast<std::size_t>(t)] = 0;
    std::sort(ids.begin(), ids.end() - M.req_rows);
    std::sort(ids.end() - M.req_rows, ids.end());
    const gguf::TensorInfo* ot = find("output.weight");
    M.head_row = static_cast<int>((E / ot->type->block_elems) * ot->type->block_bytes);
    const std::size_t head_row = static_cast<std::size_t>(M.head_row);
    std::vector<std::uint8_t> head(ids.size() * head_row);
    M.emb.alloc(ids.size() * embd_row_bytes);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        std::memcpy(head.data() + i * head_row, output_host + static_cast<std::size_t>(ids[i]) * head_row, head_row);
        std::memcpy(M.emb + i * embd_row_bytes, embedding_row(ids[i]), embd_row_bytes);
    }
    M.head_rows.alloc(head.size());
    M.head_rows.upload(head.data(), head.size());
    if (const char* const no_sketch = head_sketch ? sketch_blocker(ids.size()) : nullptr) std::fprintf(stderr, "engine: screened draft head unavailable: %s\n", no_sketch);
    else if (head_sketch) {
        M.sketch.alloc(sketch_bytes(ids.size()));
        M.sketch.upload(sketch_matrix(head.data(), head_row, ids.size(), quant::dequant_fn(ot->type_id)).get(), M.sketch.size());
    }
    M.idmap.alloc(ids.size() * 4);
    M.idmap.upload(ids.data(), ids.size() * 4);
    M.idmap_h = ids;
    if (M.req_rows > 0) {
        if (M.head_row % 16) throw std::runtime_error("unsupported: request rows of the draft head need a row size that is a multiple of 16 bytes");
        M.mark.assign(V, 0);
        M.rows_mod = std::make_unique<gpu::Module>("draft_rows");
        M.rows_fn = gpu::Kernel(*M.rows_mod, "draft_rows");
        M.h_rows.alloc(std::size_t(M.req_rows) * 3);
    }
    // the chain: one block, and a head with the rows of the draft vocabulary
    PMtp t{};
    M.table.alloc(sizeof t);
    t.layer = decode_layer(static_cast<int>(cfg.n_layer));
    t.eh_proj = table_of(M.eh_proj);
    t.enorm = M.enorm;
    t.hnorm = M.hnorm;
    t.emb = M.emb;
    t.emb_type = static_cast<int>(tok_embd->type_id);
    t.emb_row = static_cast<int>(embd_row_bytes);
    t.idmap = M.idmap.as<int>();
    t.n_rows = M.rows;
    ArrayPlan a;
    a.add(M.hprev, HD * 4);
    a.add(M.logits, std::size_t(M.rows) * 4);
    a.add(M.d_row, kMaxDraft * 4);
    a.add(t.xq, 5 * 2 * E);
    a.add(t.xm, 5 * 2 * E / 32 * 8);
    a.place(M.memory);
    PGlobalW& g = M.chain.g;
    decode_dimensions(g);
    M.chain.split_grid(wgs, 0, 8, 0);
    g.mtp = M.table.as<PMtp>();
    g.layers = &g.mtp->layer;
    g.n_layer = 1;
    g.head_hc = table_of(M.head_hc);
    g.output = table_of(output);
    g.output.w = M.head_rows.data();
    g.output.rows = M.rows;
    g.sketch = M.sketch.size() ? M.sketch.as<std::uint8_t>() : nullptr;
    g.n_vocab = M.rows;
    M.chain.open(&t.layer, &t, mode == ExpertMode::Cache, opt.prof);
    t.d_tok = M.d_tok = g.out_token;
    t.d_row = M.d_row;
    M.table.upload(&t, sizeof t);
    M.h_emb.alloc(std::size_t(kMaxCatch) * E);
    kernels[0].draft = std::make_unique<DecodeObject>("decode_mtp", "decode_mtp", g);
    st.vram_mtp_bytes = M.dense_bytes + M.head_rows.size() + M.sketch.size() + M.idmap.size() + M.memory.size() + M.chain.bytes();
    st.host_pinned_bytes += ids.size() * embd_row_bytes;
    if (mode == ExpertMode::Vram) {
        const ExpertSrc& e = expert_src[cfg.n_layer];
        st.vram_mtp_bytes += e.g->n_bytes + e.u->n_bytes + e.d->n_bytes;
    }
    if (opt.verbose)
        std::fprintf(stderr, "engine: MTP draft chain, head of %d rows (%d follow the request), %.0f MiB of VRAM without cached experts\n", M.rows, M.req_rows, st.vram_mtp_bytes / 1048576.0);
}

void Engine::Impl::mtp_request_rows(const std::int32_t* prompt, int n) {
    Mtp& M = mtp;
    if (!M.on || M.req_rows == 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t R = static_cast<std::size_t>(M.req_rows), S = static_cast<std::size_t>(M.rows) - R;
    if (++M.stamp == 0) { std::fill(M.mark.begin(), M.mark.end(), 0u); M.stamp = 1; }
    std::vector<std::int32_t> want;
    want.reserve(R);
    auto take = [&](std::int32_t t) {
        if (t < 0 || static_cast<std::uint32_t>(t) >= cfg.n_vocab) return;   // image positions have no vocabulary id
        const std::size_t u = static_cast<std::size_t>(t);
        if (M.fixed[u] || M.mark[u] == M.stamp) return;
        M.mark[u] = M.stamp;
        want.push_back(t);
    };
    for (int i = n - 1; i >= 0 && want.size() < R; --i) take(prompt[i]);
    ++st.mtp_rows_calls;
    st.mtp_rows_prompt = static_cast<int>(want.size());
    for (std::size_t i = 0; i < R && want.size() < R; ++i) take(M.fill[i]);   // R entries, so the rows always fill up
    std::sort(want.begin(), want.end());   // the row order decides ties and the sampler's draws: it must not depend on what the rows held before
    MAAVO_HIP(hipStreamSynchronize(stream));   // the staging of the previous call and the host maps are free
    int *const ids = M.h_rows, *const row = ids + R, *const gone = row + R;
    int k = 0, ng = 0;
    for (std::size_t i = 0; i < R; ++i) {
        const std::int32_t old = M.idmap_h[S + i];
        if (old == want[i]) continue;
        if (!std::binary_search(want.begin(), want.end(), old)) gone[ng++] = old;
        ids[k] = want[i];
        row[k] = static_cast<int>(S + i);
        std::memcpy(M.emb + (S + i) * embd_row_bytes, embedding_row(want[i]), embd_row_bytes);
        ++k;
    }
    if (k) {
        ++M.rows_epoch;
        for (int i = 0; i < k; ++i) M.idmap_h[static_cast<std::size_t>(row[i])] = ids[i];
        maavo_dr::RowFill a{};
        a.head_src = static_cast<const std::uint8_t*>(output.w);
        a.head_dst = M.head_rows.as<std::uint8_t>();
        a.sketch_src = head_sketch;
        a.sketch_dst = M.sketch.size() ? M.sketch.as<std::uint8_t>() : nullptr;
        a.idmap = M.idmap.as<int>();
        a.inv = sampler().remap_rows(gone, ng, ids, row, k);
        a.ids = ids;
        a.row = row;
        a.gone = gone;
        a.n = k;
        a.n_gone = ng;
        a.head_row = M.head_row;
        M.rows_fn.launch(static_cast<unsigned>(std::min(k, 480)), 256, stream, a);
    }
    st.mtp_rows_changed = k;
    st.mtp_rows_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Checks what a draft chain is asked for and fills in the part of the kernel's argument that every use of it has. The embeddings of the catch-up tokens stay in pinned memory, where the kernel reads
// them: no chain may be running.
maavo_pk::PTokenM Engine::Impl::chain_args(const char* who, int pos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int nd) {
    using namespace maavo_pk;
    const auto refuse = [&](const std::string& why) { return std::runtime_error(std::string(who) + ": " + why); };
    if (!mtp.on) throw refuse("the engine was opened without EngineOptions::mtp");
    if (ncatch < 1 || ncatch > kMaxCatch) throw refuse(std::to_string(ncatch) + " catch-up tokens (1.." + std::to_string(kMaxCatch) + " supported)");
    if (nd < 0 || nd > kMaxDraft) throw refuse(std::to_string(nd) + " drafts (0.." + std::to_string(kMaxDraft) + " supported)");
    // Positions below mtp_past() may be evaluated again: the speculative loop redoes those that were drafted with the block's own hidden state. Rows behind the current position are never read.
    if (pos0 < 0 || pos0 > mtp.n) throw refuse("position " + std::to_string(pos0) + " leaves a gap in the MTP cache (mtp_past = " + std::to_string(mtp.n) + ")");
    const int positions = ncatch + std::max(nd - 1, 0);
    try { kv_ensure(pos0 + positions); } catch (const std::runtime_error& e) { throw refuse(e.what()); }
    kv_check(pos0, positions, who);
    PTokenM tk{};
    tk.pos0 = pos0;
    tk.ncatch = ncatch;
    tk.nd = nd;
    tk.prof = opt.prof;
    tk.emb_cat = mtp.h_emb;
    tk.route_log = mtp.chain.g.route_log;
    tk.img = image_pos(pos0, who);
    for (int i = 0; i < ncatch; ++i) {
        if (ctoks[i] < 0 || static_cast<std::uint32_t>(ctoks[i]) >= cfg.n_vocab) throw refuse("token id outside the vocabulary");
        if (!hsrc_ovr && (hsel[i] < -1 || hsel[i] >= win_n || (hsel[i] >= 0 && !win_head_valid)))
            throw refuse("hidden state selector " + std::to_string(hsel[i]) + " is not available (last window pass: " + std::to_string(win_n) + " positions, " + (win_head_valid ? "head run" : "no head run") + ")");
        tk.hsrc[i] = hsrc_ovr ? hsrc_ovr[i] : hsel[i] < 0 ? mtp.hprev : win_hidden(hsel[i]);
        embd_deq(embedding_row(ctoks[i]), mtp.h_emb + std::size_t(i) * E, E);
    }
    return tk;
}

// The chain has ended and its reply is on the host. routes: the experts of `steps` steps
void Engine::Impl::end_chain(const int* routes, int steps, ExpertCache::PassGuard& pg, const char* who) {
    const maavo_pk::Ctl& c = mtp.chain.reply->ctl;
    if (c.abort) {
        pg.end();
        mtp.chain.clear_control();
        throw std::runtime_error(std::string(who) + ": a grid barrier of the draft kernel timed out");
    }
    if (cache) {
        pg.end({routes, steps, static_cast<int>(cfg.n_layer), 1, 1});
        if (opt.cache_audit) cache->audit();
        check_bad_ptr(c);
    }
    kvg_poll(who);
}

void Engine::Impl::mtp_draft(int pos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int nd, std::int32_t* drafts) {
    const auto t0 = std::chrono::steady_clock::now();
    maavo_pk::PTokenM tk = chain_args("mtp_draft", pos0, ctoks, hsel, ncatch, nd);
    tk.top = screened(mtp.chain.g.sketch, 1);
    if (tk.top) tk.logits = mtp.logits;
    if (cache) cache->check();
    ExpertCache::PassGuard pg(cache.get());
    launch(draft_kernel(), mtp.chain, tk);
    const int steps = ncatch + std::max(nd - 1, 0), cut = unlogged_steps(tk);
    mtp.chain.read(stream, nd, cache ? steps : 0);
    if (cache) cache->poll();
    MAAVO_HIP(hipStreamSynchronize(stream));
    const DecodeReply& r = *mtp.chain.reply;
    end_chain(r.routes + std::size_t(cut) * 8, steps - cut, pg, "mtp_draft");
    if (nd) std::copy_n(r.tokens, nd, drafts);
    mtp.n = pos0 + ncatch;
    st.mtp_barriers_last = r.ctl.barriers;
    st.mtp_steps_last = steps;
    st.mtp_phase_us_last = mtp.chain.phase_times(wall_khz);
    st.mtp_ms_last = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool Engine::mtp_enabled() const { return impl_->mtp.on; }

int Engine::mtp_head_rows() const { return impl_->mtp.rows; }
void Engine::mtp_request_rows(const std::int32_t* prompt, int n) { impl_->mtp_request_rows(prompt, n); }
std::vector<std::int32_t> Engine::mtp_row_tokens() const { return impl_->mtp.idmap_h; }

long Engine::mtp_rows_audit() {
    Impl& I = *impl_;
    auto& M = I.mtp;
    if (!M.on) throw std::runtime_error("mtp_rows_audit: no draft head");
    MAAVO_HIP(hipStreamSynchronize(I.stream));
    const std::size_t R = static_cast<std::size_t>(M.rows), hb = static_cast<std::size_t>(M.head_row), eb = I.embd_row_bytes;
    std::vector<std::uint8_t> head(R * hb);
    std::vector<std::int32_t> ids(R);
    M.head_rows.download(head.data(), head.size());
    M.idmap.download(ids.data(), R * 4);
    const gguf::TensorInfo* ot = I.find("output.weight");
    long bad = 0;
    if (M.sketch.size()) {
        std::vector<std::uint8_t> sketch(M.sketch.size());
        M.sketch.download(sketch.data(), sketch.size());
        bad += std::memcmp(sketch.data(), sketch_matrix(head.data(), hb, R, quant::dequant_fn(ot->type_id)).get(), sketch.size()) != 0;
    }
    std::vector<std::int32_t> inv(I.cfg.n_vocab, -1);
    for (std::size_t i = 0; i < R; ++i) {
        const std::int32_t t = M.idmap_h[i];
        if (inv[static_cast<std::size_t>(t)] >= 0) ++bad;   // a token with two rows
        inv[static_cast<std::size_t>(t)] = static_cast<std::int32_t>(i);
        bad += ids[i] != t || std::memcmp(head.data() + i * hb, ot->data + static_cast<std::size_t>(t) * hb, hb) || std::memcmp(M.emb + i * eb, I.embedding_row(t), eb);
    }
    return bad + I.sampler().audit_rows(inv.data());
}
int Engine::mtp_past() const { return impl_->mtp.n; }
void Engine::mtp_keep_hidden(int i) {
    Impl& I = *impl_;
    if (!I.mtp.on) throw std::runtime_error("mtp_keep_hidden: the engine was opened without EngineOptions::mtp");
    if (!I.win_head_valid || i < 0 || i >= I.win_n) throw std::runtime_error("mtp_keep_hidden: window position " + std::to_string(i) + " has no hidden state");
    MAAVO_HIP(hipMemcpyAsync(I.mtp.hprev, I.win_hidden(i), HD * 4, hipMemcpyDeviceToDevice, I.stream));
}
void Engine::mtp_draft(int pos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int nd, std::int32_t* drafts) { impl_->mtp_draft(pos0, ctoks, hsel, ncatch, nd, drafts); }

// Every draft is a launch of its own, with the general sampler behind it. The next one starts from the row that was drawn and from the hidden state that the launch before has left.
int Engine::Impl::mtp_draft_sampled(int pos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int nd, const sampling::Params& sp, const std::int32_t* hist, int n_hist,
                                    std::uint64_t seed, std::uint64_t index0, std::int32_t* drafts, const sampling::DraftGate* gate, int* n_steps) {
    using namespace maavo_pk;
    Mtp& M = mtp;
    if (nd < 1 || nd > kMaxDraft) throw refused_drafts("mtp_draft_sampled", nd);
    const auto t0 = std::chrono::steady_clock::now();
    PTokenM first = chain_args("mtp_draft_sampled", pos0, ctoks, hsel, ncatch, nd);
    first.nd = 1;
    first.skip_out = 1;   // the sampler writes d_tok and d_row
    first.logits = M.logits;
    first.top = screened(M.chain.g.sketch, best_needed(sp));
    GpuSampler& S = sampler();
    M.draft_epoch = M.rows_epoch;
    if (cache) cache->check();
    ExpertCache::PassGuard pg(cache.get());
    int rows = 0;
    const auto run = [&](PTokenM& tk) {
        launch(draft_kernel(), M.chain, tk);
        if (!cache) return;   // the launches overwrite each other's log: every one goes to a place of its own on the host
        const int cut = unlogged_steps(tk), steps = tk.ncatch - cut;
        MAAVO_HIP(hipMemcpyAsync(M.chain.reply->routes + std::size_t(rows) * 8, tk.route_log + std::size_t(cut) * 8, std::size_t(steps) * 8 * 4, hipMemcpyDeviceToHost, stream));
        rows += steps;
    };
    run(first);
    S.draft_step(0, M.logits, sp, hist, n_hist, seed, index0);
    if (cache) cache->poll();
    std::vector<std::int32_t> h;
    if (nd > 1) prepare_penalty_history(h, sp, hist, n_hist, nd - 1);
    PTokenM next = first;
    next.ncatch = 1;
    next.hsrc[0] = M.chain.g.Hb + std::size_t(kWMax) * HD;
    double qmax[kMaxDraft] = {};   // largest probability of every draft distribution, for the gate
    for (int j = 1; j < nd; ++j) {
        const bool pen = sp.has_penalties();   // the history of draft j contains draft j - 1: one host round trip per step
        if (pen) MAAVO_HIP(hipMemcpyAsync(M.chain.reply->tokens + (j - 1), M.d_tok + (j - 1), sizeof(*M.d_tok), hipMemcpyDeviceToHost, stream));
        if (gate) S.read_draft_weight(j - 1);
        if (pen || gate) MAAVO_HIP(hipStreamSynchronize(stream));
        if (gate) {
            qmax[j - 1] = S.draft_max_prob(j - 1);
            if (!gate->more(j, qmax)) { nd = j; break; }   // the chain ends with j drafts computed
        }
        if (pen) h.push_back(M.chain.reply->tokens[j - 1]);
        next.pos0 = pos0 + ncatch + j - 1;
        next.chain_row = M.d_row + (j - 1);
        run(next);
        S.draft_step(j, M.logits, sp, h.data(), static_cast<int>(h.size()), seed, index0 + static_cast<std::uint64_t>(j));
    }
    const bool open = gate && nd > 1 && qmax[nd - 1] == 0;   // whether the last draft is verified depends on its own weight too
    if (open) S.read_draft_weight(nd - 1);
    M.chain.read(stream, nd, 0);   // the routes are there already
    MAAVO_HIP(hipStreamSynchronize(stream));
    if (open) qmax[nd - 1] = S.draft_max_prob(nd - 1);
    end_chain(M.chain.reply->routes, rows, pg, "mtp_draft_sampled");
    for (int i = 0; i < nd; ++i) {
        drafts[i] = M.chain.reply->tokens[i];
        if (drafts[i] < 0 || static_cast<std::uint32_t>(drafts[i]) >= cfg.n_vocab) throw std::runtime_error("mtp_draft_sampled: sampler returned token id " + std::to_string(drafts[i]));
    }
    M.n = pos0 + ncatch;
    st.mtp_barriers_last = 0;   // of several launches: not collected
    st.mtp_steps_last = ncatch + nd - 1;
    st.mtp_ms_last = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (n_steps) *n_steps = nd;
    return gate ? gate->keep(nd, qmax) : nd;
}

void Engine::mtp_draft_sampled(int pos0, const std::int32_t* ctoks, const int* hsel, int ncatch, int nd, const sampling::Params& sp, const std::int32_t* hist, int n_hist, std::uint64_t seed,
                               std::uint64_t index0, std::int32_t* drafts) {
    impl_->mtp_draft_sampled(pos0, ctoks, hsel, ncatch, nd, sp, hist, n_hist, seed, index0, drafts);
}

} // namespace maavo::engine
