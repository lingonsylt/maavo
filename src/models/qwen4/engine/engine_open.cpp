// Opening an engine: binds the tensors of the model file, divides the memory, uploads the weights.
#include "models/qwen4/engine/engine_impl.h"

namespace maavo::engine {

namespace {

// MemAvailable headroom above the pinned store (plus the refusal floor of 4 GiB) below which open() prints a warning; value justified in docs/reports/task_m7.11_report.md
constexpr std::size_t kOpenWarnHeadroom = 5ull << 30;   // low enough that an idle machine (22.7-23.1 GiB available) does not warn on every run

}   // namespace

const gguf::TensorInfo* Engine::Impl::find(const std::string& name) {
    const gguf::GgufFile* src = file;
    if (mtp_gguf && name.rfind(blk(static_cast<int>(cfg.n_layer), ""), 0) == 0) src = mtp_gguf.get();   // block 40 comes from --mtp-file
    const gguf::TensorInfo* t = src->find_tensor(name);
    if (!t) throw std::runtime_error("tensor not found: " + name + (src == file ? "" : " (in the --mtp-file " + opt.mtp_file + ")"));
    if (t->unknown_type() || !t->data) throw std::runtime_error("unsupported: tensor " + name + " has an unknown ggml type");
    return t;
}

void Engine::Impl::shape(const gguf::TensorInfo* t, std::uint64_t a, std::uint64_t b, std::uint64_t c) {
    if (t->ne[0] != a || t->ne[1] != b || t->ne[2] != c || t->ne[3] != 1)
        throw std::runtime_error("tensor " + t->name + " has an unexpected shape");
}

void Engine::Impl::evict_range_any(const void* p, std::uint64_t n) const {
    file->evict_range(p, n);
    if (mtp_gguf) mtp_gguf->evict_range(p, n);
}

void Engine::Impl::bind_lin(Lin& L, const std::string& name, std::uint64_t n_in, std::uint64_t n_out) {
    const gguf::TensorInfo* t = find(name);
    shape(t, n_in, n_out, 1);
    L.rows = static_cast<int>(n_out);
    L.cols = static_cast<int>(n_in);
    if (t->type_id == 0) L.kind = Lin::F32;
    else if (t->type_id == 30) L.kind = Lin::BF16;
    else if (gpu::wtype_from_ggml(t->type_id, L.wt)) L.kind = Lin::Quant;
    else throw std::runtime_error("unsupported: tensor " + name + " has type " + quant::type_name(t->type_id) + ", no GPU kernel");
    plan.push_back({t->data, t->n_bytes, &L.w});
}

void Engine::Impl::bind_f32(const float*& dst, const std::string& name, std::uint64_t n) {
    const gguf::TensorInfo* t = find(name);
    if (t->n_elements() != n) throw std::runtime_error("tensor " + name + " has an unexpected size");
    if (t->type_id == 0) {
        plan.push_back({t->data, t->n_bytes, reinterpret_cast<const void**>(&dst)});
    } else if (t->type_id == 1 || t->type_id == 30) {  // F16, BF16 (ple_conv1d of the abliterated file) -> F32 on the host
        converted.emplace_back(n);
        quant::dequantize(t->type_id, t->data, converted.back().data(), n);
        plan.push_back({converted.back().data(), n * 4, reinterpret_cast<const void**>(&dst)});
    } else {
        throw std::runtime_error("unsupported: vector tensor " + name + " has type " + quant::type_name(t->type_id));
    }
}

void Engine::Impl::bind_router(Lin& L, const std::string& name) {
    const gguf::TensorInfo* t = find(name);
    if (t->type_id == 0) {
        shape(t, cfg.n_embd, cfg.n_expert, 1);
        const std::size_t n = t->n_elements();
        const auto* const from = static_cast<const std::uint32_t*>(static_cast<const void*>(t->data));
        std::vector<std::uint16_t>& to = routers.emplace_back(n);
        std::uint32_t lost = 0;
        for (std::size_t i = 0; i < n; ++i) {
            to[i] = static_cast<std::uint16_t>(from[i] >> 16);
            lost |= from[i] & 0xFFFF;
        }
        if (lost) throw std::runtime_error("unsupported: tensor " + name + " has values that BF16 cannot hold");
        L.rows = static_cast<int>(cfg.n_expert);
        L.cols = static_cast<int>(cfg.n_embd);
        L.kind = Lin::BF16;
        plan.push_back({to.data(), n * 2, &L.w});
        return;
    }
    bind_lin(L, name, cfg.n_embd, cfg.n_expert);
    if (L.kind != Lin::BF16) throw std::runtime_error("unsupported: tensor " + name + " has type " + quant::type_name(t->type_id) + ", not F32 or BF16");
}

void Engine::Impl::bind_all() {
    const std::uint64_t lr = cfg.hc_lr;
    const int n_bind = static_cast<int>(cfg.n_layer) + (opt.mtp ? 1 : 0);   // + the MTP block (block 40), bound like a QSA + MoE layer
    if (opt.mtp && (cfg.n_nextn == 0 || cfg.mtp_layer() != static_cast<int>(cfg.n_layer)))
        throw std::runtime_error("unavailable: --mtp requested but the model has no MTP block");
    if (!opt.mtp_file.empty()) {
        if (!opt.mtp) throw std::runtime_error("--mtp-file given without MTP being enabled");
        std::string merr;
        mtp_gguf = gguf::GgufFile::open(opt.mtp_file, merr);
        if (!mtp_gguf) throw std::runtime_error("cannot open the --mtp-file " + opt.mtp_file + ": " + merr);
        // every tensor of the file must be a block-40 tensor and none may be silently ignored: list what the binder will not use
        const std::string pre = blk(static_cast<int>(cfg.n_layer), "");
        for (const auto& t : mtp_gguf->tensors())
            if (t.name.rfind(pre, 0) != 0) std::fprintf(stderr, "engine: --mtp-file tensor %s is not a block-%d tensor and is ignored\n", t.name.c_str(), static_cast<int>(cfg.n_layer));
    }
    if (opt.mtp && opt.verbose) std::fprintf(stderr, "engine: MTP block of %s\n", opt.mtp_file.empty() ? "the model" : opt.mtp_file.c_str());
    layers.resize(n_bind);
    expert_src.resize(n_bind);
    for (int il = 0; il < n_bind; ++il) {
        const bool is_mtp_block = il == static_cast<int>(cfg.n_layer);
        const std::size_t plan0 = plan.size();
        LayerW& L = layers[il];
        auto hcb = [&](HcW& h, const char* n, const char* d, const char* u) {
            bind_f32(h.norm, blk(il, n), HD);
            bind_lin(h.down, blk(il, d), HD, lr + HC);
            bind_lin(h.up, blk(il, u), lr, HD);
        };
        hcb(L.hc_attn, "hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight");
        hcb(L.hc_ffn, "hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight");
        bind_router(L.router, blk(il, "ffn_gate_inp.weight"));
        bind_f32(L.shexp_gate, blk(il, "ffn_gate_inp_shexp.weight"), E);
        bind_lin(L.sh_gate, blk(il, "ffn_gate_shexp.weight"), E, FF);
        bind_lin(L.sh_up, blk(il, "ffn_up_shexp.weight"), E, FF);
        bind_lin(L.sh_down, blk(il, "ffn_down_shexp.weight"), FF, E);
        for (const Lin* l : {&L.sh_gate, &L.sh_up, &L.sh_down})
            if (l->kind != Lin::Quant) throw std::runtime_error("shared-expert weight of block " + std::to_string(il) + " is not quantized");
        ExpertSrc& es = expert_src[il];
        es.g = find(blk(il, "ffn_gate_exps.weight"));
        es.u = find(blk(il, "ffn_up_exps.weight"));
        es.d = find(blk(il, "ffn_down_exps.weight"));
        shape(es.g, E, FF, cfg.n_expert);
        shape(es.u, E, FF, cfg.n_expert);
        shape(es.d, FF, E, cfg.n_expert);
        if (is_mtp_block) {
            mtp.expert_kind = mtp_expert_kind_of(es.g->type_id, es.u->type_id, es.d->type_id, il);
        } else if (!gpu::moe_kind_from_ggml(es.g->type_id, es.u->type_id, es.d->type_id, L.moe_kind))
            throw std::runtime_error("unsupported: no MoE kernel for the expert types of block " + std::to_string(il) + " (gate " +
                                     quant::type_name(es.g->type_id) + ", up " + quant::type_name(es.u->type_id) + ", down " +
                                     quant::type_name(es.d->type_id) + ")");
        if (cfg.is_recurrent(il)) {
            L.gdn = true;
            bind_lin(L.qkvz, blk(il, "attn_qkv_gate.weight"), E, CD + cfg.ssm_d_inner);
            bind_lin(L.beta_alpha, blk(il, "ssm_beta_alpha.weight"), E, 2 * NV);
            bind_lin(L.ssm_out, blk(il, "ssm_out.weight"), cfg.ssm_d_inner, E);
            bind_f32(L.conv1d, blk(il, "ssm_conv1d.weight"), std::uint64_t(CD) * cfg.ssm_conv_kernel);
            bind_f32(L.dt, blk(il, "ssm_dt.bias"), NV);
            bind_f32(L.A, blk(il, "ssm_a"), NV);
            bind_f32(L.ssm_norm, blk(il, "ssm_norm.weight"), cfg.ssm_d_state);
            if (L.qkvz.kind != Lin::Quant || L.beta_alpha.kind != Lin::Quant || L.ssm_out.kind != Lin::Quant)
                throw std::runtime_error("GDN projection of block " + std::to_string(il) + " is not quantized");
        } else {
            bind_lin(L.q, blk(il, "attn_q.weight"), E, 2ull * cfg.q_total());
            bind_lin(L.k, blk(il, "attn_k.weight"), E, cfg.kv_total());
            bind_lin(L.v, blk(il, "attn_v.weight"), E, cfg.kv_total());
            bind_lin(L.o, blk(il, "attn_output.weight"), cfg.q_total(), E);
            bind_f32(L.q_norm, blk(il, "attn_q_norm.weight"), cfg.head_dim);
            bind_f32(L.k_norm, blk(il, "attn_k_norm.weight"), cfg.head_dim);
            bind_lin(L.idx_q, blk(il, "indexer.q_proj.weight"), E, std::uint64_t(cfg.idx_n_head) * cfg.idx_head_dim);
            bind_lin(L.idx_k, blk(il, "indexer.k_proj.weight"), E, cfg.idx_head_dim);
            bind_f32(L.idx_q_norm, blk(il, "indexer.q_norm.weight"), cfg.idx_head_dim);
            bind_f32(L.idx_k_norm, blk(il, "indexer.k_norm.weight"), cfg.idx_head_dim);
            for (const Lin* l : {&L.q, &L.k, &L.v, &L.o})
                if (l->kind != Lin::Quant) throw std::runtime_error("QSA projection of block " + std::to_string(il) + " is not quantized");
            if (L.idx_q.kind != Lin::BF16 || L.idx_k.kind != Lin::BF16)
                throw std::runtime_error("indexer projections of block " + std::to_string(il) + " are not BF16");
        }
        if (cfg.is_ple(il)) {
            L.has_ple = true;
            bind_lin(L.ple_key, blk(il, "ple_key.weight"), E, HD);
            bind_lin(L.ple_value, blk(il, "ple_value.weight"), E, E);
            bind_f32(L.ple_nk, blk(il, "ple_norm_key.weight"), HD);
            bind_f32(L.ple_nq, blk(il, "ple_norm_query.weight"), HD);
            bind_f32(L.ple_nc, blk(il, "ple_norm_conv.weight"), HD);
            bind_f32(L.ple_conv, blk(il, "ple_conv1d.weight"), std::uint64_t(HD) * cfg.ple_conv_kernel);
            const bool q = ple_is_quantized(find(blk(il, "ple_key.weight"))->type_id, find(blk(il, "ple_value.weight"))->type_id);   // throws for a type without a kernel
            if (q != (L.ple_key.kind == Lin::Quant) || q != (L.ple_value.kind == Lin::Quant)) throw std::logic_error("PLE projection kinds disagree with their types");
            ple_quant = ple_quant || q;
        }
        if (is_mtp_block) {
            if (L.has_ple || L.gdn) throw std::runtime_error("the MTP block is expected to be a QSA block without PLE");
            bind_lin(mtp.eh_proj, blk(il, "nextn.eh_proj.weight"), 2ull * E, E);
            bind_f32(mtp.enorm, blk(il, "nextn.enorm.weight"), E);
            bind_f32(mtp.hnorm, blk(il, "nextn.hnorm.weight"), HD);
            bind_f32(mtp.head_hc.norm, blk(il, "nextn.hc_head_norm.weight"), HD);
            bind_lin(mtp.head_hc.down, blk(il, "nextn.hc_head_down.weight"), HD, lr);
            bind_lin(mtp.head_hc.up, blk(il, "nextn.hc_head_up.weight"), lr, HD);
            for (std::size_t k = plan0; k < plan.size(); ++k) mtp.dense_bytes += align_up(plan[k].bytes, 256);
        }
    }
    bind_f32(head_hc.norm, "output_hc_norm.weight", HD);
    bind_lin(head_hc.down, "output_hc_down.weight", HD, lr);
    bind_lin(head_hc.up, "output_hc_up.weight", lr, HD);
    bind_lin(output, "output.weight", E, cfg.n_vocab);
    if (output.kind != Lin::Quant) throw std::runtime_error("output.weight is not quantized");

    tok_embd = find("token_embd.weight");
    shape(tok_embd, E, cfg.n_vocab, 1);
    embd_deq = quant::dequant_fn(tok_embd->type_id);
    if (!embd_deq) throw std::runtime_error("unsupported: token_embd type " + quant::type_name(tok_embd->type_id));
    embd_row_bytes = (E / tok_embd->type->block_elems) * tok_embd->type->block_bytes;
    engram = find("per_layer_token_embd.weight");
    if (engram->ne[0] != cfg.ple_head_dim || engram->n_dims != 2)
        throw std::runtime_error("per_layer_token_embd.weight has an unexpected shape");
    engram_deq = quant::dequant_fn(engram->type_id);
    const std::size_t want_row = engram_row_bytes_of(engram->type_id, engram->ne[0]);   // IQ4_NL or Q4_1; throws for every other type
    if (!engram_deq) throw std::runtime_error("unsupported: per_layer_token_embd type " + quant::type_name(engram->type_id) + " has no CPU dequantizer");
    engram_row_bytes = (engram->ne[0] / engram->type->block_elems) * engram->type->block_bytes;
    if (engram_row_bytes != want_row) throw std::runtime_error("unexpected engram row size");
}

void Engine::Impl::allocate(std::string&) {
    const int n_bind = static_cast<int>(layers.size());   // trunk layers (+ the MTP block)
    const int n_gdn = [&] { int n = 0; for (int il = 0; il < n_bind; ++il) n += layers[il].gdn; return n; }();
    const int n_qsa = n_bind - n_gdn;
    // dense arena
    std::size_t dense = 0;
    for (const Slot& s : plan) dense += align_up(s.bytes, 256);
    const char* const no_sketch = opt.screened_head ? sketch_blocker(cfg.n_vocab) : "switched off";
    const std::size_t sketch_b = no_sketch ? 0 : sketch_bytes(cfg.n_vocab), fine_b = no_sketch ? 0 : fine_bytes(cfg.n_vocab);   // behind the weights
    if (no_sketch && opt.exec == ExecMode::Window) std::fprintf(stderr, "engine: screened output head %s%s; every pass computes all logits\n", opt.screened_head ? "unavailable: " : "", no_sketch);
    dense += align_up(sketch_b, 256) + align_up(fine_b, 256);
    // The experts, as one record each: gate | up | down, so that one expert is one contiguous copy
    std::size_t exp_bytes = 0;
    experts.clear();
    for (const ExpertSrc& e : expert_src) {
        ExpertGeom g;
        g.len[0] = e.g->n_bytes / 256; g.len[1] = e.u->n_bytes / 256; g.len[2] = e.d->n_bytes / 256;
        g.off[1] = align_up(g.len[0], 256);
        g.off[2] = align_up(g.off[1] + g.len[1], 256);
        g.stride = align_up(g.off[2] + g.len[2], 256);
        experts.push_back({g});
        exp_bytes += 256 * g.stride;
    }
    // state
    const int ring = static_cast<int>(ring_n());
    const std::size_t state_b = Recurrent::bytes(n_gdn, ring, use_ring());   // the KV / indexer storage is separate (VMM regions)
    st.vram_state_bytes = state_b;   // + the mapped KV (EngineStats::kv_mapped_bytes)

    std::size_t free_b = 0, total_b = 0;
    gpu::vram_info(free_b, total_b);
    const std::size_t kv_full = kv_bytes_for(opt.max_ctx), kv_init = kv_bytes_for(std::min(opt.max_ctx, std::max(opt.kv_initial_positions, 1)));
    const auto other_nokv = [&] { return dense + state_b + (96ull << 20); };   // + scratch, logits, modules
    const std::size_t head_room = 768ull << 20;
    if (mode == ExpertMode::Auto) {
        mode = (other_nokv() + kv_full + exp_bytes + head_room <= free_b) ? ExpertMode::Vram : (opt.exec == ExecMode::Window ? ExpertMode::Cache : ExpertMode::HostPinned);
    }
    if (mode == ExpertMode::Cache && opt.exec != ExecMode::Window) throw std::runtime_error("unsupported: the expert cache needs the window exec mode");
    // The screened head reads so few rows of the output matrix that they can come over PCIe. With an expert cache its place in VRAM is worth more to the experts
    const gguf::TensorInfo* const matrix = find("output.weight");
    st.head_on_host = head_far = mode == ExpertMode::Cache && sketch_b > 0;
    if (head_far) {
        std::erase_if(plan, [&](const Slot& s) { return s.dst == &output.w; });
        dense -= align_up(matrix->n_bytes, 256);
    }
    st.vram_dense_bytes = dense;
    kv_grow = mode == ExpertMode::Cache;   // only the cache can give memory back: the other modes map the whole max_ctx now
    const std::size_t other = other_nokv() + (kv_grow ? kv_init : kv_full);
    const std::size_t pin_bytes = exp_bytes + (head_far ? matrix->n_bytes : 0);
    if (mode == ExpertMode::Vram && other + exp_bytes + head_room > free_b)
        throw std::runtime_error("unavailable: experts do not fit in VRAM (" + std::to_string((other + exp_bytes) >> 20) + " MiB needed, " +
                                 std::to_string(free_b >> 20) + " MiB free)");
    if (mode != ExpertMode::Vram) {
        if (other + head_room > free_b) throw std::runtime_error("unavailable: dense weights and state do not fit in VRAM");
        const std::size_t avail = platform::memory_status().available_bytes;
        if (avail < pin_bytes + (4ull << 30))
            throw std::runtime_error("unavailable: pinning " + std::to_string(pin_bytes >> 20) + " MiB of weights would leave less than 4 GiB of RAM (MemAvailable " +
                                     std::to_string(avail >> 20) + " MiB)");
        // Between the refusal above and this level the engine opens, but the kernel has to push other processes' pages to swap while the store is pinned and the rest of the run has
        // little page cache to work with (see docs/reports/task_m7.11_report.md; the same figure is used by scripts/memcheck.sh).
        if (avail < pin_bytes + kOpenWarnHeadroom)
            std::fprintf(stderr, "engine: warning: MemAvailable is %zu MiB, below the %zu MiB this open wants (%zu MiB of pinned weights + %zu MiB headroom): expect swapping while they are pinned; "
                                 "close other programs for steady timings\n", std::size_t(avail >> 20), std::size_t((pin_bytes + kOpenWarnHeadroom) >> 20), std::size_t(pin_bytes >> 20), std::size_t(kOpenWarnHeadroom >> 20));
        else if (opt.verbose)
            std::fprintf(stderr, "engine: MemAvailable %zu MiB before pinning %zu MiB of weights\n", std::size_t(avail >> 20), std::size_t(pin_bytes >> 20));
        // Whatever touched the model before leaves page-table entries and clean page cache, which make the reclaim for the allocation below slow (28 to 37 s instead of 9 to 15 s). The pinned copy
        // replaces them anyway. Every buffer is allocated before the first byte of the model is read, for the same reason (350 MB/s instead of 17 GB/s, measured).
        file->evict_cache();
        if (mtp_gguf) mtp_gguf->evict_cache();
        pinned.resize(static_cast<std::size_t>(n_bind) + head_far);
        try {
            on_threads(4, [&](int t) {   // 4 threads: 8.5 s against 12.8 s for 17 GB with one
                for (std::size_t i = static_cast<std::size_t>(t); i < pinned.size(); i += 4) pinned[i].alloc(i < experts.size() ? 256 * experts[i].g.stride : matrix->n_bytes);
            });
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("unavailable: no pinned memory for the weights: ") + e.what());
        }
        st.host_pinned_bytes += pin_bytes;
        ph("allocate: pinned memory for the weights");
    }
    output_host = matrix->data;
    if (head_far) {
        std::uint8_t* const to = pinned.back();
        on_threads(8, [&](int t) {
            const std::size_t from = matrix->n_bytes * static_cast<std::size_t>(t) / 8, end = matrix->n_bytes * static_cast<std::size_t>(t + 1) / 8;
            std::memcpy(to + from, matrix->data + from, end - from);
        });
        evict_source(matrix);
        output.w = output_host = to;
    }
    // dense weights
    ph("allocate: checks, output matrix");
    dense_arena.alloc(dense + 4096);
    {
        // Through a small pinned staging buffer, not hipMemcpy straight from the mapped model file. A hipMemcpy from pageable memory makes the HIP runtime pin the source pages for the
        // GPU (a userptr registration that outlives the copy): the 2 GB of dense tensors in the model file then stayed resident in this process, and the driver faulted them back in
        // within 0.5 s whenever they were dropped (measured: RssFile 344 MiB right after madvise, 2272 MiB 0.5 s later, docs/reports/task_m7.11_report.md). The bytes are the same.
        constexpr std::size_t kStage = std::size_t(32) << 20;
        const gpu::Pinned<std::uint8_t> stg(kStage);
        std::size_t off = 0;
        const auto upload = [&](const void* src, std::size_t bytes) {
            std::uint8_t* const at = dense_arena.as<std::uint8_t>() + off;
            for (std::size_t o = 0; o < bytes; o += kStage) {
                const std::size_t n = std::min(kStage, bytes - o);
                std::memcpy(stg, static_cast<const std::uint8_t*>(src) + o, n);
                MAAVO_HIP(hipMemcpy(at + o, stg, n, hipMemcpyHostToDevice));
            }
            off += align_up(bytes, 256);
            return at;
        };
        for (const Slot& s : plan) *s.dst = upload(s.src, s.bytes);
        if (sketch_b) {
            const double t0 = now_ms();
            const std::unique_ptr<std::uint8_t[]> fine(new std::uint8_t[fine_b]);
            head_sketch = upload(sketch_matrix(output_host, matrix->n_bytes / cfg.n_vocab, cfg.n_vocab, quant::dequant_fn(matrix->type_id), fine.get()).get(), sketch_b);
            head_fine = upload(fine.get(), fine_b);
            if (opt.verbose)
                std::fprintf(stderr, "engine: sketch of the output matrix: %.0f MiB, made in %.0f ms; the matrix (%.0f MiB) is in %s\n", (sketch_b + fine_b) / 1048576.0, now_ms() - t0,
                             matrix->n_bytes / 1048576.0, head_far ? "host memory" : "VRAM");
        }
    }
    ph("allocate: dense weights upload (page-in of the dense tensors)");
    // experts
    expert_tables.alloc(std::size_t(n_bind) * 256 * sizeof(ExpertPtrsHost));
    if (mode == ExpertMode::Cache) cache_rng.alloc(std::size_t(n_bind) * sizeof(maavo_pk::PCacheRng));
    if (mode == ExpertMode::Vram) expert_vram.alloc(exp_bytes);
    gpu::Pinned<std::uint8_t> block;   // of the experts that go to VRAM
    std::size_t voff = 0;
    for (int il = 0; il < n_bind; ++il) {
        const ExpertSrc& e = expert_src[il];
        const ExpertGeom& g = experts[il].g;
        const std::uint8_t* const from[3] = {e.g->data, e.u->data, e.d->data};
        const std::size_t bytes = 256 * g.stride;
        if (mode == ExpertMode::Vram && (il == 0 || g.stride > experts[il - 1].g.stride)) block.alloc(bytes);
        std::uint8_t* const to = mode == ExpertMode::Vram ? block : pinned[il];
        on_threads(8, [&](int t) {
            for (std::size_t x = 32 * static_cast<std::size_t>(t); x < 32 * static_cast<std::size_t>(t + 1); ++x)
                for (int k = 0; k < 3; ++k) std::memcpy(to + x * g.stride + g.off[k], from[k] + x * g.len[k], g.len[k]);
        });
        experts[il].at = to;
        if (mode == ExpertMode::Vram) {
            experts[il].at = expert_vram.as<std::uint8_t>() + voff;
            expert_vram.upload(to, bytes, voff);
            voff += bytes;
        }
        ExpertPtrsHost* const table = expert_tables.as<ExpertPtrsHost>() + std::size_t(il) * 256;
        layers[il].experts = table;
        if (mode != ExpertMode::Cache) {   // the cache writes its tables itself, with shader stores
            std::vector<ExpertPtrsHost> tab(256);
            for (std::size_t x = 0; x < 256; ++x) {
                const std::uint8_t* const r = experts[il].at + x * g.stride;
                tab[x].gate = r + g.off[0];
                tab[x].up = r + g.off[1];
                tab[x].down = r + g.off[2];
            }
            MAAVO_HIP(hipMemcpy(table, tab.data(), 256 * sizeof(ExpertPtrsHost), hipMemcpyHostToDevice));
        }
        // The source is never read again: without this the page cache of the model file grows to the size of the experts (17 GB) while the pinned store of the same size is being filled
        evict_source(e.g), evict_source(e.u), evict_source(e.d);
    }
    st.vram_expert_bytes = mode == ExpertMode::Vram ? exp_bytes : 0;
    ph("allocate: copy of the experts");

    // state
    state.alloc(state_b);
    rec.place(state.data(), n_gdn, ring, use_ring());
    for (int il = 0, g = 0; il < n_bind; ++il) if (layers[il].gdn) layers[il].gdn_index = g++;
    // KV / indexer regions: virtual ranges for max_ctx positions, physical memory mapped for the first kv_init positions (all of max_ctx unless the cache can give memory back)
    {
        const std::size_t g = gpu::VmmRegion::granularity();
        kvr.resize(std::size_t(n_qsa) * 6);
        int qi = 0;
        for (int il = 0; il < n_bind; ++il) {
            if (layers[il].gdn) continue;
            kv_layer.push_back(il);
            LayerW& Lw = layers[il];
            for (int b = 0; b < 6; ++b) {
                const std::size_t full = kv_buf_bytes(b, opt.max_ctx);
                if (full == 0) continue;
                kvr[std::size_t(qi) * 6 + b].reserve(full, g);
            }
            auto P = [&](int b) { return reinterpret_cast<_Float16*>(kvr[std::size_t(qi) * 6 + b].base()); };
            Lw.Kc = P(0); Lw.Vc = P(1);
            if (opt.kv_int8) { Lw.Ks = P(2); Lw.Vs = P(3); }
            Lw.idxraw = P(4); Lw.pooled = P(5);
            ++qi;
        }
        kv_map_dedicated(kv_grow ? std::min(opt.max_ctx, std::max(opt.kv_initial_positions, 1)) : opt.max_ctx);
    }
    st.kv_int8_resolved = opt.kv_int8 != 0;
    // scratch
    const std::size_t nblk = std::size_t(opt.max_ctx) / 4 + 16;
    const std::size_t scratch_b = (std::size_t(cfg.n_vocab) + 140000) * 4 + nblk * 4 + (2 << 20);
    scratch.alloc(scratch_b);
    st.vram_scratch_bytes = scratch_b;
    {
        std::uint8_t* p = scratch.as<std::uint8_t>();
        auto fl = [&](std::size_t n) { float* r = reinterpret_cast<float*>(p); p += align_up(n * 4, 256); return r; };
        auto in = [&](std::size_t n) { int* r = reinterpret_cast<int*>(p); p += align_up(n * 4, 256); return r; };
        H = fl(HD); xn = fl(HD); lo = fl(256); z = fl(272); gate = fl(HD); a = fl(E); inj = fl(8); y = fl(E); Eg = fl(E);
        key = fl(HD); value = fl(E); qkvz = fl(12288); ba = fl(64); u = fl(CD); beta = fl(NV); gdec = fl(NV); og = fl(4096);
        Qf = fl(8192); Kp = fl(512); Vp = fl(512); Ik = fl(128); Iq = fl(512); Qn = fl(4096); IQn = fl(512);
        scores = fl(nblk); O = fl(4096); rlog = fl(256); wts = fl(8); moe_h = fl(gpu::MoeKernels::h_bytes(1) / 4);
        moe_part = fl(gpu::MoeKernels::part_bytes(1) / 4); moe_out = fl(E); shg = fl(FF); shu = fl(FF); shh = fl(FF);
        shout = fl(E); yffn = fl(E); logits = fl(cfg.n_vocab);
        sel = in(512 + 16); nsel = in(4); ids = in(8); amax = in(4);
        xq = reinterpret_cast<std::int8_t*>(p); p += align_up(gpu::xq_bytes(1, HD), 256);
        xm = p; p += align_up(gpu::xmeta_bytes(1, HD), 256);
        eng_dev = p; p += align_up(16 * engram_row_bytes, 256);
        if (static_cast<std::size_t>(p - scratch.as<std::uint8_t>()) > scratch_b) throw std::logic_error("scratch overflow");
    }
    h_H.alloc(HD);
    h_eng.alloc(16 * engram_row_bytes);
}

std::unique_ptr<Engine> Engine::open(const gguf::GgufFile& f, const EngineOptions& opt, std::string& error) {
    std::unique_ptr<Engine> m(new Engine());
    m->impl_ = std::make_unique<Impl>();
    Impl& I = *m->impl_;
    I.file = &f;
    I.opt = opt;
    I.mode = opt.experts;
    // Int8 KV is explicit: on when asked for, off when forbidden, otherwise on iff the allocated context exceeds kv_int8_auto_ctx (window exec mode only)
    if (opt.kv_int8 < 0) {
        I.opt.kv_int8 = (opt.exec == ExecMode::Window && opt.max_ctx > opt.kv_int8_auto_ctx) ? 1 : 0;
        if (opt.verbose) std::fprintf(stderr, "engine: KV cache %s (auto: max_ctx %d %s %d%s)\n", I.opt.kv_int8 ? "int8" : "F16", opt.max_ctx, I.opt.kv_int8 ? ">" : "<=", opt.kv_int8_auto_ctx,
                                      opt.exec == ExecMode::Window ? "" : ", int8 needs the window exec mode");
    } else {
        I.opt.kv_int8 = opt.kv_int8 ? 1 : 0;
        if (opt.verbose) std::fprintf(stderr, "engine: KV cache %s (forced by the option)\n", I.opt.kv_int8 ? "int8" : "F16");
    }
    const auto t_open0 = std::chrono::steady_clock::now();
    auto t_ph = t_open0;
    const bool open_mem = [] { const char* e = std::getenv("MAAVO_OPEN_PROFILE"); return e && e[0] == '2'; }();
    auto phase = [&](const char* name) {   // open-phase timer (EngineStats::open_phases_ms; printed with verbose or MAAVO_OPEN_PROFILE=1)
        const auto t = std::chrono::steady_clock::now();
        I.st.open_phases_ms.emplace_back(name, std::chrono::duration<double, std::milli>(t - t_ph).count());
        t_ph = t;
        if (open_mem) {   // host memory of the process after every open phase (MAAVO_OPEN_PROFILE=2)
            const platform::ProcessMemory pm = platform::process_memory();
            if (pm.ok)
                std::fprintf(stderr, "engine: mem after \"%s\": anon %.0f MiB, file %.0f MiB, shmem (pinned) %.0f MiB, swapped %.0f MiB\n", name, pm.rss_anon / 1048576.0, pm.rss_file / 1048576.0,
                             pm.rss_shmem / 1048576.0, pm.swap_bytes / 1048576.0);
            else
                std::fprintf(stderr, "engine: mem after \"%s\": %s\n", name, pm.error.c_str());
        }
    };
    I.ph_cb = phase;
    try {
        if (!ModelConfig::from_gguf(f, I.cfg, error)) return nullptr;
        if (!I.cfg.validate(error)) return nullptr;
        if (I.cfg.n_expert != 256 || I.cfg.n_expert_used != 8 || I.cfg.n_embd != E || I.cfg.hc != HC || I.cfg.ssm_dt_rank != NV ||
            I.cfg.n_ff_exp != FF || I.cfg.ssm_d_state != 128 || I.cfg.head_dim != 256 || I.cfg.idx_head_dim != 128)
            throw std::runtime_error("unsupported: the engine kernels are fixed to the Qwen4-35B-A3B shapes");
        I.device = gpu::select_gfx1101().index;
        MAAVO_HIP(hipStreamCreate(&I.stream));
        phase("config + device init");
        I.bind_all();
        phase("bind tensors");
        for (const gguf::ShardInfo& sh : f.shards()) {
            const auto* m = static_cast<const std::uint8_t*>(sh.map.data);
            if (m && I.engram->data >= m && I.engram->data + I.engram->n_bytes <= m + sh.map.size) I.engram_map = &sh.map;
        }
        if (!I.engram_map) throw std::runtime_error("the engram table is not inside a mapping of the model file");
        I.gemv = std::make_unique<gpu::GemvKernels>();
        I.moe = std::make_unique<gpu::MoeKernels>();
        I.ops = std::make_unique<gpu::Launcher>("ops");
        if (opt.exec == ExecMode::Ops && I.engram->type_id == quant::GGML_Q4_1) I.evar = std::make_unique<gpu::Launcher>("engram_var");
        I.fold_mod = std::make_unique<gpu::Module>("gdn_fold");
        I.f_fold = gpu::Kernel(*I.fold_mod, "gdn_fold");
        phase("module load (gemv, moe, ops)");
        I.theta_scale = std::pow(I.cfg.rope_freq_base, -2.0f / static_cast<float>(I.cfg.n_rot));
        I.wgs = opt.wgs > 0 ? opt.wgs : 60;
        std::string why;
        I.allocate(why);
        phase("allocate: remainder (state, KV VA, scratch)");
        if (I.opt.kv_int8 && opt.exec != ExecMode::Window) throw std::runtime_error("unsupported: the int8 KV cache is implemented for the window exec mode (and its batched prefill, MTP draft) only");
        if (opt.mtp && opt.exec != ExecMode::Window) throw std::runtime_error("unsupported: the MTP draft needs the window exec mode");
        if (opt.exec == ExecMode::Window) I.setup_decode();
        phase("setup decode kernels + MTP");
        if (opt.prefill_chunk > 0) I.setup_prefill();   // before the cache arena takes the free VRAM
        if (!opt.mmproj.empty()) I.open_vision();
        phase("setup prefill");
        if (I.mode == ExpertMode::Cache) { I.setup_cache(); I.kv_static_map(); }
        phase("setup cache + seed + KV static map");
        I.kv_zero_active();   // the KV positions that are addressable from the start
        I.reset_state();
        phase("zero KV + reset");
        I.kvg_device = !I.kernels.empty() && gpu::kv_guard_present(I.window_kernel(1).module());   // built with MAAVO_KV_GUARD=1
        I.kvg_push();
        if (I.kvg_device && opt.verbose) std::fprintf(stderr, "engine: KV overrun guard: device checks are compiled in (MAAVO_KV_GUARD=1)\n");
        for (const Slot& sl : I.plan) I.evict_range_any(sl.src, sl.bytes);   // the dense tensors are on the GPU (and the rows of the draft head were copied by setup_mtp)
        I.converted.clear();
        I.converted.shrink_to_fit();
        I.routers.clear();
        I.routers.shrink_to_fit();
        phase("release dense source pages");
        if (opt.verbose)
            std::fprintf(stderr, "engine: experts %s, VRAM dense %.0f MiB + experts %.0f MiB + state %.0f MiB + scratch %.0f MiB, pinned host %.0f MiB, max_ctx %d\n",
                         I.mode == ExpertMode::Vram ? "all resident in VRAM" : I.mode == ExpertMode::Cache ? "in pinned host memory + VRAM slot cache" : "in pinned host memory (zero-copy)", I.st.vram_dense_bytes / 1048576.0,
                         I.st.vram_expert_bytes / 1048576.0, I.st.vram_state_bytes / 1048576.0, I.st.vram_scratch_bytes / 1048576.0,
                         I.st.host_pinned_bytes / 1048576.0, opt.max_ctx);
        I.st.open_total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_open0).count();
        const char* ep = std::getenv("MAAVO_OPEN_PROFILE");
        if (opt.verbose || (ep && *ep && *ep != '0')) {
            std::fprintf(stderr, "engine: open took %.0f ms:\n", I.st.open_total_ms);
            for (const auto& p : I.st.open_phases_ms) std::fprintf(stderr, "engine:   %8.0f ms  %s\n", p.second, p.first.c_str());
        }
    } catch (const std::exception& e) {
        error = e.what();
        return nullptr;
    }
    I.ph_cb = nullptr;
    return m;
}

} // namespace maavo::engine
