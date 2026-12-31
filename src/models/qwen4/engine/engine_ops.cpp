// ExecMode::Ops: one kernel launch per operation. The reference for the kernels of the window pass.
#include "models/qwen4/engine/engine_impl.h"

#include "models/qwen4/ref/layers.h"

namespace maavo::engine {

void Engine::Impl::quantize(const float* x, int cols) {
    gemv->quantize_x(x, xq, xm, cols, 1, stream);
    ++nl;
}

void Engine::Impl::lin(const Lin& l, const float* x, float* y) {
    switch (l.kind) {
        case Lin::Quant:
            gemv->gemv(l.wt, l.w, l.rows, l.cols, xq, xm, y, 1, stream);
            ++nl;
            break;
        case Lin::F32:
            L("gemv_f32x", (l.rows + 7) / 8, 256, static_cast<const float*>(l.w), x, y, l.rows, l.cols);
            break;
        case Lin::BF16:
            L("gemv_bf16x", (l.rows + 7) / 8, 256, static_cast<const std::uint16_t*>(l.w), x, y, l.rows, l.cols);
            break;
    }
}

void Engine::Impl::tap(const char* name, int il, const float* dev, int n) {
    if (!hook) return;
    MAAVO_HIP(hipStreamSynchronize(stream));
    std::vector<float> h(n);
    MAAVO_HIP(hipMemcpy(h.data(), dev, sizeof(float) * n, hipMemcpyDeviceToHost));
    hook(name, il, h.data(), n);
}

void Engine::Impl::hc_mix(const float* Hs, const HcW& w, float* a_out, float* inj_out) {
    L("rmsnorm_rows", HC, 256, Hs, w.norm, xn, E, E, cfg.rms_eps);
    quantize(xn, HD);
    if (hc_attn_half) { tap("xq_attn", cur_il, reinterpret_cast<const float*>(xq), 4096); tap("xm_attn", cur_il, reinterpret_cast<const float*>(xm), 1024); }
    lin(w.down, xn, z);
    L("hc_lo", 1, 256, static_cast<const float*>(z), lo, inj_out, static_cast<int>(cfg.hc_lr), w.down.rows, 0.25f);
    quantize(lo, static_cast<int>(cfg.hc_lr));
    lin(w.up, lo, gate);
    L("hc_mix_out", E / 256, 256, static_cast<const float*>(xn), static_cast<const float*>(gate), a_out, E, HC, 0.25f);
}

void Engine::Impl::ple(const LayerW& Lw) {
    if (engram->type_id == quant::GGML_Q4_1) evar->launch("engram_dequant_q4_1", E / 256, 256, stream, static_cast<const std::uint8_t*>(eng_dev), Eg, static_cast<int>(engram_row_bytes));
    else L("engram_dequant", E / 256, 256, static_cast<const std::uint8_t*>(eng_dev), Eg, static_cast<int>(engram_row_bytes));
    if (ple_quant) quantize(Eg, E);
    lin(Lw.ple_key, Eg, key);
    lin(Lw.ple_value, Eg, value);
    L("ple_inject", HC, 256, static_cast<const float*>(key), static_cast<const float*>(value), H, rec.history(), Lw.ple_nk,
      Lw.ple_nq, Lw.ple_nc, Lw.ple_conv, cfg.rms_eps);
}

void Engine::Impl::gdn_layer(const LayerW& Lw) {
    lin(Lw.qkvz, a, qkvz);
    lin(Lw.beta_alpha, a, ba);
    L("gdn_conv", CD / 256, 256, static_cast<const float*>(qkvz), Lw.conv1d, rec.conv(Lw.gdn_index), u, static_cast<const float*>(ba), Lw.dt,
      Lw.A, beta, gdec, CD, NV);
    L("gdn_step", NV, 128, static_cast<const float*>(u), static_cast<const float*>(qkvz), static_cast<const float*>(beta),
      static_cast<const float*>(gdec), Lw.ssm_norm, rec.S(Lw.gdn_index), og, cfg.rms_eps);
    quantize(og, static_cast<int>(cfg.ssm_d_inner));
    lin(Lw.ssm_out, og, y);
}

void Engine::Impl::qsa_layer(const LayerW& Lw, int il, int pos) {
    const int KP = cfg.kpool(il);
    const int nrot = static_cast<int>(cfg.n_rot);
    lin(Lw.q, a, Qf);
    lin(Lw.k, a, Kp);
    lin(Lw.v, a, Vp);
    lin(Lw.idx_k, a, Ik);
    lin(Lw.idx_q, a, Iq);
    L("qsa_prep", 23, 256, static_cast<const float*>(Qf), static_cast<const float*>(Kp), static_cast<const float*>(Vp),
      static_cast<const float*>(Ik), static_cast<const float*>(Iq), Lw.q_norm, Lw.k_norm, Lw.idx_q_norm, Qn, IQn, Lw.Kc,
      Lw.Vc, Lw.idxraw, pos, theta_scale, nrot, cfg.rms_eps);
    if ((pos + 1) % KP == 0)
        L("qsa_pool", 1, 128, static_cast<const _Float16*>(Lw.idxraw), Lw.pooled, Lw.idx_k_norm, pos, theta_scale, nrot,
          cfg.rms_eps);
    const int nv = (pos + 1) / KP;
    if (nv > 0) L("qsa_score", (nv + 7) / 8, 256, static_cast<const float*>(IQn), static_cast<const _Float16*>(Lw.pooled), scores, nv);
    L("qsa_topk", 1, 1024, static_cast<const float*>(scores), nv, static_cast<int>(cfg.idx_top_k) / KP, sel, nsel);
    L("qsa_attn", cfg.n_head, 256, static_cast<const float*>(Qn), static_cast<const float*>(Qf), static_cast<const _Float16*>(Lw.Kc),
      static_cast<const _Float16*>(Lw.Vc), static_cast<const int*>(sel), static_cast<const int*>(nsel), O, pos,
      1.0f / std::sqrt(static_cast<float>(cfg.head_dim)));
    quantize(O, static_cast<int>(cfg.q_total()));
    lin(Lw.o, O, y);
}

void Engine::Impl::choose_experts() {
    float l[256], w[8];
    int id[8];
    MAAVO_HIP(hipMemcpyAsync(l, rlog, sizeof l, hipMemcpyDeviceToHost, stream));
    MAAVO_HIP(hipStreamSynchronize(stream));
    chooser(cur_il, l, id);
    double sum = 0;
    for (const int e : id) sum += std::exp(double(l[e]) - l[id[0]]);
    for (int r = 0; r < 8; ++r) w[r] = static_cast<float>(std::exp(double(l[id[r]]) - l[id[0]]) / sum);
    MAAVO_HIP(hipMemcpyAsync(ids, id, sizeof id, hipMemcpyHostToDevice, stream));
    MAAVO_HIP(hipMemcpyAsync(wts, w, sizeof w, hipMemcpyHostToDevice, stream));
    MAAVO_HIP(hipStreamSynchronize(stream));
}

void Engine::Impl::moe_layer(const LayerW& Lw) {
    lin(Lw.router, a, rlog);
    tap("router_logits", cur_il, rlog, 256);
    L("moe_route_k", 1, 256, static_cast<const float*>(rlog), ids, wts);
    if (chooser) choose_experts();
    moe->run(Lw.moe_kind, Lw.experts, ids, wts, xq, xm, moe_h, moe_part, moe_out, 1, stream);
    nl += 3;
    lin(Lw.sh_gate, a, shg);
    lin(Lw.sh_up, a, shu);
    L("swiglu_k", FF / 256, 256, static_cast<const float*>(shg), static_cast<const float*>(shu), shh, FF);
    quantize(shh, FF);
    lin(Lw.sh_down, shh, shout);
    L("moe_finish", E / 256, 256, H, static_cast<const float*>(moe_out), static_cast<const float*>(shout), Lw.shexp_gate,
      static_cast<const float*>(a), static_cast<const float*>(inj), yffn, E, HC);
}

void Engine::Impl::layer(int il, int pos) {
    cur_il = il;
    const LayerW& Lw = layers[il];
    if (Lw.has_ple) ple(Lw);
    hc_attn_half = true;
    hc_mix(H, Lw.hc_attn, a, inj);
    hc_attn_half = false;
    tap("a_attn", il, a, E);
    tap("z_attn", il, z, 272);
    quantize(a, E);
    if (Lw.gdn) gdn_layer(Lw);
    else qsa_layer(Lw, il, pos);
    tap("mixer_out", il, y, E);
    L("hc_combine", E / 256, 256, H, static_cast<const float*>(y), static_cast<const float*>(inj), E, HC);
    hc_mix(H, Lw.hc_ffn, a, inj);
    tap("a_ffn", il, a, E);
    tap("z_ffn", il, z, 272);
    quantize(a, E);
    moe_layer(Lw);
    tap("ffn_out", il, yffn, E);
    tap("l_last", il, H, HD);
}

void Engine::eval(std::int32_t token, int pos, float* host_logits, std::int32_t* argmax) {
    Impl& I = *impl_;
    const ModelConfig& cfg = I.cfg;
    if (pos != I.n_past) throw std::runtime_error("eval: position " + std::to_string(pos) + " does not continue the sequence (expected " + std::to_string(I.n_past) + ")");
    try { I.kv_ensure(pos + 1); } catch (const std::runtime_error& e) { throw std::runtime_error("eval: " + std::string(e.what())); }
    if (token < 0 || static_cast<std::uint32_t>(token) >= cfg.n_vocab) throw std::runtime_error("eval: token id outside the vocabulary");
    if (I.opt.exec == ExecMode::Window) {
        if (I.hook) throw std::runtime_error("unsupported: debug taps need --exec=ops (the window kernel has no per-op taps)");
        std::int32_t am = 0;
        I.eval_window({.tokens = &token, .n = 1, .start_pos = pos, .argmax = &am, .logits = host_logits});
        if (argmax) *argmax = am;
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const std::uint64_t l0 = I.nl + I.ops->launches;
    I.history.push_back(token);

    // token embedding on the host, replicated into the 4 streams
    I.embd_deq(I.tok_embd->data + std::size_t(token) * I.embd_row_bytes, I.h_H, E);
    for (int s = 1; s < HC; ++s) std::memcpy(I.h_H + s * E, I.h_H, sizeof(float) * E);
    MAAVO_HIP(hipMemcpyAsync(I.H, I.h_H, HD * 4, hipMemcpyHostToDevice, I.stream));
    // engram rows (16 x IQ4_NL rows, gathered from the mmap into pinned staging)
    {
        std::int64_t rows[16];
        const std::int32_t p1 = pos >= 1 ? I.history[pos - 1] : -1, p2 = pos >= 2 ? I.history[pos - 2] : -1;
        cpu::ref::ple_rows(cfg, token, p1, p2, rows);
        for (int h = 0; h < 16; ++h) {
            if (rows[h] < 0 || static_cast<std::uint64_t>(rows[h]) >= I.engram->ne[1]) throw std::runtime_error("engram row out of range");
            std::memcpy(I.h_eng + h * I.engram_row_bytes, I.engram->data + std::size_t(rows[h]) * I.engram_row_bytes, I.engram_row_bytes);
        }
        MAAVO_HIP(hipMemcpyAsync(I.eng_dev, I.h_eng, 16 * I.engram_row_bytes, hipMemcpyHostToDevice, I.stream));
    }
    I.tap("inp_hc", -1, I.H, HD);
    for (int il = 0; il < static_cast<int>(cfg.n_layer); ++il) I.layer(il, pos);
    I.note_write(pos);
    I.n_past = pos + 1;

    if (host_logits || argmax) I.ops_head(host_logits, argmax);
    MAAVO_HIP(hipStreamSynchronize(I.stream));
    I.st.launches_last_eval = I.nl + I.ops->launches - l0;
    I.st.ms_last_eval = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// The logits behind the residual streams in H, and the best token (async)
void Engine::Impl::ops_head(float* host_logits, std::int32_t* argmax) {
    hc_mix(H, head_hc, a, inj);
    tap("result_norm", -1, a, E);
    quantize(a, E);
    lin(output, a, logits);
    if (argmax) L("argmax_k", 1, 1024, static_cast<const float*>(logits), static_cast<int>(cfg.n_vocab), amax);
    if (host_logits) MAAVO_HIP(hipMemcpyAsync(host_logits, logits, std::size_t(cfg.n_vocab) * 4, hipMemcpyDeviceToHost, stream));
    if (argmax) MAAVO_HIP(hipMemcpyAsync(argmax, amax, 4, hipMemcpyDeviceToHost, stream));
}

} // namespace maavo::engine
