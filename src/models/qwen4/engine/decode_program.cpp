#include "models/qwen4/engine/decode_program.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>

#include "gpu/gemv.h"

namespace maavo::engine {

using namespace maavo_pk;

namespace {

std::string type_name(int type) { return type == kF32 ? "F32" : type == kBF16 ? "BF16" : gpu::wtype_info(static_cast<gpu::WType>(type)).name; }
bool by_expert_kind(int phase) { return phase == P_GATE_UP || phase == P_EXPERT_DOWN; }

} // namespace

void ArrayPlan::place(gpu::DeviceBuffer& buf) const {
    std::size_t total = 0;
    for (const Want& w : wants_) total += w.bytes;
    buf.alloc(total);
    buf.zero();
    std::uint8_t* p = buf.as<std::uint8_t>();
    for (const Want& w : wants_) { *w.at = p; p += w.bytes; }
}

DecodeProgram::~DecodeProgram() {
    if (reply) (void)hipHostFree(reply);
    if (prof_) (void)hipHostFree(prof_);
}

// A phase is one function for all blocks, chosen by the type of its matrix; only the expert phases may differ from block to block. -1: the program does not have the phase.
void DecodeProgram::choose_functions(const PLayer* layers, const PMtp* mtp) {
    std::fill(std::begin(g.variant), std::end(g.variant), -1);
    g.gdn_layers = g.ple_layers = 0;
    std::fill(std::begin(g.expert_kind), std::end(g.expert_kind), 0);
    const auto plain = [&](std::initializer_list<int> phases, int variant = 0) { for (int p : phases) g.variant[p] = variant; };
    const auto typed = [&](int phase, std::initializer_list<PLin> matrices) {
        for (const PLin& m : matrices) {
            int& v = g.variant[phase];
            if (v >= 0 && v != m.type)
                throw std::runtime_error(std::string("unsupported: the decode kernels read the matrices of \"") + phase_name(phase) + "\" in one type, this model has " + type_name(v) + " and " + type_name(m.type));
            v = m.type;
        }
    };
    const auto fixed = [&](int phase, std::initializer_list<PLin> matrices, int type) {
        for (const PLin& m : matrices)
            if (m.type != type) throw std::runtime_error(std::string("unsupported: \"") + phase_name(phase) + "\" has a matrix of type " + type_name(m.type) + ", the decode kernels read it as " + type_name(type));
    };
    plain({P_INPUT, P_CAND, P_DRAW});
    if (mtp) typed(P_EH, {mtp->eh_proj});
    for (int il = 0; il < g.n_layer; ++il) {
        const PLayer& L = layers[il];
        const unsigned long long bit = 1ull << il;
        typed(P_DOWN_A, {L.hc_attn.down});
        typed(P_UP_A, {L.hc_attn.up});
        typed(P_DOWN_F, {L.hc_ffn.down});
        typed(P_UP_F, {L.hc_ffn.up});
        if (L.has_ple) {
            g.ple_layers |= bit;
            plain({P_PLE_ROWS, P_PLE_ADD});
            typed(P_PLE_KV, {L.ple_key, L.ple_value});
        }
        if (L.gdn) {
            g.gdn_layers |= bit;
            plain({P_GDN_STEP});
            typed(P_GDN_IN, {L.qkvz});
            fixed(P_GDN_IN, {L.beta_alpha}, kQ8_0);
            typed(P_GDN_OUT, {L.ssm_out});
        } else {
            plain({P_QSA_PREP});
            plain({P_QSA_ATTN}, L.kv_i8);
            typed(P_QSA_IN, {L.q, L.k, L.v});
            fixed(P_QSA_IN, {L.idx_q, L.idx_k}, kBF16);
            typed(P_QSA_OUT, {L.o});
        }
        typed(P_ROUTE, {L.sh_gate, L.sh_up});
        fixed(P_ROUTE, {L.router}, kBF16);
        plain({P_GATE_UP, P_EXPERT_DOWN});
        fixed(P_EXPERT_DOWN, {L.sh_down}, mtp ? down_type(L.moe_kind) : static_cast<int>(kQ8_0));
        for (int b = 0; b < 4; ++b) if ((L.moe_kind >> b) & 1) g.expert_kind[b] |= bit;
    }
    typed(P_DOWN_H, {g.head_hc.down});
    typed(P_UP_H, {g.head_hc.up});
    typed(P_HEAD, {g.output});
    if (g.sketch) {
        plain({P_SCREEN});
        typed(P_EXACT, {g.output});
    }
}

void DecodeProgram::split_grid(int wgs, int streamers, int depth, int mib) {
    const auto standing = [&](int from) { return std::max(std::min(wgs, kWgps) - from, 0) + std::max(wgs - kWgps - from, 0); };   // workgroups on the WGPs from `from` on
    int from = kWgps;
    while (from > 0 && standing(from - 1) <= streamers) --from;
    g.stream_from = from;
    g.streamers = standing(from);
    g.n_wg = wgs - g.streamers;
    g.grid = wgs + (g.streamers == 0);
    g.stream_depth = depth;
    g.stream_ahead = mib * 256;
    if (table_.size()) table_.upload(&g, sizeof g);
}

// What the streamers read: the matrices of a pass that do not depend on the routing, in the order of the phases
std::vector<PStream> DecodeProgram::matrices(const PLayer* layers) const {
    std::vector<PStream> list;
    int first = 0;
    const auto memory = [&](int il, int phase, const void* w, std::size_t bytes) {
        const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(w), from = a / 128 * 128, lines = (a + bytes + 127) / 128 - a / 128;
        const int pages = static_cast<int>((lines + 31) / 32);
        list.push_back({reinterpret_cast<const void*>(from), pages, first, static_cast<int>((lines - 1) * 128), phase_code(il, phase)});
        first += pages;
    };
    const auto matrix = [&](int il, int phase, const PLin& m) {
        const std::size_t n = std::size_t(m.rows) * static_cast<std::size_t>(m.cols);
        if (m.type == kF32 || m.type == kBF16) return memory(il, phase, m.w, n * (m.type == kF32 ? 4 : 2));
        const gpu::WTypeInfo& t = gpu::wtype_info(static_cast<gpu::WType>(m.type));
        memory(il, phase, m.w, n / static_cast<std::size_t>(t.block_elems) * static_cast<std::size_t>(t.block_bytes));
    };
    for (int il = 0; il < g.n_layer; ++il) {
        const PLayer& L = layers[il];
        if (L.has_ple) for (const PLin* m : {&L.ple_key, &L.ple_value}) matrix(il, P_PLE_KV, *m);
        matrix(il, P_DOWN_A, L.hc_attn.down);
        matrix(il, P_UP_A, L.hc_attn.up);
        if (L.gdn) {
            matrix(il, P_GDN_IN, L.qkvz);
            matrix(il, P_GDN_IN, L.beta_alpha);
            memory(il, P_GDN_STEP, L.st.gdn_S, std::size_t(kSSlot) * 4);
            matrix(il, P_GDN_OUT, L.ssm_out);
        } else {
            for (const PLin* m : {&L.q, &L.k, &L.v, &L.idx_q, &L.idx_k}) matrix(il, P_QSA_IN, *m);
            matrix(il, P_QSA_OUT, L.o);
        }
        matrix(il, P_DOWN_F, L.hc_ffn.down);
        matrix(il, P_UP_F, L.hc_ffn.up);
        for (const PLin* m : {&L.sh_gate, &L.sh_up, &L.router}) matrix(il, P_ROUTE, *m);
        matrix(il, P_EXPERT_DOWN, L.sh_down);
    }
    matrix(g.n_layer, P_DOWN_H, g.head_hc.down);
    matrix(g.n_layer, P_UP_H, g.head_hc.up);
    const int fork = first;              // a pass has one of the two
    if (!g.far) matrix(g.n_layer, P_HEAD, g.output);
    first = fork;
    if (g.sketch) memory(g.n_layer, P_SCREEN, g.sketch, std::size_t(g.output.rows) / kSketchRows * kSketchBlock);
    return list;
}

void DecodeProgram::open(const PLayer* layers, const PMtp* mtp, bool log_routes, bool profile) {
    choose_functions(layers, mtp);
    constexpr std::size_t W = kWMax, F = sizeof(float), META = 8;   // META: bytes per 32 activations and term
    const std::size_t nwg = static_cast<std::size_t>(g.grid);   // split_grid() may turn them all into workers
    std::vector<PStream> list;
    if (!mtp) list = matrices(layers);
    ArrayPlan a;
    DecodeReply* out = nullptr;
    a.add(out, sizeof(DecodeReply));
    if (profile) a.add(g.prof, std::size_t(kProfWords) * 8);
    a.add(g.Hb, 2 * W * kHD * F);
    a.add(g.hc_part, W * kHcRows * kHcParts * F);
    a.add(g.hc_sq, W * kHC * kHcParts * 8);
    a.add(g.hc_scl, W * kHC * F);
    a.add(g.hc_inj, 2 * W * kHC * F);
    a.add(g.a_f32, W * kE * F);
    a.add(g.xq_a, W * 2 * kE);
    a.add(g.xm_a, W * 2 * kE / 32 * META);
    a.add(g.xq_b, W * 2 * kMix);
    a.add(g.xm_b, W * 2 * kMix / 32 * META);
    a.add(g.ybuf, W * kE * F);
    if (!mtp) {
        a.add(g.z, W * kMix * F);
        a.add(g.ba, W * 2 * kNV * F);
        a.add(g.u, W * kCD * F);
        a.add(g.ple_eg, W * kE * F);
        a.add(g.ple_k, W * kHD * F);
        a.add(g.ple_v, W * kE * F);
        a.add(g.logits, W * static_cast<std::size_t>(g.n_vocab) * F);
        a.add(g.sched, sizeof(PSched));
        a.add(g.verdict, W * 4 * sizeof(int));
    }
    a.add(g.Qf, W * 2 * kMix * F);
    a.add(g.Kp, W * 512 * F);
    a.add(g.Vp, W * 512 * F);
    a.add(g.Ik, W * 128 * F);
    a.add(g.Iq, W * 512 * F);
    a.add(g.Qn, W * kMix * F);
    a.add(g.IQn, W * 512 * F);
    a.add(g.sel, W * kSelStride * sizeof(int));
    a.add(g.nsel, W * sizeof(int));
    a.add(g.scores, W * static_cast<std::size_t>(g.score_stride) * F);
    a.add(g.apart, std::size_t(kAttnUnits) * kAttnPart * F);
    a.add(g.rlog, W * 256 * F);
    a.add(g.shg, W * kFF * F);
    a.add(g.shu, W * kFF * F);
    a.add(g.sgv, W * F);
    a.add(g.moe_h, kMaxU * W * kFF * F);
    a.add(g.xq_h, kMaxU * W * 2 * kFF);
    a.add(g.xm_h, kMaxU * W * 2 * kFF / 32 * META);
    a.add(g.xq_s, W * 2 * kFF);
    a.add(g.xm_s, W * 2 * kFF / 32 * META);
    a.add(g.routed, W * kE * F);
    a.add(g.shout, W * kE * F);
    a.add(g.cand_v, W * nwg * F);
    a.add(g.cand_i, W * nwg * sizeof(int));
    if (g.sketch) a.add(g.lead, W * 8 * nwg * F);
    a.add(g.stream, list.size() * sizeof(PStream));
    a.place(memory_);
    if (!list.empty()) MAAVO_HIP(hipMemcpyHtoD(reinterpret_cast<hipDeviceptr_t>(const_cast<PStream*>(g.stream)), list.data(), list.size() * sizeof(PStream)));
    g.n_stream = static_cast<int>(list.size());
    if (!list.empty()) static_pages_ = list.back().first + list.back().pages;
    g.ctl = &out->ctl;
    g.out_token = out->tokens;
    g.route_log = log_routes ? out->routes : nullptr;
    MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&reply), sizeof(DecodeReply), hipHostMallocDefault));
    g.bus = &reply->ctl.count;   // any word would do
    table_.alloc(sizeof g);
    table_.upload(&g, sizeof g);
    if (profile) MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&prof_), std::size_t(kProfWords) * 8, hipHostMallocDefault));
}

void DecodeProgram::read(hipStream_t stream, int tokens, int rows) {
    const std::size_t bytes = rows ? offsetof(DecodeReply, routes) + std::size_t(rows) * 8 * sizeof(int) : offsetof(DecodeReply, tokens) + std::size_t(tokens) * sizeof(int);
    MAAVO_HIP(hipMemcpyAsync(reply, g.ctl, bytes, hipMemcpyDeviceToHost, stream));
    if (prof_) MAAVO_HIP(hipMemcpyAsync(prof_, g.prof, std::size_t(kProfWords) * 8, hipMemcpyDeviceToHost, stream));
}

void DecodeProgram::clear_control() { MAAVO_HIP(hipMemset(g.ctl, 0, sizeof(Ctl))); }

std::vector<std::pair<int, double>> DecodeProgram::phase_times(int ticks) const {
    std::vector<std::pair<int, double>> r;
    for (int i = 1; prof_ && i < kProfPairs && prof_[2 * i + 1] < static_cast<unsigned long long>(kPhases); ++i)
        r.emplace_back(static_cast<int>(prof_[2 * i + 1]), double(prof_[2 * i] - prof_[2 * i - 2]) * 1000.0 / ticks);
    return r;
}

std::vector<double> DecodeProgram::workgroup_times(int ticks) const {
    std::vector<double> r;
    if (!prof_) return r;
    const int phases = static_cast<int>(phase_times(ticks).size());
    for (int i = 0; i < std::min(phases, kProfBar); ++i)
        for (int w = 0; w < g.n_wg; ++w)
            for (int k = 0; k < 2; ++k) r.push_back(double(prof_[2 * kProfPairs + (std::size_t(i) * kProfWg + w) * 2 + k] - prof_[0]) * 1000.0 / ticks);
    return r;
}

DecodeObject::DecodeObject(const std::string& name, const char* kernel, const PGlobalW& g, const std::string& file)
    : mod_(file.empty() ? std::make_unique<gpu::Module>(name) : std::make_unique<gpu::Module>(name, file)), kernel_(*mod_, kernel) {
    std::map<std::pair<int, int>, PCode> functions;   // by phase class and variant
    for (const gpu::CodeFunction& f : mod_->functions("_ZL12decode_phaseILi", "g_code")) {
        int cls = 0, variant = 0;
        if (std::sscanf(f.name.c_str(), "_ZL12decode_phaseILi%dELi%dEE", &cls, &variant) != 2) throw std::runtime_error("code object " + name + ": unexpected phase function " + f.name);
        functions[{cls, variant}] = {static_cast<int>(f.at), static_cast<int>((f.bytes + 127) / 128)};
    }
    PCode table[kSlots] = {};
    const auto find = [&](int phase, int variant, int slot) {
        const auto it = functions.find({phase_class(phase), variant});
        if (it == functions.end())
            throw std::runtime_error("unsupported: " + name + " has no function for \"" + phase_name(phase) + "\" with " +
                                     (by_expert_kind(phase) ? "experts of kind " + std::to_string(variant) : type_name(variant) + " weights"));
        table[slot] = it->second;
    };
    for (int p = 0; p < kPhases; ++p) {
        if (g.variant[p] < 0) continue;
        if (!by_expert_kind(p)) { find(p, g.variant[p], code_slot(p, 0)); continue; }
        for (int il = 0; il < g.n_layer; ++il) {
            int kind = 0;
            for (int b = 0; b < 4; ++b) kind |= static_cast<int>((g.expert_kind[b] >> il) & 1) << b;
            find(p, kind, code_slot(p, kind));
        }
    }
    std::size_t bytes = 0;
    void* at = mod_->global("g_code", &bytes);
    if (bytes != sizeof table) throw std::runtime_error("code object " + name + ": g_code has " + std::to_string(bytes) + " bytes, expected " + std::to_string(sizeof table));
    MAAVO_HIP(hipMemcpyHtoD(at, table, sizeof table));
}

} // namespace maavo::engine
