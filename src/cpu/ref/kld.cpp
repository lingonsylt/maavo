#include "cpu/ref/kld.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace maavo::cpu::ref {

KldBase::~KldBase() = default;

std::unique_ptr<KldBase> KldBase::open(const std::string& path, std::string& error) {
    std::unique_ptr<KldBase> b(new KldBase());
    b->f_.open(path, std::ios::binary);
    if (!b->f_) { error = "cannot open " + path; return nullptr; }
    char magic[8];
    if (!b->f_.read(magic, 8) || std::memcmp(magic, "_logits_", 8) != 0) {
        error = path + " does not look like a llama-perplexity --kl-divergence-base file (bad magic)";
        return nullptr;
    }
    std::int32_t hdr[3];
    if (!b->f_.read(reinterpret_cast<char*>(hdr), 12)) { error = "truncated header in " + path; return nullptr; }
    b->n_ctx_ = hdr[0];
    b->n_vocab_ = hdr[1];
    b->n_chunk_ = hdr[2];
    if (b->n_ctx_ < 4 || b->n_vocab_ <= 0 || b->n_chunk_ <= 0 || b->n_vocab_ > (1 << 24) || b->n_ctx_ > (1 << 24)) {
        error = "implausible header values in " + path;
        return nullptr;
    }
    b->tokens_.resize(static_cast<std::size_t>(b->n_ctx_) * b->n_chunk_);
    if (!b->f_.read(reinterpret_cast<char*>(b->tokens_.data()), static_cast<std::streamsize>(b->tokens_.size() * 4))) {
        error = "truncated token list in " + path;
        return nullptr;
    }
    b->data_offset_ = 8 + 12 + static_cast<std::uint64_t>(b->tokens_.size()) * 4;
    // size check: the file must contain at least n_chunk full chunks of rows
    b->f_.clear();
    b->f_.seekg(0, std::ios::end);
    const std::streamoff fsz = b->f_.tellg();
    const unsigned long long need = b->data_offset_ + static_cast<unsigned long long>(b->n_chunk_) *
                                    static_cast<unsigned long long>(b->n_scored()) * b->nv() * 2;
    if (fsz < 0 || static_cast<unsigned long long>(fsz) < need) {
        error = path + ": file is " + std::to_string(static_cast<long long>(fsz)) + " bytes, " + std::to_string(need) +
                " expected for " + std::to_string(b->n_chunk_) + " chunks (was llama-perplexity interrupted?)";
        return nullptr;
    }
    return b;
}

bool KldBase::read_chunk(int i, std::vector<std::uint16_t>& out, std::string& error) {
    if (i < 0 || i >= n_chunk_) { error = "chunk index out of range"; return false; }
    const std::size_t n = static_cast<std::size_t>(n_scored()) * nv();
    out.resize(n);
    const std::uint64_t off = data_offset_ + static_cast<std::uint64_t>(i) * n * 2;
    f_.clear();
    f_.seekg(static_cast<std::streamoff>(off), std::ios::beg);
    if (!f_.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n * 2))) {
        error = "failed reading log-probs of chunk " + std::to_string(i);
        return false;
    }
    return true;
}

PosMetrics kld_position(int n_vocab, const float* logits, const std::uint16_t* base_log_prob, int tok) {
    float max_logit = logits[0];
    int imax = 0;
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
            imax = i;
        }
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) sum_exp += expf(logits[i] - max_logit);
    const float log_sum_exp = static_cast<float>(log(sum_exp));
    float d[2];
    std::memcpy(d, base_log_prob, sizeof(d));
    const float scale = d[0];
    const float min_log_prob = d[1];
    base_log_prob += 4;

    PosMetrics m;
    const float nll = max_logit + log_sum_exp - logits[tok];
    const float nll_base = -(scale * base_log_prob[tok] + min_log_prob);
    m.nll = nll;
    m.nll_base = nll_base;

    max_logit += log_sum_exp;
    double sum = 0;
    int imax_base = -1;
    float p_log_base_max = 0;
    for (int i = 0; i < n_vocab; ++i) {
        const float p_log_base = scale * base_log_prob[i] + min_log_prob;
        if (i == 0 || p_log_base > p_log_base_max) {
            p_log_base_max = p_log_base;
            imax_base = i;
        }
        if (p_log_base > -16.f) {
            const float p_base = expf(p_log_base);
            sum += p_base * (p_log_base - logits[i] + max_logit);
        }
    }
    m.kld = sum;
    m.same_top = imax == imax_base;
    m.p_diff = expf(-nll) - expf(-nll_base);
    return m;
}

double kld_quantise_row(int n_vocab, const float* logits, std::uint16_t* log_prob, int tok) {
    float max_logit = logits[0];
    float min_logit = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        max_logit = std::max(max_logit, logits[i]);
        min_logit = std::min(min_logit, logits[i]);
    }
    min_logit = std::max(min_logit, max_logit - 16);
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) sum_exp += expf(logits[i] - max_logit);
    const float log_sum_exp = static_cast<float>(log(sum_exp));
    const float min_log_prob = min_logit - max_logit - log_sum_exp;
    const float scale = (max_logit - min_logit) / 65535.f;
    float d[2] = {scale, min_log_prob};
    std::memcpy(log_prob, d, sizeof(d));
    log_prob += 4;
    auto nearest_int = [](float fval) {
        float val = fval + 12582912.f;
        int i;
        std::memcpy(&i, &val, sizeof(int));
        return (i & 0x007fffff) - 0x00400000;
    };
    if (scale) {
        const float inv_scale = 1 / scale;
        for (int i = 0; i < n_vocab; ++i)
            log_prob[i] = logits[i] > min_logit ? static_cast<std::uint16_t>(nearest_int(inv_scale * (logits[i] - min_logit))) : 0;
    } else {
        std::memset(log_prob, 0, static_cast<std::size_t>(n_vocab) * sizeof(std::uint16_t));
    }
    return max_logit + log_sum_exp - logits[tok];
}

void KldStats::add(const PosMetrics& m) {
    sum_nll += m.nll;
    sum_nll2 += static_cast<double>(m.nll) * m.nll;
    sum_nll_base += m.nll_base;
    sum_nll_base2 += static_cast<double>(m.nll_base) * m.nll_base;
    sum_nll_nll_base += static_cast<double>(m.nll) * m.nll_base;
    sum_kld += m.kld;
    sum_kld2 += m.kld * m.kld;
    sum_p_diff += m.p_diff;
    const double d2 = static_cast<double>(m.p_diff) * m.p_diff;
    sum_p_diff2 += d2;
    sum_p_diff4 += d2 * d2;
    max_p_diff = std::max(max_p_diff, std::fabs(m.p_diff));
    if (m.same_top) ++n_same_top;
    ++count;
    kld_values.push_back(static_cast<float>(m.kld));
}

float KldStats::max_kld() const {
    return kld_values.empty() ? 0.0f : *std::max_element(kld_values.begin(), kld_values.end());
}

float KldStats::percentile(float fraction) const {
    if (kld_values.empty()) return 0.0f;
    std::vector<float> v = kld_values;
    std::sort(v.begin(), v.end());
    if (fraction <= 0) return v.front();
    if (fraction >= 1) return v.back();
    float p = fraction * (v.size() - 1);
    std::size_t ip = static_cast<std::size_t>(p);
    p -= ip;
    return (1 - p) * v[ip] + p * v[std::min(ip + 1, v.size() - 1)];
}

} // namespace maavo::cpu::ref
