// CPU reference: llama-perplexity KLD base file reader and metrics (task M2.1).
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "cpu/ref/kld.h"
#include "test_framework.h"

using namespace maavo::cpu::ref;

namespace {

std::string tmp_path(const char* name) {
    return (std::filesystem::temp_directory_path() / name).string();
}

std::vector<float> make_logits(std::mt19937& g, int n, float scale) {
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(static_cast<std::size_t>(n));
    for (float& x : v) x = nd(g);
    return v;
}

// double-precision KL(p || q) of two logit rows
double naive_kl(const std::vector<float>& base, const std::vector<float>& ours) {
    auto lsm = [](const std::vector<float>& l) {
        double mx = *std::max_element(l.begin(), l.end()), s = 0;
        for (float v : l) s += std::exp(v - mx);
        std::vector<double> r(l.size());
        for (std::size_t i = 0; i < l.size(); ++i) r[i] = l[i] - mx - std::log(s);
        return r;
    };
    auto a = lsm(base), b = lsm(ours);
    double kl = 0;
    for (std::size_t i = 0; i < a.size(); ++i) kl += std::exp(a[i]) * (a[i] - b[i]);
    return kl;
}

// writes a base file with n_chunk chunks of n_ctx tokens, logits[chunk][j] for scored positions
void write_base(const std::string& path, int n_ctx, int n_vocab, int n_chunk,
                const std::vector<std::vector<std::vector<float>>>& logits, const std::vector<std::int32_t>& tokens) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write("_logits_", 8);
    const std::int32_t hdr[3] = {n_ctx, n_vocab, n_chunk};
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char*>(tokens.data()), static_cast<std::streamsize>(tokens.size() * 4));
    const std::size_t nv = static_cast<std::size_t>(2 * ((n_vocab + 1) / 2) + 4);
    std::vector<std::uint16_t> row(nv);
    for (int ch = 0; ch < n_chunk; ++ch)
        for (int j = n_ctx / 2; j < n_ctx - 1; ++j) {
            kld_quantise_row(n_vocab, logits[static_cast<std::size_t>(ch)][static_cast<std::size_t>(j - n_ctx / 2)].data(), row.data(),
                             tokens[static_cast<std::size_t>(ch) * n_ctx + j + 1]);
            f.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(nv * 2));
        }
}

} // namespace

MAAVO_TEST(ref_kld_file_roundtrip_identical_logits_give_zero_kl) {
    std::mt19937 g(7);
    const int n_ctx = 10, n_vocab = 37, n_chunk = 2;  // odd vocab exercises the padding of nv
    std::vector<std::int32_t> tokens(static_cast<std::size_t>(n_chunk) * n_ctx);
    for (auto& t : tokens) t = static_cast<std::int32_t>(g() % n_vocab);
    std::vector<std::vector<std::vector<float>>> L(n_chunk);
    for (auto& ch : L) for (int j = 0; j < n_ctx - 1 - n_ctx / 2; ++j) ch.push_back(make_logits(g, n_vocab, 3.0f));
    const std::string path = tmp_path("maavo_test_kld_a.bin");
    write_base(path, n_ctx, n_vocab, n_chunk, L, tokens);
    std::string err;
    auto kb = KldBase::open(path, err);
    CHECK(kb != nullptr);
    CHECK_EQ(kb->n_ctx(), n_ctx);
    CHECK_EQ(kb->n_vocab(), n_vocab);
    CHECK_EQ(kb->n_chunk(), n_chunk);
    CHECK_EQ(kb->first(), 5);
    CHECK_EQ(kb->n_scored(), 4);
    CHECK_EQ(kb->nv(), static_cast<std::size_t>(2 * 19 + 4));
    CHECK_EQ(kb->chunk_tokens(1)[3], tokens[13]);
    KldStats st;
    for (int ch = 0; ch < n_chunk; ++ch) {
        std::vector<std::uint16_t> rows;
        CHECK(kb->read_chunk(ch, rows, err));
        CHECK_EQ(rows.size(), kb->n_scored() * kb->nv());
        for (int j = 0; j < kb->n_scored(); ++j) {
            const PosMetrics m = kld_position(n_vocab, L[ch][j].data(), rows.data() + j * kb->nv(), kb->chunk_tokens(ch)[kb->first() + j + 1]);
            // the base is 16-bit quantised, so identical logits give a tiny, not exactly zero KL
            if (std::fabs(m.kld) >= 1e-4) std::printf("  kld=%g\n", m.kld);
            CHECK(std::fabs(m.kld) < 1e-4);
            CHECK(m.same_top);
            st.add(m);
        }
    }
    CHECK_EQ(st.count, 8u);
    CHECK_EQ(st.top1_agreement(), 1.0);
    CHECK(st.mean_kld() < 1e-4);
    std::remove(path.c_str());
}

MAAVO_TEST(ref_kld_perturbed_logits_match_double_precision_kl) {
    std::mt19937 g(8);
    const int n_ctx = 8, n_vocab = 64, n_chunk = 1;
    std::vector<std::int32_t> tokens(n_ctx);
    for (auto& t : tokens) t = static_cast<std::int32_t>(g() % n_vocab);
    std::vector<std::vector<std::vector<float>>> L(1);
    for (int j = 0; j < n_ctx - 1 - n_ctx / 2; ++j) L[0].push_back(make_logits(g, n_vocab, 2.0f));
    const std::string path = tmp_path("maavo_test_kld_b.bin");
    write_base(path, n_ctx, n_vocab, n_chunk, L, tokens);
    std::string err;
    auto kb = KldBase::open(path, err);
    CHECK(kb != nullptr);
    std::vector<std::uint16_t> rows;
    CHECK(kb->read_chunk(0, rows, err));
    KldStats st;
    for (int j = 0; j < kb->n_scored(); ++j) {
        std::vector<float> ours = L[0][j];
        std::normal_distribution<float> nd(0.0f, 0.3f);
        for (float& v : ours) v += nd(g);
        const PosMetrics m = kld_position(n_vocab, ours.data(), rows.data() + j * kb->nv(), tokens[kb->first() + j + 1]);
        const double want = naive_kl(L[0][j], ours);
        CHECK(want > 1e-3);
        CHECK(std::fabs(m.kld - want) < 5e-4 * std::max(1.0, want) + 2e-4);
        st.add(m);
    }
    CHECK(st.mean_kld() > 0.0);
    CHECK(st.max_kld() >= st.mean_kld());
    CHECK(st.percentile(1.0f) == st.max_kld());
    CHECK(st.percentile(0.0f) <= st.percentile(0.5f));
    CHECK(st.percentile(0.5f) <= st.percentile(0.99f));
    std::remove(path.c_str());
}

MAAVO_TEST(ref_kld_top1_disagreement_is_counted) {
    // base peaks at token 0, ours at token 1
    const int n_vocab = 8;
    std::vector<float> base(n_vocab, 0.0f), ours(n_vocab, 0.0f);
    base[0] = 5.0f;
    ours[1] = 5.0f;
    std::vector<std::uint16_t> row(static_cast<std::size_t>(2 * ((n_vocab + 1) / 2) + 4));
    kld_quantise_row(n_vocab, base.data(), row.data(), 0);
    const PosMetrics m = kld_position(n_vocab, ours.data(), row.data(), 0);
    CHECK(!m.same_top);
    CHECK(m.kld > 1.0);
    KldStats st;
    st.add(m);
    CHECK_EQ(st.top1_agreement(), 0.0);
}

MAAVO_TEST(ref_kld_open_rejects_bad_files) {
    std::string err;
    CHECK(KldBase::open(tmp_path("maavo_test_kld_missing.bin"), err) == nullptr);
    CHECK(!err.empty());
    const std::string bad = tmp_path("maavo_test_kld_bad.bin");
    {
        std::ofstream f(bad, std::ios::binary);
        f << "not a logits file at all";
    }
    err.clear();
    CHECK(KldBase::open(bad, err) == nullptr);
    CHECK(!err.empty());
    // right magic, truncated body
    {
        std::ofstream f(bad, std::ios::binary | std::ios::trunc);
        f.write("_logits_", 8);
        const std::int32_t hdr[3] = {8, 16, 3};
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    }
    err.clear();
    CHECK(KldBase::open(bad, err) == nullptr);
    CHECK(!err.empty());
    std::remove(bad.c_str());
}
