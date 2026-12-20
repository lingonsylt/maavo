// GPU sampler (M5.3): the kernel against the CPU reference of src/core/sampling.h. Needs no model: random logits, a synthetic draft vocabulary.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>

#include "core/sampling.h"
#include "engine/sampler.h"
#include "gpu/device.h"
#include "test_framework.h"

using namespace maavo;
using namespace maavo::sampling;

namespace {

constexpr int kNV = 248320;
constexpr int kDraftRows = 32768;

std::vector<float> make_logits(std::mt19937_64& g, int n, float spread) {
    std::normal_distribution<float> nd(0.f, spread);
    std::vector<float> z(static_cast<std::size_t>(n));
    for (auto& v : z) v = nd(g);
    for (int i = 0; i < 6; ++i) z[g() % static_cast<std::uint64_t>(n)] += 6.f + static_cast<float>(g() % 8);   // a few dominant tokens, like a real head
    return z;
}

Params random_params(std::mt19937_64& g, bool force_greedy = false) {
    Params p;
    p.temperature = force_greedy ? 0.f : 0.4f + static_cast<float>(g() % 14) / 10.f;
    if (g() % 3 == 0) p.top_k = 1 + static_cast<int>(g() % 80);
    if (g() % 2) p.top_p = 0.3f + static_cast<float>(g() % 70) / 100.f;
    if (g() % 3 == 0) p.min_p = static_cast<float>(g() % 25) / 100.f;
    p.temperature_last = g() % 4 == 0;
    if (g() % 3 == 0) {
        p.repeat_penalty = 1.f + static_cast<float>(g() % 8) / 10.f;
        p.presence_penalty = static_cast<float>(g() % 8) / 10.f;
        p.frequency_penalty = static_cast<float>(g() % 8) / 20.f;
        p.penalty_last_n = g() % 2 ? 64 : -1;
    }
    return p;
}

struct Dev {
    gpu::DeviceBuffer z, qz, dtok, drow, idm;
    hipStream_t stream = nullptr;
    Dev() {
        z.alloc(std::size_t(4) * kNV * 4);
        qz.alloc(std::size_t(kDraftRows) * 4);
        dtok.alloc(16 * 4);
        drow.alloc(16 * 4);
        MAAVO_HIP(hipStreamCreate(&stream));
    }
    ~Dev() { if (stream) (void)hipStreamDestroy(stream); }
};

std::vector<std::int32_t> make_hist(std::mt19937_64& g, int n) {
    std::vector<std::int32_t> h(static_cast<std::size_t>(n));
    for (auto& t : h) t = static_cast<std::int32_t>(g() % 400);
    return h;
}

} // namespace

MAAVO_TEST(smpgpu_sample_matches_cpu_reference) {
    Dev d;
    engine::GpuSampler::Config c;
    c.n_vocab = kNV;
    c.max_ctx = 1024;
    c.wgs = 60;
    c.coop = true;
    c.stream = d.stream;
    engine::GpuSampler smp(c);
    std::mt19937_64 g(2024);
    int cases = 0, mism = 0;
    for (int it = 0; it < 120; ++it) {
        const std::vector<float> z = make_logits(g, kNV, 0.5f + static_cast<float>(g() % 50) / 10.f);
        const Params p = random_params(g, it % 10 == 0);
        const std::vector<std::int32_t> hist = make_hist(g, 40 + static_cast<int>(g() % 200));
        std::vector<Entry> ent;
        build_entries(hist.data(), static_cast<int>(hist.size()), p.penalty_last_n, kNV, ent);
        const Dist ref = process(z.data(), kNV, p, ent.data(), static_cast<int>(ent.size()));
        for (int s = 0; s < 8; ++s) {
            const std::uint64_t seed = g(), index = g() % 1000;
            MAAVO_HIP(hipMemcpy(d.z.data(), z.data(), z.size() * 4, hipMemcpyHostToDevice));
            const std::int32_t tok = smp.sample_row(d.z.as<float>(), p, hist.data(), static_cast<int>(hist.size()), seed, index);
            const int want = ref.sample(rng64(seed, index, 0));
            ++cases;
            if (tok != want) {
                ++mism;
                std::printf("case %d.%d: GPU %d CPU %d (T %.2f k %d p %.2f minp %.2f tlast %d pen %d greedy %d)\n", it, s, tok, want, p.temperature, p.top_k, p.top_p, p.min_p, p.temperature_last,
                            p.has_penalties(), p.greedy());
            }
        }
    }
    std::printf("%d draws on 120 random rows: %d differ from the CPU reference\n", cases, mism);
    CHECK(mism == 0);
}

// M10.4: sample_rows draws from up to 4 rows in one launch with per-row parameters, histories, seeds and indices (rows of different sessions of one eval_ms pass):
// every draw equals sample_row on that row alone and the CPU reference, for row counts 1..4, mixed parameters (greedy rows among sampled ones, rows with and without
// top-k / top-p / penalties).
MAAVO_TEST(smpgpu_sample_rows_batched) {
    Dev d;
    engine::GpuSampler::Config c;
    c.n_vocab = kNV;
    c.max_ctx = 1024;
    c.wgs = 60;
    c.coop = true;
    c.stream = d.stream;
    engine::GpuSampler smp(c);
    std::mt19937_64 g(4104);
    int cases = 0, mism_row = 0, mism_cpu = 0;
    double t_batch = 0, t_rows = 0;
    for (int it = 0; it < 60; ++it) {
        const int n = 1 + it % 4;
        std::vector<std::vector<float>> z(static_cast<std::size_t>(n));
        std::vector<Params> p(static_cast<std::size_t>(n));
        std::vector<std::vector<std::int32_t>> hist(static_cast<std::size_t>(n));
        std::vector<std::uint64_t> seed(static_cast<std::size_t>(n)), index(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            z[i] = make_logits(g, kNV, 0.5f + static_cast<float>(g() % 50) / 10.f);
            p[i] = random_params(g, g() % 6 == 0);
            hist[i] = make_hist(g, 40 + static_cast<int>(g() % 200));
            seed[i] = g();
            index[i] = g() % 1000;
        }
        auto upload = [&]() {
            for (int i = 0; i < n; ++i) MAAVO_HIP(hipMemcpy(d.z.as<float>() + std::size_t(i) * kNV, z[i].data(), std::size_t(kNV) * 4, hipMemcpyHostToDevice));
        };
        upload();
        std::vector<engine::GpuSampler::Row> rows(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            rows[i].z = d.z.as<float>() + std::size_t(i) * kNV;
            rows[i].p = &p[i];
            rows[i].hist = hist[i].data();
            rows[i].n_hist = static_cast<int>(hist[i].size());
            rows[i].seed = seed[i];
            rows[i].index = index[i];
        }
        std::int32_t got[4] = {-1, -1, -1, -1};
        auto t0 = std::chrono::steady_clock::now();
        smp.sample_rows(rows.data(), n, got);
        t_batch += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        upload();
        t0 = std::chrono::steady_clock::now();
        std::int32_t one[4];
        for (int i = 0; i < n; ++i) one[i] = smp.sample_row(rows[i].z, p[i], hist[i].data(), static_cast<int>(hist[i].size()), seed[i], index[i]);
        t_rows += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        for (int i = 0; i < n; ++i) {
            std::vector<Entry> ent;
            build_entries(hist[i].data(), static_cast<int>(hist[i].size()), p[i].penalty_last_n, kNV, ent);
            const Dist ref = process(z[i].data(), kNV, p[i], ent.data(), static_cast<int>(ent.size()));
            const int want = ref.sample(rng64(seed[i], index[i], 0));
            ++cases;
            if (got[i] != one[i]) { ++mism_row; std::printf("case %d row %d of %d: batched %d, sample_row %d\n", it, i, n, got[i], one[i]); }
            if (got[i] != want) { ++mism_cpu; std::printf("case %d row %d of %d: batched %d, CPU %d\n", it, i, n, got[i], want); }
        }
    }
    std::printf("%d draws in 60 launches of 1..4 rows: %d differ from sample_row, %d from the CPU reference; host time %.2f ms batched, %.2f ms per-row calls (all 60 launches)\n",
                cases, mism_row, mism_cpu, t_batch, t_rows);
    CHECK(mism_row == 0);
    CHECK(mism_cpu == 0);

    // Empty rows in the middle must not shift the final row's penalty list.
    Params penalized, plain;
    penalized.presence_penalty = 5.f;
    const std::int32_t history[] = {0, 0, 1};
    std::vector<float> logits(std::size_t(4) * kNV);
    engine::GpuSampler::Row batch[4];
    const int lengths[] = {1, 3, 0, 3};
    for (int i = 0; i < 4; ++i) {
        const auto offset = std::size_t(i) * kNV;
        for (int j = 0; j < 3; ++j) logits[offset + j] = 9.f - j;
        batch[i] = {d.z.as<float>() + offset, i == 1 ? &plain : &penalized, history, lengths[i]};
    }
    d.z.upload(logits.data(), logits.size() * sizeof(float));
    std::int32_t result[4];
    smp.sample_rows(batch, 4, result);
    CHECK(result[0] == 1 && result[1] == 0 && result[2] == 0 && result[3] == 2);
}

MAAVO_TEST(smpgpu_verify_matches_cpu_reference) {
    Dev d;
    std::mt19937_64 g(99);
    // a draft vocabulary of kDraftRows distinct ascending token ids
    std::vector<std::int32_t> idmap;
    {
        std::vector<char> in(kNV, 0);
        while (static_cast<int>(idmap.size()) < kDraftRows) {
            const int t = static_cast<int>(g() % kNV);
            if (!in[static_cast<std::size_t>(t)]) { in[static_cast<std::size_t>(t)] = 1; idmap.push_back(t); }
        }
        std::sort(idmap.begin(), idmap.end());
    }
    std::vector<std::int32_t> inv(kNV, -1);
    for (int i = 0; i < kDraftRows; ++i) inv[static_cast<std::size_t>(idmap[static_cast<std::size_t>(i)])] = i;
    d.idm.alloc(idmap.size() * 4);
    d.idm.upload(idmap.data(), idmap.size() * 4);
    engine::GpuSampler::Config c;
    c.n_vocab = kNV;
    c.draft_rows = kDraftRows;
    c.idmap = idmap.data();
    c.idmap_dev = d.idm.as<std::int32_t>();
    c.max_ctx = 1024;
    c.wgs = 60;
    c.coop = true;
    c.stream = d.stream;
    c.d_tok = d.dtok.as<std::int32_t>();
    c.d_row = d.drow.as<std::int32_t>();
    engine::GpuSampler smp(c);
    int rounds = 0, bad = 0, accepted_total = 0, kk_total = 0;
    long hist_m[4] = {};
    for (int it = 0; it < 150; ++it) {
        const int k = 1 + static_cast<int>(g() % 3);
        Params p = random_params(g, it % 12 == 0);
        const std::uint64_t seed = g(), index0 = g() % 5000;
        const std::vector<std::int32_t> hist = make_hist(g, 30 + static_cast<int>(g() % 100));
        // target rows; make the draft correlated with the target (as a real draft is): zq[row] = zp[idmap[row]] + noise
        std::vector<std::vector<float>> zp;
        for (int j = 0; j <= k; ++j) zp.push_back(make_logits(g, kNV, 1.0f + static_cast<float>(g() % 30) / 10.f));
        std::vector<std::vector<float>> zq(static_cast<std::size_t>(k));
        for (int j = 0; j < k; ++j) {
            zq[static_cast<std::size_t>(j)].resize(kDraftRows);
            std::normal_distribution<float> nd(0.f, 0.7f);
            for (int r = 0; r < kDraftRows; ++r) zq[static_cast<std::size_t>(j)][static_cast<std::size_t>(r)] = zp[static_cast<std::size_t>(j)][static_cast<std::size_t>(idmap[static_cast<std::size_t>(r)])] + nd(g);
        }
        // CPU: draft tokens (the penalised history of draft j contains the earlier drafts)
        std::vector<std::int32_t> ext = hist;
        std::vector<std::int32_t> dtoks;
        std::vector<int> drows;
        std::vector<Dist> Q, P;
        for (int j = 0; j < k; ++j) {
            std::vector<Entry> ent, entr;
            build_entries(ext.data(), static_cast<int>(ext.size()), p.penalty_last_n, kNV, ent);
            for (const Entry& e : ent)
                if (inv[static_cast<std::size_t>(e.idx)] >= 0) entr.push_back({inv[static_cast<std::size_t>(e.idx)], e.count});
            Q.push_back(process(zq[static_cast<std::size_t>(j)].data(), kDraftRows, p, p.has_penalties() ? entr.data() : nullptr, p.has_penalties() ? static_cast<int>(entr.size()) : 0));
            const int row = Q.back().sample(rng64(seed, index0 + static_cast<std::uint64_t>(j), 1));
            drows.push_back(row);
            dtoks.push_back(idmap[static_cast<std::size_t>(row)]);
            ext.push_back(dtoks.back());
        }
        for (int j = 0; j <= k; ++j) {
            std::vector<Entry> ent;
            build_entries(ext.data(), static_cast<int>(hist.size()) + j, p.penalty_last_n, kNV, ent);
            P.push_back(process(zp[static_cast<std::size_t>(j)].data(), kNV, p, ent.data(), static_cast<int>(ent.size())));
        }
        const RoundResult ref = verify_round(P, Q, dtoks, drows, inv.data(), seed, index0);
        // GPU
        std::vector<std::int32_t> gh = hist;
        for (int j = 0; j < k; ++j) {
            MAAVO_HIP(hipMemcpy(d.qz.data(), zq[static_cast<std::size_t>(j)].data(), kDraftRows * 4, hipMemcpyHostToDevice));
            std::vector<std::int32_t> hh = hist;
            for (int i = 0; i < j; ++i) hh.push_back(dtoks[static_cast<std::size_t>(i)]);   // the host knows the drafts (the engine syncs per step when penalties are on)
            smp.draft_step(j, d.qz.as<float>(), p, hh.data(), static_cast<int>(hh.size()), seed, index0 + static_cast<std::uint64_t>(j));
            MAAVO_HIP(hipStreamSynchronize(d.stream));
        }
        std::int32_t gt[4], gr[4];
        MAAVO_HIP(hipMemcpy(gt, d.dtok.data(), 16, hipMemcpyDeviceToHost));
        MAAVO_HIP(hipMemcpy(gr, d.drow.data(), 16, hipMemcpyDeviceToHost));
        bool ok = true;
        for (int j = 0; j < k; ++j)
            if (gt[j] != dtoks[static_cast<std::size_t>(j)] || gr[j] != drows[static_cast<std::size_t>(j)]) ok = false;
        for (int j = 0; j <= k; ++j) MAAVO_HIP(hipMemcpy(d.z.as<float>() + std::size_t(j) * kNV, zp[static_cast<std::size_t>(j)].data(), std::size_t(kNV) * 4, hipMemcpyHostToDevice));
        const engine::GpuSampler::Verify v = smp.verify(k, d.z.as<float>(), p, hist.data(), static_cast<int>(hist.size()), dtoks.data(), seed, index0);
        ++rounds;
        accepted_total += v.accepted;
        kk_total += k;
        CHECK(v.residual_empty == ref.residual_empty);
        CHECK(v.accepted >= 0 && v.accepted <= k);
        ++hist_m[v.accepted];
        if (!ok || v.accepted != ref.accepted || v.token != ref.token) {
            ++bad;
            std::printf("round %d (k %d): draft %s, GPU accepted %d token %d, CPU accepted %d token %d (T %.2f k %d p %.2f minp %.2f pen %d greedy %d)\n", it, k, ok ? "ok" : "DIFFERS", v.accepted, v.token,
                        ref.accepted, ref.token, p.temperature, p.top_k, p.top_p, p.min_p, p.has_penalties(), p.greedy());
        }
    }
    std::printf("%d verify rounds: %d differ from the CPU reference; accepted %d of %d drafts; accepted-count histogram %ld %ld %ld %ld\n", rounds, bad, accepted_total, kk_total, hist_m[0], hist_m[1],
                hist_m[2], hist_m[3]);
    CHECK(bad == 0);
    CHECK(accepted_total > 0 && accepted_total < kk_total);

    // Make each window boundary affect the winning token. The draft and
    // target heads share the same four candidates, so every draft must pass.
    const std::int32_t hist[] = {idmap[0], idmap[0], idmap[1]};
    std::vector<float> q(kDraftRows), target(std::size_t(4) * kNV);
    for (int i = 0; i < 4; ++i) {
        q[i] = 9.f - i;
        for (int j = 0; j < 4; ++j) target[std::size_t(j) * kNV + idmap[i]] = q[i];
    }
    struct Case { int last; int winners[4]; };
    const Case cases[] = {{2, {2, 0, 1, 2}}, {1, {0, 1, 0, 1}}, {-1, {2, 3, 0, 0}}, {0, {0, 0, 0, 0}}};
    for (const auto& test : cases) {
        Params p;
        p.presence_penalty = 5.f;
        p.penalty_last_n = test.last;
        std::vector<std::int32_t> ext(hist, hist + 3);
        for (int j = 0; j < 3; ++j) {
            d.qz.upload(q.data(), q.size() * sizeof(float));
            smp.draft_step(j, d.qz.as<float>(), p, ext.data(), static_cast<int>(ext.size()), 7, j);
            MAAVO_HIP(hipStreamSynchronize(d.stream));
            ext.push_back(idmap[test.winners[j]]);
        }
        std::int32_t drafts[3];
        d.dtok.download(drafts, sizeof drafts);
        CHECK(std::equal(drafts, drafts + 3, ext.begin() + 3));
        d.z.upload(target.data(), target.size() * sizeof(float));
        const auto v = smp.verify(3, d.z.as<float>(), p, hist, 3, drafts, 7, 0);
        CHECK(v.accepted == 3 && v.token == idmap[test.winners[3]]);
    }
}

MAAVO_TEST(smpgpu_scan_boundaries) {
    // One workgroup, four adjacent tokens per lane in walk_slice. Four equal
    // logits per low-byte radix bin. Scaling by 2^-20 makes all expf weights
    // exactly 1, so top-p fractions below land on exact integer mass cutoffs.
    constexpr int n = 1024;
    Dev d;
    engine::GpuSampler::Config c;
    c.n_vocab = n;
    c.max_ctx = 16;
    c.wgs = 1;
    c.coop = true;
    c.stream = d.stream;
    engine::GpuSampler smp(c);
    std::vector<float> z(n);
    for (int i = 0; i < n; ++i) z[i] = 1.f + (i / 4) * 0x1p-23f;
    d.z.upload(z.data(), z.size() * sizeof(float));
    Params p;
    p.temperature = 0x1p20f;

    // Pick seeds on the CPU, then ask for just the targeted GPU draws.
    auto draw = [&](const Dist& ref, int first, int want) {
        CHECK(ref.W == (std::uint64_t(n - first) << 44));
        std::uint64_t seed = 0;
        while (seed < 100000 && mulhi64(rng64(seed, 0, 0), n - first) != std::uint64_t(want - first)) ++seed;
        CHECK(seed < 100000);
        CHECK(ref.sample(rng64(seed, 0, 0)) == want);
        const auto got = smp.sample_row(d.z.as<float>(), p, nullptr, 0, seed, 0);
        if (got != want) std::printf("scan k=%d p=%.9g first=%d GPU=%d CPU=%d\n", p.top_k, p.top_p, first, got, want);
        CHECK(got == want);
    };
    const Dist all = process(z.data(), n, p, nullptr, 0);
    for (int wave = 0; wave < 8; ++wave) {
        draw(all, 0, wave * 128);
        draw(all, 0, wave * 128 + 127);
    }

    auto cutoff = [&](int first) {
        const Dist ref = process(z.data(), n, p, nullptr, 0);
        CHECK(ref.kappa == fkey(z[first]));
        draw(ref, first, first);   // rejects both a missing bin and an extra lower bin
    };
    for (int bin : {1, 31, 32, 63, 64, 95, 96, 127, 128, 159, 160, 191, 192, 223, 224, 255}) {
        const int first = 4 * bin, keep = n - first;
        p.top_p = 1.f;
        p.top_k = keep;
        cutoff(first);
        p.top_k = keep - 3;   // only one of four tied tokens needed, all four must survive
        cutoff(first);
        p.top_k = 0;
        p.top_p = float(keep) / n;
        cutoff(first);
        p.top_p = std::nextafter(p.top_p, 1.f);
        cutoff(first - 4);
    }
    p.top_k = 511;   // 512 survivors, then exactly half their mass
    p.top_p = 0.5f;
    cutoff(768);

    // Greedy ties between the last token of one wave and the first token
    // of the next must always select the lower vocabulary index.
    for (int boundary = 128; boundary < n; boundary += 128) {
        std::fill(z.begin(), z.end(), -1.f);
        z[boundary - 1] = z[boundary] = 1.f;
        d.z.upload(z.data(), z.size() * sizeof(float));
        CHECK(smp.sample_row(d.z.as<float>(), Params{}, nullptr, 0, 0, 0) == boundary - 1);
    }
}

MAAVO_TEST(smpgpu_slice_intervals) {
    // Two rows get three groups each. The seventh group participates in
    // barriers and can own a residual draw, but never a regular row.
    constexpr int n = 256;
    Dev d;
    engine::GpuSampler::Config c;
    c.n_vocab = c.draft_rows = n;
    c.max_ctx = 16;
    c.wgs = 7;
    c.coop = true;
    c.stream = d.stream;
    c.d_tok = d.dtok.as<std::int32_t>();
    c.d_row = d.drow.as<std::int32_t>();
    engine::GpuSampler smp(c);
    Params p;
    p.temperature = 1.f;
    std::vector<float> z(2 * n, -100.f);
    for (int i : {0, 87, 176, 255}) z[n + i] = 0.f;   // empty middle slice
    for (int i = 240; i < n; ++i) z[i] = 0.f;          // residual entirely in group 6
    d.z.upload(z.data(), z.size() * sizeof(float));
    const Dist target = process(z.data(), n, p, nullptr, 0);
    const Dist bonus = process(z.data() + n, n, p, nullptr, 0);
    engine::GpuSampler::Row rows[2] = {{d.z.as<float>(), &p}, {d.z.as<float>() + n, &p}};
    bool seen[n] = {};
    for (int seed = 0; seed < 64; ++seed) {
        rows[0].seed = rows[1].seed = seed;
        std::int32_t got[2];
        smp.sample_rows(rows, 2, got);
        CHECK(got[0] == target.sample(rng64(seed, 0, 0)));
        CHECK(got[1] == bonus.sample(rng64(seed, 0, 0)));
        seen[got[1]] = true;
    }
    for (int i : {0, 87, 176, 255}) CHECK(seen[i]);

    for (bool reject : {false, true}) {
        std::vector<float> q(z.begin(), z.begin() + n);
        if (reject) std::reverse(q.begin(), q.end());
        d.qz.upload(q.data(), q.size() * sizeof(float));
        const auto draft = process(q.data(), n, p, nullptr, 0);
        const int id = draft.sample(rng64(42, 0, 1));
        const auto ref = verify_round({target, bonus}, {draft}, {id}, {id}, nullptr, 42, 0);
        smp.draft_step(0, d.qz.as<float>(), p, nullptr, 0, 42, 0);
        const auto got = smp.verify(1, d.z.as<float>(), p, nullptr, 0, &id, 42, 0);
        CHECK(got.accepted == (reject ? 0 : 1));
        CHECK(got.token == ref.token && !got.residual_empty);
    }
}

// Cost of the sampler kernels (host wall time of a synchronous call, 200 repetitions, median): plain draw, draft step, verify round.
MAAVO_TEST(smpgpu_timing) {
    Dev d;
    std::mt19937_64 g(5);
    std::vector<std::int32_t> idmap(kDraftRows);
    for (int i = 0; i < kDraftRows; ++i) idmap[static_cast<std::size_t>(i)] = i * 7;   // 7 * 32767 = 229369 < 248320
    d.idm.alloc(idmap.size() * 4);
    d.idm.upload(idmap.data(), idmap.size() * 4);
    engine::GpuSampler::Config c;
    c.n_vocab = kNV;
    c.draft_rows = kDraftRows;
    c.idmap = idmap.data();
    c.idmap_dev = d.idm.as<std::int32_t>();
    c.max_ctx = 1024;
    c.wgs = 60;
    c.coop = true;
    c.stream = d.stream;
    c.d_tok = d.dtok.as<std::int32_t>();
    c.d_row = d.drow.as<std::int32_t>();
    engine::GpuSampler smp(c);
    const std::vector<float> z = make_logits(g, kNV, 2.5f);
    std::vector<float> zq(kDraftRows);
    for (int r = 0; r < kDraftRows; ++r) zq[static_cast<std::size_t>(r)] = z[static_cast<std::size_t>(idmap[static_cast<std::size_t>(r)])];
    for (int j = 0; j < 4; ++j) MAAVO_HIP(hipMemcpy(d.z.as<float>() + std::size_t(j) * kNV, z.data(), std::size_t(kNV) * 4, hipMemcpyHostToDevice));
    MAAVO_HIP(hipMemcpy(d.qz.data(), zq.data(), kDraftRows * 4, hipMemcpyHostToDevice));
    const std::vector<std::int32_t> hist = make_hist(g, 64);
    struct Cfg { const char* name; Params p; };
    std::vector<Cfg> cfgs(5);
    cfgs[0] = {"T=0.7", {}}; cfgs[0].p.temperature = 0.7f;
    cfgs[1] = {"T=0.7 top_p=0.95", {}}; cfgs[1].p.temperature = 0.7f; cfgs[1].p.top_p = 0.95f;
    cfgs[2] = {"T=0.7 top_k=20 top_p=0.95", {}}; cfgs[2].p.temperature = 0.7f; cfgs[2].p.top_k = 20; cfgs[2].p.top_p = 0.95f;
    cfgs[3] = {"T=0.7 top_k=20 top_p=0.95 min_p=0.05 + penalties", {}}; cfgs[3].p = cfgs[2].p; cfgs[3].p.min_p = 0.05f; cfgs[3].p.repeat_penalty = 1.1f; cfgs[3].p.presence_penalty = 0.5f;
    cfgs[4] = {"greedy + repeat penalty", {}}; cfgs[4].p.repeat_penalty = 1.1f;
    auto med = [](std::vector<double>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    auto now = [] { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    for (const Cfg& cf : cfgs) {
        std::vector<double> tp, td, tv, tcopy, tcpu;
        std::vector<float> hz(static_cast<std::size_t>(kNV));
        std::vector<Entry> ent;
        for (int rep = 0; rep < 200; ++rep) {
            double t0 = now();
            smp.sample_row(d.z.as<float>(), cf.p, hist.data(), 64, 1, static_cast<std::uint64_t>(rep));
            tp.push_back(now() - t0);
            t0 = now();
            smp.draft_step(0, d.qz.as<float>(), cf.p, hist.data(), 64, 1, static_cast<std::uint64_t>(rep));
            MAAVO_HIP(hipStreamSynchronize(d.stream));
            td.push_back(now() - t0);
            std::int32_t drafts[3] = {};
            MAAVO_HIP(hipMemcpy(drafts, d.dtok.data(), 4, hipMemcpyDeviceToHost));
            smp.draft_step(1, d.qz.as<float>(), cf.p, hist.data(), 64, 1, static_cast<std::uint64_t>(rep) + 1);
            MAAVO_HIP(hipStreamSynchronize(d.stream));
            MAAVO_HIP(hipMemcpy(drafts, d.dtok.data(), 8, hipMemcpyDeviceToHost));
            t0 = now();
            smp.verify(2, d.z.as<float>(), cf.p, hist.data(), 64, drafts, 1, static_cast<std::uint64_t>(rep));
            tv.push_back(now() - t0);
            // the host alternative for a plain draw: copy the 248K logits of one row to the host (pageable memory), then the CPU reference of the same distribution
            t0 = now();
            MAAVO_HIP(hipMemcpy(hz.data(), d.z.data(), static_cast<std::size_t>(kNV) * 4, hipMemcpyDeviceToHost));
            const double t1 = now();
            build_entries(hist.data(), 64, cf.p.penalty_last_n, kNV, ent);
            const Dist dist = process(hz.data(), kNV, cf.p, ent.data(), static_cast<int>(ent.size()));
            volatile std::int32_t tok = dist.sample(rng64(1, static_cast<std::uint64_t>(rep), 0));
            (void)tok;
            tcopy.push_back(t1 - t0);
            tcpu.push_back(now() - t1);
        }
        std::printf("sampler wall time, median of 200 [us]: %-52s plain draw %.1f   draft step %.1f   verify k=2 %.1f   |  host alternative for a plain draw: copy 248320 floats %.1f + CPU filter and draw %.1f\n", cf.name, med(tp), med(td), med(tv), med(tcopy), med(tcpu));
    }
}
