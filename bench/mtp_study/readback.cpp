// Fixed-position MTP replay. Run from the repository root under the GPU lock.
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include "models/qwen4/engine/spec.h"

using namespace maavo;
int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("expected model and MTP paths");
    std::string err;
    auto file = gguf::GgufFile::open(argv[1], err);
    if (!file) throw std::runtime_error(err);
    engine::EngineOptions o;
    o.exec = engine::ExecMode::Window;
    o.persistent_coop = o.mtp = true;
    o.mtp_file = argv[2];
    o.mtp_vocab_list = "config/draft_vocab_corpus.i32";
    o.experts = engine::ExpertMode::Cache;
    o.cache_profile = "config/expert_profile_iq4xs.bin";
    o.max_ctx = 131344;
    auto e = engine::Engine::open(*file, o, err);
    if (!e) throw std::runtime_error(err);
    const std::vector<std::int32_t> prompt{100, 200, 300, 400};
    auto never_stop = [](std::int32_t) { return false; };
    const auto plain = engine::generate_plain(*e, prompt, 32, never_stop);
    engine::SpecConfig cfg;
    cfg.k = 3;
    engine::SpecStats stats;
    auto tokens = engine::generate_spec(*e, prompt, 32, never_stop, cfg, stats);
    if (tokens.size() != 32 || tokens != plain) throw std::runtime_error("greedy mismatch");
    std::printf("tokens");
    for (int id : tokens) std::printf(" %d", id);
    std::puts("");
    const int pos = e->mtp_past() - 1, hs = -1;
    for (int n : {0, 1, 2, 3, 4}) {
        std::int32_t first[4]{};
        std::vector<double> times;
        for (int i = 0; i < 550; ++i) {
            std::int32_t ids[4]{};
            e->mtp_draft(pos, &tokens.back(), &hs, 1, n, n ? ids : nullptr);
            if (!i) std::copy_n(ids, n, first);
            if (!std::equal(ids, ids + n, first)) throw std::runtime_error("draft mismatch");
            if (i >= 49) times.push_back(e->stats().mtp_ms_last * 1000);
        }
        std::sort(times.begin(), times.end());
        std::printf("nd %d ids %d %d %d %d us %.17g\n", n, first[0], first[1], first[2], first[3], times[times.size()/2]);
    }
} catch (const std::exception& ex) {
    std::fprintf(stderr, "unavailable: %s\n", ex.what());
    return 1;
}
