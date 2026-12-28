// One module per process for scripts/bench/ab_window.py. Run from the project root.
#include <cstdint>
#include <iterator>
#include <string>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>
#include "models/qwen4/engine/spec.h"
#include "models/qwen4/chat_template.h"
#include "core/tokenizer/tokenizer.h"
using namespace maavo;

int main(int argc, char** argv) try {
    if (argc != 3)
        throw std::runtime_error("expected model and MTP paths");
    std::string err;
    auto file = gguf::GgufFile::open(argv[1], err);
    if (!file)
        throw std::runtime_error(err);
    auto tk = tok::Tokenizer::from_gguf(*file, err);
    if (!tk)
        throw std::runtime_error(err);
    engine::EngineOptions o;
    o.exec = engine::ExecMode::Window;
    o.mtp = true;
    o.persistent_coop = false;
    o.mtp_file = argv[2];
    o.mtp_vocab_list = "config/draft_vocab_corpus.i32";
    o.experts = engine::ExpertMode::Cache;
    o.cache_profile = "config/expert_profile_iq4xs.bin";
    o.max_ctx = 131344;
    auto e = engine::Engine::open(*file, o, err);
    if (!e)
        throw std::runtime_error(err);
    auto eog = [&](int t) { return tk->is_eog(t); };
    engine::SpecConfig cfg;
    for (std::string task : {"chat", "code", "math"}) {
        std::ifstream in("bench/prompts/" + task + "_1.txt");
        tok::ChatRequest req;
        tok::ChatMessage msg;
        msg.role = "user";
        msg.content.assign(std::istreambuf_iterator<char>(in), {});
        if (msg.content.empty())
            throw std::runtime_error("missing prompt");
        req.messages.push_back(msg);
        req.add_generation_prompt = true;
        std::string text;
        if (!qwen4::render_chat(req, text, err))
            throw std::runtime_error(err);
        auto prompt = tk->encode(text, true, false);
        for (bool adaptive : {false, true}) {
            // Fixed sampled verification exercises N=3. Adaptive greedy also checks the other window sizes.
            cfg.k = 2;
            cfg.adaptive = adaptive;
            engine::GenParams gp;
            gp.max_new = 96;
            if (!adaptive) {
                gp.sampling.temperature = 1.f;
                gp.sampling.top_k = 20;
                gp.sampling.top_p = 0.95f;
                gp.seed = 9300;
            }
            std::vector<std::int32_t> ref;
            // First response warms the cache and supplies the reference for the two timed responses.
            for (int i = 0; i < 3; ++i) {
                engine::SpecStats stats;
                std::vector<std::int32_t> got;
                double seconds = engine::generate(*e, prompt, gp, eog, &cfg, &stats, {}, &got).decode_s;
                if (got.size() != 96 || (i && got != ref))
                    throw std::runtime_error("output mismatch");
                if (!i) {
                    ref = got;
                    std::printf("ids %s %d", task.c_str(), int(adaptive));
                    for (auto id : ref)
                        std::printf(" %d", id);
                    std::puts("");
                }
                std::printf("timed %s %d %d %.17g %.17g %.17g %ld %ld %ld\n", task.c_str(), int(adaptive), i, seconds, stats.verify_ms,
                            stats.draft_ms, stats.rounds_k[1], stats.rounds_k[2], stats.rounds_k[3]);
                std::fflush(stdout);
            }
        }
    }
} catch (const std::exception& ex) {
    std::fprintf(stderr, "unavailable: %s\n", ex.what());
    return 1;
}
