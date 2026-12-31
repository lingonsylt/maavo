// The Gemma 4 engine on the GPU: maavo_gemma4_gpu_tests [name-filter]. The comparison with llama.cpp is maavo-gemma4-check --kl-base; these tests check that the engine agrees with itself.
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

#include "gpu_test_main.h"
#include "models/gemma4/backend.h"

using namespace maavo;

namespace {

struct Loaded {
    std::unique_ptr<gguf::GgufFile> file;
    std::unique_ptr<gemma4::Tokenizer> tokenizer;
    std::unique_ptr<gemma4::Engine> engine;
};
Loaded g;   // one engine for all tests: opening it reads 14 GB

bool load() {
    if (g.engine) { g.engine->reset(); return true; }
    const char* env = std::getenv("MAAVO_GEMMA4_MODEL");
    const char* home = std::getenv("HOME");
    const std::string path = env ? env : std::string(home ? home : "") + "/ai/models/gguf/unsloth-gemma4/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf";
    if (!std::filesystem::exists(path)) { std::printf("SKIPPED: Gemma 4 model missing (set MAAVO_GEMMA4_MODEL)\n"); return false; }
    std::string error;
    g.file = gguf::GgufFile::open(path, error);
    CHECK(g.file != nullptr);
    g.tokenizer = gemma4::Tokenizer::from_gguf(*g.file, error);
    CHECK(g.tokenizer != nullptr);
    gemma4::EngineOptions eo;
    eo.ctx = 3000;
    eo.vram_reserve_mib = gputest::reserve_mib();
    g.engine = gemma4::Engine::open(*g.file, eo, error);
    if (!g.engine) throw mft::CheckFailure(error);
    return true;
}

std::vector<std::int32_t> text_tokens(int n) {
    std::string text;
    for (int i = 0; i < n / 8; ++i) text += "Line " + std::to_string(i) + ": the quick brown fox jumps over the lazy dog. ";
    std::vector<std::int32_t> t = g.tokenizer->encode(text, false);
    CHECK(static_cast<int>(t.size()) >= n);
    t.resize(static_cast<std::size_t>(n));
    t[0] = g.tokenizer->bos_id();
    return t;
}

std::vector<float> run(const std::vector<std::int32_t>& t, int from, int to, int batch) {   // the logits after position to - 1
    const float* z = nullptr;
    for (int at = from; at < to; at += batch) z = g.engine->eval(t.data() + at, std::min(batch, to - at), gemma4::Logits::Last);
    return {z, z + g.engine->config().n_vocab};
}

} // namespace

MAAVO_TEST(gemma4_gpu_batches_do_not_change_the_logits) {
    if (!load()) return;
    const auto t = text_tokens(200);
    const auto one = run(t, 0, 200, 1);
    for (const int batch : {5, 32}) {
        g.engine->reset();
        CHECK(run(t, 0, 200, batch) == one);
    }
}

MAAVO_TEST(gemma4_gpu_rewind_equals_a_fresh_start) {
    if (!load()) return;
    auto t = text_tokens(2000);   // beyond the ring of the sliding layers
    run(t, 0, 2000, 32);
    CHECK(!g.engine->rewind(900) && g.engine->position() == 2000);   // the ring has lost what position 900 needs
    CHECK(!g.engine->rewind(2001));
    CHECK(g.engine->rewind(1600) && g.engine->position() == 1600);
    for (int i = 1600; i < 2000; ++i) t[static_cast<std::size_t>(i)] = t[static_cast<std::size_t>(i - 1500)];
    const auto again = run(t, 1600, 2000, 32);
    g.engine->reset();
    CHECK(run(t, 0, 2000, 32) == again);
}

MAAVO_TEST(gemma4_gpu_backend_reuses_and_stops) {
    if (!load()) return;
    gemma4::Backend be(*g.engine, *g.tokenizer, "test");
    const auto prompt = be.tokenize("<bos><|turn>user\nCount from one to twenty in words.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", true);
    CHECK(be.tokenize("Count", true) == be.tokenize("<bos>Count", true) && be.tokenize("Count", true)[0] == g.tokenizer->bos_id());
    std::vector<std::int32_t> out;
    auto keep = [&](std::int32_t id) { out.push_back(id); return true; };
    server::GenOptions go;
    go.max_tokens = 40;
    auto r = be.generate(prompt, go, keep, nullptr);
    CHECK(r.error.empty() && r.stop == server::StopReason::MaxTokens && r.n_generated == 40 && out.size() == 40 && r.n_prompt_reused == 0);
    const auto first = out;
    auto next = prompt;   // the same conversation, one step further
    next.insert(next.end(), first.begin(), first.begin() + 20);
    out.clear();
    go.max_tokens = 20;
    r = be.generate(next, go, keep, nullptr);
    CHECK(r.n_prompt_reused == static_cast<int>(next.size()) - 1);
    CHECK(std::equal(out.begin(), out.end(), first.begin() + 20, first.end()));
    r = be.generate(text_tokens(1000), go, keep, [] { return true; });
    CHECK(r.stop == server::StopReason::Cancelled && r.n_generated == 0);
    out.clear();
    go.max_tokens = 40;
    r = be.generate(prompt, go, keep, nullptr);
    CHECK(out == first);
    go.max_tokens = 5000;
    r = be.generate(text_tokens(2990), go, keep, nullptr);
    CHECK(r.stop == server::StopReason::Eog || (r.stop == server::StopReason::MaxTokens && r.context_limited));
}

int main(int argc, char** argv) {
    gpu::DeviceInfo d;
    if (!gputest::take_device(d)) return 0;
    const int rc = mft::run_all(argc > 1 ? argv[1] : nullptr);
    g.engine.reset();   // while the HIP runtime is still alive
    return rc;
}
