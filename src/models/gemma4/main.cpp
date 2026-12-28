// maavo-server-gemma4: the server program of the Gemma 4 engine. Correct, not optimised (docs/RUNBOOK_new_model.md, step 2).
#include <cstdio>
#include <cstdlib>
#include <string>

#include "models/gemma4/backend.h"
#include "platform/platform_net.h"
#include "server/serve.h"

using namespace maavo;

int main(int argc, char** argv) {
    server::ServeOptions serve;
    serve.default_thinking = false;   // as the model's chat template
    gemma4::EngineOptions eo;
    std::string model;
    bool ok = true;
    for (int i = 1; ok && i < argc; ++i) {
        const server::OptionResult common = server::parse_serve_option(argc, argv, i, serve);
        if (common != server::OptionResult::Unknown) { ok = common == server::OptionResult::Ok; continue; }
        const std::string s = argv[i];
        if (i + 1 >= argc) ok = false;
        else if (s == "--model") model = argv[++i];
        else if (s == "--ctx") eo.ctx = std::atoi(argv[++i]);
        else if (s == "--vram-reserve") eo.vram_reserve_mib = std::atoi(argv[++i]);
        else ok = false;
    }
    if (!ok || model.empty() || eo.ctx < 1 || eo.vram_reserve_mib < 0) {
        std::fprintf(stderr,
                     "usage: maavo-server-gemma4 --model <gguf> [options]\n%s"
                     "  --ctx N (8192)            positions of the context\n"
                     "  --vram-reserve MiB (512)  VRAM left free; experts that do not fit are read from RAM\n",
                     server::kServeUsage);
        return 2;
    }
    std::string error;
    if (!platform::net_available(error)) { std::fprintf(stderr, "sockets %s\n", error.c_str()); return 1; }
    const auto file = gguf::GgufFile::open(model, error);
    if (!file) { std::fprintf(stderr, "cannot open model: %s\n", error.c_str()); return 1; }
    const auto tokenizer = gemma4::Tokenizer::from_gguf(*file, error);
    if (!tokenizer) { std::fprintf(stderr, "tokenizer: %s\n", error.c_str()); return 1; }
    server::ServerOptions so;
    if (!serve.no_default_sampling && !server::default_sampling_from_gguf(*file, so, error)) { std::fprintf(stderr, "%s\n", error.c_str()); return 1; }
    const auto engine = gemma4::Engine::open(*file, eo, error);
    if (!engine) { std::fprintf(stderr, "engine: %s\n", error.c_str()); return 1; }
    gemma4::Backend backend(*engine, *tokenizer, serve.model_id.empty() ? "gemma-4-26b-a4b" : serve.model_id);
    return server::serve(backend, serve, so);
}
