// maavo-server-gemma4: the server program of the Gemma 4 engine. Correct, not optimised (docs/RUNBOOK_new_model.md, step 2).
#include <cstdio>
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
    ArgReader r(argc, argv);
    while (r.next()) {
        if (server::serve_option(r, serve)) continue;
        if (r.option == "--model") r.text(model);
        else if (r.option == "--ctx") r.number(eo.ctx, 1);
        else if (r.option == "--vram-reserve") r.number(eo.vram_reserve_mib, 0);
        else r.unknown();
    }
    if (r.error.empty() && model.empty()) r.error = "no --model";
    if (!r.error.empty()) {
        std::fprintf(stderr,
                     "maavo-server-gemma4: %s\nusage: maavo-server-gemma4 --model <gguf> [options]\n%s"
                     "  --ctx N (8192)            positions of the context\n"
                     "  --vram-reserve MiB (512)  VRAM left free; experts that do not fit are read from RAM\n",
                     r.error.c_str(), server::kServeUsage);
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
