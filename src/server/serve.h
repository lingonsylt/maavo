#pragma once
// The part of a server program that does not depend on the engine: common options, default sampling from the model file, the listening loop. The main.cpp of each engine
// (src/models/<name>/main.cpp) parses its own options, opens its engine and calls serve().
#include <string>

#include "server/api.h"

namespace maavo::gguf { class GgufFile; }

namespace maavo::server {

struct ServeOptions {
    std::string host = "127.0.0.1";
    int port = 8081;
    std::string api_key, model_id, profile;
    bool allow_greedy_fallback = false;
    bool default_thinking = true;
    bool no_default_sampling = false;
    int max_tokens_cap = 0;
    bool quiet = false;
};

extern const char* const kServeUsage;   // the lines of usage() for the options below

enum class OptionResult { Ok, Unknown, Bad };
// Reads the option at argv[i] and moves i to its last argument. Unknown: not one of the common options, i is unchanged.
OptionResult parse_serve_option(int argc, char** argv, int& i, ServeOptions& o);

// The model's recommended sampling settings (general.sampling.temp / top_k / top_p) become the defaults of requests without parameters. A missing key is an error, not a guess.
bool default_sampling_from_gguf(const gguf::GgufFile& file, ServerOptions& so, std::string& error);

// Listens and serves until SIGINT or SIGTERM. `so` holds the default sampling; everything else in it is filled in from `o`. Returns the exit code of the program.
int serve(GenerateBackend& backend, const ServeOptions& o, ServerOptions so = {});

} // namespace maavo::server
