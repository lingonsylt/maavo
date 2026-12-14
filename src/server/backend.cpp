#include "server/backend.h"

namespace maavo::server {

bool GenerateBackend::apply_template(const tok::ChatRequest& req, std::string& text, std::string& error) const {
    return tok::render_chat(req, text, error);
}

} // namespace maavo::server
