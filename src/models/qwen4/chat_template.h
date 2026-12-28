#pragma once
// Native renderer for the Qwen4-35B-A3B chat template (docs/spec/qwen4exp_chat_template.jinja, the template stored in the GGUF as tokenizer.chat_template). This is NOT a Jinja
// engine: it implements exactly this template's logic, fed the way llama.cpp feeds it (core/tokenizer/chat_request.h). It therefore has no `reasoning` key, no non-string content and
// no other message keys: llama.cpp cannot deliver them to the template either.
//
// Reasoning is rendered from `reasoning_content` of assistant messages. Errors (the template's raise_exception calls, unsupported shapes) come back as false plus a message; nothing
// is rendered partially.
#include <string>
#include <vector>

#include "core/tokenizer/chat_request.h"

namespace maavo::qwen4 {

// Renders the prompt text. Special-token strings are emitted as text (the caller tokenizes it with
// parse_special = true, like llama.cpp does). `images` receives the image parts in the order of the text: only the renderer
// can tell them from the same string typed by a user.
bool render_chat(const tok::ChatRequest& req, std::string& out, std::string& error, std::vector<tok::ImageSlot>* images = nullptr);

} // namespace maavo::qwen4
