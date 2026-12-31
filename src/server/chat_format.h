#pragma once
// How one model family writes conversations: the prompt that a chat request becomes, and the syntax of the reply. Every engine has one ChatFormat, in src/models/<name>/.
// The API layer (api.cpp) knows no model's markers.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/image.h"
#include "core/tokenizer/chat_request.h"
#include "server/output_parser.h"

namespace maavo::server {

struct RenderedPrompt {
    std::string text;                     // special tokens as text: it is tokenized with parse_special = true
    std::vector<tok::ImageSlot> images;   // the image parts, in the order of the text
    bool in_reasoning = false;            // the prompt ends inside the model's reasoning: the reply starts there
};

class ChatFormat {
public:
    virtual ~ChatFormat() = default;
    // The model's chat template. false with `error` for a request it refuses (the template's raise_exception texts); `out` is undefined then.
    virtual bool render(const tok::ChatRequest& req, RenderedPrompt& out, std::string& error) const = 0;
    // A parser for one reply. `tools`: parameter types of the request's tools.
    virtual std::unique_ptr<OutputParser> reply_parser(bool in_reasoning, ToolSchemas tools) const = 0;
    // Resizes and normalises an upright RGB8 image as the model's vision encoder expects it. Called only for a backend with supports_images(). Throws std::runtime_error with a
    // message for the client.
    virtual PreprocessedImage preprocess_image(const std::uint8_t* rgb, ImageSize size) const;
};

} // namespace maavo::server
