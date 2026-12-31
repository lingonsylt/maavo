#include "models/qwen4/chat_format.h"

#include "models/qwen4/chat_template.h"
#include "models/qwen4/reply_parser.h"

namespace maavo::qwen4 {

const cpu::ref::VisionConfig& image_preprocessing() {
    static const cpu::ref::VisionConfig cfg = [] {
        cpu::ref::VisionConfig c;
        c.patch = 16;
        c.merge = 2;
        c.mean = c.std = {0.5f, 0.5f, 0.5f};
        return c;
    }();
    return cfg;
}

namespace {

class Format final : public server::ChatFormat {
public:
    bool render(const tok::ChatRequest& req, server::RenderedPrompt& out, std::string& error) const override {
        if (!render_chat(req, out.text, error, &out.images)) return false;
        out.in_reasoning = req.add_generation_prompt && !out.text.ends_with("</think>");   // the prompt ends with "<think>", or with "<think></think>" when thinking is off
        return true;
    }
    std::unique_ptr<server::OutputParser> reply_parser(bool in_reasoning, server::ToolSchemas tools) const override {
        return std::make_unique<ReplyParser>(in_reasoning, std::move(tools));
    }
    PreprocessedImage preprocess_image(const std::uint8_t* rgb, ImageSize size) const override {
        const cpu::ref::VisionConfig& cfg = image_preprocessing();
        return cpu::ref::preprocess_image(cfg, rgb, size, cpu::ref::PixelLimits::product(cfg));
    }
};

} // namespace

const server::ChatFormat& chat_format() {
    static const Format f;
    return f;
}

} // namespace maavo::qwen4
