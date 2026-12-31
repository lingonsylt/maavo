#pragma once
// Gemma 4 behind the server: one conversation at a time. The next request reuses the common prefix with the last one when the engine can go back to it.
#include <vector>

#include "models/gemma4/engine.h"
#include "models/gemma4/tokenizer.h"
#include "server/backend.h"

namespace maavo::gemma4 {

class Backend final : public server::GenerateBackend {
public:
    // Both must outlive the backend.
    Backend(Engine& engine, const Tokenizer& tokenizer, std::string model_name) : e_(engine), tk_(tokenizer), name_(std::move(model_name)) {}

    std::string model_name() const override { return name_; }
    int context_length() const override { return e_.context(); }
    const server::ChatFormat& chat_format() const override;
    // The model wants <bos> first. The chat format writes it; the text of a completion request usually does not have it.
    std::vector<std::int32_t> tokenize(const std::string& text, bool parse_special) const override {
        auto t = tk_.encode(text, parse_special);
        if (t.empty() || t[0] != tk_.bos_id()) t.insert(t.begin(), tk_.bos_id());
        return t;
    }
    std::string piece(std::int32_t id) const override { return tk_.piece(id); }
    bool is_eog(std::int32_t id) const override { return tk_.is_eog(id); }
    std::string describe() const override;
    server::GenResult generate(const std::vector<std::int32_t>& prompt, const server::GenOptions& opt, const server::TokenCallback& on_token, const server::CancelFn& cancel) override;

private:
    void run(const std::vector<std::int32_t>& prompt, const server::GenOptions& opt, const server::TokenCallback& on_token, const server::CancelFn& cancel, server::GenResult& r);

    Engine& e_;
    const Tokenizer& tk_;
    std::string name_;
    std::vector<std::int32_t> history_;   // the tokens the engine has evaluated
};

} // namespace maavo::gemma4
