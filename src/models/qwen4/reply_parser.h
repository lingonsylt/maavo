#pragma once
#include <string>
#include <string_view>
#include <vector>

#include "server/output_parser.h"

namespace maavo::qwen4 {

// Model output format (docs/spec/qwen4exp_chat_template.jinja):
//   [reasoning]</think> [content] ( <tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call> )*
// The generation prompt ends with "<think>" (thinking on: the output starts as reasoning) or "<think></think>"
// (thinking off: the output starts as content). Whitespace at the start and end of each reasoning/content section is
// trimmed, as the template does when it renders history. A tool call that cannot be parsed, or is cut off by the end
// of the generation, is returned as Content with its raw text and counted in malformed(): never dropped silently.
class ReplyParser final : public server::OutputParser {
public:
    ReplyParser(bool start_in_reasoning, server::ToolSchemas tools) : state_(start_in_reasoning ? State::Reasoning : State::Content), tools_(std::move(tools)) {}
    void feed(std::string_view text, std::vector<server::ParseEvent>& out) override;
    void finish(std::vector<server::ParseEvent>& out) override;
    int malformed() const override { return malformed_; }
    int tool_calls() const override { return n_calls_; }

private:
    enum class State { Reasoning, Content, ToolCall };
    bool parse_call(std::string_view body, server::ParsedToolCall& call) const;

    State state_;
    server::ToolSchemas tools_;
    std::string buf_;
    server::SectionWriter section_;
    int malformed_ = 0, n_calls_ = 0;
};

} // namespace maavo::qwen4
