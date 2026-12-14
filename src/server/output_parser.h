#pragma once
// Text-stream helpers between the token stream and the API formatters (task M9.1):
//   Utf8Holder     bytes -> valid UTF-8 text (an incomplete trailing sequence is held back; invalid bytes become U+FFFD)
//   StopMatcher    stop sequences on a text stream (holds back a possible partial match)
//   OutputParser   splits the model's text into reasoning / content / tool calls (Qwen4 chat template format)
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "core/json.h"

namespace maavo::server {

class Utf8Holder {
public:
    // Appends the valid, complete UTF-8 prefix of (held bytes + bytes) to out.
    void push(std::string_view bytes, std::string& out);
    // End of stream: an incomplete sequence still held becomes U+FFFD.
    void finish(std::string& out);
    std::size_t held() const { return held_.size(); }
private:
    std::string held_;
};

// Escapes nothing: plain text matching. Matching is on raw bytes (stop strings are UTF-8, so this is exact).
class StopMatcher {
public:
    explicit StopMatcher(std::vector<std::string> stops);
    // Feeds text; text safe to emit is appended to out. Returns true when a stop sequence matched (the text before it
    // was emitted, the sequence and everything after it dropped); after that the matcher ignores input.
    bool push(std::string_view text, std::string& out);
    // End of stream without a match: the held-back partial match is released.
    void finish(std::string& out);
    bool stopped() const { return stopped_; }
    const std::string& matched() const { return matched_; }   // the stop sequence that matched
private:
    std::vector<std::string> stops_;
    std::string matched_;
    std::string held_;
    bool stopped_ = false;
};

// Parameter types of the request's tools, to turn the template's text parameters back into JSON values:
// tool name -> parameter name -> JSON-schema type ("string", "integer", ... or "" when unknown).
using ToolSchemas = std::map<std::string, std::map<std::string, std::string>>;

struct ParsedToolCall {
    std::string name;
    mj::Value arguments;   // object, in the order the model wrote the parameters
};

struct ParseEvent {
    enum class Kind { Reasoning, Content, ToolCall };
    Kind kind = Kind::Content;
    std::string text;      // Reasoning, Content
    ParsedToolCall call;   // ToolCall
};

// Model output format (docs/spec/qwen4exp_chat_template.jinja):
//   [reasoning]</think> [content] ( <tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call> )*
// The generation prompt ends with "<think>" (thinking on: the output starts as reasoning) or "<think></think>"
// (thinking off: the output starts as content). Whitespace at the start and end of each reasoning/content section is
// trimmed, as the template does when it renders history. A tool call that cannot be parsed, or is cut off by the end
// of the generation, is returned as Content with its raw text and counted in malformed(): never dropped silently.
class OutputParser {
public:
    // plain = true: no interpretation at all, everything is Content (the /v1/completions path).
    OutputParser(bool start_in_reasoning, ToolSchemas tools, bool plain = false);
    void feed(std::string_view text, std::vector<ParseEvent>& out);
    void finish(std::vector<ParseEvent>& out);
    int malformed() const { return malformed_; }
    int tool_calls() const { return n_calls_; }

private:
    enum class State { Reasoning, Content, ToolCall };
    void emit_text(ParseEvent::Kind kind, std::string_view text, std::vector<ParseEvent>& out);
    void end_section() { started_ = false; pending_ws_.clear(); }
    bool parse_call(std::string_view body, ParsedToolCall& call) const;

    State state_;
    ToolSchemas tools_;
    bool plain_;
    std::string buf_;
    bool started_ = false;       // non-whitespace emitted in the current section
    std::string pending_ws_;     // trailing whitespace of the current section, not emitted yet
    int malformed_ = 0, n_calls_ = 0;
};

// Parameter value text -> JSON value, by the schema type. Unknown or "string": the text as a string. Other types: parsed
// as JSON; if that fails the text stays a string (so the client sees what the model wrote).
mj::Value convert_parameter(const std::string& text, const std::string& schema_type);

} // namespace maavo::server
