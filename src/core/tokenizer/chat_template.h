#pragma once
// Native renderer for the Qwen4-35B-A3B chat template (docs/spec/qwen4exp_chat_template.jinja,
// the template stored in the GGUF as tokenizer.chat_template). This is NOT a Jinja engine: it
// implements exactly this template's logic, fed the way llama.cpp feeds it.
//
// What "the way llama.cpp feeds it" means (common/chat.cpp, Unsloth fork build 13042):
//   * messages go through common_chat_msgs_parse_oaicompat then to_json_oaicompat: role, content
//     as a string (or text parts), reasoning_content only when non-empty, tool_call_id only when
//     non-empty, tool_calls as {type, function:{name, arguments}, id?};
//   * tools are re-serialised as {"type":"function","function":{"name","description","parameters"}}
//     (description defaults to "", parameters to {});
//   * tool-call arguments given as a JSON string are parsed to an object first (an invalid or
//     empty string is an error), non-string arguments are used as they are;
//   * enable_thinking is always passed (default true), reasoning_effort only when given.
// The renderer therefore has no `reasoning` key, no non-string content and no other message
// keys: llama.cpp cannot deliver them to the template either.
//
// Reasoning is rendered from `reasoning_content` of assistant messages.
// Errors (the template's raise_exception calls, bad JSON, unsupported shapes) come back as false
// plus a message; nothing is rendered partially.
//
// MIT: the float formatting and JSON dump rules follow llama.cpp's jinja runtime
// (common/jinja/value.cpp, MIT, Copyright (c) 2023-2026 The ggml authors).
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace maavo::tok {

// Minimal ordered JSON value (what `tojson` in the template needs: key order, int vs float).
struct Json {
    enum class Type { Null, Bool, Int, Float, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    long long i = 0;
    double d = 0.0;
    std::string s;
    std::vector<Json> a;
    std::vector<std::pair<std::string, Json>> o;

    bool is_null() const { return type == Type::Null; }
    bool is_object() const { return type == Type::Object; }
    bool is_string() const { return type == Type::String; }
    const Json* find(std::string_view key) const;
    // Same text as Jinja's `value | tojson` in llama.cpp: Python json.dumps defaults, ensure_ascii off,
    // separators ", " and ": ".
    std::string dump() const;
    static bool parse(std::string_view text, Json& out, std::string& error);
};

enum class Tri { None, False, True };

struct ChatToolCall {
    bool has_id = false;
    std::string id;
    std::string name;
    Json arguments;  // Object, or Null (no parameters). Any other type makes rendering fail.
};

struct ChatMessage {
    std::string role;                // system, developer, user, assistant, tool
    std::string content;             // text parts concatenated; media parts are already placeholders
    bool content_plain_text = true;  // false if the content had parts other than text (see tool ordering)
    std::vector<std::size_t> images; // byte offset in `content` of the "<|image_pad|>" of each image part, ascending; the same string inside text is not listed
    std::string reasoning_content;   // used only when non-empty (llama.cpp omits an empty one)
    bool has_tool_call_id = false;
    std::string tool_call_id;
    std::vector<ChatToolCall> tool_calls;
};

struct ChatRequest {
    std::vector<ChatMessage> messages;
    std::vector<Json> tools;            // normalised tool objects, see above
    bool add_generation_prompt = true;
    Tri enable_thinking = Tri::True;    // llama.cpp passes true unless told otherwise; None = the template's own default
    bool has_reasoning_effort = false;  // xhigh, high, low, off
    std::string reasoning_effort;
    Tri preserve_thinking = Tri::True;  // None renders like True (the template maps none to true)
};

// Parses an OpenAI-style request:
//   {"messages":[...], "tools":[...], "add_generation_prompt":bool, "enable_thinking":bool|null,
//    "reasoning_effort":string|null, "preserve_thinking":bool|null}
// Messages and tools are read like common_chat_msgs_parse_oaicompat / common_chat_tools_parse_oaicompat.
// Content parts: text, plus image/image_url, video/video_url, audio/audio_url which become the template's
// <|vision_start|><|image_pad|><|vision_end|> style placeholders.
bool parse_chat_request(std::string_view json_text, ChatRequest& out, std::string& error);

// Where an image part ended up in the rendered prompt (M11.3a).
struct ImageSlot {
    std::size_t offset = 0;   // byte offset of its "<|image_pad|>" (kImagePad)
    int image = 0;            // number of the image part, counted over ChatRequest::messages in order
};
inline constexpr std::string_view kImagePad = "<|image_pad|>";

// Renders the prompt text. Special-token strings are emitted as text (the caller tokenizes it with
// parse_special = true, like llama.cpp does). `images` receives the image parts in the order of the text: only the renderer
// can tell them from the same string typed by a user.
bool render_chat(const ChatRequest& req, std::string& out, std::string& error, std::vector<ImageSlot>* images = nullptr);

} // namespace maavo::tok
