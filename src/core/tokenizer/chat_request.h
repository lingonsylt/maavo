#pragma once
// A chat request as every engine's prompt renderer gets it: messages, tools and thinking settings, read from OpenAI-shaped JSON the way llama.cpp reads it. The renderers belong
// to the engines (src/models/<name>/, server/chat_format.h).
//
// The way llama.cpp feeds a template (common/chat.cpp, Unsloth fork build 13042):
//   * messages go through common_chat_msgs_parse_oaicompat then to_json_oaicompat: role, content
//     as a string (or text parts), reasoning_content only when non-empty, tool_call_id only when
//     non-empty, tool_calls as {type, function:{name, arguments}, id?};
//   * tools are re-serialised as {"type":"function","function":{"name","description","parameters"}}
//     (description defaults to "", parameters to {});
//   * tool-call arguments given as a JSON string are parsed to an object first (an invalid or
//     empty string is an error), non-string arguments are used as they are;
//   * enable_thinking is always passed (default true), reasoning_effort only when given.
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
    std::vector<std::size_t> part_ends;   // end in `content` of each part, when the content was a list of parts
    bool content_plain_text = true;  // false if the content had parts other than text (see tool ordering)
    std::vector<std::size_t> images; // byte offset in `content` of the "<|image_pad|>" of each image part, ascending; the same string inside text is not listed
    std::string reasoning_content;   // used only when non-empty (llama.cpp omits an empty one)
    bool has_tool_call_id = false;
    std::string tool_call_id;
    std::string name;                // of the tool whose result this is, when the client says it; "" otherwise
    std::vector<ChatToolCall> tool_calls;
};

struct ChatRequest {
    std::vector<ChatMessage> messages;
    std::vector<Json> tools;            // normalised tool objects, see above
    bool add_generation_prompt = true;
    Tri enable_thinking = Tri::True;    // llama.cpp passes true unless told otherwise; None = the template's own default
    bool has_reasoning_effort = false;  // xhigh, high, low, off
    std::string reasoning_effort;
    Tri preserve_thinking = Tri::None;  // None = the template's own default
};

// Parses an OpenAI-style request:
//   {"messages":[...], "tools":[...], "add_generation_prompt":bool, "enable_thinking":bool|null,
//    "reasoning_effort":string|null, "preserve_thinking":bool|null}
// Messages and tools are read like common_chat_msgs_parse_oaicompat / common_chat_tools_parse_oaicompat.
// Content parts: text, plus image/image_url, video/video_url, audio/audio_url which become <|vision_start|><|image_pad|><|vision_end|> style placeholders (Qwen's). A model that
// writes media in another way replaces them in its renderer.
bool parse_chat_request(std::string_view json_text, ChatRequest& out, std::string& error);

// Where an image part ended up in the rendered prompt (M11.3a).
struct ImageSlot {
    std::size_t offset = 0;   // byte offset of its "<|image_pad|>" (kImagePad)
    int image = 0;            // number of the image part, counted over ChatRequest::messages in order
};
inline constexpr std::string_view kImagePad = "<|image_pad|>";

// `s` without the whitespace at both ends, as Jinja's trim in llama.cpp (Unicode spaces count, invalid UTF-8 does not). `start`: bytes removed at the front.
std::string strip(const std::string& s, std::size_t* start = nullptr);

} // namespace maavo::tok
