#include "models/qwen4/chat_template.h"

#include <algorithm>
#include <initializer_list>

namespace maavo::qwen4 {

using tok::ChatMessage;
using tok::ChatRequest;
using tok::ChatToolCall;
using tok::ImageSlot;
using tok::Json;
using tok::Tri;

namespace {

bool in_set(const std::string& v, std::initializer_list<const char*> set) {
    for (const char* c : set) if (v == c) return true;
    return false;
}

void render_tool_calls(const std::vector<ChatToolCall>& calls, std::string& out) {
    for (const ChatToolCall& c : calls) {
        out += "<tool_call>\n<function=" + c.name + ">\n";
        if (c.arguments.type == Json::Type::Object) {
            for (const auto& kv : c.arguments.o) {
                out += "<parameter=" + kv.first + ">\n";
                out += kv.second.type == Json::Type::String ? kv.second.s : kv.second.dump();
                out += "\n</parameter>\n";
            }
        }
        out += "</function>\n</tool_call>";
    }
}

} // namespace

bool render_chat(const ChatRequest& req, std::string& out, std::string& error, std::vector<ImageSlot>* images) {
    out.clear();
    if (images) images->clear();
    // enable_thinking / reasoning_effort / effort (template lines 94-114)
    if (req.has_reasoning_effort && !in_set(req.reasoning_effort, {"xhigh", "high", "low", "off"})) {
        error = "Unexpected reasoning effort " + req.reasoning_effort + ". Supported efforts are xhigh, high, low and off.";
        return false;
    }
    std::string effort;
    if (req.enable_thinking == Tri::None) {
        effort = req.has_reasoning_effort ? req.reasoning_effort : "high";
    } else if (req.enable_thinking == Tri::True) {
        if (req.has_reasoning_effort && req.reasoning_effort == "off") {
            error = "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.";
            return false;
        }
        effort = req.has_reasoning_effort ? req.reasoning_effort : "high";
    } else {
        if (req.has_reasoning_effort && req.reasoning_effort != "off") {
            error = "Conflicting thinking settings: enable_thinking=false with reasoning_effort=" + req.reasoning_effort + ".";
            return false;
        }
        effort = "off";
    }
    const bool preserve_thinking = req.preserve_thinking != Tri::False;

    out += "<|im_start|>system\nReasoning effort is set to " + effort + ".";
    if (!req.tools.empty()) {
        out += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (const Json& t : req.tools) {
            out += t.dump();
            out += "\n";
        }
        out += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
               "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n"
               "</function>\n</tool_call>";
    }
    out += "<|im_end|>\n";

    // Tool-result ordering (template lines 126-174).
    std::vector<const ChatMessage*> ordered;
    {
        std::vector<std::string> call_ids;
        struct Pending { long position; const ChatMessage* message; };
        std::vector<Pending> pending;
        bool unresolved = false;
        const std::size_t n = req.messages.size();
        for (std::size_t idx = 0; idx <= n; ++idx) {
            const ChatMessage* m = idx < n ? &req.messages[idx] : nullptr;
            if (!m || m->role != "tool") {
                if (!unresolved) {
                    std::stable_sort(pending.begin(), pending.end(),
                                     [](const Pending& a, const Pending& b) { return a.position < b.position; });
                }
                for (const Pending& p : pending) ordered.push_back(p.message);
                pending.clear();
                unresolved = false;
                if (m) {
                    if (m->role == "assistant") {
                        call_ids.clear();
                        for (const ChatToolCall& c : m->tool_calls) if (c.has_id) call_ids.push_back(c.id);
                    }
                    ordered.push_back(m);
                }
            } else {
                if (!m->content_plain_text) unresolved = true;
                long position = -1;
                if (m->has_tool_call_id) {
                    for (std::size_t k = 0; k < call_ids.size(); ++k) {
                        if (call_ids[k] == m->tool_call_id) { position = static_cast<long>(k); break; }
                    }
                }
                if (position < 0) unresolved = true;
                pending.push_back({position, m});
            }
        }
    }

    long last_user = -1;
    if (!preserve_thinking) {
        for (std::size_t k = 0; k < ordered.size(); ++k) if (ordered[k]->role == "user") last_user = static_cast<long>(k);
    }

    std::vector<int> first_image;   // per message of the request: how many images come before it
    int n_images = 0;
    for (const ChatMessage& m : req.messages) { first_image.push_back(n_images); n_images += static_cast<int>(m.images.size()); }
    // Notes the images of m, whose content (without its first `cut` bytes) is about to be appended to `out`.
    auto note_images = [&](const ChatMessage& m, std::size_t cut) {
        if (!images) return;
        int n = first_image[static_cast<std::size_t>(&m - req.messages.data())];
        for (const std::size_t at : m.images) images->push_back({out.size() + at - cut, n++});
    };

    for (std::size_t k = 0; k < ordered.size(); ++k) {
        const ChatMessage& m = *ordered[k];
        const std::string role = m.role == "developer" ? "system" : m.role;
        if (role == "system" || role == "user") {
            out += "<|im_start|>" + role + "\n";
            note_images(m, 0);
            out += m.content + "<|im_end|>\n";
        } else if (role == "assistant") {
            std::string reasoning;
            if (!preserve_thinking && static_cast<long>(k) < last_user) reasoning.clear();
            else if (!m.reasoning_content.empty()) reasoning = tok::strip(m.reasoning_content);
            std::size_t cut = 0;
            const std::string content = tok::strip(m.content, &cut);
            out += "<|im_start|>assistant\n<think>" + reasoning + "</think>";
            note_images(m, cut);
            out += content;
            for (const ChatToolCall& c : m.tool_calls) {
                if (c.arguments.type != Json::Type::Object && c.arguments.type != Json::Type::Null) {
                    error = "Unexpected argument types. Expected dict.";
                    return false;
                }
            }
            render_tool_calls(m.tool_calls, out);
            out += "<|im_end|>\n";
        } else if (role == "tool") {
            out += "<|im_start|>tool\n";
            note_images(m, 0);
            out += m.content + "\n<|im_end|>\n";
        } else {
            error = "Unexpected message role " + m.role + ". Supported roles are system, developer, user, assistant and tool.";
            return false;
        }
    }
    if (req.add_generation_prompt) {
        out += "<|im_start|>assistant\n<think>";
        if (effort == "off") out += "</think>";
    }
    return true;
}

} // namespace maavo::qwen4
