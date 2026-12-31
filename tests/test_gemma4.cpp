// The CPU parts of the Gemma 4 engine. Expected prompts and token ids were recorded from llama.cpp (scripts/tokenizer/run_fuzz.sh and run_chat_fuzz.sh compare many more).
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "core/gguf/gguf.h"
#include "models/gemma4/chat_format.h"
#include "models/gemma4/tokenizer.h"
#include "test_framework.h"

using namespace maavo;

namespace {

std::vector<std::string> lines(const std::string& name) {
    std::ifstream in(std::string(MAAVO_FIXTURES_DIR) + "/gemma4/" + name);
    if (!in) throw mft::CheckFailure("cannot read " + name);
    std::vector<std::string> v;
    for (std::string l; std::getline(in, l);) v.push_back(l);
    return v;
}

std::string unhex(const std::string& h) {
    std::string s;
    for (std::size_t i = 0; i + 1 < h.size(); i += 2) s += static_cast<char>(std::stoi(h.substr(i, 2), nullptr, 16));
    return s;
}

server::RenderedPrompt render(const std::string& json) {
    tok::ChatRequest req;
    server::RenderedPrompt out;
    std::string error;
    if (!tok::parse_chat_request(json, req, error) || !gemma4::chat_format().render(req, out, error)) throw mft::CheckFailure(error);
    return out;
}

struct Reply {
    std::string reasoning, content;
    std::vector<server::ParsedToolCall> calls;
    int malformed = 0;
};
Reply parse(const std::string& text, std::size_t step, bool in_reasoning = false) {
    const auto p = gemma4::chat_format().reply_parser(in_reasoning, {});
    std::vector<server::ParseEvent> ev;
    for (std::size_t i = 0; i < text.size(); i += step) p->feed(std::string_view(text).substr(i, step), ev);
    p->finish(ev);
    Reply r;
    for (const auto& e : ev) {
        if (e.kind == server::ParseEvent::Kind::Reasoning) r.reasoning += e.text;
        else if (e.kind == server::ParseEvent::Kind::Content) r.content += e.text;
        else r.calls.push_back(e.call);
    }
    r.malformed = p->malformed();
    CHECK(p->tool_calls() == static_cast<int>(r.calls.size()));
    return r;
}

} // namespace

MAAVO_TEST(gemma4_prompts_match_llama_cpp) {
    const auto in = lines("chat.jsonl"), want = lines("chat_expected.hex");
    CHECK(in.size() == want.size() && in.size() == 100);
    for (std::size_t i = 0; i < in.size(); ++i) {
        const std::string got = render(in[i]).text;
        if (got != "<bos>" + unhex(want[i])) throw mft::CheckFailure("conversation " + std::to_string(i + 1) + " renders differently: " + got);
    }
}

MAAVO_TEST(gemma4_prompt_says_where_the_reply_starts) {
    const std::string user = R"({"messages":[{"role":"user","content":"Hi"}],"enable_thinking":)";
    const auto off = render(user + "false}"), on = render(user + "true}");
    CHECK(off.text == "<bos><|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>" && !off.in_reasoning);
    CHECK(on.text == "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n" && !on.in_reasoning);   // the model opens the channel itself
    const auto after_tool = render(R"({"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"","tool_calls":[{"type":"function","id":"1","function":{"name":"f","arguments":{}}}]},{"role":"tool","tool_call_id":"1","content":"ok"}],"enable_thinking":true})");
    CHECK(after_tool.text.ends_with("<|tool_response>response:f{value:<|\"|>ok<|\"|>}<tool_response|><|channel>thought\n") && after_tool.in_reasoning);
}

MAAVO_TEST(gemma4_messages_that_would_be_lost_are_refused) {
    const auto refused = [](const std::string& messages) {
        tok::ChatRequest req;
        server::RenderedPrompt out;
        std::string error;
        CHECK(tok::parse_chat_request("{\"messages\":[" + messages + "]}", req, error));
        return !gemma4::chat_format().render(req, out, error) && !error.empty();
    };
    const std::string user = R"({"role":"user","content":"Hi"})", tool = R"({"role":"tool","tool_call_id":"1","content":"ok"})";
    const std::string call = R"({"role":"assistant","content":"","tool_calls":[{"type":"function","id":"1","function":{"name":"f","arguments":{}}}]})";
    CHECK(refused(tool) && refused(user + "," + tool) && refused(user + "," + call + "," + user + "," + tool));
    CHECK(refused(R"({"role":"narrator","content":"Hi"})"));
    CHECK(!refused(user + "," + call + "," + tool + "," + tool));
}

MAAVO_TEST(gemma4_replies_are_split) {
    const std::string text = "<|channel>thought\nI need\nthe weather.\n<channel|>Let me look.<|tool_call>call:get_weather{city:<|\"|>Umeå, {SE}<tool_call|><|\"|>,days:3,opts:{a:[1,-2.5,true,null],b:<|\"|><|\"|>}}<tool_call|>";
    for (std::size_t step : {std::size_t{1}, std::size_t{3}, std::size_t{7}, text.size()}) {
        const Reply r = parse(text, step);
        CHECK(r.reasoning == "I need\nthe weather." && r.content == "Let me look." && r.malformed == 0 && r.calls.size() == 1);
        CHECK(r.calls[0].name == "get_weather");
        CHECK(r.calls[0].arguments.dump(0) == "{\"city\":\"Umeå, {SE}<tool_call|>\",\"days\":3,\"opts\":{\"a\":[1,-2.5,true,null],\"b\":\"\"}}");
    }
    CHECK(parse("still thinking<channel|>answer", 2, true).reasoning == "still thinking");
    CHECK(parse("<|channel>thought\n<channel|>answer", 2).content == "answer");
    const Reply mid = parse("<|channel>thought\nfirst <|tool_call>call:f{a : 1}<tool_call|>then<channel|>answer", 3);
    CHECK(mid.reasoning == "first then" && mid.content == "answer" && mid.calls.size() == 1 && mid.calls[0].arguments.dump(0) == "{\"a\":1}");
    CHECK(parse("a < b <|chan", 1).content == "a < b <|chan");
}

MAAVO_TEST(gemma4_broken_tool_calls_come_back_as_text) {
    for (const std::string bad : {"<|tool_call>call:f{a:}<tool_call|>", "<|tool_call>f{a:1}<tool_call|>", "<|tool_call>call:f{a:1<tool_call|>", "<|tool_call>call:f{a:<|\"|>cut off"}) {
        const Reply r = parse("Hi." + bad, 4);
        CHECK(r.calls.empty() && r.malformed == 1 && r.content == "Hi." + bad);
    }
}

MAAVO_TEST(gemma4_tokens_match_llama_cpp) {
    const char* env = std::getenv("MAAVO_GEMMA4_MODEL");
    const char* home = std::getenv("HOME");
    const std::string path = env ? env : std::string(home ? home : "") + "/ai/models/gguf/unsloth-gemma4/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf";
    if (!std::filesystem::exists(path)) { std::printf("SKIPPED: Gemma 4 model missing (set MAAVO_GEMMA4_MODEL)\n"); return; }
    std::string error;
    const auto file = gguf::GgufFile::open(path, error);
    CHECK(file != nullptr);
    const auto tk = gemma4::Tokenizer::from_gguf(*file, error);
    CHECK(tk != nullptr);
    auto ids = [&](const std::string& text, bool special) {
        std::string s;
        for (const std::int32_t id : tk->encode(text, special)) s += (s.empty() ? "" : " ") + std::to_string(id);
        return s;
    };
    for (const std::string& l : lines("tokenizer.tsv")) {
        const std::size_t a = l.find('\t'), b = l.find('\t', a + 1);
        const std::string text = unhex(l.substr(0, a));
        if (ids(text, true) != l.substr(a + 1, b - a - 1) || ids(text, false) != l.substr(b + 1)) throw mft::CheckFailure("other tokens for " + l.substr(0, a));
    }
    const std::string text = "Hej på dig!\n\n  int x = 3;\t漢字 🙂";
    std::string back;
    for (const std::int32_t id : tk->encode(text, false)) back += tk->piece(id);
    CHECK(back == text);
    CHECK(tk->is_eog(tk->find("<turn|>")) && tk->is_eog(tk->find("<eos>")) && !tk->is_eog(tk->find("<|channel>")));
}
