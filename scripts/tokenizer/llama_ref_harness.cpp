// Reference harness against libllama / libllama-common (llama.cpp build-vulkan, vocab only, no weights).
//
//   llama_ref_harness MODEL.gguf eog                 -> end-of-generation ids, one per line "id<TAB>text"
//   llama_ref_harness MODEL.gguf chat CONV.json      -> llama.cpp's own chat rendering of CONV.json
//   llama_ref_harness MODEL.gguf tokenize-file FILE [parse_special 0|1]
//                                                    -> ids, "[1, 2]" (llama_tokenize, escapes untouched)
//   llama_ref_harness MODEL.gguf batch-hex FILE [parse_special 0|1]
//                                                    -> per line of hex-encoded bytes: ids separated by spaces
//   llama_ref_harness MODEL.gguf chat-jsonl FILE      -> per conversation line: hex of llama.cpp's rendering or ERROR
//   llama_ref_harness MODEL.gguf info                -> a few vocab facts (special ids, add_bos, ...)
// CONV.json: {"messages":[...], "tools":[...], "add_generation_prompt":bool, "enable_thinking":bool|null,
//             "reasoning_effort":"...", "preserve_thinking":bool|null}
// Prints "ERROR: <message>" on stdout (exit 0) when llama.cpp's template raises, so error cases can be compared.
// Build: scripts/tokenizer/build_ref_harness.sh
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "chat.h"
#include "common.h"
#include "llama.h"

using json = common_json;

static std::string slurp(const char* path) {
    std::ifstream in(path, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s MODEL.gguf mode [args]\n", argv[0]); return 2; }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::fprintf(stderr, "cannot load %s\n", argv[1]); return 1; }
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const std::string mode = argv[2];

    if (mode == "eog") {
        const int n = llama_vocab_n_tokens(vocab);
        for (int i = 0; i < n; ++i) {
            if (llama_vocab_is_eog(vocab, i)) std::printf("%d\t%s\n", i, llama_vocab_get_text(vocab, i));
        }
    } else if (mode == "info") {
        std::printf("n_tokens=%d\nbos=%d\neos=%d\neot=%d\npad=%d\nadd_bos=%d\nadd_eos=%d\n",
                    llama_vocab_n_tokens(vocab), llama_vocab_bos(vocab), llama_vocab_eos(vocab),
                    llama_vocab_eot(vocab), llama_vocab_pad(vocab), (int) llama_vocab_get_add_bos(vocab),
                    (int) llama_vocab_get_add_eos(vocab));
        std::printf("fim_pre=%d fim_suf=%d fim_mid=%d fim_pad=%d fim_rep=%d fim_sep=%d\n",
                    llama_vocab_fim_pre(vocab), llama_vocab_fim_suf(vocab), llama_vocab_fim_mid(vocab),
                    llama_vocab_fim_pad(vocab), llama_vocab_fim_rep(vocab), llama_vocab_fim_sep(vocab));
    } else if (mode == "tokenize-file") {
        if (argc < 4) return 2;
        const std::string text = slurp(argv[3]);
        const bool ps = argc > 4 ? std::string(argv[4]) != "0" : true;
        const auto ids = common_tokenize(vocab, text, /*add_special=*/llama_vocab_get_add_bos(vocab), ps);
        std::printf("[");
        for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? ", " : "", ids[i]);
        std::printf("]\n");
    } else if (mode == "batch-hex") {
        // FILE: one record per line, hex-encoded bytes (empty line = empty text). Output: ids separated by spaces, per line.
        if (argc < 4) return 2;
        const bool ps = argc > 4 ? std::string(argv[4]) != "0" : true;
        std::ifstream in(argv[3]);
        std::string line, text, out;
        auto hv = [](char c) { return c <= '9' ? c - '0' : (c | 32) - 'a' + 10; };
        while (std::getline(in, line)) {
            text.clear();
            for (size_t i = 0; i + 1 < line.size(); i += 2) text.push_back((char) (hv(line[i]) * 16 + hv(line[i + 1])));
            const auto ids = common_tokenize(vocab, text, /*add_special=*/false, ps);
            out.clear();
            for (size_t i = 0; i < ids.size(); ++i) { if (i) out += ' '; out += std::to_string(ids[i]); }
            out += '\n';
            std::fwrite(out.data(), 1, out.size(), stdout);
        }
    } else if (mode == "chat-jsonl") {
        // FILE: one conversation (CONV.json format) per line. Output per line: hex of the rendering, or "ERROR".
        if (argc < 4) return 2;
        auto tmpls = common_chat_templates_init(model, "");
        std::ifstream in(argv[3]);
        std::string line;
        while (std::getline(in, line)) {
            try {
                const json conv = json::parse(line);
                common_chat_templates_inputs ci;
                ci.messages = common_chat_msgs_parse_oaicompat(conv.at("messages"));
                if (conv.contains("tools") && conv["tools"].is_array() && !conv["tools"].empty()) {
                    ci.tools = common_chat_tools_parse_oaicompat(conv["tools"]);
                }
                ci.add_generation_prompt = conv.contains("add_generation_prompt") ? conv.at("add_generation_prompt").get<bool>() : true;
                for (const char* k : {"enable_thinking", "reasoning_effort", "preserve_thinking"}) {
                    if (conv.contains(k)) ci.chat_template_kwargs[k] = conv[k].dump();
                }
                const std::string r = common_chat_templates_apply(tmpls.get(), ci).prompt.str();
                static const char* hex = "0123456789abcdef";
                std::string o;
                for (unsigned char c : r) { o += hex[c >> 4]; o += hex[c & 15]; }
                std::printf("%s\n", o.c_str());
            } catch (const std::exception&) {
                std::printf("ERROR\n");
            }
        }
    } else if (mode == "chat") {
        if (argc < 4) return 2;
        try {
            const json conv = json::parse(slurp(argv[3]));
            auto tmpls = common_chat_templates_init(model, "");
            if (!tmpls) { std::printf("ERROR: no template\n"); return 0; }
            common_chat_templates_inputs in;
            in.messages = common_chat_msgs_parse_oaicompat(conv.at("messages"));
            if (conv.contains("tools") && conv["tools"].is_array() && !conv["tools"].empty()) {
                in.tools = common_chat_tools_parse_oaicompat(conv["tools"]);
            }
            in.add_generation_prompt = conv.contains("add_generation_prompt") ? conv.at("add_generation_prompt").get<bool>() : true;
            for (const char* k : {"enable_thinking", "reasoning_effort", "preserve_thinking"}) {
                if (conv.contains(k)) in.chat_template_kwargs[k] = conv[k].dump();
            }
            const auto params = common_chat_templates_apply(tmpls.get(), in);
            const std::string s = params.prompt.str();
            std::fwrite(s.data(), 1, s.size(), stdout);
        } catch (const std::exception& e) {
            std::printf("ERROR: %s\n", e.what());
        }
    } else {
        std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
        return 2;
    }
    llama_model_free(model);
    return 0;
}
