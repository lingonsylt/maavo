// maavo-tokenize: encode or decode text with the engine's tokenizer, with options
// and output formats close to llama.cpp's llama-tokenize so the two can be diffed.
//
//   maavo-tokenize -m MODEL.gguf (-p TEXT | -f FILE | -bf FILE | --stdin) [options]
//   maavo-tokenize -m MODEL.gguf --decode (IDS_FILE | -)        ids -> raw text bytes
//   maavo-tokenize -m MODEL.gguf --chat CONV.json [options]     render the chat template, then tokenize
//
// Options (llama-tokenize compatible unless marked *):
//   --ids               print "[1, 2, 3]" instead of one "%6d -> 'piece'" line per token
//   --no-bos            do not add BOS (the Qwen4 vocab adds none anyway)
//   --no-parse-special  tokenize special-token texts as plain text
//   --show-count        print "Total number of tokens: N"
//   -e / --escape, --no-escape   process \n \r \t \' \" \\ \xNN in -p/-f/--stdin text (default: on, like llama-tokenize)
//   *--decode FILE|-    read ids ("[1, 2]" or any mix of space/comma/newline separated integers), write the decoded bytes
//   *--no-special-output   with --decode: hide control tokens (llama_token_to_piece special=false)
//   *--chat-jsonl FILE  one conversation (the --chat JSON format) per line; prints the hex of each rendering, or ERROR
//   *--time             encode speed to stderr
//   *--batch-hex FILE   one record per line, hex-encoded bytes; prints the ids of each record separated by spaces
//                       (honours --no-parse-special); used for large differential tests against llama.cpp
//   *--chat FILE        render the chat template of a conversation JSON file (see chat_template.h); with --ids/default
//                       output the rendered text is tokenized (parse_special on), with --text it is printed instead
//   *--text             with --chat: print the rendered prompt only
//   *--add-generation-prompt=0|1, *--enable-thinking=true|false|none, *--reasoning-effort=xhigh|high|low|off
//                       override the corresponding fields of the --chat file
// Exit status: 0 ok, 1 error, 2 usage.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "core/gguf/gguf.h"
#include "models/qwen4/chat_template.h"
#include "core/tokenizer/tokenizer.h"

using namespace maavo;

namespace {

// llama.cpp common.cpp string_process_escapes.
void process_escapes(std::string& input) {
    std::size_t input_len = input.length();
    std::size_t output_idx = 0;
    for (std::size_t input_idx = 0; input_idx < input_len; ++input_idx) {
        if (input[input_idx] == '\\' && input_idx + 1 < input_len) {
            switch (input[++input_idx]) {
                case 'n': input[output_idx++] = '\n'; break;
                case 'r': input[output_idx++] = '\r'; break;
                case 't': input[output_idx++] = '\t'; break;
                case '\'': input[output_idx++] = '\''; break;
                case '\"': input[output_idx++] = '\"'; break;
                case '\\': input[output_idx++] = '\\'; break;
                case 'x':
                    if (input_idx + 2 < input_len) {
                        const char x[3] = {input[input_idx + 1], input[input_idx + 2], 0};
                        char* err_p = nullptr;
                        const long val = std::strtol(x, &err_p, 16);
                        if (err_p == x + 2) {
                            input_idx += 2;
                            input[output_idx++] = char(val);
                            break;
                        }
                    }
                    [[fallthrough]];
                default:
                    input[output_idx++] = '\\';
                    input[output_idx++] = input[input_idx];
                    break;
            }
        } else {
            input[output_idx++] = input[input_idx];
        }
    }
    input.resize(output_idx);
}

bool read_all(const std::string& path, std::string& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

bool parse_ids(const std::string& s, std::vector<std::int32_t>& ids, std::string& err) {
    std::size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (c == '-' || (c >= '0' && c <= '9')) {
            char* end = nullptr;
            const long v = std::strtol(s.c_str() + i, &end, 10);
            if (end == s.c_str() + i) { err = "bad number"; return false; }
            ids.push_back(static_cast<std::int32_t>(v));
            i = static_cast<std::size_t>(end - s.c_str());
        } else if (c == ' ' || c == ',' || c == '\n' || c == '\r' || c == '\t' || c == '[' || c == ']') {
            ++i;
        } else {
            err = std::string("unexpected character '") + c + "' in id list";
            return false;
        }
    }
    return true;
}

void usage() {
    std::fprintf(stderr,
        "usage: maavo-tokenize -m MODEL.gguf (-p TEXT | -f FILE | -bf FILE | --stdin | --decode FILE|- | --chat FILE.json)\n"
        "       [--ids] [--no-bos] [--no-parse-special] [--show-count] [--no-escape] [--time]\n"
        "       [--no-special-output] [--text] [--add-generation-prompt=0|1]\n"
        "       [--enable-thinking=true|false|none] [--reasoning-effort=xhigh|high|low|off]\n");
}

} // namespace

int main(int argc, char** argv) {
    std::string chat_jsonl, batch_hex, model, prompt, file, binfile, decode_src, chat_file, effort_arg, think_arg, agp_arg;
    bool have_p = false, use_stdin = false, ids_only = false, no_bos = false, parse_special = true;
    bool show_count = false, escape = true, timing = false, special_out = true, text_only = false, decode = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](std::string& dst) {
            if (i + 1 >= argc) { usage(); std::exit(2); }
            dst = argv[++i];
        };
        auto eq = [&](const char* p, std::string& dst) {
            const std::size_t n = std::strlen(p);
            if (a.compare(0, n, p) == 0) { dst = a.substr(n); return true; }
            return false;
        };
        if (a == "-m" || a == "--model") next(model);
        else if (a == "-p" || a == "--prompt") { next(prompt); have_p = true; }
        else if (a == "-f" || a == "--file") next(file);
        else if (a == "-bf" || a == "--binary-file") next(binfile);
        else if (a == "--stdin") use_stdin = true;
        else if (a == "--ids") ids_only = true;
        else if (a == "--no-bos") no_bos = true;
        else if (a == "--no-parse-special") parse_special = false;
        else if (a == "--show-count") show_count = true;
        else if (a == "-e" || a == "--escape") escape = true;
        else if (a == "--no-escape") escape = false;
        else if (a == "--time") timing = true;
        else if (a == "--decode") { next(decode_src); decode = true; }
        else if (a == "--no-special-output") special_out = false;
        else if (a == "--batch-hex") next(batch_hex);
        else if (a == "--chat-jsonl") next(chat_jsonl);
        else if (a == "--chat") next(chat_file);
        else if (a == "--text") text_only = true;
        else if (eq("--add-generation-prompt=", agp_arg) || eq("--enable-thinking=", think_arg) ||
                 eq("--reasoning-effort=", effort_arg)) {}
        else { std::fprintf(stderr, "unknown argument '%s'\n", a.c_str()); usage(); return 2; }
    }
    if (model.empty()) { usage(); return 2; }
    const int sources = int(!chat_jsonl.empty()) + int(!batch_hex.empty()) + int(have_p) + int(!file.empty()) + int(!binfile.empty()) + int(use_stdin) +
                        int(decode) + int(!chat_file.empty());
    if (sources == 0) { std::fprintf(stderr, "error: must specify one of: --stdin, --file, --prompt, --decode, --chat\n"); return 1; }

    std::string err;
    auto gf = gguf::GgufFile::open(model, err);
    if (!gf) { std::fprintf(stderr, "error: cannot open '%s': %s\n", model.c_str(), err.c_str()); return 1; }
    auto tk = tok::Tokenizer::from_gguf(*gf, err);
    if (!tk) { std::fprintf(stderr, "error: tokenizer: %s\n", err.c_str()); return 1; }

    if (!chat_jsonl.empty()) {
        std::ifstream in(chat_jsonl);
        if (!in) { std::fprintf(stderr, "error: could not open file '%s' for reading\n", chat_jsonl.c_str()); return 1; }
        static const char* hex = "0123456789abcdef";
        std::string line;
        while (std::getline(in, line)) {
            tok::ChatRequest req;
            std::string rendered, e2;
            if (!tok::parse_chat_request(line, req, e2) || !qwen4::render_chat(req, rendered, e2)) {
                std::fputs("ERROR\n", stdout);
                continue;
            }
            std::string o;
            for (const unsigned char c : rendered) { o += hex[c >> 4]; o += hex[c & 15]; }
            std::printf("%s\n", o.c_str());
        }
        return 0;
    }

    if (!batch_hex.empty()) {
        std::ifstream in(batch_hex);
        if (!in) { std::fprintf(stderr, "error: could not open file '%s' for reading\n", batch_hex.c_str()); return 1; }
        auto hv = [](char c) { return c <= '9' ? c - '0' : (c | 32) - 'a' + 10; };
        std::string line, rec, out;
        std::vector<std::int32_t> v;
        while (std::getline(in, line)) {
            rec.clear();
            for (std::size_t i = 0; i + 1 < line.size(); i += 2) rec.push_back(static_cast<char>(hv(line[i]) * 16 + hv(line[i + 1])));
            v.clear();
            tk->encode(rec, parse_special, false, v);
            out.clear();
            for (std::size_t i = 0; i < v.size(); ++i) { if (i) out += ' '; out += std::to_string(v[i]); }
            out += '\n';
            std::fwrite(out.data(), 1, out.size(), stdout);
        }
        return 0;
    }

    if (decode) {
        std::string src;
        if (decode_src == "-") {
            src.assign(std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>());
        } else if (!read_all(decode_src, src)) {
            std::fprintf(stderr, "error: could not open file '%s' for reading\n", decode_src.c_str());
            return 1;
        }
        std::vector<std::int32_t> ids;
        if (!parse_ids(src, ids, err)) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
        const std::string out = tk->decode(ids, special_out);
        std::fwrite(out.data(), 1, out.size(), stdout);
        return 0;
    }

    std::string text;
    bool parse_special_for_encode = parse_special;
    if (!chat_file.empty()) {
        std::string json;
        if (!read_all(chat_file, json)) {
            std::fprintf(stderr, "error: could not open file '%s' for reading\n", chat_file.c_str());
            return 1;
        }
        tok::ChatRequest req;
        if (!tok::parse_chat_request(json, req, err)) {
            std::fprintf(stderr, "error: chat file: %s\n", err.c_str());
            return 1;
        }
        if (!agp_arg.empty()) req.add_generation_prompt = agp_arg != "0";
        if (!think_arg.empty()) {
            if (think_arg == "none") req.enable_thinking = tok::Tri::None;
            else if (think_arg == "true") req.enable_thinking = tok::Tri::True;
            else if (think_arg == "false") req.enable_thinking = tok::Tri::False;
            else { std::fprintf(stderr, "error: --enable-thinking expects true, false or none\n"); return 2; }
        }
        if (!effort_arg.empty()) {
            req.reasoning_effort = effort_arg == "none" ? "" : effort_arg;
            req.has_reasoning_effort = effort_arg != "none";
        }
        if (!qwen4::render_chat(req, text, err)) {
            std::fprintf(stderr, "error: render: %s\n", err.c_str());
            return 1;
        }
        if (text_only) {
            std::fwrite(text.data(), 1, text.size(), stdout);
            return 0;
        }
        parse_special_for_encode = true;
    } else if (!file.empty() || !binfile.empty()) {
        const std::string& f = file.empty() ? binfile : file;
        if (!read_all(f, text)) {
            std::fprintf(stderr, "error: could not open file '%s' for reading\n", f.c_str());
            return 1;
        }
        if (escape && !file.empty()) process_escapes(text);
    } else if (use_stdin) {
        text.assign(std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>());
        if (escape) process_escapes(text);
    } else {
        text = prompt;
        if (escape) process_escapes(text);
    }

    const bool add_special = tk->add_bos() && !no_bos;
    std::vector<std::int32_t> ids;
    const auto t0 = std::chrono::steady_clock::now();
    tk->encode(text, parse_special_for_encode, add_special, ids);
    const auto t1 = std::chrono::steady_clock::now();
    if (timing) {
        const double s = std::chrono::duration<double>(t1 - t0).count();
        std::fprintf(stderr, "encode: %zu bytes -> %zu tokens in %.6f s (%.2f MB/s, %.0f tokens/s)\n",
                     text.size(), ids.size(), s, s > 0 ? text.size() / s / 1e6 : 0.0, s > 0 ? ids.size() / s : 0.0);
    }

    std::string out;
    if (ids_only) {
        out += "[";
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (i) out += ", ";
            out += std::to_string(ids[i]);
        }
        out += "]\n";
    } else {
        char buf[32];
        std::string piece;
        for (const std::int32_t id : ids) {
            std::snprintf(buf, sizeof(buf), "%6d -> '", id);
            out += buf;
            piece.clear();
            tk->append_piece(id, true, piece);
            // llama-tokenize prints pieces with printf("%s"): a piece ends at its first NUL byte.
            out.append(piece.c_str());
            out += "'\n";
        }
    }
    if (show_count) out += "Total number of tokens: " + std::to_string(ids.size()) + "\n";
    std::fwrite(out.data(), 1, out.size(), stdout);
    return 0;
}
