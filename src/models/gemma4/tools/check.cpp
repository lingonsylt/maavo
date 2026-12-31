// maavo-gemma4-check: compares the parts of the Gemma 4 engine with llama.cpp (docs/RUNBOOK_new_model.md, step 2).
//   maavo-gemma4-check -m MODEL.gguf --batch-hex FILE [--no-parse-special]   one hex-encoded text per line -> its token ids (scripts/tokenizer/run_fuzz.sh)
//   maavo-gemma4-check -m MODEL.gguf --chat-jsonl FILE                       one conversation per line -> hex of the rendered prompt, or ERROR (scripts/tokenizer/run_chat_fuzz.sh)
//   maavo-gemma4-check -m MODEL.gguf --kl-base FILE [--chunks N] [--batch N] [--vram-reserve MiB]
//                                                                            the logits against a file of llama-perplexity --kl-divergence-base (needs the GPU)
//   maavo-gemma4-check -m MODEL.gguf --write-kl-base FILE --text FILE [--ctx N]
//                                                                            the other way round: writes such a file for llama-perplexity --kl-divergence. The markers in the
//                                                                            text become control tokens, which llama-perplexity cannot do: the way to compare on conversations
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "cpu/ref/kld.h"
#include "models/gemma4/chat_format.h"
#include "models/gemma4/engine.h"
#include "models/gemma4/tokenizer.h"
#include "platform/platform.h"

using namespace maavo;

namespace {

int nibble(char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1; }

int batch_hex(const gemma4::Tokenizer& tk, const std::string& path, bool parse_special) {
    std::ifstream in(path);
    if (!in) { std::fprintf(stderr, "cannot read %s\n", path.c_str()); return 1; }
    for (std::string line; std::getline(in, line);) {
        std::string text;
        for (std::size_t i = 0; i + 1 < line.size(); i += 2) {
            const int a = nibble(line[i]), b = nibble(line[i + 1]);
            if (a < 0 || b < 0) { std::fprintf(stderr, "%s is not hex\n", path.c_str()); return 1; }
            text += static_cast<char>(a * 16 + b);
        }
        std::string out;
        for (const std::int32_t id : tk.encode(text, parse_special)) out += (out.empty() ? "" : " ") + std::to_string(id);
        std::puts(out.c_str());
    }
    return 0;
}

int chat_jsonl(const std::string& path) {
    std::ifstream in(path);
    if (!in) { std::fprintf(stderr, "cannot read %s\n", path.c_str()); return 1; }
    for (std::string line; std::getline(in, line);) {
        if (line.empty()) continue;
        tok::ChatRequest req;
        server::RenderedPrompt out;
        std::string error;
        if (!tok::parse_chat_request(line, req, error) || !gemma4::chat_format().render(req, out, error)) {
            std::puts("ERROR");
            std::fprintf(stderr, "ERROR: %s\n", error.c_str());
            continue;
        }
        for (const char c : out.text) std::printf("%02x", static_cast<unsigned char>(c));
        std::puts("");
    }
    return 0;
}

int write_base(const gguf::GgufFile& file, const gemma4::Tokenizer& tk, const std::string& path, const std::string& text_path, int ctx) {
    std::ifstream in(text_path, std::ios::binary);
    if (!in) { std::fprintf(stderr, "cannot read %s\n", text_path.c_str()); return 1; }
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<std::int32_t> tokens = tk.encode(text, true);
    const int chunks = static_cast<int>(tokens.size()) / ctx;
    if (chunks < 1) { std::fprintf(stderr, "the text has %zu tokens, one chunk needs %d\n", tokens.size(), ctx); return 1; }
    std::string error;
    gemma4::EngineOptions eo;
    eo.ctx = ctx;
    const auto engine = gemma4::Engine::open(file, eo, error);
    if (!engine) { std::fprintf(stderr, "engine: %s\n", error.c_str()); return 1; }
    const int n_vocab = engine->config().n_vocab, first = ctx / 2;
    std::ofstream out(path, std::ios::binary);   // the layout is described in cpu/ref/kld.h
    const std::int32_t header[3] = {ctx, n_vocab, chunks};
    out.write("_logits_", 8);
    out.write(reinterpret_cast<const char*>(header), sizeof header);
    out.write(reinterpret_cast<const char*>(tokens.data()), static_cast<std::streamsize>(sizeof(std::int32_t)) * ctx * chunks);
    std::vector<std::uint16_t> row(static_cast<std::size_t>(2 * ((n_vocab + 1) / 2) + 4));
    double nll = 0;
    for (int c = 0; c < chunks; ++c) {
        std::vector<std::int32_t> chunk(tokens.begin() + static_cast<std::ptrdiff_t>(c) * ctx, tokens.begin() + static_cast<std::ptrdiff_t>(c + 1) * ctx);
        chunk[0] = tk.bos_id();
        engine->reset();
        for (int at = 0; at < ctx - 1; at += gemma4::Engine::kBatch) {
            const int n = std::min(gemma4::Engine::kBatch, ctx - 1 - at);
            const float* z = engine->eval(chunk.data() + at, n, at + n > first ? gemma4::Logits::All : gemma4::Logits::None);
            for (int i = std::max(0, first - at); i < n; ++i) {
                nll += cpu::ref::kld_quantise_row(n_vocab, z + static_cast<std::size_t>(i) * n_vocab, row.data(), chunk[static_cast<std::size_t>(at + i + 1)]);
                out.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size() * sizeof(std::uint16_t)));
            }
        }
    }
    if (!out.flush()) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); return 1; }
    std::printf("%d chunks of %d tokens, NLL %.5f\n", chunks, ctx, nll / (static_cast<double>(chunks) * (ctx - 1 - first)));
    return 0;
}

int kl(const gguf::GgufFile& file, const gemma4::Tokenizer& tk, const std::string& path, int chunks, int batch, int reserve) {
    std::string error;
    const auto base = cpu::ref::KldBase::open(path, error);
    if (!base) { std::fprintf(stderr, "%s\n", error.c_str()); return 1; }
    gemma4::EngineOptions eo;
    eo.ctx = base->n_ctx();
    eo.vram_reserve_mib = reserve;
    const auto engine = gemma4::Engine::open(file, eo, error);
    if (!engine) { std::fprintf(stderr, "engine: %s\n", error.c_str()); return 1; }
    const int n_vocab = engine->config().n_vocab;
    if (base->n_vocab() != n_vocab) { std::fprintf(stderr, "the base file has %d tokens in its vocabulary, the model %d\n", base->n_vocab(), n_vocab); return 1; }
    std::printf("experts of %d/%d layers in VRAM, batch %d, context %d\n", engine->expert_layers_in_vram(), engine->config().n_layer, batch, base->n_ctx());
    cpu::ref::KldStats total;
    std::vector<std::uint16_t> rows;
    const std::uint64_t t0 = platform::now_ns();
    const int n_chunks = chunks > 0 ? std::min(chunks, base->n_chunk()) : base->n_chunk();
    for (int c = 0; c < n_chunks; ++c) {
        if (!base->read_chunk(c, rows, error)) { std::fprintf(stderr, "%s\n", error.c_str()); return 1; }
        std::vector<std::int32_t> tokens(base->chunk_tokens(c), base->chunk_tokens(c) + base->n_ctx());
        const std::vector<std::int32_t> targets = tokens;
        tokens[0] = tk.bos_id();   // as llama-perplexity does; the file has the text's own token
        engine->reset();
        cpu::ref::KldStats chunk;
        const int last = base->first() + base->n_scored();
        for (int at = 0; at < last; at += batch) {
            const int n = std::min(batch, last - at);
            const float* z = engine->eval(tokens.data() + at, n, at + n > base->first() ? gemma4::Logits::All : gemma4::Logits::None);
            for (int i = std::max(0, base->first() - at); i < n; ++i) {
                const auto m = cpu::ref::kld_position(n_vocab, z + static_cast<std::size_t>(i) * n_vocab, rows.data() + static_cast<std::size_t>(at + i - base->first()) * base->nv(), targets[static_cast<std::size_t>(at + i + 1)]);
                total.add(m);
                chunk.add(m);
            }
        }
        std::printf("chunk %d: mean KLD %.6f, same top token %.3f%%\n", c + 1, chunk.mean_kld(), 100 * chunk.top1_agreement());
        std::fflush(stdout);
    }
    std::printf("%zu positions: mean KLD %.6f, median %.6f, 99%% %.6f, max %.6f, same top token %.3f%%, NLL %.5f (base %.5f), %.0f s\n", total.count, total.mean_kld(), total.percentile(0.5f),
                total.percentile(0.99f), total.max_kld(), 100 * total.top1_agreement(), total.mean_nll(), total.mean_nll_base(), static_cast<double>(platform::now_ns() - t0) * 1e-9);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string model, hex, chat, base, new_base, text;
    bool parse_special = true, ok = true;
    int ctx = 1024, chunks = 0, batch = gemma4::Engine::kBatch, reserve = 512;
    for (int i = 1; ok && i < argc; ++i) {
        const std::string s = argv[i];
        if (s == "--no-parse-special") { parse_special = false; continue; }
        if (i + 1 >= argc) ok = false;
        else if (s == "-m") model = argv[++i];
        else if (s == "--batch-hex") hex = argv[++i];
        else if (s == "--chat-jsonl") chat = argv[++i];
        else if (s == "--kl-base") base = argv[++i];
        else if (s == "--write-kl-base") new_base = argv[++i];
        else if (s == "--text") text = argv[++i];
        else if (s == "--ctx") ctx = std::atoi(argv[++i]);
        else if (s == "--chunks") chunks = std::atoi(argv[++i]);
        else if (s == "--batch") batch = std::atoi(argv[++i]);
        else if (s == "--vram-reserve") reserve = std::atoi(argv[++i]);
        else ok = false;
    }
    if (!ok || model.empty() || hex.empty() + chat.empty() + base.empty() + new_base.empty() != 3 || new_base.empty() != text.empty() || ctx < 4 || batch < 1 || batch > gemma4::Engine::kBatch) {
        std::fprintf(stderr, "usage: maavo-gemma4-check -m MODEL.gguf (--batch-hex FILE [--no-parse-special] | --chat-jsonl FILE | --kl-base FILE [--chunks N] [--batch 1..%d] [--vram-reserve MiB] | --write-kl-base FILE --text FILE [--ctx N])\n",
                     gemma4::Engine::kBatch);
        return 2;
    }
    if (!chat.empty()) return chat_jsonl(chat);
    std::string error;
    const auto file = gguf::GgufFile::open(model, error);
    if (!file) { std::fprintf(stderr, "cannot open model: %s\n", error.c_str()); return 1; }
    const auto tk = gemma4::Tokenizer::from_gguf(*file, error);
    if (!tk) { std::fprintf(stderr, "tokenizer: %s\n", error.c_str()); return 1; }
    if (!hex.empty()) return batch_hex(*tk, hex, parse_special);
    try {
        if (!new_base.empty()) return write_base(*file, *tk, new_base, text, ctx);
        return kl(*file, *tk, base, chunks, batch, reserve);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
