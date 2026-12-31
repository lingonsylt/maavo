#include "models/gemma4/tokenizer.h"

#include <algorithm>
#include <queue>

#include "core/tokenizer/unicode.h"

namespace maavo::gemma4 {

namespace {

constexpr std::string_view kSpace = "\xE2\x96\x81";   // U+2581
enum TokenType : std::uint8_t { kNormal = 1, kUnknown = 2, kControl = 3, kUserDefined = 4, kUnused = 5, kByte = 6 };   // GGUF tokenizer.ggml.token_type

// Spaces become U+2581, and bytes that are not UTF-8 become U+FFFD: llama.cpp cuts the text into words by code points.
std::string escape(std::string_view s) {
    std::vector<std::uint32_t> cpts;
    tok::utf8_to_cpts(s, cpts);
    std::string out;
    out.reserve(s.size() + s.size() / 4);
    for (const std::uint32_t c : cpts) { if (c == ' ') out += kSpace; else tok::append_utf8(c, out); }
    return out;
}

// Length by the lead byte alone, as llama.cpp cuts the text into its first symbols.
std::size_t lead_length(unsigned char c) {
    static constexpr std::uint8_t len[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};
    return len[c >> 4];
}

} // namespace

std::unique_ptr<Tokenizer> Tokenizer::from_gguf(const gguf::GgufFile& f, std::string& error) {
    auto fail = [&](const std::string& why) { error = why; return std::unique_ptr<Tokenizer>(); };
    const auto model = f.kv_string("tokenizer.ggml.model");
    if (!model || *model != "gemma4") return fail("tokenizer.ggml.model is not gemma4");
    const gguf::Kv *tokens = f.kv("tokenizer.ggml.tokens"), *types = f.kv("tokenizer.ggml.token_type"), *merges = f.kv("tokenizer.ggml.merges");
    if (!tokens || !tokens->is_array() || !tokens->arr.is_string()) return fail("tokenizer.ggml.tokens is missing or not a string array");
    if (!types || !types->is_array() || !types->arr.is_numeric() || types->arr.count != tokens->arr.count) return fail("tokenizer.ggml.token_type is missing or has another length");
    if (!merges || !merges->is_array() || !merges->arr.is_string()) return fail("tokenizer.ggml.merges is missing or not a string array");

    std::unique_ptr<Tokenizer> t(new Tokenizer());
    const std::uint64_t n = tokens->arr.count;
    t->texts_.reserve(n);
    t->types_.reserve(n);
    for (std::uint64_t i = 0; i < n; ++i) {
        t->texts_.emplace_back(tokens->arr.string_at(i));
        t->types_.push_back(static_cast<std::uint8_t>(types->arr.i64_at(i)));
    }
    t->ids_.reserve(n * 2);
    for (std::uint64_t i = 0; i < n; ++i) t->ids_[t->texts_[i]] = static_cast<std::int32_t>(i);   // the last of two equal texts wins, as in llama.cpp
    t->symbol_ids_ = t->ids_;
    for (int b = 0; b < 256; ++b) {
        static const char hex[] = "0123456789ABCDEF";
        const char text[] = {'<', '0', 'x', hex[b >> 4], hex[b & 15], '>', 0};
        t->bytes_[b] = t->find(text);
        if (t->bytes_[b] < 0) return fail(std::string("the vocabulary has no byte token ") + text);
    }
    auto intern = [&](std::string_view s) {
        const auto it = t->symbol_ids_.find(s);
        if (it != t->symbol_ids_.end()) return it->second;
        t->extra_.push_back(std::make_unique<std::string>(s));
        const std::int32_t id = static_cast<std::int32_t>(n + t->extra_.size() - 1);
        t->symbol_ids_.emplace(*t->extra_.back(), id);
        return id;
    };
    t->merges_.reserve(merges->arr.count * 2);
    std::string both;
    for (std::uint64_t i = 0; i < merges->arr.count; ++i) {
        const std::string_view m = merges->arr.string_at(i);
        const std::size_t cut = m.find(' ', 1);
        if (cut == std::string_view::npos) return fail("merge " + std::to_string(i) + " has no separator");
        both.assign(m.substr(0, cut));
        both += m.substr(cut + 1);
        const std::uint64_t key = static_cast<std::uint64_t>(static_cast<std::uint32_t>(intern(m.substr(0, cut)))) << 32 | static_cast<std::uint32_t>(intern(m.substr(cut + 1)));
        t->merges_.emplace(key, Merge{static_cast<std::int32_t>(i), intern(both)});   // the first of two equal merges wins
    }
    for (std::uint64_t i = 0; i < n; ++i) {
        std::uint8_t& type = t->types_[i];
        const std::string& s = t->texts_[i];
        // llama.cpp treats these as end-of-generation and as control tokens whatever the file says (<|tool_response> is user-defined in it).
        if (s == "<eos>" || s == "<turn|>" || s == "<|tool_response>") { type = kControl; t->eog_.push_back(static_cast<std::int32_t>(i)); }
        if (type == kControl || type == kUserDefined || type == kUnknown) t->specials_.push_back({s, static_cast<std::int32_t>(i), type != kUserDefined});
    }
    std::stable_sort(t->specials_.begin(), t->specials_.end(), [](const Special& a, const Special& b) { return a.text.size() > b.text.size(); });
    auto id_kv = [&](const char* key) { const gguf::Kv* kv = f.kv(key); const auto v = kv ? kv->as_i64() : std::nullopt; return v && *v >= 0 && static_cast<std::uint64_t>(*v) < n ? static_cast<std::int32_t>(*v) : -1; };
    t->bos_ = id_kv("tokenizer.ggml.bos_token_id");
    t->eos_ = id_kv("tokenizer.ggml.eos_token_id");
    if (t->bos_ < 0 || t->eos_ < 0) return fail("the file names no usable BOS or EOS token");
    for (const char* key : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"})
        if (const std::int32_t id = id_kv(key); id >= 0 && !t->is_eog(id)) t->eog_.push_back(id);
    return t;
}

bool Tokenizer::is_eog(std::int32_t id) const { return std::find(eog_.begin(), eog_.end(), id) != eog_.end(); }

std::int32_t Tokenizer::find(std::string_view text) const {
    const auto it = ids_.find(text);
    return it == ids_.end() ? -1 : it->second;
}

std::string Tokenizer::piece(std::int32_t id) const {
    if (id < 0 || id >= n_vocab()) return {};
    const std::string& s = texts_[static_cast<std::size_t>(id)];
    switch (types_[static_cast<std::size_t>(id)]) {
        case kByte: return std::string(1, static_cast<char>(std::stoi(s.substr(3, 2), nullptr, 16)));
        case kNormal: {
            std::string out;
            for (std::size_t p = 0; p < s.size();) {
                if (s.compare(p, kSpace.size(), kSpace) == 0) { out += ' '; p += kSpace.size(); }
                else out += s[p++];
            }
            return out;
        }
        case kControl: case kUserDefined: case kUnknown: return s;
        default: return {};
    }
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, bool parse_special) const {
    // Special tokens are cut out one after the other, the longest text first, each from the pieces of plain text that the earlier ones left.
    struct Piece { std::string_view text; std::int32_t id = -1; };
    std::vector<Piece> pieces;
    if (!text.empty()) pieces.push_back({text});
    for (const Special& s : specials_) {
        if (s.control && !parse_special) continue;
        if (text.find(s.text) == std::string_view::npos) continue;
        std::vector<Piece> next;
        for (const Piece& p : pieces) {
            if (p.id >= 0) { next.push_back(p); continue; }
            std::string_view rest = p.text;
            for (std::size_t at; (at = rest.find(s.text)) != std::string_view::npos; rest.remove_prefix(at + s.text.size())) {
                if (at) next.push_back({rest.substr(0, at)});
                next.push_back({rest.substr(at, s.text.size()), s.id});
            }
            if (!rest.empty()) next.push_back({rest});
        }
        pieces = std::move(next);
    }
    std::vector<std::int32_t> out;
    for (const Piece& p : pieces) {
        if (p.id >= 0) out.push_back(p.id);
        else encode_text(p.text, out);
    }
    return out;
}

void Tokenizer::encode_text(std::string_view raw, std::vector<std::int32_t>& out) const {
    // Runs of newlines are words of their own; merges never cross them.
    const std::string text = escape(raw);
    for (std::size_t b = 0; b < text.size();) {
        const bool newline = text[b] == '\n';
        std::size_t e = b;
        while (e < text.size() && (text[e] == '\n') == newline) ++e;
        const std::string_view word = std::string_view(text).substr(b, e - b);
        const std::int32_t whole = newline ? find(word) : -1;
        if (whole >= 0) out.push_back(whole);
        else encode_word(word, out);
        b = e;
    }
}

void Tokenizer::encode_word(std::string_view word, std::vector<std::int32_t>& out) const {
    struct Node { std::uint32_t begin = 0, size = 0; std::int32_t sym = -1, prev = -1, next = -1; };
    struct Pair { std::int32_t rank, left, right; std::uint32_t size; std::int32_t merged; };
    auto later = [](const Pair& a, const Pair& b) { return a.rank != b.rank ? a.rank > b.rank : a.left > b.left; };
    std::vector<Node> nodes;
    nodes.reserve(word.size());
    for (std::size_t p = 0; p < word.size();) {
        const std::size_t n = std::min(word.size() - p, lead_length(static_cast<unsigned char>(word[p])));
        const std::int32_t i = static_cast<std::int32_t>(nodes.size());
        nodes.push_back({static_cast<std::uint32_t>(p), static_cast<std::uint32_t>(n), symbol(word.substr(p, n)), i - 1, i + 1});
        p += n;
    }
    nodes.back().next = -1;
    std::priority_queue<Pair, std::vector<Pair>, decltype(later)> queue(later);
    auto offer = [&](std::int32_t l, std::int32_t r) {
        if (l < 0 || r < 0) return;
        const Node &a = nodes[static_cast<std::size_t>(l)], &b = nodes[static_cast<std::size_t>(r)];
        if (a.sym < 0 || b.sym < 0) return;
        const auto it = merges_.find(static_cast<std::uint64_t>(static_cast<std::uint32_t>(a.sym)) << 32 | static_cast<std::uint32_t>(b.sym));
        if (it != merges_.end()) queue.push({it->second.rank, l, r, a.size + b.size, it->second.merged});
    };
    for (std::size_t i = 1; i < nodes.size(); ++i) offer(static_cast<std::int32_t>(i - 1), static_cast<std::int32_t>(i));
    while (!queue.empty()) {
        const Pair p = queue.top();
        queue.pop();
        Node &a = nodes[static_cast<std::size_t>(p.left)], &b = nodes[static_cast<std::size_t>(p.right)];
        if (!a.size || !b.size || a.size + b.size != p.size) continue;   // one side was merged since
        a.size = p.size;
        a.sym = p.merged;
        a.next = b.next;
        b.size = 0;
        if (b.next >= 0) nodes[static_cast<std::size_t>(b.next)].prev = p.left;
        offer(a.prev, p.left);
        offer(p.left, a.next);
    }
    for (std::int32_t i = 0; i >= 0; i = nodes[static_cast<std::size_t>(i)].next) {
        const Node& a = nodes[static_cast<std::size_t>(i)];
        if (a.sym >= 0 && a.sym < n_vocab()) out.push_back(a.sym);
        else for (char c : word.substr(a.begin, a.size)) out.push_back(bytes_[static_cast<unsigned char>(c)]);
    }
}

} // namespace maavo::gemma4
