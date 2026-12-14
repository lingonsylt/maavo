// See tokenizer.h for the provenance and the MIT notice (llama.cpp port).
#include "core/tokenizer/tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "core/tokenizer/unicode.h"

namespace maavo::tok {

namespace {

inline std::uint64_t hash_bytes(const char* p, std::size_t n) {
    std::uint64_t h = 0x9E3779B97F4A7C15ull ^ (n * 0xC2B2AE3D27D4EB4Full);
    while (n >= 8) {
        std::uint64_t v;
        std::memcpy(&v, p, 8);
        h = (h ^ v) * 0xFF51AFD7ED558CCDull;
        h ^= h >> 32;
        p += 8;
        n -= 8;
    }
    if (n) {
        std::uint64_t v = 0;
        std::memcpy(&v, p, n);
        h = (h ^ v) * 0xFF51AFD7ED558CCDull;
        h ^= h >> 32;
    }
    h *= 0xC4CEB9FE1A85EC53ull;
    h ^= h >> 29;
    return h;
}

std::size_t pow2_at_least(std::size_t n) {
    std::size_t p = 16;
    while (p < n) p <<= 1;
    return p;
}

bool is_eog_name(std::string_view t) {
    // llama-vocab.cpp:3313-3340 (names that make a token end-of-generation).
    static const char* const kNames[] = {
        "<|eot_id|>", "<|eot|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<|flush|>",
        "<|calls|>", "<end_of_turn>", "<|endoftext|>", "</s>", "<|eom_id|>", "<EOT>", "_<EOT>",
        "[EOT]", "[EOS]", "<|end_of_text|>", "<end_of_utterance>", "<eos>", "<turn|>",
        "<|tool_response>", "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>",
        "[e~[", "<|content_model_end_sampling|>", "<|ifm|im_end|>",
    };
    for (const char* n : kNames) {
        if (t == n) return true;
    }
    return false;
}

bool is_fim_name(std::string_view t, int which) {
    // llama-vocab.cpp:3152-3260. which: 0 = pad, 1 = rep, 2 = sep (the ones that are EOG).
    static const char* const kPad[] = {"<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"};
    static const char* const kRep[] = {"<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>"};
    static const char* const kSep[] = {"<|file_sep|>", "<|plamo:file_separator|>"};
    auto in = [&](const char* const* l, std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) if (t == l[i]) return true;
        return false;
    };
    if (which == 0) return in(kPad, sizeof(kPad) / sizeof(kPad[0]));
    if (which == 1) return in(kRep, sizeof(kRep) / sizeof(kRep[0]));
    return in(kSep, sizeof(kSep) / sizeof(kSep[0]));
}

} // namespace

struct Tokenizer::Impl {
    // vocabulary
    std::string tok_arena;
    std::vector<std::uint32_t> tok_off;   // n_vocab + 1
    std::vector<std::uint32_t> vtab;      // id + 1, 0 = empty
    std::size_t vmask = 0;
    std::vector<std::uint32_t> attrs;
    // merges (first occurrence of a pair wins, like std::unordered_map::emplace)
    struct Merge {
        std::uint32_t loff, roff;
        std::uint32_t ln, rn;
        std::uint32_t rank;  // line number in tokenizer.ggml.merges
    };
    std::string merge_arena;
    std::vector<Merge> merges;
    std::vector<std::uint32_t> mtab;      // merge index + 1, 0 = empty
    std::size_t mmask = 0;
    // Integer-keyed copy of the merge table, built only when every merge's left, right and joined text is a
    // vocabulary entry and all 256 byte characters are tokens. Then a symbol is always a vocabulary token, a
    // merge lookup is one integer probe, and the result is identical to the string lookup above (the
    // precondition is checked once at load; otherwise bpe_word uses the string path).
    struct PairEntry {
        std::uint64_t key;
        std::uint32_t rank;
        std::int32_t merged;  // -1 = empty slot
    };
    bool fast = false;
    std::int32_t byte_tok[256];
    std::vector<PairEntry> ptab;
    std::size_t pmask = 0;
    // decode cache (llama's cache_token_to_piece with special = true)
    std::string piece_arena;
    std::vector<std::uint32_t> piece_off;  // n_vocab + 1

    std::string_view text(std::int32_t id) const {
        return std::string_view(tok_arena.data() + tok_off[id], tok_off[id + 1] - tok_off[id]);
    }

    std::int32_t find(const char* p, std::size_t n) const {
        std::size_t i = hash_bytes(p, n) & vmask;
        for (;; i = (i + 1) & vmask) {
            const std::uint32_t v = vtab[i];
            if (v == 0) return -1;
            const std::int32_t id = static_cast<std::int32_t>(v - 1);
            const std::uint32_t o = tok_off[id];
            if (tok_off[id + 1] - o == n && std::memcmp(tok_arena.data() + o, p, n) == 0) return id;
        }
    }

    // Rank of the merge (left, right); the two views are adjacent in memory
    // (right.data() == left.data() + ln), as symbols of one word always are.
    int rank(const char* left, std::size_t ln, std::size_t rn) const {
        const std::uint64_t h = hash_bytes(left, ln + rn) + ln * 0x9E3779B97F4A7C15ull;
        std::size_t i = (h ^ (h >> 31)) & mmask;
        for (;; i = (i + 1) & mmask) {
            const std::uint32_t v = mtab[i];
            if (v == 0) return -1;
            const Merge& m = merges[v - 1];
            if (m.ln == ln && m.rn == rn && std::memcmp(merge_arena.data() + m.loff, left, ln) == 0 &&
                std::memcmp(merge_arena.data() + m.roff, left + ln, rn) == 0) {
                return static_cast<int>(m.rank);
            }
        }
    }

    struct Frag {
        std::int32_t token;  // -1 = raw text
        std::size_t off, len;
    };

    struct Sym {
        std::int32_t off, n, prev, next;
        std::int32_t id;  // vocabulary id of the symbol text (fast path only)
    };
    struct Bigram {
        std::int32_t left, right, rank;
        std::uint32_t size;
    };
    struct Scratch {
        std::vector<std::uint32_t> cpts, lengths;
        std::string enc;
        std::vector<Sym> syms;
        std::vector<Bigram> heap;
        std::vector<std::uint8_t> obytes;  // original bytes of the word being encoded
    };

    void encode_raw(std::string_view text, std::vector<std::int32_t>& out, Scratch& s) const;
    void bpe_word(const char* w, std::size_t len, std::vector<std::int32_t>& out, Scratch& s) const;
    void bpe_word_fast(const char* w, std::size_t len, std::vector<std::int32_t>& out, Scratch& s) const;
    const PairEntry* pair(std::int32_t l, std::int32_t r) const {
        const std::uint64_t key = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(l)) << 32) | static_cast<std::uint32_t>(r);
        std::size_t i = static_cast<std::size_t>((key * 0x9E3779B97F4A7C15ull) >> 20) & pmask;
        for (;; i = (i + 1) & pmask) {
            const PairEntry& e = ptab[i];
            if (e.merged < 0) return nullptr;
            if (e.key == key) return &e;
        }
    }
};

Tokenizer::Tokenizer() = default;
Tokenizer::~Tokenizer() = default;

// ---------------------------------------------------------------------------
// create
// ---------------------------------------------------------------------------

std::unique_ptr<Tokenizer> Tokenizer::create(const VocabSource& src, std::string& error) {
    if (src.model != "gpt2") {
        error = "unsupported tokenizer.ggml.model '" + src.model + "' (only gpt2 byte-level BPE is implemented)";
        return nullptr;
    }
    if (src.pre != "qwen4" && src.pre != "qwen35") {
        error = "unsupported tokenizer.ggml.pre '" + src.pre +
                "' (implemented: qwen4, qwen35 = LLAMA_VOCAB_PRE_TYPE_QWEN35)";
        return nullptr;
    }
    if (src.clean_spaces) {
        error = "tokenizer.ggml.clean_spaces = true is not implemented (llama.cpp sets it false for qwen4)";
        return nullptr;
    }
    const std::size_t n = src.tokens.size();
    if (n == 0 || n > 0x7FFFFFFF) {
        error = "tokenizer.ggml.tokens is empty or too large";
        return nullptr;
    }
    if (!src.types.empty() && src.types.size() < n) {
        error = "tokenizer.ggml.token_type has fewer entries than tokens";
        return nullptr;
    }
    auto id_ok = [&](std::int32_t id) { return id == -1 || (id >= 0 && static_cast<std::size_t>(id) < n); };
    if (!id_ok(src.bos_id) || !id_ok(src.eos_id) || !id_ok(src.pad_id)) {
        error = "a special token id is outside the vocabulary";
        return nullptr;
    }
    if ((src.add_bos && src.bos_id < 0) || (src.add_eos && src.eos_id < 0)) {
        error = "add_bos/add_eos is set but the token id is missing";
        return nullptr;
    }

    std::unique_ptr<Tokenizer> t(new Tokenizer());
    t->impl_ = std::make_unique<Impl>();
    Impl& m = *t->impl_;
    t->n_vocab_ = static_cast<std::int32_t>(n);
    t->bos_id_ = src.bos_id;
    t->eos_id_ = src.eos_id;
    t->pad_id_ = src.pad_id;
    t->add_bos_ = src.add_bos;
    t->add_eos_ = src.add_eos;

    // Vocabulary (llama-vocab.cpp:2905-2937): an empty token becomes "[EMPTY_<i>]".
    std::size_t total = 0;
    for (const auto& s : src.tokens) total += s.empty() ? 16 : s.size();
    m.tok_arena.reserve(total);
    m.tok_off.resize(n + 1);
    m.attrs.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        m.tok_off[i] = static_cast<std::uint32_t>(m.tok_arena.size());
        if (src.tokens[i].empty()) {
            m.tok_arena += "[EMPTY_" + std::to_string(i) + "]";
        } else {
            m.tok_arena.append(src.tokens[i]);
        }
        std::uint32_t a = kAttrNormal;
        if (!src.types.empty()) {
            switch (src.types[i]) {
                case 2: a = kAttrUnknown; break;
                case 5: a = kAttrUnused; break;
                case 1: a = kAttrNormal; break;
                case 3: a = kAttrControl; break;
                case 4: a = kAttrUserDefined; break;
                case 6: a = kAttrByte; break;
                default: a = kAttrUndefined; break;
            }
        }
        m.attrs[i] = a;
        if (a & kAttrByte) {
            error = "token " + std::to_string(i) + " has type BYTE; byte tokens are not used by gpt2 BPE vocabularies and are not implemented";
            return nullptr;
        }
    }
    if (m.tok_arena.size() >= 0xFFFFFFF0u) {
        error = "vocabulary text too large";
        return nullptr;
    }
    m.tok_off[n] = static_cast<std::uint32_t>(m.tok_arena.size());
    m.vmask = pow2_at_least(n * 2) - 1;
    m.vtab.assign(m.vmask + 1, 0);
    for (std::size_t i = 0; i < n; ++i) {
        const std::string_view w = m.text(static_cast<std::int32_t>(i));
        if (m.find(w.data(), w.size()) >= 0) {
            error = "duplicate token text at id " + std::to_string(i) + " (llama.cpp aborts on this)";
            return nullptr;
        }
        std::size_t h = hash_bytes(w.data(), w.size()) & m.vmask;
        while (m.vtab[h] != 0) h = (h + 1) & m.vmask;
        m.vtab[h] = static_cast<std::uint32_t>(i + 1);
    }

    // Merges (llama-vocab.cpp:2289-2312): split at the first space after position 0.
    {
        std::size_t mtotal = 0;
        for (const auto& s : src.merges) mtotal += s.size() + 1;
        m.merge_arena.reserve(mtotal);
        m.merges.reserve(src.merges.size());
        m.mmask = pow2_at_least(src.merges.size() * 2 + 16) - 1;
        m.mtab.assign(m.mmask + 1, 0);
        for (std::size_t i = 0; i < src.merges.size(); ++i) {
            const std::string_view w = src.merges[i];
            std::size_t sep = std::string_view::npos;
            if (!w.empty()) sep = w.find(' ', 1);
            const std::string_view left = sep == std::string_view::npos ? std::string_view() : w.substr(0, sep);
            const std::string_view right = sep == std::string_view::npos ? std::string_view() : w.substr(sep + 1);
            // Duplicate pair: the first (lowest) rank is kept, like unordered_map::emplace.
            std::string tmp;
            tmp.reserve(w.size());
            tmp.append(left);
            tmp.append(right);
            if (m.rank(tmp.data(), left.size(), right.size()) >= 0) continue;
            Impl::Merge mg;
            mg.loff = static_cast<std::uint32_t>(m.merge_arena.size());
            m.merge_arena.append(left);
            mg.roff = static_cast<std::uint32_t>(m.merge_arena.size());
            m.merge_arena.append(right);
            mg.ln = static_cast<std::uint32_t>(left.size());
            mg.rn = static_cast<std::uint32_t>(right.size());
            mg.rank = static_cast<std::uint32_t>(i);
            m.merges.push_back(mg);
            const std::uint64_t hh = hash_bytes(tmp.data(), tmp.size()) + left.size() * 0x9E3779B97F4A7C15ull;
            std::size_t h = (hh ^ (hh >> 31)) & m.mmask;
            while (m.mtab[h] != 0) h = (h + 1) & m.mmask;
            m.mtab[h] = static_cast<std::uint32_t>(m.merges.size());
        }
    }
    t->n_merges_ = m.merges.size();

    // Integer pair table (see Impl::fast).
    {
        bool ok = true;
        for (int b = 0; b < 256 && ok; ++b) {
            const ByteChar& bc = byte_to_utf8(static_cast<std::uint8_t>(b));
            m.byte_tok[b] = m.find(bc.bytes, bc.len);
            ok = m.byte_tok[b] >= 0;
        }
        std::vector<Impl::PairEntry> entries;
        entries.reserve(m.merges.size());
        std::string joined;
        for (std::size_t k = 0; k < m.merges.size() && ok; ++k) {
            const Impl::Merge& mg = m.merges[k];
            const char* l = m.merge_arena.data() + mg.loff;
            const char* r = m.merge_arena.data() + mg.roff;
            joined.assign(l, mg.ln);
            joined.append(r, mg.rn);
            const std::int32_t il = m.find(l, mg.ln), ir = m.find(r, mg.rn), im = m.find(joined.data(), joined.size());
            if (il < 0 || ir < 0 || im < 0) { ok = false; break; }
            entries.push_back({(static_cast<std::uint64_t>(static_cast<std::uint32_t>(il)) << 32) | static_cast<std::uint32_t>(ir), mg.rank, im});
        }
        if (ok) {
            m.pmask = pow2_at_least(entries.size() * 2 + 16) - 1;
            m.ptab.assign(m.pmask + 1, Impl::PairEntry{0, 0, -1});
            for (const auto& e : entries) {
                std::size_t i = static_cast<std::size_t>((e.key * 0x9E3779B97F4A7C15ull) >> 20) & m.pmask;
                while (m.ptab[i].merged >= 0) i = (i + 1) & m.pmask;
                m.ptab[i] = e;
            }
            m.fast = true;
        }
    }

    // Token attribute fix-ups (llama-vocab.cpp:3313-3350, 3270-3290).
    for (std::size_t i = 0; i < n; ++i) {
        const std::string_view w = m.text(static_cast<std::int32_t>(i));
        if (is_eog_name(w) && !(m.attrs[i] & kAttrControl)) m.attrs[i] |= kAttrControl;
        if ((m.attrs[i] & kAttrControl) && w.find("unused") != std::string_view::npos) m.attrs[i] |= kAttrUnused;
    }

    // End-of-generation set. The names are llama.cpp's; for the FIM pad/rep/sep slots llama.cpp
    // keeps whichever matching token its unordered_map visits first, here the lowest id.
    {
        std::int32_t fim[3] = {-1, -1, -1};
        std::vector<char> eog(n, 0);
        for (std::size_t i = 0; i < n; ++i) {
            const std::string_view w = m.text(static_cast<std::int32_t>(i));
            for (int k = 0; k < 3; ++k) {
                if (fim[k] < 0 && is_fim_name(w, k)) fim[k] = static_cast<std::int32_t>(i);
            }
            if (is_eog_name(w)) eog[i] = 1;
        }
        for (int k = 0; k < 3; ++k) if (fim[k] >= 0) eog[fim[k]] = 1;
        if (src.eos_id >= 0) eog[src.eos_id] = 1;
        for (std::size_t i = 0; i < n; ++i) if (eog[i]) t->eog_ids_.push_back(static_cast<std::int32_t>(i));
    }

    // Special-token cache (llama-vocab.cpp:3468-3480): sorted by text length, longest first.
    // std::sort is unstable in llama.cpp; ties are broken by id here (no two special
    // tokens of this vocabulary can overlap, so the order cannot change a result).
    for (std::size_t i = 0; i < n; ++i) {
        if (m.attrs[i] & (kAttrControl | kAttrUserDefined | kAttrUnknown)) t->specials_.push_back(static_cast<std::int32_t>(i));
    }
    std::stable_sort(t->specials_.begin(), t->specials_.end(), [&](std::int32_t a, std::int32_t b) {
        return m.text(a).size() > m.text(b).size();
    });

    // Piece cache with special = true (llama_vocab::token_to_piece, BPE branch).
    m.piece_off.resize(n + 1);
    m.piece_arena.reserve(m.tok_arena.size());
    std::vector<std::uint32_t> cp;
    for (std::size_t i = 0; i < n; ++i) {
        m.piece_off[i] = static_cast<std::uint32_t>(m.piece_arena.size());
        const std::uint32_t a = m.attrs[i];
        const std::string_view w = m.text(static_cast<std::int32_t>(i));
        if (a & (kAttrControl | kAttrUnknown | kAttrUserDefined)) {
            m.piece_arena.append(w);
        } else if (a & kAttrNormal) {
            // llama_decode_text
            utf8_to_cpts(w, cp);
            for (const std::uint32_t c : cp) {
                const int b = cpt_to_byte(c);
                if (b >= 0) {
                    m.piece_arena.push_back(static_cast<char>(b));
                } else {
                    std::string u;
                    append_utf8(c, u);
                    m.piece_arena += "[UNK_BYTE_0x";
                    char hex[4];
                    for (const char ch : u) {
                        std::snprintf(hex, sizeof(hex), "%02x", static_cast<unsigned char>(ch));
                        m.piece_arena += hex;
                    }
                    m.piece_arena.append(w);  // llama.cpp appends the whole token text here
                    m.piece_arena += "]";
                }
            }
        }  // UNUSED / UNDEFINED: empty piece
    }
    m.piece_off[n] = static_cast<std::uint32_t>(m.piece_arena.size());
    return t;
}

// ---------------------------------------------------------------------------
// encode
// ---------------------------------------------------------------------------

void Tokenizer::Impl::bpe_word(const char* w, std::size_t len, std::vector<std::int32_t>& out, Scratch& s) const {
    // llm_tokenizer_bpe_session::tokenize, per word (llama-vocab.cpp:764-860).
    s.syms.clear();
    s.heap.clear();
    // ignore_merges: the whole byte-encoded word is a vocabulary entry.
    {
        const std::int32_t id = find(w, len);
        if (id >= 0) {
            out.push_back(id);
            return;
        }
    }
    // Initial symbols: one per (byte-encoded) character.
    static const std::uint8_t kLen[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};
    {
        std::int32_t index = 0;
        std::size_t off = 0;
        while (off < len) {
            std::size_t cl = kLen[static_cast<std::uint8_t>(w[off]) >> 4];
            if (cl > len - off) cl = len - off;
            Sym sym;
            sym.off = static_cast<std::int32_t>(off);
            sym.n = static_cast<std::int32_t>(cl);
            off += cl;
            sym.prev = index - 1;
            sym.next = off == len ? -1 : index + 1;
            sym.id = -1;
            ++index;
            s.syms.push_back(sym);
        }
    }
    auto cmp = [](const Bigram& l, const Bigram& r) {
        return l.rank > r.rank || (l.rank == r.rank && l.left > r.left);
    };
    auto add_bigram = [&](std::int32_t left, std::int32_t right) {
        if (left == -1 || right == -1) return;
        const Sym& a = s.syms[left];
        const Sym& b = s.syms[right];
        const int r = rank(w + a.off, static_cast<std::size_t>(a.n), static_cast<std::size_t>(b.n));
        if (r < 0) return;
        s.heap.push_back(Bigram{left, right, r, static_cast<std::uint32_t>(a.n + b.n)});
        std::push_heap(s.heap.begin(), s.heap.end(), cmp);
    };
    for (std::int32_t i = 1; i < static_cast<std::int32_t>(s.syms.size()); ++i) add_bigram(i - 1, i);

    while (!s.heap.empty()) {
        std::pop_heap(s.heap.begin(), s.heap.end(), cmp);
        const Bigram bg = s.heap.back();
        s.heap.pop_back();
        Sym& l = s.syms[bg.left];
        Sym& r = s.syms[bg.right];
        if (l.n == 0 || r.n == 0 || static_cast<std::uint32_t>(l.n + r.n) != bg.size) continue;
        l.n += r.n;
        r.n = 0;
        l.next = r.next;
        if (r.next >= 0) s.syms[r.next].prev = bg.left;
        add_bigram(l.prev, bg.left);
        add_bigram(bg.left, l.next);
    }

    for (std::size_t i = 0; i < s.syms.size(); ++i) {
        const Sym& sym = s.syms[i];
        if (sym.n == 0) continue;
        const std::int32_t id = find(w + sym.off, static_cast<std::size_t>(sym.n));
        if (id >= 0) {
            out.push_back(id);
        } else {
            // Not a vocabulary entry: llama.cpp emits one token per byte of the symbol text
            // when that single byte is itself a token, and silently drops it otherwise.
            for (std::int32_t k = 0; k < sym.n; ++k) {
                const std::int32_t b = find(w + sym.off + k, 1);
                if (b >= 0) out.push_back(b);
            }
        }
    }
}

void Tokenizer::Impl::bpe_word_fast(const char* w, std::size_t len, std::vector<std::int32_t>& out, Scratch& s) const {
    // Same algorithm as bpe_word with symbols carried as vocabulary ids (see Impl::fast).
    s.syms.clear();
    s.heap.clear();
    {
        const std::int32_t id = find(w, len);
        if (id >= 0) {
            out.push_back(id);
            return;
        }
    }
    const std::size_t nb = s.obytes.size();
    std::int32_t off = 0;
    for (std::size_t i = 0; i < nb; ++i) {
        const std::int32_t id = byte_tok[s.obytes[i]];
        const std::int32_t n = static_cast<std::int32_t>(tok_off[id + 1] - tok_off[id]);
        s.syms.push_back(Sym{off, n, static_cast<std::int32_t>(i) - 1, i + 1 == nb ? -1 : static_cast<std::int32_t>(i) + 1, id});
        off += n;
    }
    auto cmp = [](const Bigram& l, const Bigram& r) {
        return l.rank > r.rank || (l.rank == r.rank && l.left > r.left);
    };
    auto add_bigram = [&](std::int32_t left, std::int32_t right) {
        if (left == -1 || right == -1) return;
        const Sym& a = s.syms[left];
        const Sym& b = s.syms[right];
        const PairEntry* e = pair(a.id, b.id);
        if (!e) return;
        s.heap.push_back(Bigram{left, right, static_cast<std::int32_t>(e->rank), static_cast<std::uint32_t>(a.n + b.n)});
        std::push_heap(s.heap.begin(), s.heap.end(), cmp);
    };
    for (std::int32_t i = 1; i < static_cast<std::int32_t>(nb); ++i) add_bigram(i - 1, i);
    while (!s.heap.empty()) {
        std::pop_heap(s.heap.begin(), s.heap.end(), cmp);
        const Bigram bg = s.heap.back();
        s.heap.pop_back();
        Sym& l = s.syms[bg.left];
        Sym& r = s.syms[bg.right];
        if (l.n == 0 || r.n == 0 || static_cast<std::uint32_t>(l.n + r.n) != bg.size) continue;
        l.id = pair(l.id, r.id)->merged;  // present: the bigram was created from exactly this pair
        l.n += r.n;
        r.n = 0;
        l.next = r.next;
        if (r.next >= 0) s.syms[r.next].prev = bg.left;
        add_bigram(l.prev, bg.left);
        add_bigram(bg.left, l.next);
    }
    for (const Sym& sym : s.syms) {
        if (sym.n > 0) out.push_back(sym.id);
    }
}

void Tokenizer::Impl::encode_raw(std::string_view text, std::vector<std::int32_t>& out, Scratch& s) const {
    utf8_to_cpts(text, s.cpts);
    s.lengths.clear();
    qwen35_split(s.cpts.data(), s.cpts.size(), s.lengths);
    std::size_t p = 0;
    for (const std::uint32_t wl : s.lengths) {
        s.enc.clear();
        s.obytes.clear();
        for (std::size_t k = 0; k < wl; ++k) {
            const std::uint32_t c = s.cpts[p + k];
            char u[4];
            std::size_t un;
            if (c < 0x80) {
                u[0] = static_cast<char>(c);
                un = 1;
            } else if (c <= 0x7FF) {
                u[0] = static_cast<char>(0xC0 | (c >> 6));
                u[1] = static_cast<char>(0x80 | (c & 0x3F));
                un = 2;
            } else if (c <= 0xFFFF) {
                u[0] = static_cast<char>(0xE0 | (c >> 12));
                u[1] = static_cast<char>(0x80 | ((c >> 6) & 0x3F));
                u[2] = static_cast<char>(0x80 | (c & 0x3F));
                un = 3;
            } else {
                u[0] = static_cast<char>(0xF0 | (c >> 18));
                u[1] = static_cast<char>(0x80 | ((c >> 12) & 0x3F));
                u[2] = static_cast<char>(0x80 | ((c >> 6) & 0x3F));
                u[3] = static_cast<char>(0x80 | (c & 0x3F));
                un = 4;
            }
            for (std::size_t q = 0; q < un; ++q) {
                const std::uint8_t b = static_cast<std::uint8_t>(u[q]);
                const ByteChar& bc = byte_to_utf8(b);
                s.enc.push_back(bc.bytes[0]);
                if (bc.len == 2) s.enc.push_back(bc.bytes[1]);
                s.obytes.push_back(b);
            }
        }
        p += wl;
        if (fast) bpe_word_fast(s.enc.data(), s.enc.size(), out, s);
        else bpe_word(s.enc.data(), s.enc.size(), out, s);
    }
}

void Tokenizer::encode(std::string_view text, bool parse_special, bool add_special,
                       std::vector<std::int32_t>& out) const {
    const Impl& m = *impl_;
    if (add_special && add_bos_) out.push_back(bos_id_);

    if (!text.empty()) {
        // tokenizer_st_partition (llama-vocab.cpp:3692): one pass per special token, longest first.
        std::vector<Impl::Frag> frags{{-1, 0, text.size()}};
        std::vector<Impl::Frag> next;
        for (const std::int32_t sid : specials_) {
            const std::uint32_t a = m.attrs[sid];
            if (!parse_special && (a & (kAttrControl | kAttrUnknown))) continue;
            const std::string_view sp = m.text(sid);
            next.clear();
            bool changed = false;
            for (const Impl::Frag& f : frags) {
                if (f.token >= 0) { next.push_back(f); continue; }
                std::size_t base = f.off;
                const std::size_t end = f.off + f.len;
                while (true) {
                    const std::size_t match = text.substr(0, end).find(sp, base);
                    if (match == std::string_view::npos) {
                        if (base < end) next.push_back({-1, base, end - base});
                        break;
                    }
                    changed = true;
                    if (match > base) next.push_back({-1, base, match - base});
                    next.push_back({sid, 0, 0});
                    base = match + sp.size();
                    if (base >= end) break;
                }
            }
            if (changed) frags.swap(next);
        }
        Impl::Scratch scratch;
        out.reserve(out.size() + text.size() / 3 + 8);
        for (const Impl::Frag& f : frags) {
            if (f.token >= 0) {
                out.push_back(f.token);
            } else if (f.len > 0) {
                m.encode_raw(text.substr(f.off, f.len), out, scratch);
            }
        }
    }
    if (add_special && add_eos_) out.push_back(eos_id_);
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, bool parse_special, bool add_special) const {
    std::vector<std::int32_t> out;
    encode(text, parse_special, add_special, out);
    return out;
}

// ---------------------------------------------------------------------------
// decode and queries
// ---------------------------------------------------------------------------

void Tokenizer::append_piece(std::int32_t id, bool special, std::string& out) const {
    if (id < 0 || id >= n_vocab_) return;
    const Impl& m = *impl_;
    if (!special && (m.attrs[id] & (kAttrUnknown | kAttrControl))) return;
    out.append(m.piece_arena.data() + m.piece_off[id], m.piece_off[id + 1] - m.piece_off[id]);
}

std::string Tokenizer::decode(const std::int32_t* ids, std::size_t n, bool special) const {
    std::string out;
    for (std::size_t i = 0; i < n; ++i) append_piece(ids[i], special, out);
    return out;
}

std::string_view Tokenizer::token_text(std::int32_t id) const {
    if (id < 0 || id >= n_vocab_) return {};
    return impl_->text(id);
}

std::uint32_t Tokenizer::attr(std::int32_t id) const {
    if (id < 0 || id >= n_vocab_) return kAttrUndefined;
    return impl_->attrs[id];
}

std::int32_t Tokenizer::find_token(std::string_view text) const { return impl_->find(text.data(), text.size()); }

bool Tokenizer::is_eog(std::int32_t id) const {
    return std::binary_search(eog_ids_.begin(), eog_ids_.end(), id);
}

// ---------------------------------------------------------------------------
// StreamDecoder
// ---------------------------------------------------------------------------

namespace {
// Number of trailing bytes of s that form an incomplete (but so far valid) UTF-8 sequence.
std::size_t incomplete_tail(const std::string& s) {
    const std::size_t n = s.size();
    for (std::size_t k = 1; k <= 3 && k <= n; ++k) {
        const unsigned char b = static_cast<unsigned char>(s[n - k]);
        if ((b & 0xC0) == 0x80) continue;           // continuation byte: look further back
        if (b < 0xC0) return 0;                     // ASCII: complete
        const std::size_t need = b >= 0xF8 ? 0 : b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : 2;
        if (need == 0 || need <= k) return 0;       // invalid lead or already complete
        return k;                                   // the k-1 bytes after it are all continuations
    }
    return 0;
}
} // namespace

std::string StreamDecoder::push(std::int32_t id) {
    tok_->append_piece(id, special_, held_);
    const std::size_t keep = incomplete_tail(held_);
    std::string out = held_.substr(0, held_.size() - keep);
    held_.erase(0, held_.size() - keep);
    return out;
}

std::string StreamDecoder::finish() {
    std::string out;
    out.swap(held_);
    return out;
}

} // namespace maavo::tok
