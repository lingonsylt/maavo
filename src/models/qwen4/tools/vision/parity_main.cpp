// maavo-image-parity: prompts with images through the GPU engine and through the CPU reference (task M11.3b). Built only with MAAVO_GPU.
//
//   maavo-image-parity gpu -m MODEL --mmproj MMPROJ -d DIR [options] CASE...     runs every case, writes DIR/<case>.bin
//   maavo-image-parity ref -m MODEL -d DIR [--mtp] [--emulate] [--control] [-t THREADS] CASE...          the same tokens, image rows and positions through the reference; compares
//
// A case is a text file, taken as the raw prompt; a line that ends with a backslash has no newline. A line "@image FILE.ppm" stands for an image with its two marks. A line "@tail N" makes the last N tokens (default 48) go through the
// decode windows of 1, 2, 3, 4, 1, ... tokens instead of the prefill; "@tail image+K" starts the tail K tokens after the end of the last image. "@score N" compares the last N tokens
// (default 160), never one before the end of the last image. Give the two commands the same cases.
//   --cache-profile FILE   expert profile (as the server)     --mtp-list FILE   vocabulary of the draft head; with it, every tail window is followed by a draft of one token
// gpu writes the encoder's rows, so both sides see the same image tokens. ref prints per case, separately for prefill and windows: the mean and largest KL divergence (reference || GPU) in
// nats, the top-1 agreement, and with --mtp how often the first draft is the reference's best token of the draft vocabulary.
//   --emulate   the reference once more with the engine's int8 rounding of the matrix inputs (maavo-ref --emulate-maavo-quant), compared in the same way: how much of the GPU's distance
//               is that rounding                --control   the reference once more with positions that ignore the images: what a mistake there would look like
//   --differences   lists the positions where the best tokens differ
// Logits hide small mistakes in the rotary positions, the keys do not: ref also compares the rotated part of every stored key (attention keys and pooled indexer keys, all layers, with the
// draft block) as the mean and smallest cosine over the rows of the images, of the prefilled text after them and of the windows.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/gguf/gguf.h"
#include "core/image_ids.h"
#include "core/image_span.h"
#include "core/tokenizer/tokenizer.h"
#include "models/qwen4/ref/model.h"
#include "models/qwen4/engine/engine.h"
#include "models/qwen4/engine/vision_gpu.h"
#include "gpu/device.h"
#include "models/qwen4/tools/vision/files.h"

using namespace maavo;

namespace {

constexpr int E = 2048;

struct Args {
    std::string command, model, mmproj, dir, profile, mtp_list;
    std::vector<std::string> cases;
    int threads = 0, mtp_vocab = 32768;
    bool mtp = false, emulate = false, control = false, differences = false;
};

Args parse(int argc, char** argv) {
    Args a;
    if (argc > 1) a.command = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing value of " + k); return argv[++i]; };
        if (k == "-m") a.model = val();
        else if (k == "--mmproj") a.mmproj = val();
        else if (k == "-d") a.dir = val();
        else if (k == "-t") a.threads = std::atoi(val().c_str());
        else if (k == "--cache-profile") a.profile = val();
        else if (k == "--mtp-list") a.mtp_list = val();
        else if (k == "--mtp") a.mtp = true;
        else if (k == "--emulate") a.emulate = true;
        else if (k == "--control") a.control = true;
        else if (k == "--differences") a.differences = true;
        else if (k[0] == '-') throw std::runtime_error("unknown option " + k);
        else a.cases.push_back(k);
    }
    if ((a.command != "gpu" && a.command != "ref") || a.model.empty() || a.dir.empty() || a.cases.empty()) throw std::runtime_error("usage: see the head of src/models/qwen4/tools/vision/parity_main.cpp");
    return a;
}

std::string base_name(const std::string& path) {
    const std::size_t s = path.find_last_of('/') + 1;
    return path.substr(s, path.find_last_of('.') - s);
}

// ---- the file between the two commands: header, tokens, spans, image rows, then per scored position its logits, then the drafts -----------------------------------
struct Record {
    std::int32_t n = 0, tail = 0, score = 0, n_images = 0, n_vocab = 0, n_drafts = 0;   // tail: first position of the windows; score: first compared position
};
template <class T> void put(std::ofstream& f, const T* p, std::size_t n) { f.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(n * sizeof(T))); }
template <class T> void get(std::ifstream& f, T* p, std::size_t n) {
    f.read(reinterpret_cast<char*>(p), static_cast<std::streamsize>(n * sizeof(T)));
    if (!f) throw std::runtime_error("truncated case file");
}

struct Prompt {
    std::vector<std::int32_t> ids;
    std::vector<engine::Engine::ImageInput> images;
    int tail = 0, score = 0;
};

Prompt read_case(const std::string& path, const tok::Tokenizer& tk, const cpu::ref::VisionConfig* vc) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    Prompt p;
    std::string line, text, tail = "48";
    int score = 160;
    auto flush = [&] {
        const auto ids = tk.encode(text, true, false);
        p.ids.insert(p.ids.end(), ids.begin(), ids.end());
        text.clear();
    };
    while (std::getline(f, line)) {
        if (line.rfind("@tail ", 0) == 0) tail = line.substr(6);
        else if (line.rfind("@score ", 0) == 0) score = std::atoi(line.c_str() + 7);
        else if (line.rfind("@image ", 0) == 0) {
            if (!vc) throw std::runtime_error(path + ": an image needs --mmproj");
            const vision_tool::Rgb rgb = vision_tool::read_ppm(line.substr(7));
            auto img = std::make_shared<cpu::ref::PreprocessedImage>(cpu::ref::preprocess_image(*vc, rgb.px.data(), rgb.size, cpu::ref::PixelLimits::product(*vc)));
            text += "<|vision_start|>";
            flush();
            const std::uint64_t h = image_content_hash(img->size.w, img->size.h, img->pixels.data(), img->pixels.size());
            p.images.push_back({img, {static_cast<int>(p.ids.size()), img->grid_w, img->grid_h, h}});
            for (int i = 0; i < img->n_tokens(); ++i) p.ids.push_back(image_token_id(h, i));
            text = "<|vision_end|>";
        } else if (!line.empty() && line.back() == '\\') text.append(line, 0, line.size() - 1);
        else text += line + "\n";
    }
    flush();
    const int n = static_cast<int>(p.ids.size()), end = p.images.empty() ? 0 : p.images.back().span.end();
    p.tail = tail.rfind("image+", 0) == 0 ? end + std::atoi(tail.c_str() + 6) : n - std::atoi(tail.c_str());
    p.score = std::max({n - score, end, 1});
    if (p.tail <= 0 || p.tail >= n || p.tail < end) throw std::runtime_error(path + ": bad @tail");
    return p;
}

void run_gpu(const Args& a, const gguf::GgufFile& f) {
    std::string err;
    const auto tk = tok::Tokenizer::from_gguf(f, err);
    if (!tk) throw std::runtime_error(err);
    engine::EngineOptions o;   // as scripts/serve.sh, with a smaller context (its int8 KV cache is kept)
    o.exec = engine::ExecMode::Window;
    o.experts = engine::ExpertMode::Cache;
    o.persistent_coop = true;
    o.max_ctx = 16384;
    o.kv_int8 = 1;
    o.cache_profile = a.profile;
    o.mmproj = a.mmproj;
    o.prefix_cache_mib = 512;
    if (!a.mtp_list.empty()) { o.mtp = true; o.mtp_vocab = a.mtp_vocab; o.mtp_vocab_list = a.mtp_list; }
    const auto e = engine::Engine::open(f, o, err);
    if (!e) throw std::runtime_error(err);
    const int V = e->n_vocab();
    for (const std::string& c : a.cases) {
        const Prompt p = read_case(c, *tk, e->vision_config());
        const int n = static_cast<int>(p.ids.size());
        e->reset();
        std::ofstream out(a.dir + "/" + base_name(c) + ".bin", std::ios::binary);
        Record r{n, p.tail, p.score, static_cast<std::int32_t>(p.images.size()), V, 0};
        const std::streampos head = out.tellp();
        put(out, &r, 1);
        put(out, p.ids.data(), p.ids.size());
        for (const auto& x : p.images) put(out, &x.span, 1);
        const std::streampos rows_at = out.tellp();
        for (const auto& x : p.images) out.seekp(std::streamoff(x.span.count()) * E * 4, std::ios::cur);   // filled below
        std::vector<std::vector<float>> lg(static_cast<std::size_t>(n - p.score));
        engine::Engine::PrefillLogits want;
        want.lo = std::min(p.score, p.tail);
        want.hi = p.tail;
        want.fn = [&](int pos, const float* l) { if (pos >= p.score) lg[static_cast<std::size_t>(pos - p.score)].assign(l, l + V); };
        if (e->prefill(p.ids.data(), p.tail, nullptr, &want, &p.images) != p.tail) throw std::runtime_error("prefill stopped");
        const engine::Engine::PrefillInfo pi = e->prefill_info();
        std::vector<std::int32_t> drafts;   // pairs (position of the last known token, draft)
        for (int q = p.tail, w = 0; q < n; ++w) {
            const int m = std::min(n - q, w % 4 + 1);
            std::vector<float> l(std::size_t(m) * V);
            std::int32_t am[4];
            e->eval_window(p.ids.data() + q, m, q, am, l.data());
            for (int i = 0; i < m; ++i)
                if (q + i >= p.score) lg[static_cast<std::size_t>(q + i - p.score)].assign(l.begin() + std::ptrdiff_t(i) * V, l.begin() + std::ptrdiff_t(i + 1) * V);
            if (o.mtp) {   // position q + i takes the token there and the hidden state of the position before
                const int hsel[4] = {-1, 0, 1, 2};
                std::int32_t d = -1;
                e->mtp_draft(q, p.ids.data() + q, hsel, m, 1, &d);
                e->mtp_keep_hidden(m - 1);
                drafts.push_back(q + m - 1);
                drafts.push_back(d);
            }
            q += m;
        }
        out.seekp(rows_at);
        if (!p.images.empty()) {   // the engine does not hand its rows out: encode again (M11.2: the encoder repeats its output bit by bit)
            const auto vf = gguf::GgufFile::open(a.mmproj, err);
            const auto v = vf ? engine::VisionGpu::open(*vf, {}, err) : nullptr;
            if (!v) throw std::runtime_error(err);
            int most = 0;
            for (const auto& x : p.images) most = std::max(most, x.span.count());
            gpu::DeviceBuffer mem;
            mem.alloc(v->required_bytes(most));
            for (const auto& x : p.images) put(out, v->encode(*x.image, mem.data(), mem.size()), std::size_t(x.span.count()) * E);
        }
        for (const auto& l : lg) {
            if (l.empty()) throw std::runtime_error("a scored position has no logits");
            put(out, l.data(), l.size());
        }
        put(out, drafts.data(), drafts.size());
        for (const auto& t : e->state_snapshot(true))
            if (t.name == "K" || t.name == "pooled") {
                const std::int32_t hdr[3] = {t.layer, t.name == "K", static_cast<std::int32_t>(t.data.size())};
                put(out, hdr, 3);
                put(out, t.data.data(), t.data.size());
            }
        r.n_drafts = static_cast<std::int32_t>(drafts.size() / 2);
        out.seekp(head);
        put(out, &r, 1);
        out.close();
        if (!out) throw std::runtime_error("write error");
        std::printf("gpu %s: %d tokens, %d image(s) with %d tokens encoded in %.1f ms, windows from position %d, %d positions scored\n", base_name(c).c_str(), n, r.n_images, pi.image_tokens_encoded, pi.encode_ms,
                    p.tail, n - p.score);
    }
}

struct Sum {
    double kl = 0, most = 0;
    int same = 0, n = 0;
    void add(const float* ref, const float* gpu, int V) {   // KL(ref || gpu) in F64
        double mr = ref[0], mg = gpu[0];
        int ar = 0, ag = 0;
        for (int i = 1; i < V; ++i) {
            if (ref[i] > ref[ar]) ar = i;
            if (gpu[i] > gpu[ag]) ag = i;
        }
        mr = ref[ar]; mg = gpu[ag];
        double zr = 0, zg = 0, d = 0;
        for (int i = 0; i < V; ++i) { zr += std::exp(ref[i] - mr); zg += std::exp(gpu[i] - mg); }
        for (int i = 0; i < V; ++i) { const double pr = std::exp(ref[i] - mr) / zr; if (pr > 0) d += pr * ((ref[i] - mr - std::log(zr)) - (gpu[i] - mg - std::log(zg))); }
        kl += d;
        most = std::max(most, d);
        same += ar == ag;
        ++n;
    }
    void print(const char* what) const { if (n) std::printf("  %-9s%4d positions  mean KL %.6f  max KL %.6f  top-1 %d/%d\n", what, n, kl / n, most, same, n); }
};

struct Keys { int layer = 0, attention = 0; std::vector<float> d; };
constexpr int kRot = 64;   // rotated values at the start of every key

// Cosine of the rotated parts of the stored keys, GPU against reference, by where the position (of a pooled key: the last member of its block) lies
void compare_keys(const char* what, const cpu::ref::RefModel& m, const std::vector<Keys>& keys, const std::vector<ImageSpan>& spans, int tail, bool draft_block) {
    const int n_layer = static_cast<int>(m.config().n_layer), end = spans.empty() ? 0 : spans.back().end();
    double sum[2][3] = {}, low[2][3] = {{1, 1, 1}, {1, 1, 1}};
    long n[2][3] = {};
    for (const Keys& k : keys) {
        if ((k.layer == n_layer) != draft_block) continue;
        const cpu::ref::QsaState& st = m.qsa_state(k.layer);
        const std::vector<float>& ref = k.attention ? st.K : st.pooled;
        if (ref.size() != k.d.size()) throw std::runtime_error("the key tables of layer " + std::to_string(k.layer) + " differ in size");
        const std::size_t w = k.attention ? 256 : 128;   // values of one head's key; an attention row has two
        for (std::size_t o = 0; o < ref.size(); o += w) {
            const int rank = static_cast<int>(k.attention ? o / 512 : o / 128 * 4 + 3);
            const bool image = std::any_of(spans.begin(), spans.end(), [&](const ImageSpan& s) { return rank >= s.first && rank < s.end(); });
            if (!image && rank < end) continue;
            double xy = 0, xx = 0, yy = 0;
            for (std::size_t i = o; i < o + kRot; ++i) { xy += double(ref[i]) * k.d[i]; xx += double(ref[i]) * ref[i]; yy += double(k.d[i]) * k.d[i]; }
            const double c = xy / std::sqrt(xx * yy);
            const int g = image ? 0 : rank < tail ? 1 : 2;
            sum[k.attention][g] += c;
            low[k.attention][g] = std::min(low[k.attention][g], c);
            ++n[k.attention][g];
        }
    }
    for (int q = 1; q >= 0; --q) {
        std::printf("  %-9s%s keys, mean / min cosine:", what, q ? "attention" : "pooled");
        const char* where[3] = {"image", "text prefill", "windows"};
        for (int g = 0; g < 3; ++g) if (n[q][g]) std::printf("  %s %.5f / %.5f", where[g], sum[q][g] / n[q][g], low[q][g]);
        std::printf("\n");
    }
}

void run_ref(const Args& a, const gguf::GgufFile& f) {
    std::string err;
    cpu::ref::RefOptions ro;
    ro.n_threads = a.threads;
    const auto m = cpu::ref::RefModel::open(f, ro, err);
    if (!m) throw std::runtime_error(err);
    std::vector<std::int32_t> list;
    if (a.mtp) {
        std::ifstream lf(a.mtp_list, std::ios::binary);
        list.resize(static_cast<std::size_t>(a.mtp_vocab));
        get(lf, list.data(), list.size());
        std::sort(list.begin(), list.end());
    }
    for (const std::string& c : a.cases) {
        std::ifstream in(a.dir + "/" + base_name(c) + ".bin", std::ios::binary);
        if (!in) throw std::runtime_error("no result of the gpu command for " + c);
        Record r;
        get(in, &r, 1);
        std::vector<std::int32_t> ids(static_cast<std::size_t>(r.n)), rank(ids.size());
        get(in, ids.data(), ids.size());
        std::vector<ImageSpan> spans(static_cast<std::size_t>(r.n_images));
        get(in, spans.data(), spans.size());
        std::vector<std::vector<float>> enc;
        std::vector<const float*> rows(ids.size(), nullptr);
        for (const ImageSpan& s : spans) {
            enc.emplace_back(std::size_t(s.count()) * E);
            get(in, enc.back().data(), enc.back().size());
            for (int i = 0; i < s.count(); ++i) rows[static_cast<std::size_t>(s.first + i)] = enc.back().data() + std::size_t(i) * E;
        }
        std::vector<RopePos> rope(ids.size());
        std::vector<std::uint8_t> want(ids.size());
        for (int i = 0; i < r.n; ++i) { rank[i] = i; rope[i] = rope_position(spans, i); want[i] = i >= r.score; }
        cpu::ref::RefInputs ri;
        ri.rows = rows.data();
        ri.rope = rope.data();
        m->reset();
        std::vector<float> lg, h;
        m->eval(ids.data(), rank.data(), r.n, want.data(), &lg, a.mtp ? &h : nullptr, ri);
        Sum pre, win;
        std::vector<float> g(static_cast<std::size_t>(r.n_vocab));
        for (int i = r.score; i < r.n; ++i) {
            get(in, g.data(), g.size());
            const float* l = lg.data() + std::size_t(i - r.score) * r.n_vocab;
            (i < r.tail ? pre : win).add(l, g.data(), r.n_vocab);
            const auto best = [&](const float* x) { return static_cast<int>(std::max_element(x, x + r.n_vocab) - x); };
            if (a.differences && best(l) != best(g.data())) std::printf("  position %d: the reference's best token is %d, the other's %d\n", i, best(l), best(g.data()));
        }
        std::vector<std::int32_t> d(static_cast<std::size_t>(r.n_drafts) * 2);
        get(in, d.data(), d.size());
        std::vector<Keys> keys;
        for (std::int32_t hdr[3]; in.read(reinterpret_cast<char*>(hdr), sizeof hdr);) {
            keys.push_back({hdr[0], hdr[1], std::vector<float>(static_cast<std::size_t>(hdr[2]))});
            get(in, keys.back().d.data(), keys.back().d.size());
        }
        std::printf("ref %s: %d tokens, %d image(s), windows from position %d\n", base_name(c).c_str(), r.n, r.n_images, r.tail);
        pre.print("prefill");
        win.print("windows");
        compare_keys("keys", *m, keys, spans, r.tail, false);
        auto again = [&](const char* what) {   // the reference in another setting, against its own F32 result
            std::vector<float> l;
            m->reset();
            m->eval(ids.data(), rank.data(), r.n, want.data(), &l, nullptr, ri);
            Sum q;
            for (int i = 0; i < r.n - r.score; ++i) q.add(lg.data() + std::size_t(i) * r.n_vocab, l.data() + std::size_t(i) * r.n_vocab, r.n_vocab);
            q.print(what);
        };
        if (a.emulate) {
            cpu::ref::set_act_quant_emulation(2);
            std::vector<Keys> exact;
            for (const Keys& k : keys)
                if (k.layer < static_cast<int>(m->config().n_layer)) exact.push_back({k.layer, k.attention, k.attention ? m->qsa_state(k.layer).K : m->qsa_state(k.layer).pooled});
            again("int8 CPU");
            compare_keys("int8 CPU", *m, exact, spans, r.tail, false);
            cpu::ref::set_act_quant_emulation(0);
        }
        if (a.control && r.n_images) {
            ri.rope = nullptr;
            again("control");
            compare_keys("control", *m, keys, spans, r.tail, false);
            ri.rope = rope.data();
        }
        if (a.mtp && r.n_drafts) {
            std::fill(want.begin(), want.end(), 0);
            for (int k = 0; k < r.n_drafts; ++k) want[d[2 * k]] = 1;
            const std::size_t HD = h.size() / ids.size();
            std::vector<float> prev(h.size(), 0.f), ml;   // position p takes the hidden state of p - 1
            std::copy(h.begin(), h.end() - static_cast<std::ptrdiff_t>(HD), prev.begin() + static_cast<std::ptrdiff_t>(HD));
            m->reset_mtp();
            m->eval_mtp(ids.data(), rank.data(), r.n, prev.data(), want.data(), &ml, nullptr, ri);
            int same = 0;
            for (int k = 0; k < r.n_drafts; ++k) {
                const float* l = ml.data() + std::size_t(k) * r.n_vocab;
                same += *std::max_element(list.begin(), list.end(), [&](int x, int y) { return l[x] < l[y]; }) == d[2 * k + 1];
            }
            std::printf("  %-9s%4d positions  same first draft %d/%d\n", "draft", r.n_drafts, same, r.n_drafts);
            compare_keys("draft", *m, keys, spans, r.tail, true);
            if (a.control && r.n_images) {
                ri.rope = nullptr;
                m->reset_mtp();
                m->eval_mtp(ids.data(), rank.data(), r.n, prev.data(), want.data(), &ml, nullptr, ri);
                compare_keys("control", *m, keys, spans, r.tail, true);
            }
        }
        std::fflush(stdout);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Args a = parse(argc, argv);
        std::string err;
        const auto f = gguf::GgufFile::open(a.model, err);
        if (!f) throw std::runtime_error(err);
        if (a.command == "gpu") run_gpu(a, *f);
        else run_ref(a, *f);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "maavo-image-parity: %s\n", e.what());
        return 1;
    }
}
