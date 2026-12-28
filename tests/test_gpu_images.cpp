// Images in the engine and the backend (M11.3b), with the real model (UD-IQ4_XS, expert cache as in production) and the real vision file. Skips with a reason when one is missing.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "core/image_ids.h"
#include "core/image_span.h"
#include "models/qwen4/ref/model.h"
#include "models/qwen4/ref/vision.h"
#include "models/qwen4/engine/engine.h"
#include "gpu_pool.h"
#include "platform/platform.h"
#include "platform/platform_spill.h"
#include "models/qwen4/server/engine_backend.h"
#include "models/qwen4/chat_format.h"
#include "test_framework.h"

using namespace maavo;
using engine::Engine;

namespace {

using Images = std::vector<Engine::ImageInput>;

std::string find_mmproj(const std::string& model) {
    if (const char* e = std::getenv("MAAVO_MMPROJ")) return e;
    const std::filesystem::path p = std::filesystem::path(model).parent_path().parent_path() / "mmproj-BF16.gguf";
    std::error_code ec;
    return std::filesystem::exists(p, ec) ? p.string() : std::string();
}

// The production configuration with a small context. nullptr: skipped, the reason was printed.
Engine* open_with_images(tok::Tokenizer** tk) {
    const std::string model = gputest::find_iq4xs_model();
    if (model.empty()) { std::printf("SKIPPED: UD-IQ4_XS model missing (set MAAVO_IQ4XS_MODEL)\n"); return nullptr; }
    engine::EngineOptions eo;
    eo.exec = engine::ExecMode::Window;
    eo.experts = engine::ExpertMode::Cache;
    eo.persistent_coop = true;
    eo.verbose = false;
    eo.max_ctx = 8192;
    eo.kv_int8 = 1;
    eo.mtp = true;
    eo.mtp_vocab = 8192;
    eo.mtp_vocab_list = "config/draft_vocab_corpus.i32";
    gputest::draft_head_env(eo, true);
    eo.prefix_cache_mib = 640;
    eo.mmproj = find_mmproj(model);
    if (eo.mmproj.empty()) { std::printf("SKIPPED: mmproj-BF16.gguf missing (set MAAVO_MMPROJ)\n"); return nullptr; }
    std::string err;
    Engine* e = gputest::pool_engine(model, eo, err);
    if (!e) { std::printf("SKIPPED: engine unavailable: %s\n", err.c_str()); return nullptr; }
    static std::unique_ptr<tok::Tokenizer> t;
    if (!t) t = tok::Tokenizer::from_gguf(*gputest::pool_file(model, err), err);
    if (!t) throw mft::CheckFailure(err);
    *tk = t.get();
    return e;
}

// A picture of nx x ny tokens: coloured stripes, different for every seed
server::PromptImage picture(int nx, int ny, unsigned seed) {
    const cpu::ref::VisionConfig& c = qwen4::image_preprocessing();
    const int w = nx * c.align(), h = ny * c.align();
    std::vector<std::uint8_t> px(std::size_t(w) * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int k = 0; k < 3; ++k) px[(std::size_t(y) * w + x) * 3 + k] = ((x / 40 + y / 56 + static_cast<int>(seed)) >> k) & 1 ? 230 : 25;
    auto im = std::make_shared<cpu::ref::PreprocessedImage>(cpu::ref::preprocess_image(c, px.data(), {w, h}, cpu::ref::PixelLimits::product(c)));
    CHECK(im->grid_w == nx && im->grid_h == ny);
    const std::uint64_t hash = image_content_hash(w, h, im->pixels.data(), im->pixels.size());
    return {im, 0, nx, ny, hash};
}

struct Prompt {
    std::vector<std::int32_t> ids;
    std::vector<server::PromptImage> images;
    Images inputs() const {
        Images r;
        for (const auto& i : images) r.push_back({i.image, {i.first, i.nx, i.ny, i.hash}});
        return r;
    }
    std::vector<ImageSpan> spans() const {
        std::vector<ImageSpan> r;
        for (const auto& i : inputs()) r.push_back(i.span);
        return r;
    }
};
void add_text(Prompt& p, const tok::Tokenizer& tk, const std::string& s) {
    const auto t = tk.encode(s, true, false);
    p.ids.insert(p.ids.end(), t.begin(), t.end());
}
void add_image(Prompt& p, const tok::Tokenizer& tk, server::PromptImage im) {
    add_text(p, tk, "<|vision_start|>");
    im.first = static_cast<int>(p.ids.size());
    for (int i = 0; i < im.nx * im.ny; ++i) p.ids.push_back(image_token_id(im.hash, i));
    p.images.push_back(im);
    add_text(p, tk, "<|vision_end|>");
}

std::string filler(int n) {
    std::string s;
    for (int i = 0; i < n; ++i) s += "Rule " + std::to_string(i) + ": the assistant answers briefly and never invents numbers. ";
    return s;
}

bool same_state(const std::vector<Engine::StateTensor>& a, const std::vector<Engine::StateTensor>& b) {
    int d = 0;
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].name != b[i].name || a[i].layer != b[i].layer || a[i].data.size() != b[i].data.size() || std::memcmp(a[i].data.data(), b[i].data.data(), a[i].data.size() * 4) != 0)
            if (d++ < 5) std::printf("state differs: %s layer %d\n", a[i].name.c_str(), a[i].layer);
    return d == 0;
}

template <class F> bool throws(const char* part, F&& f) {
    try { f(); } catch (const std::exception& e) {
        if (std::strstr(e.what(), part)) return true;
        std::printf("another error: %s\n", e.what());
    }
    return false;
}

} // namespace

// A follow-up about an image of the session: the same text as from a fresh session, without encoding again; also after park and after spill, and with and without speculation
MAAVO_TEST(image_session_reuse_exact) {
    tok::Tokenizer* tk = nullptr;
    Engine* e = open_with_images(&tk);
    if (!e) return;
    std::string err, note;
    server::EngineBackendOptions bo;
    bo.ctx = 8192;
    bo.speculative = true;
    bo.spec_adaptive = true;
    bo.prefix_reuse = true;
    auto be = server::EngineBackend::create(*e, *tk, bo, err);
    CHECK(be && be->supports_images());
    bo.speculative = false;
    auto plain = server::EngineBackend::create(*e, *tk, bo, err);
    CHECK(plain != nullptr);
    std::vector<std::int32_t> out;
    auto ask = [&](server::EngineBackend& b, const Prompt& p, int n, bool fresh) {
        if (fresh) e->reset();
        out.clear();
        server::GenOptions go;
        go.max_tokens = n;
        go.images = p.images;
        const server::GenResult r = b.generate(p.ids, go, [&](std::int32_t id) { out.push_back(id); return true; }, nullptr);
        if (r.stop == server::StopReason::Error) std::printf("error: %s\n", r.error.c_str());
        CHECK(r.stop != server::StopReason::Error);
        CHECK(e->sequence_images() == p.spans());
        return r;
    };
    Prompt p1;
    add_text(p1, *tk, "<|im_start|>system\n" + filler(8) + "<|im_end|>\n<|im_start|>user\n");
    add_image(p1, *tk, picture(9, 9, 1));
    add_text(p1, *tk, "Describe the picture.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    ask(*be, p1, 32, true);
    CHECK(e->prefill_info().images_encoded == 1 && e->prefill_info().image_tokens_encoded == 81);
    const auto encoder_scratch = e->prefill_info().scratch_bytes;
    const std::vector<std::int32_t> first = out;
    ask(*plain, p1, 32, true);
    CHECK(out == first);                                  // speculation changes nothing
    CHECK(e->prefill_info().images_encoded == 0);         // its rows are still in host memory

    // With cached rows the same prompt fits the small layout, even with image positions.
    if (!std::getenv("MAAVO_PF_SHORT_LEND")) CHECK(e->prefill_info().scratch_bytes < encoder_scratch);

    Prompt p2 = p1;
    p2.ids.insert(p2.ids.end(), first.begin(), first.end());
    add_text(p2, *tk, "<|im_end|>\n<|im_start|>user\nCompare it with this one:");
    add_image(p2, *tk, picture(12, 7, 5));
    add_text(p2, *tk, "Which picture is wider, and which colours do both have?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    ask(*be, p2, 40, true);
    const std::vector<std::int32_t> want = out;
    ask(*plain, p2, 40, true);
    CHECK(out == want);

    const int image_end = p1.images[0].first + 81;
    ask(*be, p1, 32, true);
    CHECK(out == first);
    server::GenResult r = ask(*be, p2, 40, false);
    std::printf("follow-up: %d of %d tokens reused, image ends at %d\n", r.n_prompt_reused, r.n_prompt, image_end);
    CHECK(r.n_prompt_reused >= image_end && out == want);

    // another image of the same size at the same place: nothing from its first token on may be reused
    Prompt q = p1;
    q.images[0] = picture(9, 9, 2);
    q.images[0].first = p1.images[0].first;
    for (int i = 0; i < 81; ++i) q.ids[static_cast<std::size_t>(q.images[0].first + i)] = image_token_id(q.images[0].hash, i);
    ask(*be, p1, 4, true);
    r = ask(*be, q, 32, false);
    CHECK(r.n_prompt_reused <= q.images[0].first);
    const std::vector<std::int32_t> other = out;
    ask(*be, q, 32, true);
    CHECK(out == other);

    // park and spill, with another session with images in between
    CHECK(e->park_configure(std::size_t(512) << 20, false, err));
    ask(*be, p1, 32, true);
    const auto s1 = e->state_snapshot(true);
    Engine::ParkIo io;
    auto img = e->park(false, 8, io, err);
    CHECK(img != nullptr);
    CHECK(e->sequence_images().empty());
    ask(*be, q, 4, false);
    CHECK(e->unpark(*img, false, io, err));
    img.reset();
    CHECK(e->sequence_images() == p1.spans() && same_state(s1, e->state_snapshot(true)));
    r = ask(*be, p2, 40, false);
    CHECK(r.n_prompt_reused >= image_end && out == want);

    const std::string cache = platform::user_cache_dir(err), dir = cache + "/maavo/park-test", file = dir + "/test-images.park";
    if (cache.empty() || !platform::spill_prepare_dir(dir, note, err)) { std::printf("spill part not run: %s\n", err.c_str()); return; }
    CHECK(e->spill_configure(4, err));
    ask(*be, p1, 32, true);
    Engine::SpillIo so;
    CHECK(e->spill_write(nullptr, file, 7, 3, so, err));
    ask(*be, q, 4, true);
    Engine::ParkedPtr pool_image;
    auto job = e->spill_restore_begin(file, 7, false, err);
    CHECK(job && e->spill_restore_finish(std::move(job), pool_image, so, err));
    CHECK(e->sequence_images() == p1.spans() && same_state(s1, e->state_snapshot(true)));
    r = ask(*be, p2, 40, false);
    CHECK(r.n_prompt_reused >= image_end && out == want);

    // a file of the format before images is refused by its version
    {
        std::FILE* f = std::fopen(file.c_str(), "r+b");
        CHECK(f != nullptr);
        const std::uint32_t old = 2;
        std::fseek(f, 8, SEEK_SET);
        CHECK(std::fwrite(&old, 4, 1, f) == 1);
        std::fclose(f);
        CHECK(!e->spill_restore_begin(file, 7, false, err));
        CHECK(err.find("format version 2") != std::string::npos);
    }
    CHECK(platform::spill_remove(file, err));
    e->reset();
}

// Pieces that end inside an image give the state of one call; cancelling between two images leaves nothing behind
MAAVO_TEST(image_prefill_pieces_and_cancel) {
    tok::Tokenizer* tk = nullptr;
    Engine* e = open_with_images(&tk);
    if (!e) return;
    Prompt p;
    add_text(p, *tk, filler(3));
    add_image(p, *tk, picture(14, 11, 3));
    add_text(p, *tk, filler(2));
    add_image(p, *tk, picture(8, 10, 6));
    add_text(p, *tk, filler(6));
    const Images in = p.inputs();
    const int n = static_cast<int>(p.ids.size());

    int asked = 0;
    e->set_prefill_cancel([&] { return ++asked == 2; });   // asked before the run, then after every image
    CHECK_EQ(e->prefill(p.ids.data(), n, nullptr, nullptr, &in), 0);
    CHECK(e->prefill_info().cancelled && e->prefill_info().images_encoded == 1);
    CHECK(e->n_past() == 0 && e->sequence_images().empty());
    e->set_prefill_cancel(nullptr);

    std::int32_t a = -1, b = -1;
    CHECK_EQ(e->prefill(p.ids.data(), n, &a, nullptr, &in), n);
    CHECK_EQ(e->prefill_info().images_encoded, 1);   // the first one is known
    const auto s = e->state_snapshot(true);
    e->reset();
    int cuts = 0;
    for (int q = 0; q < n;) {
        const int m = e->prefill_piece_len(q, std::min(64, n - q), n - q, 0);
        cuts += !image_token_fits({}, q, p.ids[static_cast<std::size_t>(q)]);
        CHECK_EQ(e->prefill_part(p.ids.data() + q, m, {0, n}, &b, nullptr, &in), m);
        q += m;
    }
    std::printf("%d tokens, %d pieces started inside an image\n", n, cuts);
    CHECK(cuts >= 2);
    CHECK_EQ(a, b);
    CHECK(same_state(s, e->state_snapshot(true)));
    CHECK(e->sequence_images() == p.spans());
    e->reset();
}

MAAVO_TEST(image_refusals) {
    tok::Tokenizer* tk = nullptr;
    Engine* e = open_with_images(&tk);
    if (!e) return;
    Prompt p;
    add_text(p, *tk, "One two three ");
    add_image(p, *tk, picture(8, 8, 4));
    add_text(p, *tk, "four five six seven");
    const int n = static_cast<int>(p.ids.size()), first = p.images[0].first;
    const Images in = p.inputs();
    CHECK(throws("outside the vocabulary", [&] { e->prefill(p.ids.data(), n); }));   // image ids without an image
    std::vector<std::int32_t> bad = p.ids;
    bad[static_cast<std::size_t>(first + 5)] = 11;
    CHECK(throws("is not the image token", [&] { e->prefill(bad.data(), n, nullptr, nullptr, &in); }));
    Images none = in;
    none[0].image = nullptr;
    none[0].span.hash ^= 1;   // no rows are known for it
    CHECK(throws("was not given", [&] { e->prefill(p.ids.data(), n, nullptr, nullptr, &none); }));
    CHECK_EQ(e->n_past(), 0);
    std::int32_t am = -1;
    CHECK_EQ(e->prefill(p.ids.data(), first + 10, nullptr, nullptr, &in), first + 10);   // stops inside the image
    CHECK(throws("before the end of an image", [&] { e->eval_window(&bad[0], 1, first + 10, &am); }));
    Images other = in;
    other[0].span.hash ^= 1;
    CHECK(throws("is not the one", [&] { e->prefill(p.ids.data() + first + 10, 20, nullptr, nullptr, &other); }));
    CHECK_EQ(e->prefill(p.ids.data() + first + 10, n - first - 10, &am, nullptr, &in), n - first - 10);
    std::string err;
    CHECK(!e->save_state("unused", {}, err) && err.find("images") != std::string::npos);
    e->reset();
    CHECK_EQ(e->prefill(p.ids.data(), first), first);   // text runs on after a reset
    e->reset();
}

// The rotated keys of every attention layer and of the draft block, from the prefill and from the decode windows (the image ends inside a block of 4), against the CPU reference.
// A reference that ignores the image positions is the counter-check: its keys must differ clearly.
MAAVO_TEST(image_keys_match_reference) {
    tok::Tokenizer* tk = nullptr;
    Engine* e = open_with_images(&tk);
    if (!e) return;
    Prompt p;
    add_text(p, *tk, "A picture: ");
    add_image(p, *tk, picture(9, 8, 7));
    add_text(p, *tk, "It shows stripes in several colours. " + filler(2));
    const int n = static_cast<int>(p.ids.size()), end = p.images[0].first + 72;
    CHECK((end & 3) != 0);
    const Images in = p.inputs();
    std::string err;
    CHECK_EQ(e->prefill(p.ids.data(), end + 1, nullptr, nullptr, &in), end + 1);
    for (int q = end + 1, w = 0; q < n; ++w) {
        const int m = std::min(n - q, w % 4 + 1), hsel[4] = {-1, 0, 1, 2};
        std::int32_t am[4];
        e->eval_window(p.ids.data() + q, m, q, am);
        e->mtp_draft(q, p.ids.data() + q, hsel, m, 0, nullptr);
        e->mtp_keep_hidden(m - 1);
        q += m;
    }
    const auto state = e->state_snapshot(true);
    const std::string model = gputest::find_iq4xs_model(), mmproj = find_mmproj(model);
    gputest::pool_close();
    gputest::pool_release_store();   // the reference needs the host memory

    const auto vf = gguf::GgufFile::open(mmproj, err);
    const auto enc = vf ? cpu::ref::VisionEncoder::open(*vf, {}, err) : nullptr;
    CHECK(enc != nullptr);
    cpu::ref::ThreadPool pool(8);
    const std::vector<float> rows = enc->encode(pool, *p.images[0].image);
    const auto file = gguf::GgufFile::open(model, err);
    CHECK(file != nullptr);
    const auto ref = cpu::ref::RefModel::open(*file, {}, err);
    CHECK(ref != nullptr);
    const int L = static_cast<int>(ref->config().n_layer);
    std::vector<std::int32_t> rank(p.ids.size());
    std::vector<RopePos> rope(p.ids.size());
    std::vector<const float*> row(p.ids.size(), nullptr);
    const std::vector<ImageSpan> spans = p.spans();
    for (int i = 0; i < n; ++i) {
        rank[i] = i;
        rope[i] = rope_position(spans, i);
        if (i >= spans[0].first && i < end) row[i] = rows.data() + std::size_t(i - spans[0].first) * 2048;
    }
    double mean[2][2] = {};   // [image positions, control][trunk, draft block]
    for (int control = 0; control < 2; ++control) {
        std::vector<float> h, prev;
        const cpu::ref::RefInputs ri{row.data(), control ? nullptr : rope.data()};
        ref->reset();
        ref->reset_mtp();
        ref->eval(p.ids.data(), rank.data(), n, nullptr, nullptr, &h, ri);
        prev.assign(h.size(), 0.0f);
        std::copy(h.begin(), h.end() - 8192, prev.begin() + 8192);
        ref->eval_mtp(p.ids.data(), rank.data(), n, prev.data(), nullptr, nullptr, nullptr, ri);
        double low[2] = {1, 1};
        long cnt[2] = {};
        for (const auto& t : state) {
            const bool k = t.name == "K";
            if (!k && t.name != "pooled") continue;
            const std::vector<float>& r = k ? ref->qsa_state(t.layer).K : ref->qsa_state(t.layer).pooled;
            CHECK_EQ(r.size(), t.data.size());
            const std::size_t w = k ? 256 : 128;
            for (std::size_t o = 0; o < r.size(); o += w) {
                if ((k ? o / 512 : o / 128 * 4 + 3) < static_cast<std::size_t>(spans[0].first) + 8) continue;   // the first tokens have the same positions in both
                double xy = 0, xx = 0, yy = 0;
                for (std::size_t i = o; i < o + 64; ++i) { xy += double(r[i]) * t.data[i]; xx += double(r[i]) * r[i]; yy += double(t.data[i]) * t.data[i]; }
                const int g = t.layer == L;
                const double c = xy / std::sqrt(xx * yy);
                mean[control][g] += c;
                low[g] = std::min(low[g], c);
                ++cnt[g];
            }
        }
        for (int g = 0; g < 2; ++g) {
            mean[control][g] /= static_cast<double>(cnt[g]);
            std::printf("%s, %s: mean cosine %.5f, smallest %.5f, %ld keys\n", control ? "control" : "image positions", g ? "draft block" : "trunk", mean[control][g], low[g], cnt[g]);
        }
    }
    for (int g = 0; g < 2; ++g) CHECK(mean[0][g] > 0.98 && mean[0][g] - mean[1][g] > 0.05);
}
