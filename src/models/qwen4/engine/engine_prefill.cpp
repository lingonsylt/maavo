// The batched prefill, with images.
#include "models/qwen4/engine/engine_impl.h"

namespace maavo::engine {

// ---- batched prefill -----------------------------------------------------------------------------------------------------------------------------
void Engine::Impl::setup_prefill() {
    PrefillBinding b;
    b.cfg = &cfg;
    b.layers = &layers;
    b.head_hc = head_hc;
    b.output = output;
    b.stream = stream;
    b.theta_scale = theta_scale;
    b.max_ctx = opt.max_ctx;
    b.kv_i8 = opt.kv_int8 != 0;
    b.state = &rec;
    const bool checkpoints = opt.prefix_cache_mib > 0 && opt.prefix_interval > 0;
    if (checkpoints) b.image = image_buffer();
    b.tok_embd = tok_embd->data;
    b.embd_row_bytes = embd_row_bytes;
    b.embd_deq = embd_deq;
    b.engram = engram->data;
    b.engram_rows = engram->ne[1];
    b.engram_row_bytes = engram_row_bytes;
    b.engram_type = engram->type_id;
    b.engram_map = engram_map;
    if (mtp.on) {
        b.mtp = true;
        b.mtp_eh = mtp.eh_proj;
        b.mtp_enorm = mtp.enorm;
        b.mtp_hnorm = mtp.hnorm;
        end_hidden = mtp.hprev;
    } else {
        own_hidden.alloc(HD * 4);
        end_hidden = own_hidden.as<float>();
    }
    b.behind = end_hidden;
    if (mode == ExpertMode::Cache) {
        for (std::size_t il = 0; il < cfg.n_layer; ++il) b.stores.push_back({experts[il].at, experts[il].g});
        b.ranges = cache_rng.as<maavo_pk::PCacheRng>();
    }
    pf = std::make_unique<Prefiller>(std::move(b), opt.prefill_chunk, opt.prefill_prof);
    if (checkpoints) pf->set_chunk_hook([this](int pos, bool in_image) { if (in_image || pf_ckpt_due(pos)) ckpt_take(pos, in_image); });
    pf->set_progress([this](int pos) { follow_vram(); if (on_progress) on_progress(pos); });   // between two chunks nothing is in flight
    if (opt.verbose) std::fprintf(stderr, "engine: batched prefill in chunks of up to %d tokens, up to %.0f MiB of scratch memory\n", opt.prefill_chunk, static_cast<double>(pf->memory()) / 1048576.0);
}

bool Engine::prefill_available() const { return impl_->pf != nullptr; }
void Engine::set_prefill_tap(std::function<void(int, int, int, const float*)> f) {
    if (!impl_->pf) throw std::runtime_error("set_prefill_tap: the engine was opened without a prefill scratch");
    impl_->pf->set_tap(std::move(f));
}
const Engine::PrefillInfo& Engine::prefill_info() const { return impl_->pf_info; }

void Engine::debug_limit_prefill_staging(int experts) { if (impl_->pf) impl_->pf->debug_limit_staging(experts); }
void Engine::debug_fail_prefill_feed() { if (impl_->pf) impl_->pf->debug_fail_feed(); }

void Engine::set_prefill_cancel(std::function<bool()> f) {
    if (impl_->pf) impl_->pf->set_cancel(std::move(f));
}
void Engine::set_prefill_progress(std::function<void(int)> f) {
    impl_->on_progress = std::move(f);
}

// ---- images -----------------------------------------------------------------------------------------------------------------------------
// Checks everything an image will need, so that a server that starts can also take one. Uses no device memory.
void Engine::Impl::open_vision() {
    const std::string what = "unavailable: images (" + opt.mmproj + "): ";
    if (opt.exec != ExecMode::Window || !pf) throw std::runtime_error(what + "they need the window exec mode and the batched prefill");
    std::string why;
    vision_file = gguf::GgufFile::open(opt.mmproj, why);
    if (!vision_file) throw std::runtime_error(what + why);
    vision = VisionGpu::open(*vision_file, {}, why);
    if (!vision) throw std::runtime_error(what + why);
    const cpu::ref::VisionConfig& vc = vision->config();
    if (static_cast<std::uint32_t>(vc.n_out) != cfg.n_embd) throw std::runtime_error(what + "the encoder writes rows of " + std::to_string(vc.n_out) + " values, the model reads " + std::to_string(cfg.n_embd));
    const int most = static_cast<int>(cpu::ref::PixelLimits::product(vc).max_pixels / (std::int64_t(vc.align()) * vc.align()));
    const std::size_t need = vision->required_bytes(most), have = pf->memory();
    if (have < need)
        throw std::runtime_error(what + "an image of " + std::to_string(most) + " tokens needs " + std::to_string(need) + " bytes, the memory of the prefill has " + std::to_string(have) + " (--prefill-chunk is too small)");
    if (opt.verbose) std::fprintf(stderr, "engine: images on, up to %d tokens each, encoder in the memory of the prefill (%.0f of %.0f MiB)\n", most, need / 1048576.0, have / 1048576.0);
}

maavo_pk::PImagePos Engine::Impl::image_pos(int first, const char* who) const {
    if (images.empty()) return maavo_pk::kNoImages;
    const int end = images.back().end();
    if (first < end) throw std::runtime_error(std::string(who) + ": position " + std::to_string(first) + " lies before the end of an image (" + std::to_string(end) + "): only the batched prefill evaluates images");
    const RopePos r = rope_position(images, end & ~3);
    return {first - rope_position(images, first).t, end & 3 ? end & ~3 : -1, {r.t, r.h, r.w}};
}

Engine::Impl::ImageRows Engine::Impl::find_image_rows(std::uint64_t hash) {
    const auto it = std::find_if(image_rows.begin(), image_rows.end(), [&](const auto& e) { return e.first == hash; });
    if (it == image_rows.end()) return nullptr;
    std::rotate(it, it + 1, image_rows.end());
    return image_rows.back().second;
}

// The images of the sequence up to position `end`: those already evaluated and the new ones of `in`
std::vector<ImageSpan> Engine::Impl::merge_images(const std::vector<ImageInput>* in, int end) const {
    std::vector<ImageSpan> out = images;
    if (in)
        for (const ImageInput& x : *in) {
            const ImageSpan& s = x.span;
            if (s.first >= end) break;
            if (std::find(out.begin(), out.end(), s) != out.end()) continue;
            if (s.first < n_past) throw std::runtime_error("prefill: the image at position " + std::to_string(s.first) + " is not the one that was evaluated there");
            if (s.nx < 1 || s.ny < 1 || (!out.empty() && s.first < out.back().end())) throw std::runtime_error("prefill: bad image span at position " + std::to_string(s.first));
            out.push_back(s);
        }
    return out;
}

// What the prefill of the positions from `first` on needs: the rows of every image that is not completely evaluated, known ones or from the encoder
PrefillImages Engine::Impl::prefill_images(std::vector<ImageSpan> spans, const std::vector<ImageInput>* in, int first) {
    PrefillImages r;
    r.spans = std::move(spans);
    r.rows.resize(r.spans.size());
    std::vector<std::shared_ptr<const cpu::ref::PreprocessedImage>> todo(r.spans.size());
    bool encode = false;
    for (std::size_t k = 0; k < r.spans.size(); ++k) {
        const ImageSpan& s = r.spans[k];
        if (s.end() <= first || (r.rows[k] = find_image_rows(s.hash))) continue;
        if (in) for (const ImageInput& x : *in) if (x.span == s) todo[k] = x.image;
        if (!vision) throw std::runtime_error("unavailable: prefill: images need a vision file (EngineOptions::mmproj)");
        if (!todo[k]) throw std::runtime_error("prefill: the image at position " + std::to_string(s.first) + " was not given");
        if (todo[k]->grid_w != s.nx || todo[k]->grid_h != s.ny) throw std::runtime_error("prefill: the image at position " + std::to_string(s.first) + " does not have the size of its tokens");
        encode = true;
    }
    if (encode)
        r.encode = [this, todo = std::move(todo)](PrefillImages& r, void* mem, std::size_t bytes) {
            for (std::size_t k = 0; k < todo.size(); ++k) {
                if (!todo[k] || (r.rows[k] = find_image_rows(r.spans[k].hash))) continue;   // the same image twice
                const auto t = std::chrono::steady_clock::now();
                const float* rows = vision->encode(*todo[k], mem, bytes);
                r.rows[k] = std::make_shared<const std::vector<float>>(rows, rows + std::size_t(r.spans[k].count()) * E);
                image_rows.emplace_back(r.spans[k].hash, r.rows[k]);
                std::size_t held = 0;
                for (const auto& e : image_rows) held += e.second->size() * 4;
                while (held > kImageRowBytes) { held -= image_rows.front().second->size() * 4; image_rows.erase(image_rows.begin()); }
                pf_info.encode_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
                ++pf_info.images_encoded;
                pf_info.image_tokens_encoded += r.spans[k].count();
                if (pf->cancelled()) return false;
            }
            return true;
        };
    return r;
}

const cpu::ref::VisionConfig* Engine::vision_config() const { return impl_->vision ? &impl_->vision->config() : nullptr; }
std::vector<ImageSpan> Engine::sequence_images() const { return impl_->images; }

int Engine::prefill(const std::int32_t* tokens, int n, std::int32_t* argmax_last, const PrefillLogits* want, const std::vector<ImageInput>* images) {
    return prefill_part(tokens, n, {impl_->n_past, impl_->n_past + n}, argmax_last, want, images);
}

int Engine::prefill_part(const std::int32_t* tokens, int n, const PrefillRun& run, std::int32_t* argmax_last, const PrefillLogits* want, const std::vector<ImageInput>* images) {
    Impl& I = *impl_;
    const int from = I.n_past;
    if (!I.pf) throw std::runtime_error("prefill: the engine was opened without the batched prefill (EngineOptions::prefill_chunk = 0)");
    I.follow_vram();
    if (I.hook) throw std::runtime_error("unsupported: debug taps need teacher-forced evaluation (--prefill teacher)");
    if (n < 1 || run.pos0 < 0 || run.pos0 > from || from + n > run.end)
        throw std::runtime_error("prefill: the positions [" + std::to_string(from) + ", " + std::to_string(from + n) + ") are no piece of the run [" + std::to_string(run.pos0) + ", " + std::to_string(run.end) + ")");
    if (I.mtp.on && I.mtp.n != from)
        throw std::runtime_error("prefill: the MTP cache (" + std::to_string(I.mtp.n) + " positions) does not match n_past (" + std::to_string(from) + "); the batched prefill fills it contiguously");
    I.pf_cuts = PrefillCuts(run.pos0, I.opt.prefill_chunk);
    I.pf_end = run.end;
    // The attention takes the tokens of a chunk in pairs, from the first one on
    if (((from - (from < I.pf_cuts.next(run.pos0) ? run.pos0 : 0)) & 1) != 0) throw std::runtime_error("prefill: a piece of a run must start an even number of positions behind the start of its chunk");
    I.pf_info = {};
    if (I.pf->cancelled()) {   // later the prefiller asks, between the chunks
        I.pf_info.cancelled = true;
        return 0;
    }
    std::vector<ImageSpan> spans = I.merge_images(images, from + n);
    // The end of a run that is no multiple of 64 is no good place to go on from: the GDN blocks work on groups of 64 positions, and one uninterrupted run would round differently. So the call goes back to
    // the checkpoint at the last multiple of 64 and evaluates the tokens behind it again. Without that checkpoint (no prefix cache, or a small one) it goes on in place and says so.
    std::vector<std::int32_t> longer;
    if (I.tail_dirty()) {
        const int back = from & ~63;
        const std::uint64_t hash = Impl::fnv(I.history.data(), back);
        const auto ck = std::find_if(I.ckpts.begin(), I.ckpts.end(), [&](const Impl::Ckpt& c) { return c.pos == back && c.hash == hash; });
        if (back == 0 || ck != I.ckpts.end()) {
            longer.assign(I.history.begin() + back, I.history.end());
            longer.insert(longer.end(), tokens, tokens + n);
            if (back == 0) I.reset_state();
            else { I.ckpt_load(*ck); I.stand_at(back); }
        } else
            I.pf_info.resume_inexact = true;
    }
    const int start = I.n_past;
    I.tail_pos = -1;
    try { I.kv_ensure(from + n); } catch (const std::runtime_error& e) { throw std::runtime_error("prefill: " + std::string(e.what())); }
    I.note_write(start);
    I.kv_check(start, from + n - start, "prefill");
    PrefillImages pictures;
    if (!spans.empty()) pictures = I.prefill_images(spans, images, start);
    I.settle();
    PrefillCall call;
    call.tokens = longer.empty() ? tokens : longer.data();
    call.n = from + n - start;
    call.pos0 = start;
    call.run_start = std::min(run.pos0, start);
    call.run_end = run.end;
    call.history = &I.history;
    call.want = want;
    call.images = spans.empty() ? nullptr : &pictures;
    I.drop_matrix();   // the run borrows the rows
    I.pf->run(call, I.pf_info);
    I.kvg_poll("prefill");
    const int done = I.pf_info.tokens_done;
    I.pf_info.rerun_tokens = from - start;
    I.pf_info.tokens_done = std::max(0, start + done - from);
    I.n_past += done;
    I.images = std::move(spans);
    trim_images(I.images, I.n_past);
    if (I.mtp.on) I.mtp.n = I.n_past;   // its cache holds every position, and its kept hidden state is the one behind the last
    I.no_window();
    I.prefill_end = done == call.n;
    if (argmax_last && I.prefill_end) {
        if (I.opt.exec == ExecMode::Window) I.head_pass(argmax_last, Impl::kNoLogits);
        else {
            MAAVO_HIP(hipMemcpyAsync(I.H, I.end_hidden, HD * 4, hipMemcpyDeviceToDevice, I.stream));
            I.ops_head(nullptr, argmax_last);
            MAAVO_HIP(hipStreamSynchronize(I.stream));
        }
    }
    // The next turn of a conversation goes on from the end of the run
    if (done > 0 && (I.n_past == run.end ? (I.n_past & 63) == 0 : I.opt.prefix_interval > 0 && I.pf_ckpt_due(I.n_past))) {
        const auto t = std::chrono::steady_clock::now();
        I.ckpt_take(I.n_past);
        I.pf_info.end_ckpt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    }
    if (done > 0 && (I.n_past & 63) != 0) {
        I.tail_pos = I.n_past;
        I.tail_hash = Impl::fnv(I.history.data(), I.n_past);
    }
    return I.pf_info.tokens_done;
}

int Engine::prefill_piece_len(int pos, int n, int rem, int run_pos0) const {
    if (!impl_->pf || n >= rem) return n;
    const int cut = PrefillCuts(run_pos0, impl_->opt.prefill_chunk).next(run_pos0);
    if ((run_pos0 & 1) != 0 && pos + n < cut) return std::min(rem, cut - pos);   // the first chunk pairs its tokens from an odd position on: no piece ends inside it
    const int end = (pos + n) & ~63;
    return end > pos ? end - pos : std::min(rem, (pos & ~63) + 64 - pos);
}

} // namespace maavo::engine
