// M11.3b: runs the cases of maavo-image-parity through llama.cpp (libllama and libmtmd, MIT, public API only, CPU) and writes files that `maavo-image-parity ref` reads in place of the
// engine's: the token ids, the image tokens of llama.cpp's encoder, the logits of the scored positions, and the rotated keys of every QSA layer (evaluation callback).
//
//   image_logits MODEL MMPROJ OUT_DIR THREADS CASE...
//
// The micro-batch holds a whole image (n_ubatch 2048): with a smaller one llama.cpp looks the n-gram predecessors of later parts up by position (docs/spec/qwen4exp_vision.md section 7.4).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

struct record { int32_t n = 0, tail = 0, score = 0, n_images = 0, n_vocab = 0, n_drafts = 0; };   // as in src/models/qwen4/tools/vision/parity_main.cpp
struct span { int32_t first, nx, ny, pad; uint64_t hash; };

// Rotated keys by layer, in the order of the ranks: [0] pooled keys (128 values), [1] attention keys (2 heads of 256)
using key_map = std::map<int, std::vector<float>>;

static bool take_keys(ggml_tensor * t, bool ask, void * user) {
    int il = -1, len = 0;
    // whole names only: ggml calls the keys before their rotation "Kcur-3 (reshaped)"
    const bool attention = sscanf(t->name, "Kcur-%d%n", &il, &len) == 1 && !t->name[len] && t->ne[0] == 256 && t->ne[1] == 2;
    if (!attention && (sscanf(t->name, "indexer_k-%d%n", &il, &len) != 1 || t->name[len])) return !ask;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) throw std::runtime_error("unexpected key tensor");
    std::vector<float> & v = ((key_map *) user)[attention][il];
    const size_t at = attention ? v.size() : 0;   // the pooled keys come as the whole table every time
    v.resize(at + (size_t) ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data() + at, 0, ggml_nbytes(t));
    return true;
}

static mtmd::bitmap_ptr read_ppm(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    std::string magic;
    int w = 0, h = 0, maxv = 0;
    f >> magic >> w >> h >> maxv;
    f.get();
    if (!f || magic != "P6" || w <= 0 || h <= 0 || maxv != 255) throw std::runtime_error("bad PPM " + path);
    std::vector<unsigned char> rgb((size_t) w * h * 3);
    f.read((char *) rgb.data(), (std::streamsize) rgb.size());
    if ((size_t) f.gcount() != rgb.size()) throw std::runtime_error("truncated PPM " + path);
    return mtmd::bitmap_ptr(mtmd_bitmap_init(w, h, rgb.data()));
}

static void run_case(const std::string & path, const std::string & dir, llama_context * lctx, mtmd_context * mctx, int n_embd, int n_vocab, key_map * keys) {
    keys[0].clear();
    keys[1].clear();
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::string line, text;
    int score = 160;
    std::vector<mtmd::bitmap_ptr> images;
    while (std::getline(f, line)) {
        if (line.rfind("@tail ", 0) == 0) continue;
        if (line.rfind("@score ", 0) == 0) { score = atoi(line.c_str() + 7); continue; }
        if (line.rfind("@image ", 0) == 0) { images.push_back(read_ppm(line.substr(7))); text += mtmd_get_marker(mctx); continue; }
        if (!line.empty() && line.back() == '\\') text.append(line, 0, line.size() - 1);
        else text += line + "\n";
    }
    std::vector<const mtmd_bitmap *> bm;
    for (const auto & b : images) bm.push_back(b.get());
    mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
    const mtmd_input_text in = { text.c_str(), text.size(), /* add_special */ false, /* parse_special */ true };
    if (mtmd_tokenize(mctx, chunks.get(), &in, bm.data(), bm.size()) != 0) throw std::runtime_error("mtmd_tokenize failed");

    record r;
    std::vector<int32_t> ids;
    std::vector<span> spans;
    std::vector<float> rows;
    size_t n = 0;
    int end = 0;
    for (size_t c = 0; c < mtmd_input_chunks_size(chunks.get()); c++) {
        const mtmd_input_chunk * k = mtmd_input_chunks_get(chunks.get(), c);
        n += mtmd_input_chunk_get_n_tokens(k);
        if (mtmd_input_chunk_get_type(k) != MTMD_INPUT_CHUNK_TYPE_TEXT) end = (int) n;
    }
    r.n = (int32_t) n;
    r.score = std::max({ r.n - score, end, 1 });
    r.tail = r.n;
    r.n_vocab = n_vocab;
    std::vector<float> logits;
    llama_memory_clear(llama_get_memory(lctx), true);
    llama_pos pos = 0;
    for (size_t c = 0; c < mtmd_input_chunks_size(chunks.get()); c++) {
        const mtmd_input_chunk * k = mtmd_input_chunks_get(chunks.get(), c);
        const int rank = (int) ids.size();
        if (mtmd_input_chunk_get_type(k) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t m = 0;
            const llama_token * t = mtmd_input_chunk_get_tokens_text(k, &m);
            llama_batch b = llama_batch_init((int32_t) m, 0, 1);
            b.n_tokens = (int32_t) m;
            for (size_t i = 0; i < m; i++) {
                b.token[i] = t[i];
                b.pos[i] = pos + (llama_pos) i;
                b.n_seq_id[i] = 1;
                b.seq_id[i][0] = 0;
                b.logits[i] = rank + (int) i >= r.score;
            }
            if (llama_decode(lctx, b) != 0) throw std::runtime_error("llama_decode failed");
            for (size_t i = 0; i < m; i++) if (b.logits[i]) { const float * l = llama_get_logits_ith(lctx, (int32_t) i); logits.insert(logits.end(), l, l + n_vocab); }
            llama_batch_free(b);
            ids.insert(ids.end(), t, t + m);
            pos += (llama_pos) m;
        } else {
            const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(k);
            const int nt = (int) mtmd_input_chunk_get_n_tokens(k);
            // the grid from the public positions: x and y of the last token
            const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(it, 0, (size_t) nt - 1);
            const span s = { rank, (int32_t) last.x + 1, (int32_t) last.y + 1, 0, (uint64_t) spans.size() + 1 };
            if (s.nx * s.ny != nt) throw std::runtime_error("unexpected image positions");
            spans.push_back(s);
            if (mtmd_encode_chunk(mctx, k) != 0) throw std::runtime_error("encode failed");
            float * e = mtmd_get_output_embd(mctx);
            rows.insert(rows.end(), e, e + (size_t) nt * n_embd);
            if (mtmd_helper_decode_image_chunk(mctx, lctx, k, e, pos, 0, 2048, &pos, nullptr, nullptr) != 0) throw std::runtime_error("image decode failed");
            ids.insert(ids.end(), (size_t) nt, -2);   // the reference takes these positions from the rows
        }
    }
    r.n_images = (int32_t) spans.size();
    const size_t a = path.find_last_of('/') + 1;
    std::ofstream out(dir + "/" + path.substr(a, path.find_last_of('.') - a) + ".bin", std::ios::binary);
    out.write((const char *) &r, sizeof r);
    out.write((const char *) ids.data(), (std::streamsize) (ids.size() * 4));
    out.write((const char *) spans.data(), (std::streamsize) (spans.size() * sizeof(span)));
    out.write((const char *) rows.data(), (std::streamsize) (rows.size() * 4));
    out.write((const char *) logits.data(), (std::streamsize) (logits.size() * 4));
    for (int a = 1; a >= 0; a--)
        for (auto & [il, v] : keys[a]) {
            if (!a) v.resize(std::min(v.size(), n / 4 * 128));   // the complete blocks
            const int32_t h[3] = { il, a, (int32_t) v.size() };
            out.write((const char *) h, sizeof h);
            out.write((const char *) v.data(), (std::streamsize) (v.size() * 4));
        }
    out.close();
    if (!out) throw std::runtime_error("write error");
    printf("llama.cpp %s: %d tokens, %d image(s), %d positions scored, last position %d\n", path.c_str() + a, r.n, r.n_images, r.n - r.score, (int) pos - 1);
    fflush(stdout);
}

int main(int argc, char ** argv) {
    if (argc < 6) { fprintf(stderr, "usage: image_logits MODEL MMPROJ OUT_DIR THREADS CASE...\n"); return 2; }
    try {
        llama_backend_init();
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        llama_model * model = llama_model_load_from_file(argv[1], mp);
        if (!model) throw std::runtime_error("cannot load the model");
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 4096;
        cp.n_batch = cp.n_ubatch = 2048;
        key_map keys[2];
        cp.cb_eval = take_keys;
        cp.cb_eval_user_data = keys;
        cp.n_threads = cp.n_threads_batch = atoi(argv[4]);
        llama_context * lctx = llama_init_from_model(model, cp);
        if (!lctx) throw std::runtime_error("cannot create the context");
        mtmd_context_params vp = mtmd_context_params_default();
        vp.use_gpu = false;
        vp.n_threads = atoi(argv[4]);
        vp.warmup = false;
        mtmd::context_ptr mctx(mtmd_init_from_file(argv[2], model, vp));
        if (!mctx) throw std::runtime_error("cannot load the vision file");
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        for (int i = 5; i < argc; i++) run_case(argv[i], argv[3], lctx, mctx.get(), llama_model_n_embd(model), n_vocab, keys);
        mctx.reset();
        llama_free(lctx);
        llama_model_free(model);
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "image_logits: %s\n", e.what());
        return 1;
    }
}
