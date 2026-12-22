// M11.1: runs llama.cpp's own preprocessing and vision encoder (libmtmd, MIT) on one PPM image and writes its results, for the
// comparison with maavo-vision. It uses libmtmd's internal headers, because the public API needs the text model's vocabulary to
// produce an image chunk. No encoder code is changed.
//
//   mtmd_dump MMPROJ IMAGE.ppm OUT_PREFIX [--threads N] [--flash auto|on|off] [--taps]
//
// Writes OUT_PREFIX.pixels.bin (rows = height * width, 3 columns), OUT_PREFIX.tokens.bin and, with --taps, OUT_PREFIX.<node>.bin for
// the nodes patch_bias and layer_out-N. File format: int32 rows, int32 columns, F32 values.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "mtmd-image.h"
#include "mtmd-impl.h"
#include "mtmd-model.h"
#include "mtmd-subcontext.h"

static void write_array(const std::string & path, const float * d, int32_t rows, int32_t cols) {
    std::ofstream f(path, std::ios::binary);
    const int32_t hdr[2] = { rows, cols };
    f.write((const char *) hdr, sizeof(hdr));
    f.write((const char *) d, (std::streamsize) sizeof(float) * rows * cols);
    f.close();
    if (!f) throw std::runtime_error("cannot write " + path);
}

struct tap_state {
    std::string prefix;
};

static bool eval_cb(ggml_tensor * t, bool ask, void * user) {
    const bool want = strcmp(t->name, "patch_bias") == 0 || strncmp(t->name, "layer_out-", 10) == 0;
    if (ask) return want;
    if (!want) return true;
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) throw std::runtime_error(std::string("unexpected layout of node ") + t->name);
    std::vector<float> d(ggml_nelements(t));
    ggml_backend_tensor_get(t, d.data(), 0, ggml_nbytes(t));
    write_array(((tap_state *) user)->prefix + "." + t->name + ".bin", d.data(), (int32_t) (ggml_nelements(t) / t->ne[0]), (int32_t) t->ne[0]);
    return true;
}

static int run(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: mtmd_dump MMPROJ IMAGE.ppm OUT_PREFIX [--threads N] [--flash auto|on|off] [--taps]\n");
        return 2;
    }
    int threads = 4;
    bool taps = false;
    mtmd_flash_attn_type flash = MTMD_FLASH_ATTN_TYPE_AUTO;
    for (int i = 4; i < argc; i++) {
        const std::string a = argv[i], v = i + 1 < argc ? argv[i + 1] : "";
        if (a == "--taps") { taps = true; continue; }
        if (a == "--threads" && atoi(v.c_str()) > 0) threads = atoi(v.c_str());
        else if (a == "--flash" && (v == "auto" || v == "on" || v == "off")) flash = v == "auto" ? MTMD_FLASH_ATTN_TYPE_AUTO : v == "on" ? MTMD_FLASH_ATTN_TYPE_ENABLED : MTMD_FLASH_ATTN_TYPE_DISABLED;
        else throw std::runtime_error("bad option " + a);
        i++;
    }

    std::ifstream f(argv[2], std::ios::binary);   // the headers maavo-vision gen writes: no comments
    std::string magic;
    int w = 0, h = 0, maxv = 0;
    f >> magic >> w >> h >> maxv;
    f.get();
    if (!f || magic != "P6" || w <= 0 || h <= 0 || maxv != 255) throw std::runtime_error("bad PPM");
    std::vector<uint8_t> rgb((size_t) w * h * 3);
    f.read((char *) rgb.data(), (std::streamsize) rgb.size());
    if ((size_t) f.gcount() != rgb.size()) throw std::runtime_error("truncated PPM");

    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu) throw std::runtime_error("no CPU backend");
    mtmd_models models = mtmd_model_load(argv[1], mtmd_model_params(), ggml_backend_dev_buffer_type(cpu));
    if (!models.v) throw std::runtime_error("no vision model in the file");
    tap_state ts{ argv[3] };
    mtmd_backends backends(nullptr, threads, models.v->max_nodes, taps ? eval_cb : nullptr, &ts);
    mtmd_subctx_params sp{ flash, /* warmup */ false };
    mtmd_subcontext ctx(*models.v, backends, sp);

    mtmd_image_u8 img;
    img.set_size({ w, h }, false);
    img.cpy_buf(rgb);
    const mtmd_image_preproc_out pre = mtmd_image_preprocessor_qwen3vl(models.v.get()).preprocess(img);
    if (pre.entries.size() != 1) throw std::runtime_error("expected one preprocessed image");
    const mtmd_image_f32 & px = pre.entries[0];
    write_array(ts.prefix + ".pixels.bin", px.get_ro_buf().data(), px.nx() * px.ny(), 3);

    // encode() copies the result only into a buffer that already has the right size
    const int n_out = models.v->hparams.projection_dim, align = models.v->hparams.patch_size * models.v->hparams.n_merge;
    const int n_tok = (px.nx() / align) * (px.ny() / align);
    std::vector<float> out((size_t) n_tok * n_out);
    const int64_t t0 = ggml_time_us();
    if (!ctx.encode_image(threads, &px, out)) throw std::runtime_error("encode failed");
    write_array(ts.prefix + ".tokens.bin", out.data(), n_tok, n_out);
    printf("llama.cpp: image %dx%d -> %dx%d, %d tokens, flash attention %s, encode %.3f s, %d threads\n", w, h, px.nx(), px.ny(), n_tok,
           ctx.flash_attn_type == MTMD_FLASH_ATTN_TYPE_ENABLED ? "on" : "off", (ggml_time_us() - t0) / 1e6, threads);
    return 0;
}

int main(int argc, char ** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception & e) {
        fprintf(stderr, "mtmd_dump: %s\n", e.what());
        return 1;
    }
}
