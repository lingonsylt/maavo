// maavo-vision-gpu: the vision encoder on the GPU for single images (task M11.2). Built only with MAAVO_GPU.
//
//   maavo-vision-gpu encode-gpu -m MMPROJ -i IMAGE.ppm [-i ...] [options]
//
//   -o FILE            write the image tokens of the last image (format: src/models/qwen4/tools/vision/files.h)
//   --ref FILE         compare the image tokens with FILE; one per -i, in the same order
//   --merger-gelu erf|tanh     activation of the merger (default erf, the product; tanh: parity with llama.cpp)
//   --min-tokens N --max-tokens N   size limits (default 64 and 2116, the product)
//   --runs N           timed runs per image after one untimed run (default 0: only the first run)
//   --profile          GPU time per phase of the last run; the events slow the run down, so do not use its total
//   --taps DIR         write the hidden state after the patch embedding and after every block into DIR (needs one -i)
//   --vram-file FILE   sysfs file with the used VRAM (mem_info_vram_used of the card); printed at four points, with the peak of the encodes
//   -t N               host threads that copy the weights (default 2)
// The memory block is allocated once, for the largest image. Exit status: 0 ok, 1 error, 2 usage.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "models/qwen4/engine/vision_gpu.h"
#include "models/qwen4/tools/vision/files.h"

#include "gpu/device.h"

using namespace maavo;
using namespace maavo::cpu::ref;
using namespace maavo::vision_tool;

namespace {

[[noreturn]] void usage(const char* why) {
    std::fprintf(stderr, "maavo-vision-gpu: %s\nusage: maavo-vision-gpu encode-gpu -m MMPROJ -i IMAGE.ppm [-i ...] [options]\n(options: see the head of src/models/qwen4/tools/vision/gpu_main.cpp)\n", why);
    std::exit(2);
}

struct Args {
    std::string model, out, taps, vram;
    std::vector<std::string> images, refs;
    int runs = 0, min_tokens = 0, max_tokens = 0;
    engine::VisionGpuOptions opt;
};

Args parse(int argc, char** argv) {
    Args a;
    if (argc < 2 || std::strcmp(argv[1], "encode-gpu") != 0) usage("the command is encode-gpu");
    for (int i = 2; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string { if (i + 1 >= argc) usage(("missing value of " + k).c_str()); return argv[++i]; };
        auto num = [&]() { const int v = std::atoi(val().c_str()); if (v <= 0) usage((k + " needs a positive number").c_str()); return v; };
        if (k == "-m") a.model = val();
        else if (k == "-i") a.images.push_back(val());
        else if (k == "-o") a.out = val();
        else if (k == "--ref") a.refs.push_back(val());
        else if (k == "--taps") a.taps = val();
        else if (k == "--vram-file") a.vram = val();
        else if (k == "--runs") a.runs = num();
        else if (k == "--profile") a.opt.profile = true;
        else if (k == "--min-tokens") a.min_tokens = num();
        else if (k == "--max-tokens") a.max_tokens = num();
        else if (k == "-t") a.opt.copy_threads = num();
        else if (k == "--merger-gelu") {
            const std::string v = val();
            if (v == "tanh") a.opt.merger_gelu = MergerGelu::Tanh; else if (v == "erf") a.opt.merger_gelu = MergerGelu::Erf; else usage("--merger-gelu needs tanh or erf");
        } else usage(("unknown option " + k).c_str());
    }
    if (a.model.empty() || a.images.empty()) usage("-m and -i are required");
    if (!a.refs.empty() && a.refs.size() != a.images.size()) usage("give one --ref per -i");
    if (!a.taps.empty() && a.images.size() != 1) usage("--taps needs exactly one -i");
    return a;
}

long long read_number(const std::string& path) {
    std::ifstream f(path);
    long long v = -1;
    if (!(f >> v)) throw std::runtime_error("unavailable: cannot read a number from " + path);
    return v;
}

// Highest value of the sysfs file while the object lives, polled every millisecond.
class Peak {
public:
    explicit Peak(std::string path) : path_(std::move(path)) {
        if (!path_.empty()) th_ = std::thread([this] { while (!stop_) { poll(); std::this_thread::sleep_for(std::chrono::milliseconds(1)); } });
    }
    ~Peak() { stop(); }
    long long stop() {
        if (th_.joinable()) { stop_ = true; th_.join(); }
        return peak_;
    }
private:
    void poll() { std::ifstream f(path_); long long v = 0; if (f >> v) peak_ = std::max(peak_, v); }
    std::string path_;
    std::atomic<bool> stop_{false};
    long long peak_ = -1;
    std::thread th_;
};

int run(const Args& a) {
    auto vram = [&](const char* when) { if (!a.vram.empty()) std::printf("vram_used %s %lld\n", when, read_number(a.vram)); };
    vram("start");
    std::string err;
    const auto file = gguf::GgufFile::open(a.model, err);
    if (!file) throw std::runtime_error(a.model + ": " + err);
    gpu::select_gfx1101();
    const auto enc = engine::VisionGpu::open(*file, a.opt, err);
    if (!enc) throw std::runtime_error(a.model + ": " + err);
    vram("encoder_open");
    PixelLimits lim = PixelLimits::product(enc->config());
    const std::int64_t area = std::int64_t(enc->config().align()) * enc->config().align();
    if (a.min_tokens) lim.min_pixels = a.min_tokens * area;
    if (a.max_tokens) lim.max_pixels = a.max_tokens * area;

    std::vector<PreprocessedImage> images;
    int most = 0;
    for (const std::string& path : a.images) {
        const Rgb img = read_ppm(path);
        check_aspect_ratio(img.size);
        images.push_back(preprocess_image(enc->config(), img.px.data(), img.size, lim));
        most = std::max(most, images.back().n_tokens());
    }
    const std::size_t bytes = enc->required_bytes(most);
    gpu::DeviceBuffer block(bytes);
    std::printf("block %zu bytes for %d tokens\n", bytes, most);
    vram("block_allocated");
    Peak peak(a.vram);

    for (std::size_t n = 0; n < images.size(); ++n) {
        const PreprocessedImage& p = images[n];
        std::printf("== %s -> %dx%d, %d tokens (%d x %d)\n", a.images[n].c_str(), p.size.w, p.size.h, p.n_tokens(), p.grid_w, p.grid_h);
        engine::VisionGpu::Tap tap;
        if (!a.taps.empty())
            tap = [&](int layer, const float* h, int rows, int cols) { write_array(a.taps + "/" + (layer < 0 ? std::string("embed") : "layer_out-" + std::to_string(layer)) + ".bin", h, rows, cols); };
        engine::VisionGpuStats s;
        const float* e = nullptr;
        std::vector<double> ms;
        for (int r = 0; r <= a.runs; ++r) {
            e = enc->encode(p, block.data(), bytes, &s, tap);
            std::printf("%s ms_total %.3f ms_stage %.3f ms_wait %.3f weights %llu launches %llu\n", r ? "run" : "first", s.ms_total, s.ms_stage, s.ms_wait, static_cast<unsigned long long>(s.weight_bytes), static_cast<unsigned long long>(s.launches));
            if (r) ms.push_back(s.ms_total);
        }
        if (!ms.empty()) {
            std::sort(ms.begin(), ms.end());
            const std::size_t k = ms.size();
            std::printf("median_ms %.3f min %.3f max %.3f runs %zu\n", k % 2 ? ms[k / 2] : 0.5 * (ms[k / 2 - 1] + ms[k / 2]), ms.front(), ms.back(), k);
        }
        for (const auto& [label, t] : s.phase_ms) std::printf("phase %-10s %.3f ms\n", label.c_str(), t);
        if (!a.refs.empty()) print_diff("tokens", e, p.n_tokens(), enc->config().n_out, read_array(a.refs[n]));
        if (!a.out.empty() && n + 1 == images.size()) write_array(a.out, e, p.n_tokens(), enc->config().n_out);
    }
    if (!a.vram.empty()) std::printf("vram_used peak_encode %lld\n", peak.stop());
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const Args a = parse(argc, argv);
    try {
        return run(a);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "maavo-vision-gpu: %s\n", e.what());
        return 1;
    }
}
