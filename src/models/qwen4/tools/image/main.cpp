// maavo-image: what the server does to an image of a request (task M11.3a), for files. CPU only.
//   maavo-image decode IN OUT.ppm    upright RGB as the server sees it, before the resize
//   maavo-image time RUNS FILE...    decode and resize time per file (median and all runs), size and tokens
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/image_ids.h"
#include "platform/platform.h"
#include "models/qwen4/chat_format.h"
#include "server/image_input.h"

using namespace maavo;

namespace {

std::vector<std::uint8_t> read_file(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open the file");
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

void print_times(const char* what, std::vector<double> ms) {
    std::vector<double> s = ms;
    std::sort(s.begin(), s.end());
    std::printf("  %s median %.3f ms  (", what, s.size() % 2 ? s[s.size() / 2] : (s[s.size() / 2 - 1] + s[s.size() / 2]) / 2);
    for (std::size_t i = 0; i < ms.size(); ++i) std::printf("%s%.3f", i ? " " : "", ms[i]);
    std::printf(")\n");
}

} // namespace

int main(int argc, char** argv) {
    const char* file = "";
    try {
        if (argc == 4 && !std::strcmp(argv[1], "decode")) {
            file = argv[2];
            const std::vector<std::uint8_t> in = read_file(file);
            const server::RgbImage im = server::decode_image(in.data(), in.size());
            std::ofstream out(argv[3], std::ios::binary);
            out << "P6\n" << im.w << " " << im.h << "\n255\n";
            out.write(reinterpret_cast<const char*>(im.rgb.data()), static_cast<std::streamsize>(im.rgb.size()));
            out.close();
            if (!out) throw std::runtime_error("cannot write the output");
            return 0;
        }
        if (argc >= 4 && !std::strcmp(argv[1], "time") && std::atoi(argv[2]) > 0) {
            const cpu::ref::VisionConfig& cfg = qwen4::image_preprocessing();
            for (int a = 3; a < argc; ++a) {
                file = argv[a];
                const std::vector<std::uint8_t> in = read_file(file);
                std::vector<double> decode, resize;
                server::RgbImage im;
                cpu::ref::PreprocessedImage p;
                for (int r = 0; r < std::atoi(argv[2]); ++r) {
                    const std::uint64_t t0 = platform::now_ns();
                    im = server::decode_image(in.data(), in.size());
                    const std::uint64_t t1 = platform::now_ns();
                    p = cpu::ref::preprocess_image(cfg, im.rgb.data(), {im.w, im.h}, cpu::ref::PixelLimits::product(cfg));
                    (void)image_content_hash(p.size.w, p.size.h, p.pixels.data(), p.pixels.size());
                    decode.push_back(static_cast<double>(t1 - t0) * 1e-6);
                    resize.push_back(static_cast<double>(platform::now_ns() - t1) * 1e-6);
                }
                std::printf("%s: %zu bytes, %d x %d -> %d x %d, %d tokens\n", file, in.size(), im.w, im.h, p.size.w, p.size.h, p.n_tokens());
                print_times("decode", decode);
                print_times("resize", resize);
            }
            return 0;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s: %s\n", file, e.what());
        return 1;
    }
    std::fprintf(stderr, "usage: maavo-image decode IN OUT.ppm | maavo-image time RUNS FILE...\n");
    return 2;
}
