#include "core/pack/writer.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>

#include "core/pack/format.h"
#include "platform/platform.h"

namespace maavo::pack {

namespace {

struct Span {
    std::uint64_t offset = 0;    // relative to data_start
    std::uint64_t bytes = 0;
    const std::uint8_t* src = nullptr;  // raw copy source, or
    const gguf::Kv* kv = nullptr;       // a KV region payload
    const char* what = "";
};

class Out {
public:
    explicit Out(std::FILE* f) : f_(f) {}
    bool write(const void* p, std::size_t n, std::string& err) {
        const std::uint8_t* b = static_cast<const std::uint8_t*>(p);
        constexpr std::size_t kChunk = std::size_t{8} << 20;
        while (n > 0) {
            const std::size_t c = std::min(n, kChunk);
            if (std::fwrite(b, 1, c, f_) != c) {
                err = std::string("write failed: ") + std::strerror(errno);
                return false;
            }
            b += c;
            n -= c;
            pos_ += c;
        }
        return true;
    }
    bool zeros(std::uint64_t n, std::string& err) {
        static const std::vector<std::uint8_t> z(1 << 20, 0);
        while (n > 0) {
            const std::size_t c = static_cast<std::size_t>(std::min<std::uint64_t>(n, z.size()));
            if (!write(z.data(), c, err)) return false;
            n -= c;
        }
        return true;
    }
    std::uint64_t pos() const { return pos_; }
private:
    std::FILE* f_;
    std::uint64_t pos_ = 0;
};

} // namespace

bool write_pack(const PackPlan& plan, const std::string& out_path,
                const WriteOptions& opt, std::string& error) {
    namespace fs = std::filesystem;
    if (plan.header_json.empty() || (kPrefixBytes + plan.header_bytes) % kRegionAlign != 0) {
        error = "internal error: write_pack called before finish_header()";
        return false;
    }
    if (plan.header_bytes > 0xFFFFFFFFull) {
        error = "pack header larger than 4 GiB";
        return false;
    }
    if (opt.check_disk_space) {
        fs::path dir = fs::path(out_path).parent_path();
        if (dir.empty()) dir = ".";
        const platform::DiskFree df = platform::disk_free_bytes(dir.string());
        if (!df.ok) {
            error = "unavailable: cannot determine free disk space of " + dir.string() + ": " + df.error;
            return false;
        }
        const std::uint64_t need = plan.file_bytes() + opt.disk_margin;
        if (df.bytes < need) {
            error = "not enough free disk space in " + dir.string() + ": need " + std::to_string(need) +
                    " bytes (pack + margin), have " + std::to_string(df.bytes);
            return false;
        }
    }

    // ---- spans of the data section, in offset order
    std::vector<Span> spans;
    for (const KvRegionPlan& r : plan.kv_regions) {
        Span s; s.offset = r.offset; s.bytes = r.spec.bytes; s.kv = r.kv; s.what = "kv array";
        spans.push_back(s);
    }
    for (const TensorPlan& t : plan.tensors) {
        Span s; s.offset = t.offset; s.bytes = t.src->n_bytes; s.src = t.src->data; s.what = "tensor";
        spans.push_back(s);
    }
    for (const ExpertLayerPlan& lp : plan.expert_layers) {
        for (std::size_t pos = 0; pos < lp.storage_order.size(); ++pos) {
            const std::uint64_t e = lp.storage_order[pos];
            for (int pi = 0; pi < 3; ++pi) {
                Span s;
                s.offset = lp.offset + pos * lp.unit_bytes + lp.part[pi].offset_in_unit;
                s.bytes = lp.part[pi].bytes;
                s.src = lp.part[pi].src->data + e * lp.part[pi].bytes;
                s.what = "expert part";
                spans.push_back(s);
            }
        }
    }
    std::sort(spans.begin(), spans.end(),
              [](const Span& a, const Span& b) { return a.offset < b.offset; });
    for (std::size_t i = 1; i < spans.size(); ++i)
        if (spans[i - 1].offset + spans[i - 1].bytes > spans[i].offset) {
            error = "internal error: layout spans overlap at data offset " + std::to_string(spans[i].offset);
            return false;
        }
    if (!spans.empty() && spans.back().offset + spans.back().bytes > plan.data_bytes) {
        error = "internal error: a span extends past the data section";
        return false;
    }

    const std::string tmp = out_path + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) {
        error = "cannot create " + tmp + ": " + std::strerror(errno);
        return false;
    }
    auto fail = [&](const std::string& e) {
        error = e;
        std::fclose(f);
        std::error_code ec;
        fs::remove(tmp, ec);
        return false;
    };
    Out out(f);
    std::string err;

    // ---- prefix + header
    {
        std::uint8_t pre[kPrefixBytes];
        std::memcpy(pre, kMagic, 8);
        const std::uint32_t ver = kFormatVersion;
        const std::uint32_t hb = static_cast<std::uint32_t>(plan.header_bytes);
        std::memcpy(pre + 8, &ver, 4);
        std::memcpy(pre + 12, &hb, 4);
        if (!out.write(pre, sizeof(pre), err) ||
            !out.write(plan.header_json.data(), plan.header_json.size(), err))
            return fail(err);
    }
    const std::uint64_t data_start = plan.data_start();
    if (out.pos() != data_start) return fail("internal error: header size mismatch");

    // ---- data
    std::uint64_t next_report = 0;
    for (const Span& s : spans) {
        if (data_start + s.offset < out.pos()) return fail("internal error: span order");
        if (!out.zeros(data_start + s.offset - out.pos(), err)) return fail(err);
        if (s.kv) {
            std::string kerr;
            std::uint64_t written = 0;
            const bool ok = kv_region_stream(*s.kv, [&](const void* p, std::size_t n) {
                written += n;
                return out.write(p, n, err);
            }, kerr);
            if (!ok) return fail(!err.empty() ? err : kerr);
            if (written != s.bytes) return fail("internal error: KV region '" + s.kv->key + "' size mismatch");
        } else {
            if (!out.write(s.src, static_cast<std::size_t>(s.bytes), err)) return fail(err);
        }
        if (opt.progress && out.pos() >= next_report) {
            std::fprintf(stderr, "\r  written %.2f / %.2f GiB",
                         static_cast<double>(out.pos()) / (1ull << 30),
                         static_cast<double>(plan.file_bytes()) / (1ull << 30));
            next_report = out.pos() + (std::uint64_t{256} << 20);
        }
    }
    if (!out.zeros(data_start + plan.data_bytes - out.pos(), err)) return fail(err);
    if (opt.progress) std::fprintf(stderr, "\r  written %.2f / %.2f GiB\n",
                                   static_cast<double>(out.pos()) / (1ull << 30),
                                   static_cast<double>(plan.file_bytes()) / (1ull << 30));
    if (out.pos() != plan.file_bytes()) return fail("internal error: final size mismatch");
    if (std::fflush(f) != 0) return fail(std::string("flush failed: ") + std::strerror(errno));
    if (std::fclose(f) != 0) {
        std::error_code ec;
        fs::remove(tmp, ec);
        error = std::string("close failed: ") + std::strerror(errno);
        return false;
    }
    std::error_code ec;
    fs::rename(tmp, out_path, ec);
    if (ec) {
        error = "rename " + tmp + " -> " + out_path + " failed: " + ec.message();
        return false;
    }
    return true;
}

} // namespace maavo::pack
