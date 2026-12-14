// maavo-pack: GGUF -> maavo pack v0 converter (docs/spec/engine_architecture.md section 4).
//   maavo-pack <gguf shard1> <out.maavo> [--verify] [--verify-only] [--dry-run]
//              [--force] [--quiet] [--engram-dir DIR]
// --dry-run   print the layout plan (regions, sizes, offsets); reads only the
//             GGUF header, writes nothing.
// --verify    after writing, re-read pack and GGUF and compare every byte.
// --verify-only  verify an existing <out.maavo> against the GGUF (no write).
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>

#include "core/gguf/gguf.h"
#include "core/pack/layout.h"
#include "core/pack/reader.h"
#include "core/pack/verify.h"
#include "core/pack/writer.h"
#include "platform/platform.h"

using namespace maavo;

namespace {

void usage() {
    std::fprintf(stderr,
        "usage: maavo-pack <gguf shard1> <out.maavo> [--verify] [--verify-only] [--dry-run]\n"
        "                  [--force] [--quiet] [--engram-dir DIR]\n"
        "  Converts a GGUF (pass shard 1 of a split model) into a maavo pack v0.\n"
        "  --dry-run      print the layout plan only (reads the GGUF header, writes nothing)\n"
        "  --verify       after writing, compare every byte of every tensor pack vs GGUF\n"
        "  --verify-only  verify an existing pack against the GGUF, write nothing\n"
        "  --force        overwrite an existing output file\n"
        "  --engram-dir   directory to look for the engram shard if the recorded path is gone\n");
}

std::string gb(std::uint64_t b) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.3f GB / %.3f GiB", static_cast<double>(b) / 1e9,
                  static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0));
    return buf;
}

void print_plan(const pack::PackPlan& plan) {
    const gguf::GgufFile& g = *plan.gguf;
    std::printf("== maavo pack v0 layout plan ==\n");
    std::printf("source          : %s (%zu shard(s), %zu tensors)\n", plan.gguf_path.c_str(),
                g.shards().size(), g.tensors().size());
    std::printf("arch            : %.*s\n", static_cast<int>(g.kv_string("general.architecture")->size()),
                g.kv_string("general.architecture")->data());
    std::printf("header          : %llu bytes JSON region (16-byte prefix + header = %llu, 4096-aligned); data_start = %llu\n",
                static_cast<unsigned long long>(plan.header_bytes),
                static_cast<unsigned long long>(16 + plan.header_bytes),
                static_cast<unsigned long long>(plan.data_start()));
    std::printf("\nregions (offsets relative to data_start; file offset = data_start + offset)\n");
    std::printf("  %-12s %16s %16s %10s   %s\n", "region", "offset", "bytes", "entries", "size");
    for (const pack::RegionPlan& r : plan.regions)
        std::printf("  %-12s %16llu %16llu %10llu   %s\n", r.name.c_str(),
                    static_cast<unsigned long long>(r.offset), static_cast<unsigned long long>(r.bytes),
                    static_cast<unsigned long long>(r.count), gb(r.bytes).c_str());
    std::printf("  data section total (4096-padded): %llu bytes\n", static_cast<unsigned long long>(plan.data_bytes));

    // tensors per role
    std::map<std::string, std::pair<std::uint64_t, std::uint64_t>> byrole;  // role -> {count, bytes}
    for (std::size_t k = 0; k < g.tensors().size(); ++k) {
        auto& e = byrole[pack::role_name(plan.classes[k].role)];
        ++e.first;
        e.second += g.tensors()[k].n_bytes;
    }
    std::printf("\ntensors by role (source GGUF bytes)\n");
    for (const auto& [role, v] : byrole)
        std::printf("  %-12s %6llu tensors  %16llu bytes   %s\n", role.c_str(),
                    static_cast<unsigned long long>(v.first), static_cast<unsigned long long>(v.second),
                    gb(v.second).c_str());

    // experts
    if (!plan.expert_layers.empty()) {
        std::uint64_t payload = 0, units = 0, unit_total = 0;
        std::map<std::uint64_t, std::vector<int>> by_unit;
        for (const pack::ExpertLayerPlan& l : plan.expert_layers) {
            for (int pi = 0; pi < 3; ++pi) payload += l.part[pi].bytes * l.n_experts;
            units += l.n_experts;
            unit_total += l.unit_bytes * l.n_experts;
            by_unit[l.unit_bytes].push_back(l.layer);
        }
        std::printf("\nexpert units: %zu layers, %llu units (one per layer x expert)\n",
                    plan.expert_layers.size(), static_cast<unsigned long long>(units));
        std::printf("  expert payload %llu bytes (%s); with 256-B part alignment and 4096-B unit padding: %llu bytes (%s), overhead %.3f%%\n",
                    static_cast<unsigned long long>(payload), gb(payload).c_str(),
                    static_cast<unsigned long long>(unit_total), gb(unit_total).c_str(),
                    payload ? 100.0 * static_cast<double>(unit_total - payload) / static_cast<double>(payload) : 0.0);
        for (const auto& [ub, layers] : by_unit) {
            const pack::ExpertLayerPlan* ex = nullptr;
            for (const auto& l : plan.expert_layers) if (l.unit_bytes == ub) { ex = &l; break; }
            std::string ls;
            for (std::size_t i = 0; i < layers.size() && i < 12; ++i) ls += (i ? "," : "") + std::to_string(layers[i]);
            if (layers.size() > 12) ls += ",...";
            std::printf("  unit_bytes %8llu (%5.1f KiB): %2zu layer(s) [%s]; gate %s %llu B, up %s %llu B, down %s %llu B per expert (first such layer %d)\n",
                        static_cast<unsigned long long>(ub), static_cast<double>(ub) / 1024.0, layers.size(), ls.c_str(),
                        quant::type_name(ex->part[0].src->type_id).c_str(), static_cast<unsigned long long>(ex->part[0].bytes),
                        quant::type_name(ex->part[1].src->type_id).c_str(), static_cast<unsigned long long>(ex->part[1].bytes),
                        quant::type_name(ex->part[2].src->type_id).c_str(), static_cast<unsigned long long>(ex->part[2].bytes),
                        ex->layer);
        }
        std::string mt;
        for (int l : plan.mtp_layers) mt += (mt.empty() ? "" : ",") + std::to_string(l);
        std::printf("  mtp layer(s): %s (own dense tensors in region 'mtp', experts follow the same unit layout)\n",
                    mt.empty() ? "none" : mt.c_str());
    }
    // kv
    {
        std::uint64_t kvb = 0;
        for (const auto& r : plan.kv_regions) kvb += r.spec.bytes;
        std::printf("\nKV pairs: %zu in the header; %zu long arrays / non-UTF-8 strings stored as data regions (%llu bytes)\n",
                    g.kvs().size(), plan.kv_regions.size(), static_cast<unsigned long long>(kvb));
        for (const auto& r : plan.kv_regions)
            std::printf("  %-44s %-14s %10llu elements %12llu bytes @ %llu\n", r.kv->key.c_str(), r.spec.dtype.c_str(),
                        static_cast<unsigned long long>(r.spec.count), static_cast<unsigned long long>(r.spec.bytes),
                        static_cast<unsigned long long>(r.offset));
    }
    if (plan.engram.src) {
        const gguf::TensorInfo& t = *plan.engram.src;
        std::printf("\nengram reference (NOT copied): %s, shard %u (%s), file offset %llu, %llu bytes (%s), type %s\n",
                    t.name.c_str(), t.shard + 1, g.shards()[t.shard].path.c_str(),
                    static_cast<unsigned long long>(t.file_offset), static_cast<unsigned long long>(t.n_bytes),
                    gb(t.n_bytes).c_str(), quant::type_name(t.type_id).c_str());
    }
    std::uint64_t copied = 0;
    for (const auto& t : plan.tensors) copied += t.src->n_bytes;
    std::printf("\npack file size: %llu bytes (%s)\n", static_cast<unsigned long long>(plan.file_bytes()),
                gb(plan.file_bytes()).c_str());
    std::printf("  = prefix+header %llu + data section %llu\n", static_cast<unsigned long long>(plan.data_start()),
                static_cast<unsigned long long>(plan.data_bytes));
    std::printf("  copied dense/token_embd/mtp tensor payload: %llu bytes (%s)\n",
                static_cast<unsigned long long>(copied), gb(copied).c_str());
}

} // namespace

int main(int argc, char** argv) {
    std::string in, out, engram_dir;
    bool verify = false, verify_only = false, dry = false, force = false, quiet = false;
    int npos = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--verify") verify = true;
        else if (a == "--verify-only") verify_only = true;
        else if (a == "--dry-run") dry = true;
        else if (a == "--force") force = true;
        else if (a == "--quiet") quiet = true;
        else if (a == "--engram-dir" && i + 1 < argc) engram_dir = argv[++i];
        else if (a == "-h" || a == "--help") { usage(); return 0; }
        else if (!a.empty() && a[0] == '-') { std::fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); return 2; }
        else if (npos == 0) { in = a; ++npos; }
        else if (npos == 1) { out = a; ++npos; }
        else { usage(); return 2; }
    }
    if (npos < 1 || (npos < 2 && !dry)) { usage(); return 2; }
    if (verify_only && dry) { std::fprintf(stderr, "--verify-only and --dry-run cannot be combined\n"); return 2; }

    std::string err;
    std::unique_ptr<gguf::GgufFile> g = gguf::GgufFile::open(in, err);
    if (!g) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }

    pack::PackPlan plan;
    if (!pack::build_plan(*g, in, plan, err) || !pack::finish_header(plan, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    if (!quiet || dry) print_plan(plan);
    if (dry) { std::printf("\n(dry run: nothing written)\n"); return 0; }

    if (!verify_only) {
        if (platform::path_exists(out) && !force) {
            std::fprintf(stderr, "error: %s exists (use --force to overwrite)\n", out.c_str());
            return 1;
        }
        pack::WriteOptions wo;
        wo.progress = !quiet;
        if (!pack::write_pack(plan, out, wo, err)) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
        std::printf("wrote %s (%llu bytes)\n", out.c_str(), static_cast<unsigned long long>(plan.file_bytes()));
    }
    if (verify || verify_only) {
        pack::PackOpenOptions po;
        po.engram_dir = engram_dir;
        std::unique_ptr<pack::PackFile> p = pack::PackFile::open(out, err, po);
        if (!p) { std::fprintf(stderr, "error: cannot reopen the pack for verification: %s\n", err.c_str()); return 1; }
        pack::VerifyReport rep;
        pack::VerifyOptions vo;
        vo.progress = !quiet;
        if (!pack::verify_pack(*p, *g, vo, rep, err)) {
            std::fprintf(stderr, "VERIFY FAILED: %s\n", err.c_str());
            return 1;
        }
        std::printf("VERIFY OK\n");
        std::printf("  copied tensors compared byte for byte : %llu\n", static_cast<unsigned long long>(rep.tensors_compared));
        std::printf("  expert slices compared byte for byte  : %llu\n", static_cast<unsigned long long>(rep.expert_parts_compared));
        std::printf("  payload bytes compared (pack vs GGUF) : %llu\n", static_cast<unsigned long long>(rep.bytes_compared));
        std::printf("  padding bytes proven zero             : %llu\n", static_cast<unsigned long long>(rep.padding_bytes_checked));
        std::printf("  KV pairs compared                     : %llu (%llu region bytes)\n",
                    static_cast<unsigned long long>(rep.kvs_compared), static_cast<unsigned long long>(rep.kv_region_bytes_compared));
        if (rep.engram_checked)
            std::printf("  engram reference                      : %llu bytes referenced, not copied; descriptor matched%s\n",
                        static_cast<unsigned long long>(rep.engram_bytes),
                        rep.engram_bytes_compared ? ", head/tail 1 MiB windows compared" : ", shard not resolved");
        for (const std::string& n : rep.notes) std::printf("  note: %s\n", n.c_str());
    }
    return 0;
}
