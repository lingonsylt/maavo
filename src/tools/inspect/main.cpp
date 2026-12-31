// maavo-inspect <gguf> [--no-tensors]
// Lists the KV pairs (arrays summarised), the tensor table and the size totals per class of a GGUF (shard 1 of a split model).
// Exit status: 0 ok, 1 cannot open or parse, 2 usage, 3 listed, but the file has unknown tensor types or tensors without a class (both are flagged).
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>

#include "core/gguf/classify.h"
#include "core/gguf/gguf.h"

using namespace maavo;

namespace {

std::string trunc_str(std::string_view s, std::size_t max) {
    std::string out;
    for (std::size_t i = 0; i < s.size() && out.size() < max; ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) out += '?';
        else out += static_cast<char>(c);
    }
    if (s.size() > max || out.size() > max) {
        out.resize(std::min(out.size(), max));
        out += "...(" + std::to_string(s.size()) + " bytes)";
    }
    return out;
}

std::string fmt_double(double d) {
    char b[48];
    std::snprintf(b, sizeof(b), "%.9g", d);
    return b;
}

std::string shape_str(const std::uint64_t* ne, std::uint32_t n) {
    std::string s = "[";
    for (std::uint32_t i = 0; i < n; ++i) s += (i ? "," : "") + std::to_string(ne[i]);
    return s + "]";
}

std::string gb(std::uint64_t b) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%9.3f GB %9.3f GiB", static_cast<double>(b) / 1e9,
                  static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0));
    return buf;
}

std::string kv_value_str(const gguf::Kv& kv) {
    using gguf::KvType;
    switch (kv.type) {
        case KvType::U8: case KvType::U16: case KvType::U32: case KvType::U64: return std::to_string(kv.u);
        case KvType::I8: case KvType::I16: case KvType::I32: case KvType::I64: return std::to_string(kv.i);
        case KvType::F32: case KvType::F64: return fmt_double(kv.f);
        case KvType::Bool: return kv.u ? "true" : "false";
        case KvType::String: return "\"" + trunc_str(kv.s, 110) + "\"";
        case KvType::Array: {
            std::string s = std::string("array<") + gguf::kv_type_name(kv.arr.elem_type) + ">[" +
                            std::to_string(kv.arr.count) + "]";
            const std::uint64_t n = std::min<std::uint64_t>(kv.arr.count, kv.arr.is_string() ? 3 : 8);
            if (n) s += " [";
            for (std::uint64_t i = 0; i < n; ++i) {
                if (i) s += ", ";
                if (kv.arr.is_string()) s += "\"" + trunc_str(kv.arr.string_at(i), 28) + "\"";
                else if (kv.arr.elem_type == KvType::F32 || kv.arr.elem_type == KvType::F64) s += fmt_double(kv.arr.f64_at(i));
                else if (kv.arr.elem_type == KvType::I8 || kv.arr.elem_type == KvType::I16 ||
                         kv.arr.elem_type == KvType::I32 || kv.arr.elem_type == KvType::I64) s += std::to_string(kv.arr.i64_at(i));
                else s += std::to_string(kv.arr.u64_at(i));
            }
            if (n) s += kv.arr.count > n ? ", ...]" : "]";
            return s;
        }
    }
    return "?";
}

struct Totals { std::uint64_t n = 0, bytes = 0; };

int inspect_gguf(const std::string& path, bool tensors) {
    std::string err;
    std::unique_ptr<gguf::GgufFile> g = gguf::GgufFile::open(path, err);
    if (!g) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
    std::printf("== maavo-inspect: %s ==\nGGUF, %zu shard(s), %zu tensors\n", path.c_str(), g->shards().size(), g->tensors().size());
    for (std::size_t i = 0; i < g->shards().size(); ++i) {
        const gguf::ShardInfo& s = g->shards()[i];
        std::printf("shard %zu: %s\n  version %u, size %llu bytes (%s), %llu KVs, %llu tensors, alignment %llu, tensor data starts at %llu\n",
                    i + 1, s.path.c_str(), s.version, static_cast<unsigned long long>(s.file_size), gb(s.file_size).c_str(),
                    static_cast<unsigned long long>(s.kv_count), static_cast<unsigned long long>(s.tensor_count),
                    static_cast<unsigned long long>(s.alignment), static_cast<unsigned long long>(s.data_offset));
    }
    for (std::size_t i = 1; i < g->shards().size(); ++i) {
        const auto& kvs = g->shards()[i].kvs;
        std::printf("shard %zu KVs:", i + 1);
        for (const gguf::Kv& kv : kvs) std::printf(" %s=%s", kv.key.c_str(), kv_value_str(kv).c_str());
        std::printf("\n");
    }
    std::printf("\n== KV pairs (shard 1) ==\n");
    for (const gguf::Kv& kv : g->kvs())
        std::printf("%-48s %-7s %s\n", kv.key.c_str(), gguf::kv_type_name(kv.type), kv_value_str(kv).c_str());

    std::vector<std::string> names;
    for (const auto& t : g->tensors()) names.push_back(t.name);
    const gguf::ClassifyResult cr = gguf::classify_tensors_lenient(names);
    const gguf::Kv* arch = g->kv("general.architecture");
    const bool classes = arch && arch->type == gguf::KvType::String && arch->s.starts_with("qwen4");   // the classes are those of the Qwen4 engine

    int flagged = 0;
    if (tensors) {
        std::printf("\n== Tensors ==\n%-44s %-10s %-22s %14s %5s %14s\n", "name", "type", "shape", "bytes", "shard", "offset");
        for (std::size_t k = 0; k < g->tensors().size(); ++k) {
            const gguf::TensorInfo& t = g->tensors()[k];
            std::string flag;
            if (t.unknown_type()) flag += "  <-- UNKNOWN TYPE " + std::to_string(t.type_id) + " (size not computed)";
            if (classes && !cr.matched[k]) flag += "  <-- UNCLASSIFIED";
            std::printf("%-44s %-10s %-22s %14s %5u %14llu%s\n", t.name.c_str(), quant::type_name(t.type_id).c_str(),
                        shape_str(t.ne, t.n_dims).c_str(), t.size_known ? std::to_string(t.n_bytes).c_str() : "?",
                        t.shard + 1, static_cast<unsigned long long>(t.offset), flag.c_str());
        }
    }

    // ---- per-class totals
    Totals experts, experts_main, experts_mtp, dense, engram, embd, mtp, vision, unclassified, unknown, total;
    std::map<std::string, Totals> by_type;
    std::uint64_t unknown_ids_seen = 0;
    for (std::size_t k = 0; k < g->tensors().size(); ++k) {
        const gguf::TensorInfo& t = g->tensors()[k];
        const gguf::Classified& c = cr.cls[k];
        const bool is_mtp_layer = std::find(cr.mtp_layers.begin(), cr.mtp_layers.end(), c.layer) != cr.mtp_layers.end();
        auto add = [&](Totals& x) { ++x.n; x.bytes += t.n_bytes; };
        if (t.unknown_type()) { ++unknown.n; ++unknown_ids_seen; ++flagged; }
        add(total);
        Totals& bt = by_type[quant::type_name(t.type_id)];
        ++bt.n;
        bt.bytes += t.n_bytes;
        if (!classes) continue;
        if (!cr.matched[k]) { add(unclassified); ++flagged; }
        else if (c.role == gguf::Role::ExpertUnit) { add(experts); add(is_mtp_layer ? experts_mtp : experts_main); }
        else if (c.role == gguf::Role::Dense) add(dense);
        else if (c.role == gguf::Role::Engram) add(engram);
        else if (c.role == gguf::Role::TokenEmbd) add(embd);
        else if (c.role == gguf::Role::Mtp) add(mtp);
        else if (c.role == gguf::Role::Vision) add(vision);
    }
    std::printf("\n== Per-class totals (GB = 1e9 bytes) ==\n");
    auto row = [](const char* name, const Totals& x) {
        std::printf("%-34s %6llu tensors %16llu bytes   %s\n", name, static_cast<unsigned long long>(x.n),
                    static_cast<unsigned long long>(x.bytes), gb(x.bytes).c_str());
    };
    if (classes) {
        row("routed experts (all layers)", experts);
        row("  of which main layers", experts_main);
        row("  of which MTP layer", experts_mtp);
        row("dense (non-MTP layers + head)", dense);
        row("engram (per_layer_token_embd)", engram);
        row("token_embd", embd);
        row("mtp block (dense, non-expert)", mtp);
        if (vision.n) row("vision (v.*, mm.*)", vision);
        if (unclassified.n) row("UNCLASSIFIED", unclassified);
    }
    row("total (all tensors)", total);
    if (classes) {
        const std::uint64_t parts = experts.bytes + dense.bytes + engram.bytes + embd.bytes + mtp.bytes + vision.bytes + unclassified.bytes;
        std::printf("class sum check: classes add up to %llu bytes; total of tensors %llu bytes -> %s\n",
                    static_cast<unsigned long long>(parts), static_cast<unsigned long long>(total.bytes),
                    parts == total.bytes ? "match" : "MISMATCH (a tensor class is missing from this table, or tensors of unknown type have no size)");
        if (!cr.mtp_layers.empty()) {
            std::printf("MTP layer(s) (a layer owning blk.N.nextn.* tensors):");
            for (int l : cr.mtp_layers) std::printf(" %d", l);
            std::printf("\n");
        }
    } else {
        std::printf("no classes: they are those of the Qwen4 engine, and this is another architecture\n");
    }
    std::printf("\n== Per-type totals ==\n");
    for (const auto& [name, x] : by_type)
        std::printf("%-14s %6llu tensors %16llu bytes   %s\n", name.c_str(), static_cast<unsigned long long>(x.n),
                    static_cast<unsigned long long>(x.bytes), gb(x.bytes).c_str());
    if (unknown_ids_seen) std::printf("\nFLAG: %llu tensor(s) have a ggml type id that is not in the type table; their sizes are not computed and not included above.\n",
                                      static_cast<unsigned long long>(unknown_ids_seen));
    if (unclassified.n) std::printf("FLAG: %llu tensor(s) match no classification pattern.\n",
                                    static_cast<unsigned long long>(unclassified.n));
    return flagged ? 3 : 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string path;
    bool tensors = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-tensors") tensors = false;
        else if (a == "-h" || a == "--help") {
            std::printf("usage: maavo-inspect <gguf shard 1> [--no-tensors]\n");
            return 0;
        } else if (!a.empty() && a[0] == '-') { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
        else if (path.empty()) path = a;
        else { std::fprintf(stderr, "usage: maavo-inspect <gguf shard 1> [--no-tensors]\n"); return 2; }
    }
    if (path.empty()) { std::fprintf(stderr, "usage: maavo-inspect <gguf shard 1> [--no-tensors]\n"); return 2; }
    return inspect_gguf(path, tensors);
}
