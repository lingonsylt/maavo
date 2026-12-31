// maavo-inspect <gguf or pack> [--no-tensors]
// Lists KV pairs (arrays summarised), the tensor table and per-class size
// totals of a GGUF (shard 1 of a split model) or of a maavo pack.
// Exit status: 0 ok, 1 cannot open/parse, 2 usage, 3 listed fine but the file
// has unknown tensor types or unclassifiable tensors (both are flagged).
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>

#include "core/gguf/gguf.h"
#include "core/pack/classify.h"
#include "core/pack/format.h"
#include "core/pack/reader.h"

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
    const pack::ClassifyResult cr = pack::classify_tensors_lenient(names);
    const gguf::Kv* arch = g->kv("general.architecture");
    const bool classes = arch && arch->type == gguf::KvType::String && arch->s.starts_with("qwen4");   // the classes are those of the Qwen4 engine's pack format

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
        const pack::Classified& c = cr.cls[k];
        const bool is_mtp_layer = std::find(cr.mtp_layers.begin(), cr.mtp_layers.end(), c.layer) != cr.mtp_layers.end();
        auto add = [&](Totals& x) { ++x.n; x.bytes += t.n_bytes; };
        if (t.unknown_type()) { ++unknown.n; ++unknown_ids_seen; ++flagged; }
        add(total);
        Totals& bt = by_type[quant::type_name(t.type_id)];
        ++bt.n;
        bt.bytes += t.n_bytes;
        if (!classes) continue;
        if (!cr.matched[k]) { add(unclassified); ++flagged; }
        else if (c.role == pack::Role::ExpertUnit) { add(experts); add(is_mtp_layer ? experts_mtp : experts_main); }
        else if (c.role == pack::Role::Dense) add(dense);
        else if (c.role == pack::Role::Engram) add(engram);
        else if (c.role == pack::Role::TokenEmbd) add(embd);
        else if (c.role == pack::Role::Mtp) add(mtp);
        else if (c.role == pack::Role::Vision) add(vision);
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
        if (vision.n) row("vision (v.*, mm.*; not packed in v0)", vision);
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
    if (unclassified.n) std::printf("FLAG: %llu tensor(s) match no classification pattern (maavo-pack would refuse this file).\n",
                                    static_cast<unsigned long long>(unclassified.n));
    return flagged ? 3 : 0;
}

int inspect_pack(const std::string& path, bool tensors) {
    std::string err;
    pack::PackOpenOptions po;
    po.resolve_engram = false;  // inspect lists the reference; resolving is reported separately
    std::unique_ptr<pack::PackFile> p = pack::PackFile::open(path, err, po);
    if (!p) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
    std::printf("== maavo-inspect: %s ==\nmaavo pack v0, %llu bytes (%s)\n", path.c_str(),
                static_cast<unsigned long long>(p->file_size()), gb(p->file_size()).c_str());
    std::printf("arch %s; header %llu bytes; data_start %llu\n", p->arch().c_str(),
                static_cast<unsigned long long>(p->header_bytes()), static_cast<unsigned long long>(p->data_start()));
    if (const mj::Value* src = p->header().find("source"))
        if (const mj::Value* sh = src->find("shards"))
            for (const mj::Value& s : sh->items())
                std::printf("source shard %lld: %s (%lld bytes, sha256 %s)\n", s.find("index")->as_integer(),
                            s.find("path")->as_string().c_str(), s.find("size")->as_integer(),
                            s.find("sha256")->as_string().c_str());
    std::printf("\n== Regions (offsets relative to data_start) ==\n");
    if (const mj::Value* rs = p->header().find("regions"))
        for (const auto& [name, r] : rs->members())
            std::printf("%-12s offset %14lld bytes %14lld entries %8lld\n", name.c_str(), r.find("offset")->as_integer(),
                        r.find("bytes")->as_integer(), r.find("count")->as_integer());
    std::printf("\n== KV pairs ==\n");
    if (const mj::Value* m = p->header().find("model"))
        if (const mj::Value* kv = m->find("kv"))
            for (const auto& [key, e] : kv->members()) {
                const std::string ty = e.find("type")->as_string();
                std::string val;
                if (const mj::Value* r = e.find("region"))
                    val = "region " + r->find("dtype")->as_string() + " x" + std::to_string(r->find("count")->as_integer()) +
                          " (" + std::to_string(r->find("bytes")->as_integer()) + " bytes @ " + std::to_string(r->find("offset")->as_integer()) + ")";
                else if (const mj::Value* v = e.find("value")) {
                    if (v->is_string()) val = "\"" + trunc_str(v->as_string(), 110) + "\"";
                    else if (v->is_bool()) val = v->as_bool() ? "true" : "false";
                    else val = v->dump(0);
                } else if (const mj::Value* vs = e.find("values")) {
                    val = "array<" + e.find("elem_type")->as_string() + ">[" + std::to_string(vs->items().size()) + "] " + trunc_str(vs->dump(0), 100);
                }
                std::printf("%-48s %-7s %s\n", key.c_str(), ty.c_str(), val.c_str());
            }
    std::map<std::string, Totals> by_role;
    int flagged = 0;
    if (tensors) std::printf("\n== Tensors ==\n%-44s %-10s %-22s %14s %-12s %14s\n", "name", "type", "shape", "bytes", "role", "offset");
    for (const pack::PackTensor& t : p->tensors()) {
        if (tensors)
            std::printf("%-44s %-10s %-22s %14llu %-12s %14s\n", t.name.c_str(), t.type->name, shape_str(t.ne, t.n_dims).c_str(),
                        static_cast<unsigned long long>(t.bytes), pack::role_name(t.role),
                        t.has_data ? std::to_string(t.offset).c_str() : (t.role == pack::Role::Engram ? "(reference)" : "(in units)"));
        Totals& x = by_role[pack::role_name(t.role)];
        ++x.n;
        x.bytes += t.bytes;
    }
    std::printf("\n== Per-role totals (GB = 1e9 bytes) ==\n");
    std::uint64_t total = 0;
    for (const auto& [role, x] : by_role) {
        std::printf("%-12s %6llu tensors %16llu bytes   %s\n", role.c_str(), static_cast<unsigned long long>(x.n),
                    static_cast<unsigned long long>(x.bytes), gb(x.bytes).c_str());
        total += x.bytes;
    }
    std::printf("%-12s %6s         %16llu bytes   %s\n", "total", "", static_cast<unsigned long long>(total), gb(total).c_str());
    std::printf("\n== Expert units ==\n");
    const auto layers = p->expert_layers();
    std::uint64_t unit_total = 0;
    for (int l : layers) {
        const std::uint64_t ub = p->unit_bytes(l), n = p->n_experts(l);
        unit_total += ub * n;
        const auto u0 = p->expert_unit(l, 0);
        std::printf("layer %2d: %3llu experts, unit_bytes %8llu, gate %s/%llu up %s/%llu down %s/%llu\n", l,
                    static_cast<unsigned long long>(n), static_cast<unsigned long long>(ub),
                    quant::type_name(u0->gate.type_id).c_str(), static_cast<unsigned long long>(u0->gate.bytes),
                    quant::type_name(u0->up.type_id).c_str(), static_cast<unsigned long long>(u0->up.bytes),
                    quant::type_name(u0->down.type_id).c_str(), static_cast<unsigned long long>(u0->down.bytes));
    }
    std::printf("expert region total: %zu layers, %llu bytes (%s)\n", layers.size(),
                static_cast<unsigned long long>(unit_total), gb(unit_total).c_str());
    if (p->engram().present) {
        const pack::EngramRef& e = p->engram();
        std::printf("\n== Engram reference (not copied) ==\n%s: %s shape %s, %llu bytes (%s)\n  shard %u: %s (recorded size %llu), file offset %llu\n",
                    e.tensor.c_str(), quant::type_name(e.type_id).c_str(), shape_str(e.ne, e.n_dims).c_str(),
                    static_cast<unsigned long long>(e.bytes), gb(e.bytes).c_str(), e.shard_index, e.shard_path.c_str(),
                    static_cast<unsigned long long>(e.shard_size), static_cast<unsigned long long>(e.offset));
    }
    return flagged;
}

} // namespace

int main(int argc, char** argv) {
    std::string path;
    bool tensors = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-tensors") tensors = false;
        else if (a == "-h" || a == "--help") {
            std::printf("usage: maavo-inspect <gguf shard1 | .maavo pack> [--no-tensors]\n");
            return 0;
        } else if (!a.empty() && a[0] == '-') { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
        else if (path.empty()) path = a;
        else { std::fprintf(stderr, "usage: maavo-inspect <gguf or pack> [--no-tensors]\n"); return 2; }
    }
    if (path.empty()) { std::fprintf(stderr, "usage: maavo-inspect <gguf or pack> [--no-tensors]\n"); return 2; }
    char magic[8] = {0};
    if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
        const std::size_t n = std::fread(magic, 1, 8, f);
        std::fclose(f);
        if (n < 4) { std::fprintf(stderr, "error: %s is too short to be a GGUF or pack\n", path.c_str()); return 1; }
    } else {
        std::fprintf(stderr, "error: cannot open %s\n", path.c_str());
        return 1;
    }
    if (std::memcmp(magic, pack::kMagic, 8) == 0) return inspect_pack(path, tensors);
    if (std::memcmp(magic, "GGUF", 4) == 0) return inspect_gguf(path, tensors);
    std::fprintf(stderr, "error: %s is neither a GGUF (magic GGUF) nor a maavo pack (magic MAAVOPK)\n", path.c_str());
    return 1;
}
