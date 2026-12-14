#include "core/pack/layout.h"

#include <algorithm>
#include <climits>
#include <filesystem>
#include <map>

#include "core/pack/format.h"

namespace maavo::pack {

namespace {

namespace fs = std::filesystem;

std::string abs_path(const std::string& p) {
    std::error_code ec;
    const fs::path a = fs::absolute(fs::path(p), ec);
    return ec ? p : a.lexically_normal().string();
}

mj::Value shape_json(const std::uint64_t* ne, int n) {
    mj::Value a = mj::Value::array();
    for (int i = 0; i < n; ++i) a.push_back(exact_u64(ne[i]));
    return a;
}

constexpr const char* kPartNames[3] = {"gate", "up", "down"};

int part_index(ExpertPart p) { return p == ExpertPart::Gate ? 0 : (p == ExpertPart::Up ? 1 : 2); }

} // namespace

std::vector<SourceShard> source_shards(const gguf::GgufFile& g) {
    std::vector<SourceShard> out;
    for (const gguf::ShardInfo& s : g.shards()) {
        SourceShard x;
        x.path = abs_path(s.path);
        x.file = fs::path(s.path).filename().string();
        x.size = s.file_size;
        out.push_back(std::move(x));
    }
    return out;
}

bool build_plan(const gguf::GgufFile& g, const std::string& gguf_path,
                PackPlan& plan, std::string& error) {
    plan = PackPlan();
    plan.gguf = &g;
    plan.gguf_path = gguf_path;

    const auto& tensors = g.tensors();
    std::vector<std::string> names;
    names.reserve(tensors.size());
    for (const auto& t : tensors) names.push_back(t.name);
    ClassifyResult cr;
    {
        std::vector<Classified> cls;
        if (!classify_tensors(names, cls, error)) return false;
        plan.classes = cls;
        cr = classify_tensors_lenient(names);  // for mtp_layers
        plan.mtp_layers = cr.mtp_layers;
    }

    // ---- validation of tensor kinds
    for (std::size_t k = 0; k < tensors.size(); ++k) {
        const gguf::TensorInfo& t = tensors[k];
        const Classified& c = plan.classes[k];
        if (!t.size_known) {
            error = "tensor '" + t.name + "' has unknown ggml type id " + std::to_string(t.type_id) +
                    ": cannot pack a tensor whose size is unknown (unknown types fail loudly)";
            return false;
        }
        if (c.role == Role::Vision) {
            error = "tensor '" + t.name + "' is a vision tensor; pack v0 does not pack vision "
                    "(vision weights come from the mmproj file and go to a separate *.vision.maavo)";
            return false;
        }
        if (c.role == Role::Engram) {
            if (plan.engram.src) {
                error = "more than one engram tensor ('" + plan.engram.src->name + "' and '" + t.name + "')";
                return false;
            }
            plan.engram.src = &t;
        }
    }

    // ---- model arch
    {
        const auto arch = g.kv_string("general.architecture");
        if (!arch || arch->empty()) {
            error = "KV general.architecture is missing or not a string";
            return false;
        }
    }

    // ---- expert layers
    struct Trio { const gguf::TensorInfo* p[3] = {nullptr, nullptr, nullptr}; };
    std::map<int, Trio> trios;
    for (std::size_t k = 0; k < tensors.size(); ++k) {
        const Classified& c = plan.classes[k];
        if (c.role != Role::ExpertUnit) continue;
        const int pi = part_index(c.part);
        Trio& tr = trios[c.layer];
        if (tr.p[pi]) {
            error = "layer " + std::to_string(c.layer) + ": duplicate expert " + kPartNames[pi] + " tensor";
            return false;
        }
        tr.p[pi] = &tensors[k];
    }
    for (auto& [layer, tr] : trios) {
        ExpertLayerPlan lp;
        lp.layer = layer;
        lp.is_mtp = std::find(plan.mtp_layers.begin(), plan.mtp_layers.end(), layer) != plan.mtp_layers.end();
        for (int pi = 0; pi < 3; ++pi) {
            const gguf::TensorInfo* t = tr.p[pi];
            if (!t) {
                error = "layer " + std::to_string(layer) + ": missing expert " + kPartNames[pi] + " tensor";
                return false;
            }
            if (t->n_dims != 3 || t->ne[3] != 1) {
                error = "tensor '" + t->name + "': expert tensors must be 3D (ne0, ne1, n_experts); got " +
                        std::to_string(t->n_dims) + " dims";
                return false;
            }
            const std::uint64_t n_exp = t->ne[2];
            if (n_exp == 0 || n_exp > 65535) {
                error = "tensor '" + t->name + "': implausible expert count " + std::to_string(n_exp);
                return false;
            }
            if (pi == 0) lp.n_experts = static_cast<std::uint32_t>(n_exp);
            else if (lp.n_experts != n_exp) {
                error = "layer " + std::to_string(layer) + ": expert tensors disagree on the expert count (" +
                        std::to_string(lp.n_experts) + " vs " + std::to_string(n_exp) + ")";
                return false;
            }
            if (t->n_bytes % n_exp != 0) {
                error = "tensor '" + t->name + "': byte size is not divisible by the expert count";
                return false;
            }
            lp.part[pi].src = t;
            lp.part[pi].bytes = t->n_bytes / n_exp;
            lp.part[pi].ne0 = t->ne[0];
            lp.part[pi].ne1 = t->ne[1];
        }
        std::uint64_t off = 0;
        for (int pi = 0; pi < 3; ++pi) {
            off = align_up(off, kTensorAlign);
            lp.part[pi].offset_in_unit = off;
            off += lp.part[pi].bytes;
        }
        lp.unit_bytes = align_up(off, kRegionAlign);
        lp.storage_order.resize(lp.n_experts);
        for (std::uint32_t e = 0; e < lp.n_experts; ++e) lp.storage_order[e] = e;
        plan.expert_layers.push_back(std::move(lp));
    }

    // ---- copied tensors: token_embd, dense, mtp
    struct Item { const gguf::TensorInfo* t; Classified c; int region_rank; };
    std::vector<Item> items;
    for (std::size_t k = 0; k < tensors.size(); ++k) {
        const Classified& c = plan.classes[k];
        if (c.role == Role::Dense) items.push_back({&tensors[k], c, 1});
        else if (c.role == Role::TokenEmbd) items.push_back({&tensors[k], c, 0});
        else if (c.role == Role::Mtp) items.push_back({&tensors[k], c, 2});
    }
    std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        if (a.region_rank != b.region_rank) return a.region_rank < b.region_rank;
        const int la = a.c.layer < 0 ? INT_MAX : a.c.layer;   // head tensors after all layers
        const int lb = b.c.layer < 0 ? INT_MAX : b.c.layer;
        if (la != lb) return la < lb;
        if (a.c.rank != b.c.rank) return a.c.rank < b.c.rank;
        return a.t->name < b.t->name;
    });

    // ---- KV regions
    std::vector<KvRegionPlan> kvr;
    for (const gguf::Kv& kv : g.kvs()) {
        if (!kv_uses_region(kv)) continue;
        KvRegionPlan p;
        p.kv = &kv;
        if (!kv_region_spec(kv, p.spec, error)) return false;
        kvr.push_back(std::move(p));
    }

    // ---- assign offsets, region by region
    std::uint64_t cursor = 0;
    auto open_region = [&](const char* name) {
        cursor = align_up(cursor, kRegionAlign);
        RegionPlan r;
        r.name = name;
        r.offset = cursor;
        plan.regions.push_back(r);
    };
    auto close_region = [&]() {
        RegionPlan& r = plan.regions.back();
        r.bytes = cursor - r.offset;
    };

    if (!kvr.empty()) {
        open_region("kvdata");
        for (KvRegionPlan& p : kvr) {
            cursor = align_up(cursor, kKvArrayAlign);
            p.offset = cursor;
            cursor += p.spec.bytes;
        }
        plan.regions.back().count = kvr.size();
        close_region();
        plan.kv_regions = std::move(kvr);
    }
    static const char* const kCopiedRegions[3] = {"token_embd", "dense", "mtp"};
    for (int rr = 0; rr < 3; ++rr) {
        bool any = false;
        for (const Item& it : items) any = any || it.region_rank == rr;
        if (!any) continue;
        open_region(kCopiedRegions[rr]);
        std::uint64_t n = 0;
        for (const Item& it : items) {
            if (it.region_rank != rr) continue;
            cursor = align_up(cursor, kTensorAlign);
            TensorPlan tp;
            tp.src = it.t;
            tp.cls = it.c;
            tp.region = kCopiedRegions[rr];
            tp.offset = cursor;
            cursor += it.t->n_bytes;
            plan.tensors.push_back(tp);
            ++n;
        }
        plan.regions.back().count = n;
        close_region();
    }
    if (!plan.expert_layers.empty()) {
        open_region("experts");
        std::uint64_t n = 0;
        for (ExpertLayerPlan& lp : plan.expert_layers) {
            cursor = align_up(cursor, kRegionAlign);
            lp.offset = cursor;
            cursor += static_cast<std::uint64_t>(lp.n_experts) * lp.unit_bytes;
            n += lp.n_experts;
        }
        plan.regions.back().count = n;
        close_region();
    }
    plan.data_bytes = align_up(cursor, kRegionAlign);
    return true;
}

mj::Value header_value(const PackPlan& plan) {
    const gguf::GgufFile& g = *plan.gguf;
    mj::Value root = mj::Value::object();
    root.set("format", mj::Value::string("maavo-pack"));
    root.set("version", mj::Value::integer(kFormatVersion));
    {
        mj::Value a = mj::Value::object();
        a.set("region", mj::Value::integer(kRegionAlign));
        a.set("tensor", mj::Value::integer(kTensorAlign));
        a.set("expert_unit", mj::Value::integer(kRegionAlign));
        a.set("kv_array", mj::Value::integer(kKvArrayAlign));
        root.set("alignment", std::move(a));
        root.set("offsets_relative_to", mj::Value::string("data_start = 16 + header_bytes"));
    }
    // ---- model
    {
        mj::Value m = mj::Value::object();
        m.set("arch", mj::Value::string(std::string(*g.kv_string("general.architecture"))));
        mj::Value kvs = mj::Value::object();
        for (const gguf::Kv& kv : g.kvs()) {
            const KvRegionPlan* rp = nullptr;
            for (const KvRegionPlan& r : plan.kv_regions)
                if (r.kv == &kv) { rp = &r; break; }
            kvs.set(kv.key, kv_to_json(kv, rp ? &rp->spec : nullptr, rp ? rp->offset : 0));
        }
        m.set("kv", std::move(kvs));
        root.set("model", std::move(m));
    }
    // ---- source
    {
        mj::Value src = mj::Value::object();
        mj::Value shards = mj::Value::array();
        const auto ss = source_shards(g);
        for (std::size_t i = 0; i < ss.size(); ++i) {
            mj::Value s = mj::Value::object();
            s.set("index", mj::Value::integer(static_cast<long long>(i + 1)));
            s.set("path", mj::Value::string(ss[i].path));
            s.set("file", mj::Value::string(ss[i].file));
            s.set("size", exact_u64(ss[i].size));
            s.set("sha256", mj::Value::string("not computed"));
            shards.push_back(std::move(s));
        }
        src.set("shards", std::move(shards));
        root.set("source", std::move(src));
    }
    // ---- regions
    {
        mj::Value rs = mj::Value::object();
        for (const RegionPlan& r : plan.regions) {
            mj::Value o = mj::Value::object();
            o.set("offset", exact_u64(r.offset));
            o.set("bytes", exact_u64(r.bytes));
            o.set("count", exact_u64(r.count));
            rs.set(r.name, std::move(o));
        }
        root.set("regions", std::move(rs));
        root.set("data_bytes", exact_u64(plan.data_bytes));
    }
    // ---- tensors (every GGUF tensor, in GGUF order)
    {
        std::map<const gguf::TensorInfo*, const TensorPlan*> copied;
        for (const TensorPlan& t : plan.tensors) copied[t.src] = &t;
        mj::Value arr = mj::Value::array();
        const auto& ts = g.tensors();
        for (std::size_t k = 0; k < ts.size(); ++k) {
            const gguf::TensorInfo& t = ts[k];
            const Classified& c = plan.classes[k];
            mj::Value o = mj::Value::object();
            o.set("name", mj::Value::string(t.name));
            o.set("ggml_type", mj::Value::string(quant::type_name(t.type_id)));
            o.set("type_id", mj::Value::integer(t.type_id));
            o.set("shape", shape_json(t.ne, static_cast<int>(t.n_dims)));
            o.set("bytes", exact_u64(t.n_bytes));
            o.set("role", mj::Value::string(role_name(c.role)));
            if (c.layer >= 0) o.set("layer", mj::Value::integer(c.layer));
            auto it = copied.find(&t);
            if (it != copied.end()) {
                o.set("region", mj::Value::string(it->second->region));
                o.set("offset", exact_u64(it->second->offset));
            } else if (c.role == Role::ExpertUnit) {
                o.set("region", mj::Value::string("experts"));
                o.set("part", mj::Value::string(expert_part_name(c.part)));
                o.set("offset", mj::Value::null());  // stored inside the expert units
            } else {
                o.set("region", mj::Value::string("engram"));
                o.set("offset", mj::Value::null());  // referenced, not copied
            }
            arr.push_back(std::move(o));
        }
        root.set("tensors", std::move(arr));
    }
    // ---- experts
    if (!plan.expert_layers.empty()) {
        mj::Value ex = mj::Value::object();
        ex.set("n_layers", mj::Value::integer(static_cast<long long>(plan.expert_layers.size())));
        ex.set("storage_order", mj::Value::string("expert_id"));
        mj::Value layers = mj::Value::array();
        for (const ExpertLayerPlan& lp : plan.expert_layers) {
            mj::Value l = mj::Value::object();
            l.set("layer", mj::Value::integer(lp.layer));
            l.set("mtp", mj::Value::boolean(lp.is_mtp));
            l.set("n_experts", mj::Value::integer(lp.n_experts));
            l.set("unit_bytes", exact_u64(lp.unit_bytes));
            l.set("offset", exact_u64(lp.offset));
            mj::Value parts = mj::Value::object();
            for (int pi = 0; pi < 3; ++pi) {
                const ExpertPartPlan& p = lp.part[pi];
                mj::Value o = mj::Value::object();
                o.set("type", mj::Value::string(quant::type_name(p.src->type_id)));
                o.set("type_id", mj::Value::integer(p.src->type_id));
                o.set("shape", [&] { mj::Value s = mj::Value::array(); s.push_back(exact_u64(p.ne0)); s.push_back(exact_u64(p.ne1)); return s; }());
                o.set("bytes", exact_u64(p.bytes));
                o.set("offset_in_unit", exact_u64(p.offset_in_unit));
                o.set("tensor", mj::Value::string(p.src->name));
                parts.set(kPartNames[pi], std::move(o));
            }
            l.set("parts", std::move(parts));
            mj::Value units = mj::Value::array();
            for (std::size_t pos = 0; pos < lp.storage_order.size(); ++pos) {
                const std::uint64_t uoff = lp.offset + pos * lp.unit_bytes;
                mj::Value u = mj::Value::object();
                u.set("expert_id", mj::Value::integer(lp.storage_order[pos]));
                u.set("offset", exact_u64(uoff));
                for (int pi = 0; pi < 3; ++pi) {
                    mj::Value o = mj::Value::object();
                    o.set("offset", exact_u64(uoff + lp.part[pi].offset_in_unit));
                    o.set("bytes", exact_u64(lp.part[pi].bytes));
                    o.set("type", mj::Value::string(quant::type_name(lp.part[pi].src->type_id)));
                    u.set(kPartNames[pi], std::move(o));
                }
                units.push_back(std::move(u));
            }
            l.set("units", std::move(units));
            layers.push_back(std::move(l));
        }
        ex.set("layers", std::move(layers));
        root.set("experts", std::move(ex));
    }
    // ---- engram (reference)
    if (plan.engram.src) {
        const gguf::TensorInfo& t = *plan.engram.src;
        const auto ss = source_shards(g);
        mj::Value e = mj::Value::object();
        e.set("tensor", mj::Value::string(t.name));
        e.set("shard_index", mj::Value::integer(static_cast<long long>(t.shard + 1)));
        e.set("shard_path", mj::Value::string(ss[t.shard].path));
        e.set("shard_file", mj::Value::string(ss[t.shard].file));
        e.set("shard_size", exact_u64(ss[t.shard].size));
        e.set("offset", exact_u64(t.file_offset));  // absolute offset inside the shard file
        e.set("bytes", exact_u64(t.n_bytes));
        e.set("type", mj::Value::string(quant::type_name(t.type_id)));
        e.set("type_id", mj::Value::integer(t.type_id));
        e.set("shape", shape_json(t.ne, static_cast<int>(t.n_dims)));
        root.set("engram", std::move(e));
    }
    return root;
}

bool finish_header(PackPlan& plan, std::string& error) {
    try {
        std::string j = header_value(plan).dump(0);
        const std::uint64_t total = align_up(kPrefixBytes + j.size(), kRegionAlign);
        plan.header_bytes = total - kPrefixBytes;
        j.resize(static_cast<std::size_t>(plan.header_bytes), ' ');
        plan.header_json = std::move(j);
    } catch (const std::exception& e) {
        error = std::string("building the pack header failed: ") + e.what();
        return false;
    }
    return true;
}

} // namespace maavo::pack
