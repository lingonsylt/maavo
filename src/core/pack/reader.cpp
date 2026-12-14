#include "core/pack/reader.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <set>

#include "core/pack/format.h"
#include "core/pack/kv_codec.h"

namespace maavo::pack {

namespace {

// JSON numbers up to 2^53 are numbers; larger exact values are decimal strings.
bool json_u64(const mj::Value* v, std::uint64_t& out) {
    if (!v) return false;
    if (v->is_number()) {
        if (!v->is_integer() || v->as_number() < 0) return false;
        out = static_cast<std::uint64_t>(v->as_integer());
        return true;
    }
    if (v->is_string() && !v->as_string().empty()) {
        const std::string& s = v->as_string();
        std::uint64_t acc = 0;
        for (char c : s) {
            if (c < '0' || c > '9') return false;
            const std::uint64_t d = static_cast<std::uint64_t>(c - '0');
            if (acc > (UINT64_MAX - d) / 10) return false;
            acc = acc * 10 + d;
        }
        out = acc;
        return true;
    }
    return false;
}
bool json_str(const mj::Value* v, std::string& out) {
    if (!v || !v->is_string()) return false;
    out = v->as_string();
    return true;
}

Role role_from_name(const std::string& n, bool& ok) {
    ok = true;
    if (n == "dense") return Role::Dense;
    if (n == "expert_unit") return Role::ExpertUnit;
    if (n == "engram") return Role::Engram;
    if (n == "token_embd") return Role::TokenEmbd;
    if (n == "mtp") return Role::Mtp;
    if (n == "vision") return Role::Vision;
    ok = false;
    return Role::Dense;
}
ExpertPart part_from_name(const std::string& n, bool& ok) {
    ok = true;
    if (n == "gate") return ExpertPart::Gate;
    if (n == "up") return ExpertPart::Up;
    if (n == "down") return ExpertPart::Down;
    ok = false;
    return ExpertPart::None;
}

} // namespace

struct PackOpener {
    static bool parse(PackFile& f, const PackOpenOptions& opt, std::string& error) {
        const std::string& P = f.path_;
        auto bad = [&](const std::string& m) { error = P + ": " + m; return false; };
        const std::uint64_t size = f.map_.size;
        const std::uint8_t* b = f.base();
        if (size < kPrefixBytes || std::memcmp(b, kMagic, 8) != 0) return bad("not a maavo pack (bad magic)");
        std::uint32_t ver, hb;
        std::memcpy(&ver, b + 8, 4);
        std::memcpy(&hb, b + 12, 4);
        if (ver != kFormatVersion)
            return bad("unsupported pack version " + std::to_string(ver) + " (this reader handles version 0)");
        if ((kPrefixBytes + hb) % kRegionAlign != 0) return bad("header size is not 4096-aligned");
        if (kPrefixBytes + hb > size) return bad("file is truncated inside the header");
        f.header_bytes_ = hb;
        std::string text(reinterpret_cast<const char*>(b + kPrefixBytes), hb);
        std::string perr;
        if (!mj::parse(text, f.header_, perr)) return bad("header JSON is malformed: " + perr);
        const mj::Value& H = f.header_;
        if (!H.is_object()) return bad("header is not a JSON object");
        std::string s;
        if (!json_str(H.find("format"), s) || s != "maavo-pack") return bad("header 'format' is not maavo-pack");
        std::uint64_t u = 0;
        if (!json_u64(H.find("version"), u) || u != kFormatVersion) return bad("header 'version' mismatch");
        std::uint64_t data_bytes = 0;
        if (!json_u64(H.find("data_bytes"), data_bytes)) return bad("header lacks data_bytes");
        if (data_bytes % kRegionAlign != 0) return bad("data_bytes is not 4096-aligned");
        if (kPrefixBytes + hb + data_bytes != size)
            return bad("file size " + std::to_string(size) + " does not match header (expected " +
                       std::to_string(kPrefixBytes + hb + data_bytes) + "): truncated or corrupt");

        // ---- regions
        const mj::Value* regions = H.find("regions");
        if (!regions || !regions->is_object()) return bad("header lacks 'regions'");
        for (const auto& [name, r] : regions->members()) {
            std::uint64_t off, by;
            if (!json_u64(r.find("offset"), off) || !json_u64(r.find("bytes"), by))
                return bad("region '" + name + "' is malformed");
            if (off % kRegionAlign != 0) return bad("region '" + name + "' is not 4096-aligned");
            if (off > data_bytes || by > data_bytes - off) return bad("region '" + name + "' exceeds the data section");
        }

        // ---- tensors
        const mj::Value* ts = H.find("tensors");
        if (!ts || !ts->is_array()) return bad("header lacks 'tensors'");
        f.tensors_.reserve(ts->items().size());
        for (const mj::Value& t : ts->items()) {
            PackTensor pt;
            std::string tname, rname, tyname;
            std::uint64_t type_id = 0;
            if (!json_str(t.find("name"), pt.name) || !json_u64(t.find("type_id"), type_id) ||
                !json_u64(t.find("bytes"), pt.bytes) || !json_str(t.find("role"), rname) ||
                !json_str(t.find("ggml_type"), tyname))
                return bad("a tensor entry is malformed");
            pt.type_id = static_cast<std::uint32_t>(type_id);
            pt.type = quant::type_info(pt.type_id);
            if (!pt.type) return bad("tensor '" + pt.name + "': unknown ggml type id " + std::to_string(type_id));
            if (tyname != pt.type->name) return bad("tensor '" + pt.name + "': ggml_type name disagrees with type_id");
            bool ok = false;
            pt.role = role_from_name(rname, ok);
            if (!ok) return bad("tensor '" + pt.name + "': unknown role '" + rname + "'");
            const mj::Value* sh = t.find("shape");
            if (!sh || !sh->is_array() || sh->items().empty() || sh->items().size() > 4)
                return bad("tensor '" + pt.name + "': bad shape");
            pt.n_dims = static_cast<std::uint32_t>(sh->items().size());
            for (std::size_t d = 0; d < sh->items().size(); ++d)
                if (!json_u64(&sh->items()[d], pt.ne[d])) return bad("tensor '" + pt.name + "': bad shape");
            std::uint64_t expect = 0;
            std::string qerr;
            if (!quant::tensor_bytes(pt.type_id, pt.ne, expect, qerr)) return bad("tensor '" + pt.name + "': " + qerr);
            if (expect != pt.bytes) return bad("tensor '" + pt.name + "': byte count disagrees with type and shape");
            if (const mj::Value* l = t.find("layer")) {
                std::uint64_t lv;
                if (!json_u64(l, lv)) return bad("tensor '" + pt.name + "': bad layer");
                pt.layer = static_cast<int>(lv);
            }
            if (const mj::Value* p = t.find("part")) {
                std::string pn;
                bool pk = false;
                if (!json_str(p, pn)) return bad("tensor '" + pt.name + "': bad part");
                pt.part = part_from_name(pn, pk);
                if (!pk) return bad("tensor '" + pt.name + "': unknown part '" + pn + "'");
            }
            const mj::Value* off = t.find("offset");
            if (off && !off->is_null()) {
                if (!json_u64(off, pt.offset)) return bad("tensor '" + pt.name + "': bad offset");
                if (pt.offset % kTensorAlign != 0) return bad("tensor '" + pt.name + "': offset not 256-aligned");
                if (pt.offset > data_bytes || pt.bytes > data_bytes - pt.offset)
                    return bad("tensor '" + pt.name + "': data extends past the end of the file");
                pt.has_data = true;
                pt.data = f.base() + f.data_start() + pt.offset;
            }
            if (!f.tensor_index_.emplace(pt.name, f.tensors_.size()).second)
                return bad("duplicate tensor name '" + pt.name + "'");
            f.tensors_.push_back(std::move(pt));
        }

        // ---- experts
        if (const mj::Value* ex = H.find("experts")) {
            const mj::Value* layers = ex->find("layers");
            if (!layers || !layers->is_array()) return bad("'experts.layers' missing");
            std::set<int> seen;
            for (const mj::Value& L : layers->items()) {
                PackFile::ExpertLayer el;
                std::uint64_t layer, nexp;
                if (!json_u64(L.find("layer"), layer) || !json_u64(L.find("n_experts"), nexp) ||
                    !json_u64(L.find("unit_bytes"), el.unit_bytes) || !json_u64(L.find("offset"), el.offset))
                    return bad("an experts layer entry is malformed");
                el.layer = static_cast<int>(layer);
                el.n_experts = static_cast<std::uint32_t>(nexp);
                if (!seen.insert(el.layer).second) return bad("duplicate experts layer " + std::to_string(layer));
                if (el.unit_bytes == 0 || el.unit_bytes % kRegionAlign != 0)
                    return bad("layer " + std::to_string(layer) + ": unit_bytes is not a multiple of 4096");
                if (el.offset % kRegionAlign != 0) return bad("layer " + std::to_string(layer) + ": offset not 4096-aligned");
                if (nexp == 0 || nexp > 65535) return bad("layer " + std::to_string(layer) + ": bad expert count");
                if (el.offset > data_bytes || nexp * el.unit_bytes > data_bytes - el.offset)
                    return bad("layer " + std::to_string(layer) + ": units extend past the end of the file");
                const mj::Value* parts = L.find("parts");
                const mj::Value* units = L.find("units");
                if (!parts || !units || !units->is_array() || units->items().size() != nexp)
                    return bad("layer " + std::to_string(layer) + ": parts/units missing or wrong length");
                static const char* const pn[3] = {"gate", "up", "down"};
                struct PartMeta { std::uint64_t type, ne0, ne1, bytes, off; } pm[3];
                for (int pi = 0; pi < 3; ++pi) {
                    const mj::Value* p = parts->find(pn[pi]);
                    const mj::Value* shp = p ? p->find("shape") : nullptr;
                    if (!p || !shp || !shp->is_array() || shp->items().size() != 2 ||
                        !json_u64(p->find("type_id"), pm[pi].type) || !json_u64(&shp->items()[0], pm[pi].ne0) ||
                        !json_u64(&shp->items()[1], pm[pi].ne1) || !json_u64(p->find("bytes"), pm[pi].bytes) ||
                        !json_u64(p->find("offset_in_unit"), pm[pi].off))
                        return bad("layer " + std::to_string(layer) + ": malformed part '" + pn[pi] + "'");
                    if (pm[pi].off % kTensorAlign != 0 || pm[pi].off + pm[pi].bytes > el.unit_bytes)
                        return bad("layer " + std::to_string(layer) + ": part '" + pn[pi] + "' violates alignment or unit bounds");
                    std::uint64_t row = 0;
                    std::string qerr;
                    if (!quant::row_bytes(static_cast<std::uint32_t>(pm[pi].type), pm[pi].ne0, row, qerr))
                        return bad("layer " + std::to_string(layer) + ": part '" + pn[pi] + "': " + qerr);
                    if (row * pm[pi].ne1 != pm[pi].bytes)
                        return bad("layer " + std::to_string(layer) + ": part '" + pn[pi] + "' size disagrees with its shape");
                }
                el.by_id.resize(nexp);
                std::vector<bool> filled(nexp, false);
                std::vector<bool> slot_used(nexp, false);
                el.storage_order.reserve(nexp);
                for (const mj::Value& U : units->items()) {
                    std::uint64_t id, uoff;
                    if (!json_u64(U.find("expert_id"), id) || !json_u64(U.find("offset"), uoff))
                        return bad("layer " + std::to_string(layer) + ": malformed unit entry");
                    if (id >= nexp || filled[id])
                        return bad("layer " + std::to_string(layer) + ": expert_id " + std::to_string(id) +
                                   " is out of range or duplicated");
                    if (uoff % kRegionAlign != 0 || uoff < el.offset ||
                        uoff + el.unit_bytes > el.offset + nexp * el.unit_bytes)
                        return bad("layer " + std::to_string(layer) + ": unit offset out of range or misaligned");
                    const std::uint64_t slot = (uoff - el.offset) / el.unit_bytes;
                    if ((uoff - el.offset) % el.unit_bytes != 0 || slot >= nexp || slot_used[slot])
                        return bad("layer " + std::to_string(layer) + ": unit slot misaligned or used twice");
                    slot_used[slot] = true;
                    filled[id] = true;
                    el.storage_order.push_back(static_cast<std::uint32_t>(id));
                    ExpertUnitView v;
                    v.expert_id = static_cast<std::uint32_t>(id);
                    v.layer = el.layer;
                    v.offset = uoff;
                    v.unit_bytes = el.unit_bytes;
                    v.unit = f.base() + f.data_start() + uoff;
                    ExpertPartView* dst[3] = {&v.gate, &v.up, &v.down};
                    for (int pi = 0; pi < 3; ++pi) {
                        const mj::Value* pe = U.find(pn[pi]);
                        std::uint64_t po, pb;
                        if (!pe || !json_u64(pe->find("offset"), po) || !json_u64(pe->find("bytes"), pb))
                            return bad("layer " + std::to_string(layer) + ": malformed unit part");
                        if (pb != pm[pi].bytes || po != uoff + pm[pi].off)
                            return bad("layer " + std::to_string(layer) + ": unit part disagrees with the layer's part layout");
                        dst[pi]->data = f.base() + f.data_start() + po;
                        dst[pi]->bytes = pb;
                        dst[pi]->offset = po;
                        dst[pi]->type_id = static_cast<std::uint32_t>(pm[pi].type);
                        dst[pi]->ne0 = pm[pi].ne0;
                        dst[pi]->ne1 = pm[pi].ne1;
                    }
                    el.by_id[id] = v;
                }
                f.expert_layers_.push_back(std::move(el));
            }
            std::sort(f.expert_layers_.begin(), f.expert_layers_.end(),
                      [](const auto& a, const auto& c) { return a.layer < c.layer; });
        }

        // ---- engram
        if (const mj::Value* e = H.find("engram")) {
            EngramRef& r = f.engram_;
            std::uint64_t si, ty;
            if (!json_str(e->find("tensor"), r.tensor) || !json_u64(e->find("shard_index"), si) ||
                !json_str(e->find("shard_path"), r.shard_path) || !json_str(e->find("shard_file"), r.shard_file) ||
                !json_u64(e->find("shard_size"), r.shard_size) || !json_u64(e->find("offset"), r.offset) ||
                !json_u64(e->find("bytes"), r.bytes) || !json_u64(e->find("type_id"), ty))
                return bad("'engram' reference is malformed");
            r.shard_index = static_cast<std::uint32_t>(si);
            r.type_id = static_cast<std::uint32_t>(ty);
            const mj::Value* sh = e->find("shape");
            if (!sh || !sh->is_array() || sh->items().empty() || sh->items().size() > 4)
                return bad("'engram' shape is malformed");
            r.n_dims = static_cast<std::uint32_t>(sh->items().size());
            for (std::size_t d = 0; d < sh->items().size(); ++d)
                if (!json_u64(&sh->items()[d], r.ne[d])) return bad("'engram' shape is malformed");
            r.present = true;
            if (r.offset > r.shard_size || r.bytes > r.shard_size - r.offset)
                return bad("'engram' reference extends past its recorded shard size");
            if (opt.resolve_engram && !resolve_engram(f, opt, error)) return false;
        }
        return true;
    }

    static bool resolve_engram(PackFile& f, const PackOpenOptions& opt, std::string& error) {
        namespace fs = std::filesystem;
        const EngramRef& r = f.engram_;
        std::string path = r.shard_path;
        std::error_code ec;
        if (!fs::exists(path, ec)) {
            if (opt.engram_dir.empty()) {
                error = f.path_ + ": the engram shard is missing: " + r.shard_path +
                        " (pass the directory holding " + r.shard_file + " as the engram directory to override)";
                return false;
            }
            path = (fs::path(opt.engram_dir) / r.shard_file).string();
            if (!fs::exists(path, ec)) {
                error = f.path_ + ": the engram shard is missing at " + r.shard_path + " and at " + path;
                return false;
            }
        }
        gguf::OpenOptions go;
        go.resolve_shards = false;
        std::string gerr;
        std::unique_ptr<gguf::GgufFile> g = gguf::GgufFile::open(path, gerr, go);
        if (!g) {
            error = f.path_ + ": cannot open the engram shard: " + gerr;
            return false;
        }
        if (g->shards().front().file_size != r.shard_size) {
            error = f.path_ + ": engram shard " + path + " has size " + std::to_string(g->shards().front().file_size) +
                    ", the pack recorded " + std::to_string(r.shard_size) + " (a different file)";
            return false;
        }
        const gguf::TensorInfo* t = g->find_tensor(r.tensor);
        if (!t) {
            error = f.path_ + ": tensor '" + r.tensor + "' is not in the engram shard " + path;
            return false;
        }
        bool same = t->type_id == r.type_id && t->file_offset == r.offset && t->size_known &&
                    t->n_bytes == r.bytes && t->n_dims == r.n_dims;
        for (int d = 0; d < 4; ++d) same = same && t->ne[d] == r.ne[d];
        if (!same) {
            error = f.path_ + ": engram shard " + path + " disagrees with the recorded reference (type, shape, offset or size)";
            return false;
        }
        f.engram_data_ = t->data;
        f.engram_path_ = path;
        f.engram_gguf_ = std::move(g);
        return true;
    }
};

std::unique_ptr<PackFile> PackFile::open(const std::string& path, std::string& error,
                                         const PackOpenOptions& opt) {
    error.clear();
    std::unique_ptr<PackFile> f(new PackFile());
    f->path_ = path;
    platform::MapResult mr = platform::map_file_readonly(path);
    if (!mr.ok) {
        error = mr.error;
        return nullptr;
    }
    f->map_ = mr.file;
    try {
        if (!PackOpener::parse(*f, opt, error)) return nullptr;
    } catch (const std::exception& e) {
        error = path + ": internal error while reading: " + e.what();
        return nullptr;
    }
    return f;
}

PackFile::~PackFile() {
    engram_gguf_.reset();
    platform::unmap_file(map_);
}

const PackTensor* PackFile::find_tensor(const std::string& name) const {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

std::vector<int> PackFile::expert_layers() const {
    std::vector<int> v;
    for (const ExpertLayer& l : expert_layers_) v.push_back(l.layer);
    return v;
}
std::uint32_t PackFile::n_experts(int layer) const {
    for (const ExpertLayer& l : expert_layers_) if (l.layer == layer) return l.n_experts;
    return 0;
}
std::uint64_t PackFile::unit_bytes(int layer) const {
    for (const ExpertLayer& l : expert_layers_) if (l.layer == layer) return l.unit_bytes;
    return 0;
}
const std::vector<std::uint32_t>& PackFile::storage_order(int layer) const {
    static const std::vector<std::uint32_t> empty;
    for (const ExpertLayer& l : expert_layers_) if (l.layer == layer) return l.storage_order;
    return empty;
}
std::optional<ExpertUnitView> PackFile::expert_unit(int layer, std::uint32_t expert_id) const {
    for (const ExpertLayer& l : expert_layers_) {
        if (l.layer != layer) continue;
        if (expert_id >= l.n_experts) return std::nullopt;
        return l.by_id[expert_id];
    }
    return std::nullopt;
}

const mj::Value* PackFile::model_kv(const std::string& key) const {
    const mj::Value* m = header_.find("model");
    const mj::Value* kv = m ? m->find("kv") : nullptr;
    return kv ? kv->find(key) : nullptr;
}
std::optional<std::string> PackFile::kv_string(const std::string& key) const {
    const mj::Value* e = model_kv(key);
    if (!e) return std::nullopt;
    const mj::Value* t = e->find("type");
    const mj::Value* v = e->find("value");
    if (!t || !t->is_string() || t->as_string() != "string" || !v || !v->is_string()) return std::nullopt;
    return v->as_string();
}
std::optional<std::uint64_t> PackFile::kv_u64(const std::string& key) const {
    const mj::Value* e = model_kv(key);
    if (!e) return std::nullopt;
    const mj::Value* t = e->find("type");
    if (!t || !t->is_string()) return std::nullopt;
    const std::string& ty = t->as_string();
    if (ty != "u8" && ty != "u16" && ty != "u32" && ty != "u64" && ty != "i8" && ty != "i16" &&
        ty != "i32" && ty != "i64")
        return std::nullopt;
    std::uint64_t u;
    if (!json_u64(e->find("value"), u)) return std::nullopt;
    return u;
}
std::optional<KvRegionView> PackFile::kv_region(const std::string& key) const {
    const mj::Value* e = model_kv(key);
    const mj::Value* r = e ? e->find("region") : nullptr;
    if (!r) return std::nullopt;
    KvRegionView v;
    std::uint64_t off;
    if (!json_str(r->find("dtype"), v.dtype) || !json_u64(r->find("offset"), off) ||
        !json_u64(r->find("bytes"), v.bytes) || !json_u64(r->find("count"), v.count))
        return std::nullopt;
    if (data_start() + off + v.bytes > map_.size) return std::nullopt;
    v.data = at(off);
    return v;
}
std::string PackFile::arch() const {
    const mj::Value* m = header_.find("model");
    const mj::Value* a = m ? m->find("arch") : nullptr;
    return a && a->is_string() ? a->as_string() : std::string();
}

} // namespace maavo::pack
