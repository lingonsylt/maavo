#include "core/pack/verify.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "core/pack/classify.h"
#include "core/pack/format.h"
#include "core/pack/kv_codec.h"

namespace maavo::pack {

namespace {

// Compares two byte ranges in 64 MiB steps; returns the first differing index or n.
std::uint64_t first_diff(const std::uint8_t* a, const std::uint8_t* b, std::uint64_t n) {
    constexpr std::uint64_t kStep = std::uint64_t{64} << 20;
    for (std::uint64_t i = 0; i < n; i += kStep) {
        const std::uint64_t c = std::min(kStep, n - i);
        if (std::memcmp(a + i, b + i, static_cast<std::size_t>(c)) == 0) continue;
        std::uint64_t k = i;
        while (a[k] == b[k]) ++k;
        return k;
    }
    return n;
}

struct SpanRec {
    std::uint64_t off, bytes;
    std::string what;
};

bool all_zero(const std::uint8_t* p, std::uint64_t n) {
    std::uint64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        std::uint64_t w;
        std::memcpy(&w, p + i, 8);
        if (w) return false;
    }
    for (; i < n; ++i)
        if (p[i]) return false;
    return true;
}

} // namespace

bool verify_pack(const PackFile& pack, const gguf::GgufFile& g,
                 const VerifyOptions& opt, VerifyReport& rep, std::string& error) {
    rep = VerifyReport();
    auto fail = [&](const std::string& m) { error = "verify: " + m; return false; };
    const auto& gt = g.tensors();

    // ---- the pack must describe exactly the GGUF's tensors, classified the same way
    if (pack.tensors().size() != gt.size())
        return fail("tensor count differs: pack " + std::to_string(pack.tensors().size()) +
                    ", GGUF " + std::to_string(gt.size()));
    std::vector<std::string> names;
    for (const auto& t : gt) names.push_back(t.name);
    std::vector<Classified> cls;
    if (!classify_tensors(names, cls, error)) return false;

    std::vector<SpanRec> spans;
    std::uint64_t engram_count = 0;
    int last_progress_layer = -2;

    for (std::size_t k = 0; k < gt.size(); ++k) {
        const gguf::TensorInfo& s = gt[k];
        const PackTensor* p = pack.find_tensor(s.name);
        if (!p) return fail("tensor '" + s.name + "' is missing from the pack");
        if (p->type_id != s.type_id || p->n_dims != s.n_dims || p->bytes != s.n_bytes)
            return fail("tensor '" + s.name + "': type, rank or size differs from the GGUF");
        for (int d = 0; d < 4; ++d)
            if (p->ne[d] != s.ne[d]) return fail("tensor '" + s.name + "': shape differs from the GGUF");
        if (p->role != cls[k].role || p->layer != cls[k].layer || p->part != cls[k].part)
            return fail("tensor '" + s.name + "': role/layer/part in the pack differs from the classifier");

        if (opt.progress && cls[k].layer != last_progress_layer && cls[k].layer >= 0 && cls[k].layer % 5 == 0) {
            std::fprintf(stderr, "\r  verifying layer %d ...", cls[k].layer);
            last_progress_layer = cls[k].layer;
        }

        if (cls[k].role == Role::Engram) {
            ++engram_count;
            const EngramRef& r = pack.engram();
            if (!r.present) return fail("the pack has no engram reference");
            if (r.tensor != s.name || r.type_id != s.type_id || r.bytes != s.n_bytes ||
                r.offset != s.file_offset || r.shard_index != s.shard + 1 || r.n_dims != s.n_dims)
                return fail("engram reference differs from the GGUF tensor '" + s.name + "'");
            for (int d = 0; d < 4; ++d)
                if (r.ne[d] != s.ne[d]) return fail("engram reference shape differs from the GGUF");
            rep.engram_checked = true;
            rep.engram_bytes = s.n_bytes;
            if (pack.engram_resolved()) {
                // Same file, never copied: compare a head and a tail window to prove
                // that the pack's own mapping resolves to the same bytes.
                const std::uint64_t w = std::min<std::uint64_t>(s.n_bytes, std::uint64_t{1} << 20);
                if (first_diff(pack.engram_data(), s.data, w) != w ||
                    first_diff(pack.engram_data() + (s.n_bytes - w), s.data + (s.n_bytes - w), w) != w)
                    return fail("the resolved engram bytes differ from the GGUF tensor");
                rep.engram_bytes_compared = true;
            } else {
                rep.notes.push_back("engram shard not resolved by the reader: reference compared by descriptor only");
            }
            continue;
        }

        if (cls[k].role == Role::ExpertUnit) {
            if (p->has_data) return fail("expert tensor '" + s.name + "' is recorded as a standalone copy");
            const std::uint32_t n = static_cast<std::uint32_t>(s.ne[2]);
            if (pack.n_experts(cls[k].layer) != n)
                return fail("layer " + std::to_string(cls[k].layer) + ": expert count differs from the GGUF");
            const std::uint64_t per = s.n_bytes / n;
            for (std::uint32_t e = 0; e < n; ++e) {
                const auto u = pack.expert_unit(cls[k].layer, e);
                if (!u) return fail("layer " + std::to_string(cls[k].layer) + ": expert " + std::to_string(e) + " has no unit");
                const ExpertPartView& pv = cls[k].part == ExpertPart::Gate ? u->gate
                                         : cls[k].part == ExpertPart::Up ? u->up : u->down;
                if (pv.bytes != per || pv.type_id != s.type_id || pv.ne0 != s.ne[0] || pv.ne1 != s.ne[1])
                    return fail("layer " + std::to_string(cls[k].layer) + " expert " + std::to_string(e) +
                                ": part type/shape/size differs from '" + s.name + "'");
                const std::uint8_t* src = s.data + static_cast<std::uint64_t>(e) * per;
                const std::uint64_t d = first_diff(pv.data, src, per);
                if (d != per)
                    return fail("layer " + std::to_string(cls[k].layer) + " expert " + std::to_string(e) +
                                " part of '" + s.name + "': byte " + std::to_string(d) + " differs");
                rep.bytes_compared += per;
                ++rep.expert_parts_compared;
                spans.push_back({pv.offset, per, "expert part"});
            }
            continue;
        }

        // copied tensor
        if (!p->has_data) return fail("tensor '" + s.name + "' has no data in the pack");
        const std::uint64_t d = first_diff(p->data, s.data, s.n_bytes);
        if (d != s.n_bytes) return fail("tensor '" + s.name + "': byte " + std::to_string(d) + " differs from the GGUF");
        rep.bytes_compared += s.n_bytes;
        ++rep.tensors_compared;
        spans.push_back({p->offset, s.n_bytes, "tensor " + s.name});
    }
    if (opt.progress) std::fprintf(stderr, "\r  verifying tensors done.        \n");
    if (engram_count > 1) return fail("more than one engram tensor");
    if (engram_count == 0 && pack.engram().present) return fail("the pack has an engram reference but the GGUF has none");

    // ---- KV pairs: the pack's model.kv equals shard 1's KVs, exactly
    {
        const mj::Value* m = pack.header().find("model");
        const mj::Value* kvs = m ? m->find("kv") : nullptr;
        if (!kvs || !kvs->is_object()) return fail("the pack has no model.kv");
        if (kvs->members().size() != g.kvs().size())
            return fail("KV count differs: pack " + std::to_string(kvs->members().size()) +
                        ", GGUF " + std::to_string(g.kvs().size()));
        for (const gguf::Kv& kv : g.kvs()) {
            const mj::Value* e = kvs->find(kv.key);
            if (!e) return fail("KV '" + kv.key + "' is missing from the pack");
            KvRegionSpec spec;
            const bool region = kv_uses_region(kv);
            std::uint64_t roff = 0;
            if (region) {
                if (!kv_region_spec(kv, spec, error)) return false;
                const auto rv = pack.kv_region(kv.key);
                if (!rv) return fail("KV '" + kv.key + "': region missing or out of range in the pack");
                if (rv->dtype != spec.dtype || rv->count != spec.count || rv->bytes != spec.bytes)
                    return fail("KV '" + kv.key + "': region descriptor differs from the GGUF");
                roff = static_cast<std::uint64_t>(e->find("region")->find("offset")->as_integer());
                // stream the GGUF payload and compare it with the pack bytes
                std::uint64_t pos = 0;
                bool same = true;
                std::string serr;
                const bool ok = kv_region_stream(kv, [&](const void* p, std::size_t n) {
                    if (pos + n > rv->bytes || std::memcmp(rv->data + pos, p, n) != 0) same = false;
                    pos += n;
                    return same;
                }, serr);
                if (!ok || !same || pos != rv->bytes) return fail("KV '" + kv.key + "': region bytes differ from the GGUF");
                rep.kv_region_bytes_compared += rv->bytes;
                spans.push_back({roff, rv->bytes, "kv " + kv.key});
            }
            const std::string want = kv_to_json(kv, region ? &spec : nullptr, roff).dump(0);
            if (want != e->dump(0)) return fail("KV '" + kv.key + "': header entry differs from the GGUF value");
            ++rep.kvs_compared;
        }
        const mj::Value* src = pack.header().find("source");
        const mj::Value* shards = src ? src->find("shards") : nullptr;
        if (!shards || !shards->is_array() || shards->items().size() != g.shards().size())
            return fail("source shard list differs from the GGUF's");
        for (std::size_t i = 0; i < g.shards().size(); ++i) {
            const mj::Value* sz = shards->items()[i].find("size");
            if (!sz || !sz->is_number() || static_cast<std::uint64_t>(sz->as_integer()) != g.shards()[i].file_size)
                return fail("source shard " + std::to_string(i + 1) + " size differs from the GGUF's");
        }
    }

    // ---- layout: spans in bounds, no overlaps, every gap zero
    std::sort(spans.begin(), spans.end(), [](const SpanRec& a, const SpanRec& b) { return a.off < b.off; });
    const std::uint64_t data_bytes = pack.file_size() - pack.data_start();
    std::uint64_t cur = 0;
    for (const SpanRec& s : spans) {
        if (s.off < cur) return fail("overlapping data at " + s.what);
        if (s.off > data_bytes || s.bytes > data_bytes - s.off) return fail(s.what + " extends past the data section");
        if (!all_zero(pack.at(cur), s.off - cur))
            return fail("non-zero padding before " + s.what + " (data offset " + std::to_string(cur) + ")");
        rep.padding_bytes_checked += s.off - cur;
        cur = s.off + s.bytes;
    }
    if (!all_zero(pack.at(cur), data_bytes - cur)) return fail("non-zero padding at the end of the data section");
    rep.padding_bytes_checked += data_bytes - cur;
    return true;
}

} // namespace maavo::pack
