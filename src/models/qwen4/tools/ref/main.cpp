// maavo-ref: CPU reference forward pass (F32) and parity tool.
//
//   maavo-ref --model <gguf shard1> --tokens <ids file> [options]
//   maavo-ref --model <gguf shard1> --kl-base <llama-perplexity base.kld> [options]
//
// Options:
//   --tokens FILE        token ids: text (whitespace/comma separated integers) or raw int32
//                        little endian when the name ends in .bin / .i32
//   --kl-base FILE       llama-perplexity --kl-divergence-base file. Tokens, chunk boundaries and
//                        the scored second half of each chunk come from the file (as llama-perplexity
//                        does); BOS handling follows tokenizer.ggml.add_bos_token.
//   --chunk-start K      (--kl-base) skip the first K chunks (0-based); with --chunks N: evaluate chunks K..K+N-1
//   --chunks N           only the first N chunks (default: all in the file)
//   --batch N            tokens per eval call (default 512)
//   --threads N          worker threads (default: hardware concurrency)
//   --kv-f16             round K/V/indexer keys through F16 when stored (llama.cpp's default cache type)
//   --logits FILE        write float32 logits: scored positions (--kl-base) or the last token
//                        (--tokens; all tokens with --logits-all)
//   --logits-all
//   --dump-layers DIR    per-layer hidden-state dumps (float32 [tokens][width] + index.json) for the
//                        first --dump-limit tokens (default 16) of the first chunk/sequence
//   --dump-limit N
//   --routing PREFIX     per-layer router logits, selected experts and weights: PREFIX.bin + PREFIX.json
//   --routing-no-logits  (--routing) leave the router logits out of PREFIX.bin (records hold ids and weights only)
//   --predict PREFIX     router-prediction experiment (task M2.3): PREFIX.bin + PREFIX.json, for every trunk layer L < 39 and
//                        every token the top-16 expert ids that layer L+1's router predicts from the residual at the end of
//                        layer L (variant 0) and at the start of layer L (variant 1); definition in layers.h (PredictTap)
//   --write-base FILE    write a llama-perplexity --kl-divergence-base file from OUR logits (the F32 oracle). Tokens and
//                        chunking come from --kl-base (whose KL is then also reported) or from --tokens split into
//                        --ctx sized chunks (remainder dropped, as llama-perplexity does)
//   --ctx N              (--tokens with --write-base) context size, default 4096
//   --kld-out FILE       (--kl-base) per scored position TSV: chunk, position, target token, KLD, top-1 equal, nll ours, nll base
//   --report FILE        JSON report (KL statistics, timing)
//   --generate N         (--tokens) after the prefill, greedily generate N tokens (argmax, lowest index on
//                        ties) and print their ids on one line ("generated ids: ...")
//   --decode N           (--tokens) evaluate the last N tokens one at a time after prefilling the
//                        rest and report the decode speed
//   --emulate-maavo-quant DIAGNOSTIC: round-trip matmul inputs through the GPU engine's quantize_x scheme (int8 per 32,
//                        fp32 scale amax/127); separates "int8 activation noise" from a real engine error
//   --emulate-maavo-quant2 DIAGNOSTIC: as above with a second int8 term for the residual (about 15 bits per activation)
//   --emulate-act-quant  DIAGNOSTIC: round-trip matmul inputs through llama.cpp's CPU activation formats (Q8_K/Q8_0/F16/BF16)
//   --bind-only          open the model, bind and validate every tensor (shape/type), then exit; reads no weights
//   --mtp-study MODE     (--tokens) M5.1 MTP acceptance study, MODE gen (greedy generation from the prompt ids, then
//                        draft at every generated position) or tf (teacher-forced over the ids); see src/models/qwen4/tools/ref/mtp_study.h
//     --study-n N          gen: tokens to generate (stops early at an end-of-generation token)
//     --study-k K          drafts per round (default 4)
//     --study-v LIST       reduced draft head sizes, comma separated (default 4096,8192,16384,32768; the full head is always added)
//     --study-rank FILE    int32 token ids, most frequent first (a permutation of the vocabulary); default: token id order
//     --study-cache PREFIX trunk phase cache (read if present, else written): PREFIX.ids/.h/.amax/.meta
//     --study-skip N       tf: first scored position (default 32)
//     --study-max-pos N    score at most N positions
//     --study-tsv FILE     per position accepted length for every head
//     --study-lattice FILE dflash: per position the selector candidates and pair scores (sampled drafting, scored offline)
//     --study-selfcheck    instead of the study: check that truncate_mtp rolls the MTP cache back bit-exactly
//     --study-ablate N     instead of the study: compare h pairing conventions over N positions
//   --dflash-study MODE  (--dflash DRAFTER.gguf --study-cache PREFIX [--study-import M5.1PREFIX | --tokens]) M8.1 DFlash2 drafter
//                        acceptance study (gen or tf), see src/models/qwen4/tools/ref/dflash_study.h; options --study-block B, --study-stride S,
//                        --study-v LIST, --study-rank FILE, --study-skip N, --study-max-pos N, --study-tsv FILE,
//                        --study-ablate-features (--study-ablate N positions) instead of the study
//   --mtp-check          (--tokens) run the MTP block over the sequence and compare its argmax with the
//                        trunk's argmax and with the actual next token (sanity check, not a parity test)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "core/gguf/gguf.h"
#include "core/json.h"
#include "cpu/ref/kld.h"
#include "models/qwen4/ref/model.h"
#include "models/qwen4/ref/dflash.h"
#include "dflash_study.h"
#include "mtp_study.h"

using namespace maavo;
using namespace maavo::cpu::ref;

namespace {

struct Args {
    std::string mtp_file, mtp_study, study_lattice, study_cache, study_rank, study_v = "4096,8192,16384,32768", study_tsv;
    bool study_selfcheck = false;
    std::string dflash_study, dflash_model, study_import;
    int study_block = 0, study_stride = 1;
    bool study_ablate_features = false;
    int study_n = 0, study_k = 4, study_skip = 32, study_max_pos = 0, study_ablate = 0;
    std::string model, tokens, kl_base, logits, dump_dir, routing, report, kld_out, predict, write_base;
    int chunks = -1, chunk_start = 0, batch = 512, threads = 0, dump_limit = 16, decode = 0, generate = 0, ctx = 4096;
    bool routing_no_logits = false;
    bool kv_f16 = false, logits_all = false, mtp_check = false, bind_only = false, emulate_act_quant = false, emulate_maavo = false, emulate_maavo2 = false;
};

void usage() {
    std::fprintf(stderr,
        "usage: maavo-ref --model <gguf shard1> (--tokens FILE | --kl-base FILE) [--chunks N] [--batch N]\n"
        "                 [--threads N] [--kv-f16] [--bind-only] [--logits FILE [--logits-all]] [--dump-layers DIR [--dump-limit N]]\n"
        "                 [--routing PREFIX] [--report FILE] [--decode N] [--mtp-check]\n");
}

bool parse_args(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        auto next = [&](std::string& dst) {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", s.c_str()); return false; }
            dst = argv[++i];
            return true;
        };
        auto next_int = [&](int& dst) {
            std::string v;
            if (!next(v)) return false;
            try { dst = std::stoi(v); } catch (...) { std::fprintf(stderr, "bad number for %s: %s\n", s.c_str(), v.c_str()); return false; }
            return true;
        };
        if (s == "--model") { if (!next(a.model)) return false; }
        else if (s == "--tokens") { if (!next(a.tokens)) return false; }
        else if (s == "--kl-base") { if (!next(a.kl_base)) return false; }
        else if (s == "--logits") { if (!next(a.logits)) return false; }
        else if (s == "--dump-layers") { if (!next(a.dump_dir)) return false; }
        else if (s == "--routing") { if (!next(a.routing)) return false; }
        else if (s == "--report") { if (!next(a.report)) return false; }
        else if (s == "--predict") { if (!next(a.predict)) return false; }
        else if (s == "--write-base") { if (!next(a.write_base)) return false; }
        else if (s == "--ctx") { if (!next_int(a.ctx)) return false; }
        else if (s == "--mtp-study") { if (!next(a.mtp_study)) return false; }
        else if (s == "--mtp-file") { if (!next(a.mtp_file)) return false; }   // M5.4: MTP block from this GGUF
        else if (s == "--dflash-study") { if (!next(a.dflash_study)) return false; }
        else if (s == "--dflash") { if (!next(a.dflash_model)) return false; }
        else if (s == "--study-import") { if (!next(a.study_import)) return false; }
        else if (s == "--study-block") { if (!next_int(a.study_block)) return false; }
        else if (s == "--study-stride") { if (!next_int(a.study_stride)) return false; }
        else if (s == "--study-ablate-features") a.study_ablate_features = true;
        else if (s == "--study-n") { if (!next_int(a.study_n)) return false; }
        else if (s == "--study-k") { if (!next_int(a.study_k)) return false; }
        else if (s == "--study-skip") { if (!next_int(a.study_skip)) return false; }
        else if (s == "--study-max-pos") { if (!next_int(a.study_max_pos)) return false; }
        else if (s == "--study-ablate") { if (!next_int(a.study_ablate)) return false; }
        else if (s == "--study-selfcheck") a.study_selfcheck = true;
        else if (s == "--study-lattice") { if (!next(a.study_lattice)) return false; }
        else if (s == "--study-cache") { if (!next(a.study_cache)) return false; }
        else if (s == "--study-rank") { if (!next(a.study_rank)) return false; }
        else if (s == "--study-v") { if (!next(a.study_v)) return false; }
        else if (s == "--study-tsv") { if (!next(a.study_tsv)) return false; }
        else if (s == "--routing-no-logits") a.routing_no_logits = true;
        else if (s == "--kld-out") { if (!next(a.kld_out)) return false; }
        else if (s == "--chunks") { if (!next_int(a.chunks)) return false; }
        else if (s == "--chunk-start") { if (!next_int(a.chunk_start)) return false; }
        else if (s == "--batch") { if (!next_int(a.batch)) return false; }
        else if (s == "--threads") { if (!next_int(a.threads)) return false; }
        else if (s == "--dump-limit") { if (!next_int(a.dump_limit)) return false; }
        else if (s == "--decode") { if (!next_int(a.decode)) return false; }
        else if (s == "--generate") { if (!next_int(a.generate)) return false; }
        else if (s == "--kv-f16") a.kv_f16 = true;
        else if (s == "--logits-all") a.logits_all = true;
        else if (s == "--mtp-check") a.mtp_check = true;
        else if (s == "--bind-only") a.bind_only = true;
        else if (s == "--emulate-act-quant") a.emulate_act_quant = true;
        else if (s == "--emulate-maavo-quant") a.emulate_maavo = true;
        else if (s == "--emulate-maavo-quant2") a.emulate_maavo2 = true;
        else { std::fprintf(stderr, "unknown argument %s\n", s.c_str()); return false; }
    }
    if (a.model.empty() || (a.tokens.empty() && a.kl_base.empty() && !a.bind_only && a.dflash_study.empty())) return false;
    if (a.routing_no_logits && a.routing.empty()) { std::fprintf(stderr, "--routing-no-logits needs --routing\n"); return false; }
    if (!a.write_base.empty() && a.chunk_start != 0) { std::fprintf(stderr, "--write-base cannot be combined with --chunk-start\n"); return false; }
    if (a.ctx < 4) { std::fprintf(stderr, "--ctx must be >= 4\n"); return false; }
    if (a.batch < 1) { std::fprintf(stderr, "--batch must be >= 1\n"); return false; }
    return true;
}

bool read_tokens(const std::string& path, std::vector<std::int32_t>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    const bool bin = path.size() > 4 && (path.compare(path.size() - 4, 4, ".bin") == 0 || path.compare(path.size() - 4, 4, ".i32") == 0);
    if (bin) {
        std::vector<char> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (raw.size() % 4) { err = path + ": size is not a multiple of 4"; return false; }
        out.resize(raw.size() / 4);
        std::memcpy(out.data(), raw.data(), raw.size());
        return true;
    }
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    for (char& ch : text) if (ch == ',' || ch == '[' || ch == ']') ch = ' ';
    std::istringstream is(text);
    long long v;
    while (is >> v) {
        if (v < 0 || v > 0x7fffffff) { err = path + ": token id out of range: " + std::to_string(v); return false; }
        out.push_back(static_cast<std::int32_t>(v));
    }
    if (!is.eof()) { err = path + ": unparsable token list"; return false; }
    if (out.empty()) { err = path + ": no tokens"; return false; }
    return true;
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---- dumps ----

struct LayerDump {
    std::string dir;
    int limit = 0;
    struct Buf { int width = 0; int il = 0; std::string name; std::vector<float> data; int n = 0; };
    std::map<std::string, Buf> bufs;
    void tap(const char* name, int il, int pos0, int n, int width, const float* data) {
        if (pos0 >= limit) return;
        const int take = std::min(n, limit - pos0);
        const std::string key = std::string(name) + "_" + std::to_string(il);
        Buf& b = bufs[key];
        b.width = width; b.il = il; b.name = name;
        if (b.n != pos0) return;  // only contiguous prefix
        b.data.insert(b.data.end(), data, data + static_cast<std::size_t>(take) * width);
        b.n += take;
    }
    bool write(std::string& err) {
        mj::Value idx = mj::Value::object();
        idx.set("format", mj::Value::string("float32 little endian, [tokens][width], file <name>_<layer>.f32; layer -1 for non-layer taps"));
        mj::Value arr = mj::Value::array();
        for (auto& kv : bufs) {
            const std::string path = dir + "/" + kv.first + ".f32";
            std::ofstream f(path, std::ios::binary);
            if (!f) { err = "cannot write " + path; return false; }
            f.write(reinterpret_cast<const char*>(kv.second.data.data()), static_cast<std::streamsize>(kv.second.data.size() * 4));
            mj::Value e = mj::Value::object();
            e.set("file", mj::Value::string(kv.first + ".f32"));
            e.set("name", mj::Value::string(kv.second.name));
            e.set("layer", mj::Value::integer(kv.second.il));
            e.set("tokens", mj::Value::integer(kv.second.n));
            e.set("width", mj::Value::integer(kv.second.width));
            arr.push_back(e);
        }
        idx.set("tensors", arr);
        std::ofstream f(dir + "/index.json");
        f << idx.dump(2) << "\n";
        return true;
    }
};

struct RoutingWriter {
    std::ofstream bin;
    std::string prefix;
    std::uint64_t offset = 0;
    mj::Value records = mj::Value::array();
    bool with_logits = true;
    void open(const std::string& p) {
        prefix = p;
        bin.open(p + ".bin", std::ios::binary);
    }
    void add(const RoutingTap& t, int sequence) {
        mj::Value r = mj::Value::object();
        r.set("sequence", mj::Value::integer(sequence));
        r.set("layer", mj::Value::integer(t.il));
        r.set("pos0", mj::Value::integer(t.pos0));
        r.set("n", mj::Value::integer(t.n));
        if (with_logits) {
            r.set("logits_offset", mj::Value::integer(static_cast<long long>(offset)));
            bin.write(reinterpret_cast<const char*>(t.logits), static_cast<std::streamsize>(sizeof(float)) * t.n * t.n_expert);
            offset += sizeof(float) * static_cast<std::uint64_t>(t.n) * t.n_expert;
        }
        r.set("ids_offset", mj::Value::integer(static_cast<long long>(offset)));
        bin.write(reinterpret_cast<const char*>(t.ids), static_cast<std::streamsize>(sizeof(std::int32_t)) * t.n * t.k);
        offset += sizeof(std::int32_t) * static_cast<std::uint64_t>(t.n) * t.k;
        r.set("weights_offset", mj::Value::integer(static_cast<long long>(offset)));
        bin.write(reinterpret_cast<const char*>(t.weights), static_cast<std::streamsize>(sizeof(float)) * t.n * t.k);
        offset += sizeof(float) * static_cast<std::uint64_t>(t.n) * t.k;
        records.push_back(r);
    }
    void close(int n_expert, int k) {
        bin.close();
        mj::Value idx = mj::Value::object();
        idx.set("format", mj::Value::string("PREFIX.bin holds, per record in order: [float32 logits[n][n_expert] only when with_logits], int32 ids[n][k] (selection order), float32 weights[n][k] (normalised); little endian. sequence = chunk index, pos0 = position of the first token of the record"));
        idx.set("with_logits", mj::Value::boolean(with_logits));
        idx.set("n_expert", mj::Value::integer(n_expert));
        idx.set("k", mj::Value::integer(k));
        idx.set("bin_bytes", mj::Value::integer(static_cast<long long>(offset)));
        idx.set("records", records);
        std::ofstream f(prefix + ".json");
        f << idx.dump(1) << "\n";
    }
};

struct PredictWriter {
    std::ofstream bin;
    std::string prefix;
    std::uint64_t offset = 0;
    mj::Value records = mj::Value::array();
    void open(const std::string& p) {
        prefix = p;
        bin.open(p + ".bin", std::ios::binary);
    }
    void add(const PredictTap& t, int sequence) {
        mj::Value r = mj::Value::object();
        r.set("sequence", mj::Value::integer(sequence));
        r.set("layer", mj::Value::integer(t.layer));
        r.set("target", mj::Value::integer(t.target));
        r.set("variant", mj::Value::integer(t.variant));
        r.set("pos0", mj::Value::integer(t.pos0));
        r.set("n", mj::Value::integer(t.n));
        r.set("offset", mj::Value::integer(static_cast<long long>(offset)));
        const std::size_t bytes = static_cast<std::size_t>(t.n) * PredictTap::kMax;
        bin.write(reinterpret_cast<const char*>(t.ids), static_cast<std::streamsize>(bytes));
        offset += bytes;
        records.push_back(r);
    }
    void close() {
        bin.close();
        mj::Value idx = mj::Value::object();
        idx.set("format", mj::Value::string("PREFIX.bin: per record uint8 ids[n][16], the top-16 experts of layer `target` by descending router logit (ties: lower id first), predicted from the residual at the END of `layer` (variant 0) or the START of `layer` (variant 1); see src/models/qwen4/ref/layers.h PredictTap"));
        idx.set("k_max", mj::Value::integer(PredictTap::kMax));
        idx.set("bin_bytes", mj::Value::integer(static_cast<long long>(offset)));
        idx.set("records", records);
        std::ofstream f(prefix + ".json");
        f << idx.dump(1) << "\n";
    }
};

// quantises the rows of `logits` into llama-perplexity base rows in parallel; rows: n_rows * nv uint16 (zeroed padding)
void quantise_parallel(int n_vocab, const std::vector<float>& logits, int n_rows, std::size_t nv,
                       const std::int32_t* targets, std::vector<std::uint16_t>& rows) {
    rows.assign(static_cast<std::size_t>(n_rows) * nv, 0);
    const int nth = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    std::atomic<int> next{0};
    auto work = [&] {
        for (;;) {
            const int i = next.fetch_add(1);
            if (i >= n_rows) break;
            kld_quantise_row(n_vocab, logits.data() + static_cast<std::size_t>(i) * n_vocab, rows.data() + static_cast<std::size_t>(i) * nv, targets[i]);
        }
    };
    for (int i = 1; i < nth; ++i) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
}

// computes KL metrics for the rows of `logits` in parallel
void metrics_parallel(int n_vocab, const std::vector<float>& logits, int n_rows, const std::uint16_t* base, std::size_t nv,
                      const std::int32_t* targets, std::vector<PosMetrics>& out) {
    out.resize(static_cast<std::size_t>(n_rows));
    const int nth = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    std::atomic<int> next{0};
    auto work = [&] {
        for (;;) {
            const int i = next.fetch_add(1);
            if (i >= n_rows) break;
            out[static_cast<std::size_t>(i)] = kld_position(n_vocab, logits.data() + static_cast<std::size_t>(i) * n_vocab,
                                                            base + static_cast<std::size_t>(i) * nv, targets[i]);
        }
    };
    for (int i = 1; i < nth; ++i) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
}

int argmax_row(const float* x, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i) if (x[i] > x[b]) b = i;
    return b;
}

} // namespace

int main(int argc, char** argv) {
    Args a;
    if (!parse_args(argc, argv, a)) { usage(); return 2; }
    std::string err;
    auto gf = gguf::GgufFile::open(a.model, err);
    if (!gf) { std::fprintf(stderr, "cannot open model: %s\n", err.c_str()); return 1; }
    RefOptions ro;
    ro.n_threads = a.threads;
    ro.kv_f16 = a.kv_f16;
    std::unique_ptr<gguf::GgufFile> mtp_gf;
    if (!a.mtp_file.empty()) {
        mtp_gf = gguf::GgufFile::open(a.mtp_file, err);
        if (!mtp_gf) { std::fprintf(stderr, "cannot open --mtp-file: %s\n", err.c_str()); return 1; }
        ro.mtp_file = mtp_gf.get();
    }
    set_act_quant_emulation(a.emulate_maavo2 ? 3 : a.emulate_maavo ? 2 : a.emulate_act_quant ? 1 : 0);
    const double t_open0 = now_s();
    auto model = RefModel::open(*gf, ro, err);
    if (!model) { std::fprintf(stderr, "cannot load model: %s\n", err.c_str()); return 1; }
    const model::ModelConfig& cfg = model->config();
    std::printf("model: %s\nconfig: %s\nthreads: %d  batch: %d  kv_f16: %s  act-quant emulation: %s  (bind time %.2f s)\n", a.model.c_str(),
                cfg.describe().c_str(), a.threads > 0 ? a.threads : static_cast<int>(std::thread::hardware_concurrency()),
                a.batch, a.kv_f16 ? "yes" : "no", a.emulate_act_quant ? "yes" : "no", now_s() - t_open0);
    if (a.bind_only) {
        std::printf("bind-only: all tensors found with the expected shapes and types; no weights read, nothing evaluated\n");
        return 0;
    }

    if (!a.dflash_study.empty()) {
        std::vector<std::int32_t> toks;
        if (!a.tokens.empty() && !read_tokens(a.tokens, toks, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        if (a.dflash_model.empty()) { std::fprintf(stderr, "--dflash-study needs --dflash <drafter gguf>\n"); return 2; }
        auto dgf = gguf::GgufFile::open(a.dflash_model, err);
        if (!dgf) { std::fprintf(stderr, "cannot open the drafter: %s\n", err.c_str()); return 1; }
        auto drafter = DflashDrafter::open(*dgf, *model, err);
        if (!drafter) { std::fprintf(stderr, "cannot load the drafter: %s\n", err.c_str()); return 1; }
        std::printf("drafter: %s\n  %s\n", a.dflash_model.c_str(), drafter->config().describe().c_str());
        study::DflashStudyOptions so;
        so.mode = a.dflash_study; so.n_gen = a.study_n; so.cache_prefix = a.study_cache; so.import_prefix = a.study_import; so.lattice_out = a.study_lattice; so.rank_file = a.study_rank;
        so.block = a.study_block; so.skip_first = a.study_skip; so.max_positions = a.study_max_pos; so.stride = a.study_stride; so.tsv_out = a.study_tsv;
        so.batch = 128; so.ablate_features = a.study_ablate_features; so.ablate_positions = a.study_ablate > 0 ? a.study_ablate : 300;
        so.eog = {248044, 248046, 248063, 248064, 248065};  // as in the M5.1 study
        {
            std::istringstream is(a.study_v);
            std::string item;
            while (std::getline(is, item, ',')) if (!item.empty()) so.vsizes.push_back(std::stoi(item));
        }
        mj::Value rep = mj::Value::object();
        rep.set("model", mj::Value::string(a.model));
        rep.set("drafter_file", mj::Value::string(a.dflash_model));
        rep.set("threads", mj::Value::integer(a.threads));
        int rc = 1;
        try { rc = study::run_dflash_study(*model, *drafter, toks, so, rep); }
        catch (const std::exception& ex) { std::fprintf(stderr, "dflash-study failed: %s\n", ex.what()); return 1; }
        if (rc == 0 && !a.report.empty()) { std::ofstream f(a.report); f << rep.dump(2) << "\n"; }
        return rc;
    }

    if (!a.mtp_study.empty()) {
        std::vector<std::int32_t> toks;
        if (!read_tokens(a.tokens, toks, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        study::StudyOptions so;
        so.mode = a.mtp_study; so.n_gen = a.study_n; so.cache_prefix = a.study_cache; so.rank_file = a.study_rank;
        so.k_max = a.study_k; so.skip_first = a.study_skip; so.max_positions = a.study_max_pos; so.tsv_out = a.study_tsv;
        so.ablate_positions = a.study_ablate; so.selfcheck = a.study_selfcheck;
        so.eog = {248044, 248046, 248063, 248064, 248065};  // spec section 3.9 / open item 6 (not confirmed from a load log)
        {
            std::istringstream is(a.study_v);
            std::string item;
            while (std::getline(is, item, ',')) if (!item.empty()) so.vsizes.push_back(std::stoi(item));
        }
        mj::Value rep = mj::Value::object();
        rep.set("model", mj::Value::string(a.model));
        rep.set("threads", mj::Value::integer(a.threads));
        rep.set("output_head_type_note", mj::Value::string("row bytes are those of the output tensor of this model file"));
        int rc = 1;
        try { rc = study::run_mtp_study(*model, toks, so, rep); }
        catch (const std::exception& ex) { std::fprintf(stderr, "mtp-study failed: %s\n", ex.what()); return 1; }
        if (rc == 0 && !a.report.empty()) { std::ofstream f(a.report); f << rep.dump(2) << "\n"; }
        return rc;
    }

    LayerDump dump;
    RoutingWriter routing;
    PredictWriter predict;
    int sequence = 0;
    bool dumping = false;
    Hooks hooks;
    if (!a.dump_dir.empty()) {
        dump.dir = a.dump_dir;
        dump.limit = a.dump_limit;
        std::string e2;
        // best effort: the directory must exist
        hooks.tensor = [&](const char* name, int il, int pos0, int n, int width, const float* data) {
            if (dumping) dump.tap(name, il, pos0, n, width, data);
        };
    }
    if (!a.routing.empty()) {
        routing.open(a.routing + "");
        routing.with_logits = !a.routing_no_logits;
        hooks.routing = [&](const RoutingTap& t) { routing.add(t, sequence); };
    }
    if (!a.predict.empty()) {
        predict.open(a.predict);
        hooks.predict = [&](const PredictTap& t) { predict.add(t, sequence); };
    }
    model->set_hooks(hooks);

    // BOS handling as llama-perplexity: the first token of each chunk is replaced by BOS when add_bos
    bool add_bos = false;
    std::int32_t bos = -1;
    if (const gguf::Kv* kv = gf->kv("tokenizer.ggml.add_bos_token")) {
        auto b = kv->as_bool();
        add_bos = b && *b;
    }
    if (add_bos) {
        const gguf::Kv* kv = gf->kv("tokenizer.ggml.bos_token_id");
        auto v = kv ? kv->as_u64() : std::nullopt;
        if (!v) { std::fprintf(stderr, "add_bos_token is true but tokenizer.ggml.bos_token_id is missing\n"); return 1; }
        bos = static_cast<std::int32_t>(*v);
    }
    std::printf("add_bos_token: %s\n", add_bos ? "true" : "false");

    mj::Value report = mj::Value::object();
    report.set("model", mj::Value::string(a.model));
    report.set("kv_f16", mj::Value::boolean(a.kv_f16));
    report.set("batch", mj::Value::integer(a.batch));
    report.set("threads", mj::Value::integer(a.threads > 0 ? a.threads : static_cast<int>(std::thread::hardware_concurrency())));

    std::ofstream logits_out;
    if (!a.logits.empty()) {
        logits_out.open(a.logits, std::ios::binary);
        if (!logits_out) { std::fprintf(stderr, "cannot write %s\n", a.logits.c_str()); return 1; }
    }

    std::ofstream kld_out;
    if (!a.kld_out.empty()) {
        kld_out.open(a.kld_out);
        if (!kld_out) { std::fprintf(stderr, "cannot write %s\n", a.kld_out.c_str()); return 1; }
        kld_out << "chunk\tposition\ttarget\tkld\tsame_top1\tnll_ours\tnll_base\n";
        kld_out.precision(9);
    }

    if (!a.kl_base.empty() || !a.write_base.empty()) {
        // ------------------------------------------------------------ KL mode (base == nullptr: only --write-base)
        std::unique_ptr<KldBase> base;
        std::vector<std::int32_t> own_tokens;  // --tokens source (no base file)
        int n_chunk = 0, n_ctx = a.ctx;
        if (!a.kl_base.empty()) {
            base = KldBase::open(a.kl_base, err);
            if (!base) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            if (base->n_vocab() != static_cast<int>(cfg.n_vocab)) {
                std::fprintf(stderr, "vocabulary mismatch: base file %d, model %u\n", base->n_vocab(), cfg.n_vocab);
                return 1;
            }
            n_chunk = base->n_chunk();
            n_ctx = base->n_ctx();
        } else {
            if (a.tokens.empty()) { std::fprintf(stderr, "--write-base needs --kl-base or --tokens\n"); return 1; }
            if (!read_tokens(a.tokens, own_tokens, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            n_chunk = static_cast<int>(own_tokens.size() / static_cast<std::size_t>(n_ctx));
            if (n_chunk < 1) { std::fprintf(stderr, "fewer tokens (%zu) than one context (%d)\n", own_tokens.size(), n_ctx); return 1; }
        }
        const int c_first = std::min(std::max(a.chunk_start, 0), n_chunk);
        if (a.chunks >= 0) n_chunk = std::min(n_chunk, c_first + a.chunks);
        const int first = n_ctx / 2, n_scored = n_ctx - 1 - n_ctx / 2;
        const std::size_t nv_row = static_cast<std::size_t>(2 * ((static_cast<int>(cfg.n_vocab) + 1) / 2) + 4);
        auto chunk_tokens = [&](int ci) -> const std::int32_t* {
            return base ? base->chunk_tokens(ci) : own_tokens.data() + static_cast<std::size_t>(ci) * n_ctx;
        };
        std::ofstream base_out;
        if (!a.write_base.empty()) {
            base_out.open(a.write_base, std::ios::binary);
            if (!base_out) { std::fprintf(stderr, "cannot write %s\n", a.write_base.c_str()); return 1; }
            const std::int32_t hdr[3] = {n_ctx, static_cast<std::int32_t>(cfg.n_vocab), n_chunk};
            base_out.write("_logits_", 8);
            base_out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
            for (int ci = 0; ci < n_chunk; ++ci)
                base_out.write(reinterpret_cast<const char*>(chunk_tokens(ci)), static_cast<std::streamsize>(sizeof(std::int32_t)) * n_ctx);
        }
        std::printf("%s: n_ctx=%d n_vocab=%u n_chunk=%d (using %d)  scored positions per chunk: %d (positions %d..%d)%s\n",
                    base ? "kl-base" : "tokens", n_ctx, cfg.n_vocab, base ? base->n_chunk() : n_chunk, n_chunk - c_first, n_scored, first, n_ctx - 2,
                    a.write_base.empty() ? "" : "  [writing base]");
        KldStats total;
        mj::Value chunks_json = mj::Value::array();
        std::vector<std::uint16_t> rows;
        std::printf("%5s %12s %12s %12s %10s %9s %9s\n", "chunk", "mean KLD", "p99 KLD", "max KLD", "top1 %", "PPL(ours)", "PPL(base)");
        const double t_all0 = now_s();
        std::size_t tokens_evaluated = 0;
        for (int ci = c_first; ci < n_chunk; ++ci) {
            sequence = ci;
            dumping = (ci == c_first) && !a.dump_dir.empty();
            model->reset();
            std::vector<std::int32_t> toks(chunk_tokens(ci), chunk_tokens(ci) + n_ctx);
            if (add_bos) toks[0] = bos;
            if (base && !base->read_chunk(ci, rows, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            KldStats cs;
            const double t0 = now_s();
            for (int start = 0; start < n_ctx; start += a.batch) {
                const int n = std::min(a.batch, n_ctx - start);
                std::vector<std::int32_t> pos(static_cast<std::size_t>(n));
                std::vector<std::uint8_t> want(static_cast<std::size_t>(n), 0);
                std::vector<std::int32_t> targets, wpos;
                int first_row = -1, n_want = 0;
                for (int i = 0; i < n; ++i) {
                    pos[static_cast<std::size_t>(i)] = start + i;
                    if (start + i >= first && start + i <= n_ctx - 2) {
                        want[static_cast<std::size_t>(i)] = 1;
                        if (first_row < 0) first_row = start + i - first;
                        targets.push_back(toks[static_cast<std::size_t>(start + i + 1)]);
                        wpos.push_back(start + i);
                        ++n_want;
                    }
                }
                std::vector<float> logits;
                try {
                    model->eval(toks.data() + start, pos.data(), n, want.data(), &logits, nullptr);
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "eval failed: %s\n", ex.what());
                    return 1;
                }
                tokens_evaluated += static_cast<std::size_t>(n);
                if (n_want > 0 && base_out.is_open()) {
                    std::vector<std::uint16_t> qrows;
                    quantise_parallel(static_cast<int>(cfg.n_vocab), logits, n_want, nv_row, targets.data(), qrows);
                    base_out.write(reinterpret_cast<const char*>(qrows.data()), static_cast<std::streamsize>(qrows.size() * 2));
                    if (!base_out) { std::fprintf(stderr, "write error on %s (disk full?)\n", a.write_base.c_str()); return 1; }
                }
                if (n_want > 0 && base) {
                    std::vector<PosMetrics> pm;
                    metrics_parallel(base->n_vocab(), logits, n_want, rows.data() + static_cast<std::size_t>(first_row) * base->nv(),
                                     base->nv(), targets.data(), pm);
                    for (std::size_t k = 0; k < pm.size(); ++k) {
                        const PosMetrics& m = pm[k];
                        cs.add(m); total.add(m);
                        if (kld_out.is_open())
                            kld_out << ci << '\t' << wpos[k] << '\t' << targets[k] << '\t' << m.kld << '\t' << (m.same_top ? 1 : 0)
                                    << '\t' << m.nll << '\t' << m.nll_base << '\n';
                    }
                    if (logits_out.is_open())
                        logits_out.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * 4));
                }
                std::fprintf(stderr, "\r  chunk %d: %d/%d tokens (%.1f s)", ci + 1, start + n, n_ctx, now_s() - t0);
            }
            std::fprintf(stderr, "\r%60s\r", "");
            const double dt = now_s() - t0;
            const double ppl = std::exp(cs.mean_nll()), ppl_b = std::exp(cs.mean_nll_base());
            if (base)
                std::printf("%5d %12.6f %12.6f %12.6f %9.3f%% %9.4f %9.4f   (%.1f s, %.2f tok/s)\n", ci + 1, cs.mean_kld(),
                            cs.percentile(0.99f), cs.max_kld(), 100.0 * cs.top1_agreement(), ppl, ppl_b, dt, n_ctx / dt);
            else
                std::printf("%5d chunk evaluated and written (%.1f s, %.2f tok/s)\n", ci + 1, dt, n_ctx / dt);
            std::fflush(stdout);
            mj::Value cj = mj::Value::object();
            cj.set("chunk", mj::Value::integer(ci));
            cj.set("scored", mj::Value::integer(static_cast<long long>(cs.count)));
            cj.set("mean_kld", mj::Value::number(cs.mean_kld()));
            cj.set("p99_kld", mj::Value::number(cs.percentile(0.99f)));
            cj.set("max_kld", mj::Value::number(cs.max_kld()));
            cj.set("top1_agreement", mj::Value::number(cs.top1_agreement()));
            cj.set("ppl_ours", mj::Value::number(ppl));
            cj.set("ppl_base", mj::Value::number(ppl_b));
            cj.set("seconds", mj::Value::number(dt));
            chunks_json.push_back(cj);
            if (dumping) {
                if (!dump.write(err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
                dumping = false;
            }
        }
        const double t_all = now_s() - t_all0;
        if (base_out.is_open()) {
            base_out.close();
            std::printf("base written: %s\n", a.write_base.c_str());
        }
        if (!base) {
            std::printf("speed (prefill, includes logits): %.2f tokens/s over %zu tokens in %.1f s\n", tokens_evaluated / t_all, tokens_evaluated, t_all);
        } else {
        std::printf("\n====== overall (%zu scored positions, %d chunks) ======\n", total.count, n_chunk - c_first);
        std::printf("mean KLD       : %.6f\n", total.mean_kld());
        std::printf("p99 KLD        : %.6f\n", total.percentile(0.99f));
        std::printf("p99.9 KLD      : %.6f\n", total.percentile(0.999f));
        std::printf("median KLD     : %.6f\n", total.percentile(0.5f));
        std::printf("max KLD        : %.6f\n", total.max_kld());
        std::printf("top-1 agreement: %.4f %%  (%zu / %zu)\n", 100.0 * total.top1_agreement(), total.n_same_top, total.count);
        std::printf("PPL ours / base: %.5f / %.5f\n", std::exp(total.mean_nll()), std::exp(total.mean_nll_base()));
        std::printf("mean delta p   : %.5f %%   max |delta p|: %.5f\n", total.count ? 100.0 * total.sum_p_diff / total.count : 0.0, total.max_p_diff);
        std::printf("speed (prefill, includes logits and KL): %.2f tokens/s over %zu tokens in %.1f s\n",
                    tokens_evaluated / t_all, tokens_evaluated, t_all);
        report.set("mode", mj::Value::string("kl"));
        report.set("kl_base", mj::Value::string(a.kl_base));
        report.set("n_ctx", mj::Value::integer(n_ctx));
        report.set("chunks", chunks_json);
        mj::Value ov = mj::Value::object();
        ov.set("scored", mj::Value::integer(static_cast<long long>(total.count)));
        ov.set("mean_kld", mj::Value::number(total.mean_kld()));
        ov.set("p99_kld", mj::Value::number(total.percentile(0.99f)));
        ov.set("p999_kld", mj::Value::number(total.percentile(0.999f)));
        ov.set("median_kld", mj::Value::number(total.percentile(0.5f)));
        ov.set("max_kld", mj::Value::number(total.max_kld()));
        ov.set("top1_agreement", mj::Value::number(total.top1_agreement()));
        ov.set("ppl_ours", mj::Value::number(std::exp(total.mean_nll())));
        ov.set("ppl_base", mj::Value::number(std::exp(total.mean_nll_base())));
        ov.set("tokens_per_second_prefill", mj::Value::number(tokens_evaluated / t_all));
        report.set("overall", ov);
        }
    } else {
        // ------------------------------------------------------------ plain token mode
        std::vector<std::int32_t> toks;
        if (!read_tokens(a.tokens, toks, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        if (a.chunks >= 0) std::fprintf(stderr, "note: --chunks is ignored with --tokens\n");
        std::printf("tokens: %zu\n", toks.size());
        if (add_bos) toks[0] = bos;  // keep the llama-perplexity convention
        const int n_total = static_cast<int>(toks.size());
        const int n_decode = std::min(a.decode, n_total - 1);
        const int n_prefill = n_total - n_decode;
        dumping = !a.dump_dir.empty();
        model->reset();
        std::vector<float> h_all;
        std::vector<std::int32_t> trunk_argmax;
        const bool want_all = a.logits_all || a.mtp_check;
        if (a.mtp_check && n_total > 1024) { std::fprintf(stderr, "--mtp-check needs <= 1024 tokens (all logits are kept)\n"); return 1; }
        std::vector<float> last_logits;
        const double t0 = now_s();
        for (int start = 0; start < n_prefill; start += a.batch) {
            const int n = std::min(a.batch, n_prefill - start);
            std::vector<std::int32_t> pos(static_cast<std::size_t>(n));
            std::vector<std::uint8_t> want(static_cast<std::size_t>(n), 0);
            for (int i = 0; i < n; ++i) {
                pos[static_cast<std::size_t>(i)] = start + i;
                if (want_all || start + i == n_total - 1 || (n_decode == 0 && start + i == n_prefill - 1)) want[static_cast<std::size_t>(i)] = 1;
            }
            std::vector<float> logits, h;
            try {
                model->eval(toks.data() + start, pos.data(), n, want.data(), &logits, a.mtp_check ? &h : nullptr);
            } catch (const std::exception& ex) { std::fprintf(stderr, "eval failed: %s\n", ex.what()); return 1; }
            if (a.mtp_check) h_all.insert(h_all.end(), h.begin(), h.end());
            const std::size_t rows_out = logits.size() / cfg.n_vocab;
            for (std::size_t r = 0; r < rows_out; ++r) {
                if (a.mtp_check) trunk_argmax.push_back(argmax_row(logits.data() + r * cfg.n_vocab, static_cast<int>(cfg.n_vocab)));
            }
            if (logits_out.is_open() && !logits.empty() && (a.logits_all || n_decode == 0))
                logits_out.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * 4));
            if (!logits.empty()) last_logits.assign(logits.end() - cfg.n_vocab, logits.end());
            std::fprintf(stderr, "\r  prefill %d/%d (%.1f s)", start + n, n_prefill, now_s() - t0);
        }
        std::fprintf(stderr, "\r%60s\r", "");
        const double t_prefill = now_s() - t0;
        std::printf("prefill: %d tokens in %.2f s = %.2f tokens/s\n", n_prefill, t_prefill, n_prefill / t_prefill);
        report.set("mode", mj::Value::string("tokens"));
        report.set("prefill_tokens", mj::Value::integer(n_prefill));
        report.set("prefill_seconds", mj::Value::number(t_prefill));
        report.set("prefill_tokens_per_second", mj::Value::number(n_prefill / t_prefill));
        if (dumping) {
            if (!dump.write(err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            dumping = false;
        }
        if (n_decode > 0) {
            const double t1 = now_s();
            for (int i = 0; i < n_decode; ++i) {
                const std::int32_t pos = n_prefill + i;
                const std::uint8_t want = 1;
                std::vector<float> logits;
                model->eval(toks.data() + pos, &pos, 1, &want, &logits, nullptr);
                if (logits_out.is_open() && (a.logits_all || i == n_decode - 1))
                    logits_out.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * 4));
                last_logits = logits;
            }
            const double t_dec = now_s() - t1;
            std::printf("decode (batch 1): %d tokens in %.2f s = %.3f tokens/s\n", n_decode, t_dec, n_decode / t_dec);
            report.set("decode_tokens", mj::Value::integer(n_decode));
            report.set("decode_seconds", mj::Value::number(t_dec));
            report.set("decode_tokens_per_second", mj::Value::number(n_decode / t_dec));
        }
        if (a.generate > 0 && !last_logits.empty()) {
            std::vector<std::int32_t> gen;
            for (int i = 0; i < a.generate; ++i) {
                const std::int32_t nxt = argmax_row(last_logits.data(), static_cast<int>(cfg.n_vocab));
                gen.push_back(nxt);
                if (i + 1 == a.generate) break;
                const std::int32_t pos = n_total + i;
                const std::uint8_t want = 1;
                std::vector<float> logits;
                try { model->eval(&nxt, &pos, 1, &want, &logits, nullptr); }
                catch (const std::exception& ex) { std::fprintf(stderr, "eval failed: %s\n", ex.what()); return 1; }
                last_logits = logits;
            }
            std::printf("generated ids:");
            for (auto t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
        if (!last_logits.empty()) {
            std::vector<int> idx(last_logits.size());
            for (std::size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int>(i);
            std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int x, int y) { return last_logits[x] > last_logits[y]; });
            std::printf("top-5 next tokens after the last position:");
            for (int i = 0; i < 5; ++i) std::printf(" %d(%.3f)", idx[i], last_logits[idx[i]]);
            std::printf("\n");
        }
        if (a.mtp_check) {
            model->reset_mtp();
            const int hd = static_cast<int>(cfg.hc_dim());
            std::vector<float> hprev(static_cast<std::size_t>(n_total) * hd, 0.0f);
            for (int p = 1; p < n_total; ++p)
                std::memcpy(hprev.data() + static_cast<std::size_t>(p) * hd, h_all.data() + static_cast<std::size_t>(p - 1) * hd, sizeof(float) * hd);
            std::vector<std::int32_t> pos(static_cast<std::size_t>(n_total));
            for (int i = 0; i < n_total; ++i) pos[static_cast<std::size_t>(i)] = i;
            std::vector<std::uint8_t> want(static_cast<std::size_t>(n_total), 1);
            std::vector<float> ml;
            model->eval_mtp(toks.data(), pos.data(), n_total, hprev.data(), want.data(), &ml, nullptr);
            int agree_trunk = 0, hit_next = 0, trunk_hit_next = 0, cnt = 0;
            for (int p = 0; p + 1 < n_total; ++p) {
                const int m = argmax_row(ml.data() + static_cast<std::size_t>(p) * cfg.n_vocab, static_cast<int>(cfg.n_vocab));
                agree_trunk += m == trunk_argmax[static_cast<std::size_t>(p)];
                hit_next += m == toks[static_cast<std::size_t>(p + 1)];
                trunk_hit_next += trunk_argmax[static_cast<std::size_t>(p)] == toks[static_cast<std::size_t>(p + 1)];
                ++cnt;
            }
            std::printf("MTP check over %d positions (sanity only; the MTP has no llama.cpp parity reference here):\n", cnt);
            std::printf("  MTP argmax == trunk argmax at the same position : %.2f %% (%d/%d)\n", 100.0 * agree_trunk / cnt, agree_trunk, cnt);
            std::printf("  MTP argmax == actual next token                 : %.2f %% (%d/%d)\n", 100.0 * hit_next / cnt, hit_next, cnt);
            std::printf("  trunk argmax == actual next token               : %.2f %% (%d/%d)\n", 100.0 * trunk_hit_next / cnt, trunk_hit_next, cnt);
            report.set("mtp_agree_trunk", mj::Value::number(static_cast<double>(agree_trunk) / cnt));
            report.set("mtp_hit_next", mj::Value::number(static_cast<double>(hit_next) / cnt));
            report.set("trunk_hit_next", mj::Value::number(static_cast<double>(trunk_hit_next) / cnt));
            report.set("mtp_positions", mj::Value::integer(cnt));
        }
    }
    if (!a.predict.empty()) predict.close();
    if (!a.routing.empty()) routing.close(static_cast<int>(cfg.n_expert), static_cast<int>(cfg.n_expert_used));
    if (!a.report.empty()) {
        std::ofstream f(a.report);
        f << report.dump(2) << "\n";
    }
    return 0;
}
