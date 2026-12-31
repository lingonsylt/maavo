// Code objects: reading them, and running launches on a few threads of the processor.
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cxxabi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "emu.h"

namespace emu {
namespace {

constexpr u32 kGarbage = 0xffc0deadu;   // what registers and LDS hold at the start: not a number, not an address

template <class T> T get(const u8* p) { T v; std::memcpy(&v, p, sizeof v); return v; }
int setting(const char* name, int otherwise) { const char* e = std::getenv(name); return e && *e ? std::atoi(e) : otherwise; }

// The notes of a code object are MessagePack. Reads what is needed of it: maps, arrays, strings and numbers.
class Pack {
public:
    explicit Pack(const u8* p) : p_(p) {}
    std::size_t map() { const u8 c = *p_++; return (c & 0xf0) == 0x80 ? c & 15u : c == 0xde ? big<u16>() : c == 0xdf ? big<u32>() : fail(c); }
    std::size_t array() { const u8 c = *p_++; return (c & 0xf0) == 0x90 ? c & 15u : c == 0xdc ? big<u16>() : c == 0xdd ? big<u32>() : fail(c); }
    std::string text() {
        const u8 c = *p_++;
        const std::size_t n = (c & 0xe0) == 0xa0 ? c & 31u : c == 0xd9 ? big<u8>() : c == 0xda ? big<u16>() : fail(c);
        p_ += n;
        return {reinterpret_cast<const char*>(p_ - n), n};
    }
    u64 number() { const u8 c = *p_++; return c < 0x80 ? c : c == 0xcc ? big<u8>() : c == 0xcd ? big<u16>() : c == 0xce ? big<u32>() : c == 0xcf ? big<u64>() : fail(c); }
    void skip() {
        const u8 c = *p_;
        if ((c & 0xf0) == 0x80 || c == 0xde || c == 0xdf) { for (std::size_t n = 2 * map(); n > 0; --n) skip(); }
        else if ((c & 0xf0) == 0x90 || c == 0xdc || c == 0xdd) { for (std::size_t n = array(); n > 0; --n) skip(); }
        else if ((c & 0xe0) == 0xa0 || c == 0xd9 || c == 0xda) (void)text();
        else if (c == 0xc0 || c == 0xc2 || c == 0xc3 || c >= 0xe0) ++p_;   // nil, false, true, small negative numbers
        else (void)number();
    }

private:
    template <class T> T big() { T v = 0; for (std::size_t k = 0; k < sizeof(T); ++k) v = static_cast<T>(v << 8 | *p_++); return v; }
    [[noreturn]] static std::size_t fail(u8 c) { throw std::runtime_error("notes of the code object: unexpected byte " + std::to_string(c)); }
    const u8* p_;
};

// Threads that wait for work; run(f) calls f(0) .. f(n - 1) at the same time
class Team {
public:
    explicit Team(int n) : n_(n) { for (int k = 1; k < n; ++k) t_.emplace_back([this, k] { work(k); }); }
    int size() const { return n_; }
    void run(const std::function<void(int)>& f) {
        f_ = &f;
        left_ = n_ - 1;
        turn_.fetch_add(1);
        turn_.notify_all();
        f(0);
        for (int l; (l = left_.load()) != 0;) left_.wait(l);
    }

private:
    void work(int k) {
        for (u64 seen = 0;; ) {
            turn_.wait(seen);
            seen = turn_.load();
            (*f_)(k);
            if (left_.fetch_sub(1) == 1) left_.notify_all();
        }
    }
    int n_;
    std::vector<std::thread> t_;
    const std::function<void(int)>* f_ = nullptr;
    std::atomic<u64> turn_{0};
    std::atomic<int> left_{0};
};
Team& team() { static Team* t = new Team(std::max(1, setting("MAAVO_EMU_THREADS", 4))); return *t; }   // never destroyed: its threads wait to the end of the process

struct Launch {
    const Kernel* k = nullptr;
    const Code* code = nullptr;
    u32 grid[3] = {}, block[3] = {}, threads = 0;
    alignas(64) u8 args[16384];
    alignas(64) u8 packet[64];
};

void start(Group& g, const Launch& a, u32 index) {
    g.at[0] = static_cast<int>(index % a.grid[0]);
    g.at[1] = static_cast<int>(index / a.grid[0] % a.grid[1]);
    g.at[2] = static_cast<int>(index / a.grid[0] / a.grid[1]);
    g.done = false;
    const u32 waves = (a.threads + 31) / 32;
    while (g.waves.size() < waves) g.waves.push_back(std::make_unique<Wave>());
    g.waves.resize(waves);
    g.lds.resize(a.k->lds);
    for (std::size_t p = 0; p + 4 <= g.lds.size(); p += 4) std::memcpy(g.lds.data() + p, &kGarbage, 4);
    g.scratch_bytes = a.k->scratch;
    g.scratch.assign(std::size_t{waves} * 32 * g.scratch_bytes, 0xad);
    for (u32 i = 0; i < waves; ++i) {
        Wave& w = *g.waves[i];
        std::fill_n(w.v[0].l, 32 * 257, kGarbage);
        std::fill_n(w.s, SGPRS, kGarbage);
        w.scc = false;
        w.state = Wave::Run;
        w.pc = a.code->at(a.k->entry);
        w.g = &g;
        w.id = static_cast<int>(i);
        w.scratch = g.scratch.data() + std::size_t{i} * 32 * g.scratch_bytes;
        w.seen[0] = w.seen[1] = {};
        w.mates[0] = w.mates[1] = {};
        w.polled = 0;
        w.vague = false;
        w.executed = 0;
        const u32 lanes = std::min(32u, a.threads - 32 * i);
        w.exec() = lanes == 32 ? ~0u : (1u << lanes) - 1u;
        int s = 0;
        const auto give = [&](bool on, u64 x, int n) { if (on) for (int k = 0; k < n; ++k) w.s[s++] = static_cast<u32>(k < 2 ? x >> (32 * k) : 0); };
        const u32 p = a.k->properties, r = a.k->rsrc2;
        give(p & 1, 0, 4);                                           // private segment buffer: not used with flat scratch
        give(p & 2, reinterpret_cast<u64>(a.packet), 2);
        give(p & 4, 0, 2);                                           // queue
        give(p & 8, reinterpret_cast<u64>(a.args), 2);
        give(p & 16, 0, 2);                                          // dispatch id
        give(p & 32, 0, 2);                                          // flat scratch
        give(p & 64, a.k->scratch, 1);
        give(r >> 7 & 1, static_cast<u64>(g.at[0]), 1);
        give(r >> 8 & 1, static_cast<u64>(g.at[1]), 1);
        give(r >> 9 & 1, static_cast<u64>(g.at[2]), 1);
        for (u32 l = 0; l < lanes; ++l) {
            const u32 t = 32 * i + l;
            w.v[0].l[l] = t % a.block[0] | t / a.block[0] % a.block[1] << 10 | t / a.block[0] / a.block[1] << 20;
        }
    }
}

bool changed(const Wave& w) {
    if (w.vague) return true;
    for (int k = 0; k < 2; ++k)
        if (w.seen[k].at && w.seen[k].sum() != w.seen_sum[k]) return true;
    return false;
}
// Runs the waves of a workgroup as far as they get. force: also those that wait for a word that still holds what they saw. true: something was done besides looking.
bool advance(Group& g, const Code& code, bool force) {
    bool moved = false;
    for (;;) {
        bool ran = false;
        std::size_t done = 0, waiting = 0;
        for (const auto& p : g.waves) {
            Wave& w = *p;
            if (w.state == Wave::Run) {
                run(w, code);
                ran = true;
            } else if (w.state == Wave::Poll && (force || changed(w))) {
                const u64 before = w.executed;
                w.state = Wave::Run;
                run(w, code);
                ran = ran || w.state != Wave::Poll || w.executed - before > 256;
            }
            done += w.state == Wave::Done;
            waiting += w.state == Wave::Barrier;
        }
        force = false;
        moved = moved || ran;
        if (done == g.waves.size()) { g.done = true; return moved; }
        if (waiting > 0 && waiting + done == g.waves.size()) {
            for (const auto& p : g.waves) if (p->state == Wave::Barrier) p->state = Wave::Run;
            continue;
        }
        if (!ran) return moved;
    }
}

std::atomic<u64> g_jump{0};
u64 microseconds() { return static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count()); }

void describe(const Launch& a, const std::vector<std::unique_ptr<Group>>& groups, u32 n) {
    for (u32 k = 0; k < n; ++k)
        for (const auto& w : groups[k]->waves) {
            if (w->state == Wave::Done) continue;
            std::fprintf(stderr, "    workgroup %u wave %d: %s at %s", k, w->id, w->state == Wave::Barrier ? "barrier" : w->state == Wave::Poll ? "poll" : "run", where(*w, *a.code).c_str());
            if (w->state == Wave::Poll)
                for (const Wave::Look& l : w->seen) if (l.at) std::fprintf(stderr, ", %p holds %d", static_cast<const void*>(l.at), static_cast<int>(*l.at));
            std::fprintf(stderr, "\n");
        }
}

// Calls and time per kernel, printed at the end when MAAVO_EMU_STATS is set. With MAAVO_EMU_STATS=2 also what a workgroup costs on the card: a lower limit of the time of a kernel is
// workgroups x clocks / (120 SIMDs or 30 LDS pipelines x 2.43 GHz), or its bytes at 580 GB/s. And for the functions that a kernel calls what a wave does in a call, and how much code ran at all.
// LDS clocks: how long the LDS is busy; best: how long it would be if no two lanes wanted different words of a bank at the same time. MAAVO_EMU_STATS=3 lists the instructions that lose most by that.
struct Stats {
    struct Row { u64 launches = 0, groups = 0, instructions = 0, us = 0, alu = 0, lds = 0, best = 0, load = 0, store = 0; };
    std::map<std::string, Row> rows;
    const int level = setting("MAAVO_EMU_STATS", 0);
    const bool on = level > 0;
    std::map<const Code*, std::vector<Cost>> costs;
    struct Object {                              // one whose kernel calls functions; it may be unloaded before the end
        const Kernel* kernel;
        std::string name;
        std::vector<Program::Function> functions;
        std::vector<u32> at;                     // of the instructions
        std::vector<Cost> cost;
        std::vector<Tally> ran;
        std::vector<std::string> text;           // with MAAVO_EMU_STATS=3
        u64 launches = 0;
    };
    std::vector<Object> objects;
    void add(Row& r, const Kernel& k, const std::vector<Tally>& ran) {
        const Code& code = k.program->code();
        std::vector<Cost>& c = costs[&code];
        if (c.empty()) for (const Inst& i : code.inst) c.push_back(cost(i.text));
        if (k.program->functions().size() > 1) {
            auto o = std::find_if(objects.begin(), objects.end(), [&](const Object& x) { return x.kernel == &k && x.ran.size() == ran.size(); });
            if (o == objects.end()) {
                o = objects.insert(o, {&k, k.name, k.program->functions(), {}, c, std::vector<Tally>(ran.size()), {}});
                for (const Inst& i : code.inst) {
                    o->at.push_back(i.at);
                    if (level > 2) o->text.emplace_back(i.text);
                }
            }
            ++o->launches;
            for (std::size_t i = 0; i < ran.size(); ++i) { o->ran[i].hits += ran[i].hits; o->ran[i].lds += ran[i].lds; }
        }
        for (std::size_t i = 0; i < ran.size(); ++i) {
            const u64 n = ran[i].hits;
            r.alu += n * c[i].alu;
            r.lds += ran[i].lds;
            r.best += n * c[i].lds;
            r.load += n * c[i].load;
            r.store += n * c[i].store;
        }
    }
    ~Stats() {
        if (!on) return;
        std::vector<std::pair<std::string, Row>> v(rows.begin(), rows.end());
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.us > b.second.us; });
        std::fprintf(stderr, "%-28s %9s %11s %14s %9s\n", "kernel", "launches", "workgroups", "instructions", "seconds");
        for (const auto& [name, r] : v) std::fprintf(stderr, "%-28s %9llu %11llu %14llu %9.2f\n", name.c_str(), static_cast<unsigned long long>(r.launches), static_cast<unsigned long long>(r.groups), static_cast<unsigned long long>(r.instructions), static_cast<double>(r.us) * 1e-6);
        if (level < 2) return;
        std::fprintf(stderr, "%-28s %11s %11s %11s %11s %11s   per workgroup\n", "kernel", "ALU clocks", "LDS clocks", "best", "bytes read", "written");
        for (const auto& [name, r] : v) {
            const double n = static_cast<double>(r.groups);
            std::fprintf(stderr, "%-28s %11.0f %11.0f %11.0f %11.0f %11.0f\n", name.c_str(), static_cast<double>(r.alu) / n, static_cast<double>(r.lds) / n, static_cast<double>(r.best) / n, static_cast<double>(r.load) / n, static_cast<double>(r.store) / n);
        }
        for (const Object& o : objects) functions(o);
    }
    // code: KB of the function's lines of 64 bytes that ran. fetched: KB of the lines a wave went through, those of a loop every time.
    static void functions(const Object& o) {
        std::fprintf(stderr, "%s, %llu launches of an object with %.0f KB of code\n%-28s %11s %11s %11s %11s %11s %11s %11s %11s %11s %11s   per wave\n", o.name.c_str(), static_cast<unsigned long long>(o.launches),
                     (o.at.back() - o.at.front()) / 1024.0, "function", "calls", "instructions", "ALU clocks", "LDS clocks", "best", "bytes read", "written", "size, KB", "code, KB", "fetched, KB");
        for (const Program::Function& f : o.functions) {
            const auto from = static_cast<std::size_t>(std::lower_bound(o.at.begin(), o.at.end(), f.at) - o.at.begin());
            const u64 calls = from < o.ran.size() ? o.ran[from].hits : 0;
            if (calls == 0) continue;
            double all = 0, alu = 0, lds = 0, best = 0, load = 0, store = 0;
            std::map<u32, u64> lines;            // of 64 bytes: how often a wave went through
            std::vector<std::pair<double, std::size_t>> lost;
            for (std::size_t i = from; i < o.at.size() && o.at[i] < f.at + f.bytes; ++i) {
                const double n = static_cast<double>(o.ran[i].hits), busy = static_cast<double>(o.ran[i].lds), needed = n * o.cost[i].lds;
                all += n; alu += n * o.cost[i].alu; lds += busy; best += needed; load += n * o.cost[i].load; store += n * o.cost[i].store;
                if (busy > needed) lost.push_back({busy - needed, i});
                u64& l = lines[o.at[i] / 64];
                l = std::max(l, o.ran[i].hits);
            }
            double ran = 0, fetched = 0;
            for (const auto& [at, n] : lines) { ran += n > 0; fetched += static_cast<double>(n); }
            int bad = 0;
            char* const plain = abi::__cxa_demangle(f.name.c_str(), nullptr, nullptr, &bad);
            const std::string name = plain ? std::string(plain, std::strcspn(plain, "(")) : f.name;
            std::free(plain);
            const double n = static_cast<double>(calls);
            std::fprintf(stderr, "%-28s %11llu %11.0f %11.0f %11.0f %11.0f %11.0f %11.0f %11.1f %11.1f %11.1f\n", name.c_str(), static_cast<unsigned long long>(calls), all / n, alu / n, lds / n, best / n, load / n, store / n,
                         static_cast<double>(f.bytes) / 1024, ran / 16, fetched / n / 16);
            if (o.text.empty()) continue;
            std::sort(lost.begin(), lost.end(), std::greater<>());
            for (std::size_t k = 0; k < std::min<std::size_t>(lost.size(), 6); ++k) {
                const std::size_t i = lost[k].second;
                std::fprintf(stderr, "    %8.0f lost, %.1f times %.1f clocks: %06x %s\n", lost[k].first / n, static_cast<double>(o.ran[i].hits) / n, static_cast<double>(o.ran[i].lds) / static_cast<double>(o.ran[i].hits), o.at[i], o.text[i].c_str());
            }
        }
    }
};
Stats g_stats;

} // namespace

u64 kernel_clock() { return microseconds() + g_jump.load(std::memory_order_relaxed); }

// ---------------------------------------------------------------------------------------------
Ranges& ranges() { static Ranges* r = new Ranges; return *r; }   // never destroyed: it is used by objects that die late

void Ranges::add(const void* p, std::size_t n) {
    std::unique_lock lock(m_);
    r_[reinterpret_cast<u64>(p)] = reinterpret_cast<u64>(p) + n;
    ++version_;
}
void Ranges::drop(const void* p) {
    std::unique_lock lock(m_);
    r_.erase(reinterpret_cast<u64>(p));
    ++version_;
}
bool Ranges::has(u64 a, u64 end) const {
    struct Last { u64 version = 0, lo[4] = {1, 1, 1, 1}, hi[4] = {}; int next = 0; };
    static thread_local Last t;
    const u64 v = version_.load(std::memory_order_acquire);
    if (t.version != v) { t = Last{}; t.version = v; }
    for (int k = 0; k < 4; ++k) if (a >= t.lo[k] && end <= t.hi[k]) return true;
    std::shared_lock lock(m_);
    auto it = r_.upper_bound(a);
    if (it == r_.begin()) return false;
    --it;
    if (end > it->second) return false;
    t.lo[t.next] = it->first;
    t.hi[t.next] = it->second;
    t.next = (t.next + 1) & 3;
    return true;
}
std::string Ranges::describe(u64 a, int bytes) const {
    std::shared_lock lock(m_);
    char b[200];
    const auto next = r_.upper_bound(a);
    int n = std::snprintf(b, sizeof b, "%d bytes at %#llx", bytes, static_cast<unsigned long long>(a));
    if (next != r_.begin()) {
        const auto& [from, to] = *std::prev(next);
        n += std::snprintf(b + n, sizeof b - static_cast<std::size_t>(n), ", byte %llu of an allocation of %llu", static_cast<unsigned long long>(a - from), static_cast<unsigned long long>(to - from));
    }
    if (next != r_.end()) std::snprintf(b + n, sizeof b - static_cast<std::size_t>(n), ", %llu in front of the next one", static_cast<unsigned long long>(next->first - a));
    return b;
}

// ---------------------------------------------------------------------------------------------
Program::Program(const void* image) {
    const u8* p = static_cast<const u8*>(image);
    if (std::memcmp(p, "__CLANG_OFFLOAD_BUNDLE__", 24) == 0) {
        const u8* e = p + 32;
        const u8* found = nullptr;
        for (u64 left = get<u64>(p + 24); left > 0 && !found; --left) {   // entries: offset, size, length of the target name, target name
            const u64 len = get<u64>(e + 16);
            if (std::string(reinterpret_cast<const char*>(e + 24), len).find("amdgcn") != std::string::npos) found = p + get<u64>(e);
            e += 24 + len;
        }
        if (!found) throw std::runtime_error("the bundle has no amdgcn entry");
        p = found;
    }
    if (std::memcmp(p, "\x7f" "ELF\x02", 5) != 0) throw std::runtime_error("not an ELF64 image");
    elf_.assign(p, p + get<u64>(p + 0x28) + std::size_t{get<u16>(p + 0x3a)} * get<u16>(p + 0x3c));   // the section headers are at the end
    load();
}

void Program::load() {
    const u8* const f = elf_.data();
    // segments
    const u8* const ph = f + get<u64>(f + 0x20);
    const int segments = get<u16>(f + 0x38);
    for (int k = 0; k < segments; ++k)
        if (const u8* h = ph + k * 56; get<u32>(h) == 1) bytes_ = std::max<std::size_t>(bytes_, get<u64>(h + 16) + get<u64>(h + 40));
    void* const m = mmap(nullptr, bytes_ + 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) throw std::runtime_error("no memory for a code object");
    image_ = static_cast<u8*>(m);
    for (int k = 0; k < segments; ++k)
        if (const u8* h = ph + k * 56; get<u32>(h) == 1) std::memcpy(image_ + get<u64>(h + 16), f + get<u64>(h + 8), get<u64>(h + 32));
    ranges().add(image_, bytes_);
    code_.base = reinterpret_cast<u64>(image_);
    // sections
    const u8* const sh = f + get<u64>(f + 0x28);
    const int sections = get<u16>(f + 0x3c);
    for (int k = 0; k < sections; ++k) {
        const u8* const h = sh + k * 64;
        const u8* const data = f + get<u64>(h + 24);
        const u64 size = get<u64>(h + 32);
        const auto names = [&] { return reinterpret_cast<const char*>(f + get<u64>(sh + get<u32>(h + 40) * 64 + 24)); };
        if (get<u32>(h + 4) == 11) {   // dynamic symbols
            for (u64 at = 0; at + 24 <= size; at += 24) symbols_[names() + get<u32>(data + at)] = {get<u64>(data + at + 8), get<u64>(data + at + 16)};
        } else if (get<u32>(h + 4) == 2) {   // all symbols
            for (u64 at = 0; at + 24 <= size; at += 24)
                if ((data[at + 4] & 15) == 2) functions_.push_back({get<u64>(data + at + 8), get<u64>(data + at + 16), names() + get<u32>(data + at)});
        } else if (get<u32>(h + 4) == 7) {   // notes
            for (u64 at = 0; at + 12 <= size;) {
                const u64 name = get<u32>(data + at), desc = get<u32>(data + at + 4);
                const u8* const d = data + at + 12 + (name + 3) / 4 * 4;
                if (get<u32>(data + at + 8) == 32) notes(d);
                at += 12 + (name + 3) / 4 * 4 + (desc + 3) / 4 * 4;
            }
        }
    }
    for (auto& [name, k] : kernels_) {
        const auto s = symbols_.find(name + ".kd");
        if (s == symbols_.end()) throw std::runtime_error("kernel without a descriptor: " + name);
        const u8* const d = image_ + s->second.first;
        k.lds = get<u32>(d);
        k.scratch = get<u32>(d + 4);
        k.kernarg = get<u32>(d + 8);
        k.entry = reinterpret_cast<u64>(d) + static_cast<u64>(get<i64>(d + 16));
        k.rsrc2 = get<u32>(d + 52);
        k.properties = get<u16>(d + 56);
        k.program = this;
    }
}

void Program::notes(const u8* p) {
    Pack top(p);
    for (std::size_t n = top.map(); n > 0; --n) {
        if (top.text() != "amdhsa.kernels") { top.skip(); continue; }
        for (std::size_t left = top.array(); left > 0; --left) {
            Kernel k;
            for (std::size_t keys = top.map(); keys > 0; --keys) {
                const std::string key = top.text();
                if (key == ".name") k.name = top.text();
                else if (key == ".args") {
                    for (std::size_t args = top.array(); args > 0; --args) {
                        Kernel::Arg a;
                        for (std::size_t parts = top.map(); parts > 0; --parts) {
                            const std::string part = top.text();
                            if (part == ".offset") a.offset = static_cast<u32>(top.number());
                            else if (part == ".size") a.size = static_cast<u32>(top.number());
                            else if (part == ".value_kind") a.kind = top.text();
                            else top.skip();
                        }
                        k.args.push_back(a);
                    }
                } else top.skip();
            }
            kernels_[k.name] = k;
        }
    }
}

Program::~Program() {
    ranges().drop(image_);
    munmap(image_, bytes_ + 8192);
}
const Kernel* Program::kernel(const std::string& name) const { const auto k = kernels_.find(name); return k == kernels_.end() ? nullptr : &k->second; }
void* Program::symbol(const std::string& name, std::size_t& bytes) const {
    const auto s = symbols_.find(name);
    if (s == symbols_.end()) return nullptr;
    bytes = s->second.second;
    return image_ + s->second.first;
}

// The text of the code comes from llvm-objdump, which reads the object from a file without a name
const Code& Program::code() const {
    std::call_once(read_, [this] {
        const int fd = memfd_create("code object", 0);
        if (fd < 0 || write(fd, elf_.data(), elf_.size()) != static_cast<ssize_t>(elf_.size())) throw std::runtime_error("cannot hand the code object to llvm-objdump");
        const std::string command = std::string(MAAVO_EMU_OBJDUMP) + " -d --no-show-raw-insn --mcpu=gfx1101 /proc/self/fd/" + std::to_string(fd);
        std::FILE* const out = popen(command.c_str(), "r");
        if (!out) throw std::runtime_error("cannot run " + command);
        char* line = nullptr;
        std::size_t room = 0;
        u32 first = 0;
        bool any = false;
        for (ssize_t n; (n = getline(&line, &room, out)) > 0;) {   // "\t<instruction>   // <address>: <words> [<label>]"
            const std::string_view s(line, static_cast<std::size_t>(n));
            const auto c = s.rfind("// ");
            if (s[0] != '\t' || c == std::string_view::npos) continue;
            char* end = nullptr;
            const u32 address = static_cast<u32>(std::strtoul(line + c + 3, &end, 16));
            u32 words = 0;
            if (*end == ':') for (++end; *end == ' ' && end[1] != '<'; end += 9) ++words;
            std::string_view text = s.substr(1, c - 1);
            while (!text.empty() && text.back() == ' ') text.remove_suffix(1);
            if (!any) { first = address / 4; any = true; code_.first = first; }
            code_.index.resize(address / 4 - first + words, static_cast<u32>(code_.inst.size()));
            (void)decode(code_, std::string(text), address, 4 * words);
        }
        std::free(line);
        if (pclose(out) != 0 || !any) throw std::runtime_error("llvm-objdump failed: " + command);
        close(fd);
        for (Inst& i : code_.inst) if (i.target) i.target = code_.at(code_.base + i.target);
    });
    return code_;
}

// ---------------------------------------------------------------------------------------------
void launch(const Kernel& k, const u32 (&grid)[3], const u32 (&block)[3], void** args, bool together) {
    static std::mutex one;
    const std::lock_guard lock(one);
    static Launch* const a = [] { auto* l = new Launch; ranges().add(l, sizeof *l); return l; }();
    static std::vector<std::unique_ptr<Group>> groups;
    const u64 t0 = microseconds();
    a->k = &k;
    a->code = &k.program->code();
    for (int d = 0; d < 3; ++d) { a->grid[d] = grid[d]; a->block[d] = block[d]; }
    a->threads = block[0] * block[1] * block[2];
    const u32 n = grid[0] * grid[1] * grid[2];
    if (k.kernarg > sizeof a->args) throw std::runtime_error("too many arguments: " + k.name);
    std::memset(a->args, 0, k.kernarg);
    int next = 0;
    for (const Kernel::Arg& p : k.args) {
        if (!p.kind.starts_with("hidden_")) { std::memcpy(a->args + p.offset, args[next++], p.size); continue; }
        const int d = p.kind.back() - 'x';
        u64 x = 0;
        if (p.kind.starts_with("hidden_block_count_")) x = grid[d];
        else if (p.kind.starts_with("hidden_group_size_")) x = block[d];
        else if (p.kind == "hidden_grid_dims") x = 3;
        std::memcpy(a->args + p.offset, &x, p.size);
    }
    std::memset(a->packet, 0, sizeof a->packet);
    for (int d = 0; d < 3; ++d) {
        const u16 b = static_cast<u16>(block[d]);
        const u32 g = grid[d] * block[d];
        std::memcpy(a->packet + 4 + 2 * d, &b, 2);
        std::memcpy(a->packet + 12 + 4 * d, &g, 4);
    }

    const auto guarded = [&](const std::function<void()>& f) {
        try { f(); } catch (const std::exception& e) {   // a kernel that fails takes the process with it, as on the hardware
            std::fflush(stdout);
            std::fprintf(stderr, "emulated kernel %s failed: %s\n", k.name.c_str(), e.what());
            std::abort();
        }
    };
    std::atomic<u64> count{0};
    std::vector<Tally> ran(g_stats.level > 1 ? a->code->inst.size() : 0);
    std::mutex ran_m;
    struct Counting {   // of one thread
        std::vector<Tally>& all;
        std::mutex& m;
        std::vector<Tally> mine{std::vector<Tally>(all.size())};
        Counting(std::vector<Tally>& a, std::mutex& l) : all(a), m(l) { tally = all.empty() ? nullptr : mine.data(); }
        ~Counting() {
            tally = nullptr;
            const std::lock_guard lock(m);
            for (std::size_t i = 0; i < all.size(); ++i) { all[i].hits += mine[i].hits; all[i].lds += mine[i].lds; }
        }
    };
    if (!together) {
        std::atomic<u32> index{0};
        std::atomic<u64> steps{0};
        const auto work = [&](int) {
            guarded([&] {
                const Counting counting(ran, ran_m);
                static thread_local Group g;
                u64 c = 0;
                for (u32 i; (i = index.fetch_add(1)) < n;) {
                    start(g, *a, i);
                    // A workgroup may wait for one that runs at the same time, but not for one that has not started
                    u64 seen = 0, since = 0;
                    for (bool idle = false; !g.done;) {
                        if (advance(g, *a->code, idle)) { idle = false; ++steps; continue; }
                        const u64 at = steps.load(), now = microseconds();
                        if (!idle || at != seen) { seen = at; since = now; }
                        else if (now - since > 2000000) throw std::runtime_error("a workgroup waits for itself or for one that does not run");
                        idle = true;
                        std::this_thread::yield();
                    }
                    for (const auto& w : g.waves) c += w->executed;
                }
                count += c;
            });
        };
        if (n == 1) work(0); else team().run(work);
    } else {
        while (groups.size() < n) groups.push_back(std::make_unique<Group>());
        std::atomic<u32> left{n};
        std::atomic<u64> steps{0};
        // MAAVO_EMU_SLOW: after that many seconds, what the waves of the launch are doing. They run on meanwhile, so this is for the eye only.
        static const int slow = setting("MAAVO_EMU_SLOW", 0);
        std::mutex over_m;
        std::condition_variable over_cv;
        bool over = false;
        std::thread watch;
        if (slow > 0) watch = std::thread([&] {
            std::unique_lock lock(over_m);
            if (over_cv.wait_for(lock, std::chrono::seconds(slow), [&] { return over; })) return;
            std::fprintf(stderr, "emulated kernel %s: still running after %d s\n", k.name.c_str(), slow);
            describe(*a, groups, n);
        });
        struct Join {
            std::thread& t; std::mutex& m; std::condition_variable& cv; bool& over;
            ~Join() { if (!t.joinable()) return; { std::lock_guard lock(m); over = true; } cv.notify_all(); t.join(); }
        } join{watch, over_m, over_cv, over};
        const auto work = [&](int me) {
            guarded([&] {
                const Counting counting(ran, ran_m);
                const u32 size = static_cast<u32>(team().size());
                for (u32 i = static_cast<u32>(me); i < n; i += size) start(*groups[i], *a, i);
                static std::atomic<u32> ready{0};
                if (ready.fetch_add(1) + 1 == size) { ready = 0; left.notify_all(); steps = 1; steps.notify_all(); }
                steps.wait(0);
                u64 seen = 0, since = microseconds();
                bool idle = false;
                int jumps = 0;
                for (u32 from = static_cast<u32>(me) * n / size; left.load() > 0;) {
                    bool moved = false;
                    for (u32 k2 = 0; k2 < n; ++k2) {
                        Group& g = *groups[(from + k2) % n];
                        if (g.done || g.busy.exchange(true)) continue;
                        if (!g.done && advance(g, *a->code, idle)) {
                            moved = true;
                            if (g.done) --left;
                        }
                        g.busy = false;
                    }
                    idle = !moved;
                    if (moved) { ++steps; continue; }
                    const u64 s = steps.load(), now = microseconds();
                    if (s != seen) { seen = s; since = now; jumps = 0; continue; }
                    if (now - since < 2000000) { std::this_thread::yield(); continue; }
                    // Everybody waits, and nothing will change that: let the clock of the kernels run, so that they give up by themselves
                    if (me == 0 && ++jumps > 100) { describe(*a, groups, n); throw std::runtime_error("all workgroups wait"); }
                    if (me == 0 && jumps == 1) {
                        std::fprintf(stderr, "emulated kernel %s: all workgroups wait, the clock jumps\n", k.name.c_str());
                        describe(*a, groups, n);
                    }
                    if (me == 0) g_jump += 100000000;
                }
            });
        };
        team().run(work);
        for (u32 i = 0; i < n; ++i) for (const auto& w : groups[i]->waves) count += w->executed;
    }
    if (g_stats.on) {
        Stats::Row& r = g_stats.rows[k.name];
        ++r.launches;
        r.groups += n;
        r.instructions += count;
        r.us += microseconds() - t0;
        if (g_stats.level > 1) g_stats.add(r, k, ran);
    }
}

} // namespace emu
