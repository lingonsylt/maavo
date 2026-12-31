#pragma once
// Runs the gfx1101 code objects of the project on the processor, one instruction at a time, so that kernels can be tested without a graphics card. isa.cpp executes the instructions, program.cpp
// reads code objects and runs launches, hip.cpp is the part of the HIP runtime that the engine uses.
//
// Memory is the process's own: a device address is a host address. Every access of a kernel must lie in memory that HIP has handed out (Ranges). Instructions finish one after the other, so missing
// waits, hazards and caches do not show. rcp, sqrt, exp and log are rounded correctly, which the hardware does not do in the last bit; everything else has the bits of the hardware.
//
// Not part of the engine: it stands in for libamdhip64.so.7 of Linux and uses Linux calls (memfd, mmap) directly. docs/RUNBOOK_tests.md says how to use it.
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

namespace emu {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i16 = std::int16_t;
using i32 = std::int32_t;
using i64 = std::int64_t;

struct alignas(64) Vec { u32 l[32]; };

// Scalar registers by number, as the hardware counts them
enum : int { VCC = 106, NULL_REG = 124, M0 = 125, EXEC = 126, SGPRS = 128 };
constexpr int DPP_TEMP = 256;   // vector register that takes the permuted source of a DPP instruction

struct Operand {
    enum Kind : u8 { None, V, S, C } kind = None;
    bool neg = false, abs = false, hi = false;   // hi: the upper half of the register
    u8 n = 1;                                    // registers
    u16 reg = 0;
    u64 bits = 0;                                // C: the value in the type of the instruction
};

struct Group;
struct Inst;
struct Wave {
    Vec v[257];
    u32 s[SGPRS];
    bool scc = false;
    enum State : u8 { Run, Barrier, Poll, Done } state = Run;
    u32 pc = 0;                     // index of the next instruction
    Group* g = nullptr;
    int id = 0;
    u8* scratch = nullptr;          // [32][Group::scratch_bytes]
    // A short loop around a load that goes past the caches waits for another workgroup. The words it looked at last and what they held; vague: a vector load, which can wait for any of its lanes.
    struct Look {
        const u32* at = nullptr;
        int words = 0;
        u32 sum() const { u32 h = 0; for (int k = 0; k < words; ++k) h = h * 0x01000193u + __atomic_load_n(at + k, __ATOMIC_ACQUIRE); return h; }
    } seen[2];
    u32 seen_sum[2] = {};
    bool vague = false;
    u32 polled = 0;                 // pc behind the last such load
    // The last two instructions that loaded a word or two from the memory of the workgroup: how often in a row each has found the same there, with no other access to memory in between. A loop around
    // them waits for another wave of the workgroup.
    struct Mate { Look look; u32 sum = 0, pc = 0, same = 0; } mates[2];
    int mate = 0;                   // the later one
    void works() { mates[0].same = mates[1].same = 0; }
    u64 executed = 0;
    u32& exec() { return s[EXEC]; }
    u32 exec() const { return s[EXEC]; }
};
struct Group {
    int at[3] = {};
    std::vector<std::unique_ptr<Wave>> waves;
    std::vector<u8> lds, scratch;
    std::size_t scratch_bytes = 0;  // per lane
    std::atomic<bool> busy{false};
    bool done = false;
};

using Fn = void (*)(Wave&, const Inst&);
using Calc = void (*)(const Wave&, const Inst&, Vec&);
struct Inst {
    Fn fn = nullptr;
    Calc calc = nullptr;            // the 32-bit results alone (dual and DPP instructions)
    Operand d, d2, s[4];
    i32 offset = 0, offset1 = 0;
    u32 target = 0;                 // branches: index of the instruction
    u16 unit = 0;                   // ds_*2addr: bytes per step of an offset
    u8 words = 0;                   // LDS: words of 4 bytes that a lane reads or writes at an address
    bool glc = false, bound = false;
    u8 lane[32] = {};               // DPP, swizzle: source lane
    u32 write = ~0u;                // DPP: lanes that the row and bank masks let write
    bool any = false;               // DPP: sources that are off count (fi)
    u32 at = 0;                     // address in the code object
    const char* text = nullptr;
};

// Code of a code object, with the addresses it is called by
struct Code {
    std::vector<Inst> inst;
    std::vector<u32> index;         // [address / 4 - first] instruction that starts there or the next one
    u64 base = 0;                   // host address of the image
    u32 first = 0;                  // lowest address / 4
    std::vector<std::unique_ptr<char[]>> texts;
    u32 at(u64 host) const;         // index of the instruction at a host address
};

// Appends the instruction to code; false: it does nothing here (waits, hints). An instruction that is not known throws when it is executed.
bool decode(Code& code, const std::string& text, u32 address, u32 bytes);
// Executes until the wave stops at a barrier, waits for another workgroup or ends
void run(Wave& w, const Code& code);
// While this is not null, run() counts here how often this thread executes each instruction of the code, and the clocks that the LDS spends on them (see lds_clocks)
struct Tally { u64 hits = 0, lds = 0; };
extern thread_local Tally* tally;

// What the card needs to execute an instruction for a wave: clocks of the arithmetic units of a SIMD, clocks of the LDS when no lane has to wait for another, bytes from and to memory
struct Cost { u32 alu = 0, lds = 0, load = 0, store = 0; };
Cost cost(std::string_view text);
// The instruction a thread is executing, for messages
std::string where(const Wave& w, const Code& code);

// Memory that kernels may touch
class Ranges {
public:
    void add(const void* p, std::size_t n);
    void drop(const void* p);
    bool has(u64 a, u64 end) const;
    std::string describe(u64 a, int bytes) const;   // where an access lies, for messages

private:
    mutable std::shared_mutex m_;
    std::map<u64, u64> r_;
    std::atomic<u64> version_{1};
};
Ranges& ranges();

struct Kernel {
    std::string name;
    u64 entry = 0;                  // host address
    u32 lds = 0, scratch = 0, kernarg = 0, rsrc2 = 0;
    u16 properties = 0;
    struct Arg { u32 offset = 0, size = 0; std::string kind; };
    std::vector<Arg> args;
    const class Program* program = nullptr;
};

class Program {
public:
    explicit Program(const void* image);   // an ELF object or an offload bundle that holds one
    ~Program();
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;
    const Kernel* kernel(const std::string& name) const;
    void* symbol(const std::string& name, std::size_t& bytes) const;
    const Code& code() const;              // read at the first launch
    struct Function { u64 at = 0, bytes = 0; std::string name; };
    const std::vector<Function>& functions() const { return functions_; }

private:
    void load();
    void notes(const u8* p);
    std::vector<u8> elf_;
    u8* image_ = nullptr;
    std::size_t bytes_ = 0;
    mutable std::once_flag read_;
    mutable Code code_;
    std::map<std::string, Kernel> kernels_;
    std::map<std::string, std::pair<u64, u64>> symbols_;
    std::vector<Function> functions_;
};

// Runs a launch to its end. together: all workgroups exist at the same time and may wait for each other.
void launch(const Kernel& k, const u32 (&grid)[3], const u32 (&block)[3], void** args, bool together);

// Ticks of the 100 MHz clock as kernels see it: slower than real, because timeouts in kernels are made for the hardware
u64 kernel_clock();

} // namespace emu
