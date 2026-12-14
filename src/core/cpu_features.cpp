#include "core/cpu_features.h"

#include <cstdio>
#include <cstdlib>
#include <map>

namespace maavo {

namespace {
bool bit(std::uint32_t v, int n) { return (v >> n) & 1u; }
}

CpuFeatures decode_cpu_features(const CpuidWords& w) {
    CpuFeatures f;
    f.fma = bit(w.leaf1_ecx, 12);
    f.avx = bit(w.leaf1_ecx, 28);
    f.f16c = bit(w.leaf1_ecx, 29);
    f.avx2 = bit(w.leaf7_0_ebx, 5);
    f.avx512f = bit(w.leaf7_0_ebx, 16);
    f.avx512dq = bit(w.leaf7_0_ebx, 17);
    f.avx512ifma = bit(w.leaf7_0_ebx, 21);
    f.avx512bw = bit(w.leaf7_0_ebx, 30);
    f.avx512vl = bit(w.leaf7_0_ebx, 31);
    f.avx512vbmi = bit(w.leaf7_0_ecx, 1);
    f.avx512vbmi2 = bit(w.leaf7_0_ecx, 6);
    f.avx512vnni = bit(w.leaf7_0_ecx, 11);
    f.avx512bitalg = bit(w.leaf7_0_ecx, 12);
    f.avx512vpopcntdq = bit(w.leaf7_0_ecx, 14);
    f.avx_vnni = bit(w.leaf7_1_eax, 4);
    f.avx512bf16 = bit(w.leaf7_1_eax, 5);
    f.have_xcr0 = w.have_xcr0;
    if (w.have_xcr0) {
        const std::uint64_t x = w.xcr0;
        f.os_ymm_state = ((x >> 1) & 1) && ((x >> 2) & 1);
        f.os_zmm_state = f.os_ymm_state && ((x >> 5) & 1) && ((x >> 6) & 1)
                         && ((x >> 7) & 1);
    }
    return f;
}

std::vector<std::pair<std::string, bool>> cpuinfo_flag_view(const CpuFeatures& f) {
    return {
        {"avx", f.avx},
        {"avx2", f.avx2},
        {"fma", f.fma},
        {"f16c", f.f16c},
        {"avx512f", f.avx512f},
        {"avx512dq", f.avx512dq},
        {"avx512bw", f.avx512bw},
        {"avx512vl", f.avx512vl},
        {"avx512ifma", f.avx512ifma},
        {"avx512vbmi", f.avx512vbmi},
        {"avx512_vbmi2", f.avx512vbmi2},
        {"avx512_vnni", f.avx512vnni},
        {"avx512_bitalg", f.avx512bitalg},
        {"avx512_vpopcntdq", f.avx512vpopcntdq},
        {"avx512_bf16", f.avx512bf16},
        {"avx_vnni", f.avx_vnni},
    };
}

CpuidDump parse_cpuid_dump(const std::string& text) {
    CpuidDump out;
    // key = (leaf << 32) | subleaf -> eax, ebx, ecx, edx
    std::map<std::uint64_t, std::uint32_t[4]> regs;
    bool have_xcr0 = false;
    std::uint64_t xcr0 = 0;
    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t eol = text.find('\n', pos);
        if (eol == std::string::npos) eol = text.size();
        const std::string line = text.substr(pos, eol - pos);
        pos = eol + 1;
        unsigned leaf = 0, sub = 0, a = 0, b = 0, c = 0, d = 0;
        if (std::sscanf(line.c_str(),
                        "leaf 0x%x subleaf 0x%x: eax=%x ebx=%x ecx=%x edx=%x",
                        &leaf, &sub, &a, &b, &c, &d) == 6) {
            auto& r = regs[((std::uint64_t)leaf << 32) | sub];
            r[0] = a; r[1] = b; r[2] = c; r[3] = d;
            continue;
        }
        unsigned long long x = 0;
        if (std::sscanf(line.c_str(), "xcr0 = 0x%llx", &x) == 1) {
            xcr0 = x;
            have_xcr0 = line.find("osxsave = yes") != std::string::npos;
        }
    }
    auto need = [&](unsigned leaf, unsigned sub) -> const std::uint32_t* {
        auto it = regs.find(((std::uint64_t)leaf << 32) | sub);
        if (it == regs.end()) {
            out.error = "cpuid dump lacks leaf " + std::to_string(leaf)
                        + " subleaf " + std::to_string(sub);
            return nullptr;
        }
        return it->second;
    };
    const std::uint32_t* l1 = need(1, 0);
    if (!l1) return out;
    const std::uint32_t* l70 = need(7, 0);
    if (!l70) return out;
    const std::uint32_t* l71 = need(7, 1);
    if (!l71) return out;
    out.words.leaf1_ecx = l1[2];
    out.words.leaf7_0_ebx = l70[1];
    out.words.leaf7_0_ecx = l70[2];
    out.words.leaf7_1_eax = l71[0];
    out.words.have_xcr0 = have_xcr0;
    out.words.xcr0 = xcr0;
    out.ok = true;
    return out;
}

} // namespace maavo
