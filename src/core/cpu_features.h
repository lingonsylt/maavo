#pragma once
// Decoding of raw CPUID words into ISA features (task 0.2c). Pure, shared,
// platform-independent code. The platform layer only executes CPUID/XGETBV
// and hands the raw registers here.
//
// Bit positions (Intel SDM vol. 2 / AMD APM vol. 3), verified against the
// real capture tests/fixtures/linux_real/cpuid_leaves.txt and /proc/cpuinfo:
//   leaf 1   ECX  : FMA[12] OSXSAVE[27] AVX[28] F16C[29]
//   leaf 7.0 EBX  : AVX2[5] AVX512F[16] DQ[17] IFMA[21] BW[30] VL[31]
//   leaf 7.0 ECX  : AVX512_VBMI[1] VBMI2[6] VNNI[11] BITALG[12] VPOPCNTDQ[14]
//   leaf 7.1 EAX  : AVX-VNNI (VEX)[4] AVX512_BF16[5]
//   XCR0          : SSE[1] AVX/YMM[2] opmask[5] ZMM_Hi256[6] Hi16_ZMM[7]
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace maavo {

struct CpuidWords {
    std::uint32_t leaf1_ecx = 0;
    std::uint32_t leaf7_0_ebx = 0;
    std::uint32_t leaf7_0_ecx = 0;
    std::uint32_t leaf7_1_eax = 0;
    bool have_xcr0 = false;       // false: the OS state could not be read
    std::uint64_t xcr0 = 0;
};

struct CpuFeatures {
    bool avx = false, avx2 = false, fma = false, f16c = false;
    bool avx512f = false, avx512dq = false, avx512bw = false, avx512vl = false;
    bool avx512ifma = false, avx512vbmi = false, avx512vbmi2 = false;
    bool avx512vnni = false, avx512bitalg = false, avx512vpopcntdq = false;
    bool avx512bf16 = false;
    bool avx_vnni = false;        // VEX-encoded VNNI (Raptor Lake etc.)
    bool have_xcr0 = false;
    bool os_ymm_state = false;    // XCR0 bits 1 and 2: OS saves XMM and YMM
    bool os_zmm_state = false;    // XCR0 bits 5, 6, 7 (+ 1, 2): opmask and ZMM
    // CPU supports the feature AND the OS saves the needed register state.
    bool avx512_usable() const { return avx512f && have_xcr0 && os_zmm_state; }
    bool avx2_usable() const { return avx2 && have_xcr0 && os_ymm_state; }
};

CpuFeatures decode_cpu_features(const CpuidWords& w);

// (name as printed in /proc/cpuinfo "flags", decoded value) for every flag the
// decoder knows. Used by the unit test that cross-checks CPUID against cpuinfo.
std::vector<std::pair<std::string, bool>> cpuinfo_flag_view(const CpuFeatures& f);

// Parses the capture format of tests/fixtures/linux_real/cpuid_leaves.txt:
//   leaf 0x%08x subleaf 0x%08x: eax=.. ebx=.. ecx=.. edx=..
//   xcr0 = 0x%016x osxsave = yes|no
// Missing leaves are an error (ok = false, error says which).
struct CpuidDump {
    bool ok = false;
    std::string error;
    CpuidWords words;
};
CpuidDump parse_cpuid_dump(const std::string& text);

} // namespace maavo
