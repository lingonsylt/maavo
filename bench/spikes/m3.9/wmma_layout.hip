// M3.9 spike: verify the gfx1101 wave32 WMMA int8 operand/accumulator layout used by the tiles. Prints only facts it measured.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
// mode 0: upper half lanes replicate the lower half; mode 1: upper half lanes hold different (random) data
__global__ void k(const int8_t* A, const int8_t* B, int* C, int mode, int asign, int bsign) {
    const int l = threadIdx.x;
    // A[m][k] row-major 16x16, B[k][n] stored as Bt[n][k]: lane holds row m=l%16 of A and column n=l%16 of B (16 contiguous K int8)
    const int r = l & 15;
    const int hiA = ((mode == 1 || mode == 2) && l >= 16) ? 1 : 0, hiB = ((mode == 1 || mode == 3) && l >= 16) ? 1 : 0;
    v4i a = *(const v4i*)(A + (hiA ? 256 : 0) + r * 16);
    v4i b = *(const v4i*)(B + (hiB ? 256 : 0) + r * 16);
    v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
    if (asign && bsign) c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
    else if (!asign && bsign) c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a, true, b, c, false);
    else if (asign && !bsign) c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, false, b, c, false);
    else c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a, false, b, c, false);
    for (int i = 0; i < 8; ++i) C[l * 8 + i] = c[i];   // C[lane][reg]
}
int main() {
    int8_t hA[512], hB[512];
    srand(1);
    for (int i = 0; i < 512; ++i) { hA[i] = (int8_t)(rand() % 256 - 128); hB[i] = (int8_t)(rand() % 256 - 128); }
    int8_t *dA, *dB; int* dC;
    hipMalloc(&dA, 512); hipMalloc(&dB, 512); hipMalloc(&dC, 32 * 8 * 4);
    hipMemcpy(dA, hA, 512, hipMemcpyHostToDevice); hipMemcpy(dB, hB, 512, hipMemcpyHostToDevice);
    for (int mode = 0; mode < 4; ++mode) for (int s = 3; s < 4; ++s) {
        const int asign = s & 1, bsign = s >> 1;
        k<<<1, 32>>>(dA, dB, dC, mode, asign, bsign);
        int hC[256];
        hipMemcpy(hC, dC, sizeof hC, hipMemcpyDeviceToHost);
        // reference: D[m][n] = sum_k A[m][k] * B[n][k] (A, B signedness per flags); lanes 0..15 data only
        int bad_lo = 0, bad_hi = 0, bad_alt = 0;
        for (int l = 0; l < 32; ++l) for (int i = 0; i < 8; ++i) {
            const int n = l & 15, m = 2 * i + (l >> 4);
            int ref = 0;
            for (int kk = 0; kk < 16; ++kk) {
                const int a = asign ? (int)(int8_t)hA[m * 16 + kk] : (int)(uint8_t)hA[m * 16 + kk];
                const int b = bsign ? (int)(int8_t)hB[n * 16 + kk] : (int)(uint8_t)hB[n * 16 + kk];
                ref += a * b;
            }
            if (hC[l * 8 + i] != ref) ++bad_lo;
            // alternative layout hypothesis: m = i + 8 * (l >> 4)
            const int m2 = i + 8 * (l >> 4);
            int ref2 = 0;
            for (int kk = 0; kk < 16; ++kk) {
                const int a = asign ? (int)(int8_t)hA[m2 * 16 + kk] : (int)(uint8_t)hA[m2 * 16 + kk];
                const int b = bsign ? (int)(int8_t)hB[n * 16 + kk] : (int)(uint8_t)hB[n * 16 + kk];
                ref2 += a * b;
            }
            if (hC[l * 8 + i] != ref2) ++bad_alt;
        }
        (void)bad_hi;
        if (mode >= 1) {   // which (A row, B column) of the 32-row buffers produced upper-half outputs? (hA/hB rows 0..15 = lower lanes' data, 16..31 = upper lanes' data)
            for (int i = 0; i < 8; i += 3) for (int n = 0; n < 16; n += 5) {
                const int v = hC[(16 + n) * 8 + i];
                printf("  mode %d upper out reg %d col %d: matches (Arow,Bcol) =", mode, i, n);
                int cnt = 0;
                for (int ra = 0; ra < 32; ++ra) for (int rb = 0; rb < 32; ++rb) {
                    int d = 0;
                    for (int kk = 0; kk < 16; ++kk) d += (int)(int8_t)hA[ra * 16 + kk] * (int)(int8_t)hB[rb * 16 + kk];
                    if (d == v) { printf(" (%d,%d)", ra, rb); ++cnt; }
                }
                printf("%s\n", cnt ? "" : " none");
            }
        }
        printf("mode %d (upper lanes %s) A %s B %s: mismatches vs layout m=2i+lane/16: %d of 256; vs m=i+8*(lane/16): %d\n", mode,
               mode == 0 ? "replicate" : mode == 1 ? "A and B upper differ" : mode == 2 ? "A upper differs" : "B upper differs", asign ? "signed" : "unsigned", bsign ? "signed" : "unsigned", bad_lo, bad_alt);
    }
    return 0;
}
