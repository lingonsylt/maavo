// pf_qsa_prep and pf_qsa_pool (prefill_ops.hip) for chunks behind or inside an image, whose rotary positions come from a table: (t, h, w) of the positions from first on. Loaded with the first image.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "prefill_prep.h"

using namespace pf;

struct TablePos {
    const int* table;
    int first;
    __device__ int operator()(int rank) const { return table[(rank - first) * 3 + threadIdx.x % 3]; }
};
extern "C" __global__ __launch_bounds__(256) void pf_qsa_prep(const float* Qf, const float* Kp, const float* Vp, const float* Ik, const float* Iq, const float* qn, const float* kn,
                                                             const float* iqn, float* Qn, float* IQn, f16* Kc, f16* Vc, f16* idxraw, int pos0, float theta_scale, int n_rot, float eps, int kv_only,
                                                             f16* Ks, f16* Vs, int kv_i8, const int* table, int first) {
    qsa_prep(Qf, Kp, Vp, Ik, Iq, qn, kn, iqn, Qn, IQn, Kc, Vc, idxraw, pos0, theta_scale, n_rot, eps, kv_only, Ks, Vs, kv_i8, TablePos{table, first});
}
extern "C" __global__ __launch_bounds__(128) void pf_qsa_pool(const f16* idxraw, f16* pooled, const float* kn, int b0, float theta_scale, int n_rot, float eps, const int* table, int first) {
    qsa_pool(idxraw, pooled, kn, b0, theta_scale, n_rot, eps, TablePos{table, first});
}
