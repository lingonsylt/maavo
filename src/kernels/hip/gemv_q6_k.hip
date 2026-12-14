// Decode GEMV kernels, type Q6_K (M3.1). Instantiations: N in {1,2,4,8} tokens x rows-per-slot x column split.
#include "gemv_common.h"

MAAVO_GEMV_ALL(PolQ6_K, q6_k)
