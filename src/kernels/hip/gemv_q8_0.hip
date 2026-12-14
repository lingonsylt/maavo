// Decode GEMV kernels, type Q8_0 (M3.1). Instantiations: N in {1,2,4,8} tokens x rows-per-slot x column split.
#include "gemv_common.h"

MAAVO_GEMV_ALL(PolQ8_0, q8_0)
