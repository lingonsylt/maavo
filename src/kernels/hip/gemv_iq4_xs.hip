// Decode GEMV kernels, type IQ4_XS (M3.1). Instantiations: N in {1,2,4,8} tokens x rows-per-slot x column split.
#include "gemv_common.h"

MAAVO_GEMV_ALL(PolIQ4_XS, iq4_xs)
