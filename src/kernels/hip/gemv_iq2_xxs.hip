// Decode GEMV kernels, type IQ2_XXS (M3.1). Instantiations: N in {1,2,4,8} tokens x rows-per-slot x column split.
#include "iq_lds_init.h"

MAAVO_GEMV_ALL(PolIQ2_XXS, iq2_xxs)
