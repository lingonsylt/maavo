// Decode GEMV kernels, type IQ3_S (M4.1, UD-IQ3_XXS experts). Instantiations: N in {1,2,4,8} tokens x rows-per-slot x column split.
#include "iq_lds_init.h"

MAAVO_GEMV_ALL(PolIQ3_S, iq3_s)
