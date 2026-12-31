// Decode GEMV kernels, type IQ2_S (needed by the UD-IQ2_XXS expert tensors).
#include "iq_lds_init.h"

MAAVO_GEMV_ALL(PolIQ2_S, iq2_s)
