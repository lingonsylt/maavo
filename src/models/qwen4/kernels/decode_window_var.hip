// M12.1: the window kernels of files whose engram table is Q4_1 and / or whose PLE projections are quantized (the abliterated AD-IQ4_XS file: Q4_1 table, Q8_0
// projections). Same source as decode_window.hip; M121_VAR = 1 selects the engram format at run time (PGlobalW::engram_type), quantizes the engram values
// into the activation scratch, and keeps only the expert kinds 0 (IQ4_XS/IQ4_XS/Q4_K) and 1 (Q5_K). decode_window.co does not define it and is unchanged.
#define M121_VAR 1
#include "decode_window.hip"
