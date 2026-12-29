// VP26 V4: decode_window_spec_shell.hip with the fused hyper-connection phases (hc_fused.h). Not bit-identical to the int8 path, so the engine loads it only together with
// decode_window_hcf.hip (N = 1): MAAVO_HC_FUSED=1 with MAAVO_SHELL_KERNELS=1.
#define V4_HCF 1
#define MAAVO_LANES 1
#include "decode_window_spec_shell.hip"
