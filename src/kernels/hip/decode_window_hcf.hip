// VP26 V4: the N = 1 window kernels of decode_window.hip with the fused hyper-connection phases (hc_fused.h): the same bits as the N = 2..4 kernels of decode_window_spec_shell_hcf.hip.
#define V4_HCF 1
#define V4_N1_ONLY 1
#include "decode_window.hip"
