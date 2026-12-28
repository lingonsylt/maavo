// VP26 V4: the multi-session window kernels (decode_window_ms.hip, N = 1..4) as a thin shell and with the fused hyper-connection phases (hc_fused.h).
#define V4_HCF 1
#define VP26_SHELL 1
#include "decode_window_ms.hip"
