// VP26 V6: the N = 2..4 window kernels of decode_window_spec.hip with every phase class compiled as a function of its own (VP26_SHELL, decode_window.hip). Same source for
// the work of the phases (decode_window_phase.inc), bit-identical. The engine loads this object instead of decode_window_spec with MAAVO_SHELL_KERNELS=1.
#define VP26_SHELL 1
#include "decode_window_spec.hip"
