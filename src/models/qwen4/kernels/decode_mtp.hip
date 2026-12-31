// The draft chain of a speculative round: up to kMaxCatch + kMaxDraft - 1 steps of the MTP block in one cooperative launch.
#define DRAFT 1
#define TOKENS 1
#include "decode_shell.h"

extern "C" __global__ __launch_bounds__(256) void decode_mtp(const PGlobalW* G, PTokenM tk) { decode_kernel(G, tk); }
