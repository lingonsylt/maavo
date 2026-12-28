// M10.3: the multi-session window kernels (decode_window_ms1..4), in a code object of their own (docs/design/m10_concurrency.md sections 2.2, 2.3 and 6).
// Same source as decode_window.hip and window_common.h; M103_MS = 1 takes the position, the recurrent-state ring and the KV rows of every token from the
// pass' token table (PTokMs) and the session descriptors (PSessDesc), so one pass evaluates tokens of up to kWMax sessions. Per token the arithmetic is the
// single-sequence window's, so each session's outputs are bit-identical to its own window passes. The code objects decode_window.co and decode_window_spec.co
// do not define M103_MS and are unchanged. M717_CONVREG = 1 as in the spec object (D1 conv epilogue for N >= 2).
#ifndef M717_CONVREG
#define M717_CONVREG 1
#endif
#define M103_MS 1
#include "decode_window.hip"
