#ifndef MAAVO_QUANT_BLOCKS_H
#define MAAVO_QUANT_BLOCKS_H
// Plain-C block layouts of the ggml quant types the engine supports, shared by
// host code and device code (hipcc). NO std:: here, no C++ library headers,
// no anonymous unions: it must compile as C++20 (gcc), as HIP C++ (hipcc) and
// as C11.
//
// Layouts are the ggml formats, which are the specification we implement
// (MIT, llama.cpp authors): ref/llama.cpp/ggml/src/ggml-common.h, the struct
// definitions cited per type below. ggml_half there is a 16-bit IEEE half; here
// it is stored as uint16_t (bit pattern), converted by the user of the block.
// The ggml unions (d,m / dm) are flattened to the two fields d and m (dmin):
// the byte layout is identical.
#include <stdint.h>

#ifdef __cplusplus
#define MAAVO_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define MAAVO_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

#define MAAVO_QK_K 256          /* ggml-common.h:89 super-block size */
#define MAAVO_K_SCALE_SIZE 12   /* ggml-common.h:90 */
#define MAAVO_QK4_0 32
#define MAAVO_QK4_1 32
#define MAAVO_QK5_0 32
#define MAAVO_QK5_1 32
#define MAAVO_QK8_0 32
#define MAAVO_QK8_1 32
#define MAAVO_QK4_NL 32

typedef uint16_t maavo_half;  /* IEEE binary16 bit pattern */

/* ggml-common.h:200 */
typedef struct { maavo_half d; uint8_t qs[MAAVO_QK4_0 / 2]; } maavo_block_q4_0;
MAAVO_STATIC_ASSERT(sizeof(maavo_block_q4_0) == 18, "block_q4_0");

/* ggml-common.h:207 */
typedef struct { maavo_half d; maavo_half m; uint8_t qs[MAAVO_QK4_1 / 2]; } maavo_block_q4_1;
MAAVO_STATIC_ASSERT(sizeof(maavo_block_q4_1) == 20, "block_q4_1");

/* ggml-common.h:243 */
typedef struct { maavo_half d; uint8_t qh[4]; uint8_t qs[MAAVO_QK5_0 / 2]; } maavo_block_q5_0;
MAAVO_STATIC_ASSERT(sizeof(maavo_block_q5_0) == 22, "block_q5_0");

/* ggml-common.h:251 */
typedef struct { maavo_half d; maavo_half m; uint8_t qh[4]; uint8_t qs[MAAVO_QK5_1 / 2]; } maavo_block_q5_1;
MAAVO_STATIC_ASSERT(sizeof(maavo_block_q5_1) == 24, "block_q5_1");

/* ggml-common.h:265 */
typedef struct { maavo_half d; int8_t qs[MAAVO_QK8_0]; } maavo_block_q8_0;
MAAVO_STATIC_ASSERT(sizeof(maavo_block_q8_0) == 34, "block_q8_0");

/* ggml-common.h:272 */
typedef struct { maavo_half d; maavo_half s; int8_t qs[MAAVO_QK8_1]; } maavo_block_q8_1;
MAAVO_STATIC_ASSERT(sizeof(maavo_block_q8_1) == 36, "block_q8_1");

/* ggml-common.h:316 */
typedef struct {
    uint8_t scales[MAAVO_QK_K / 16];
    uint8_t qs[MAAVO_QK_K / 4];
    maavo_half d;
    maavo_half dmin;
} maavo_block_q2_K;
MAAVO_STATIC_ASSERT(sizeof(maavo_block_q2_K) == 84, "block_q2_K");

/* ggml-common.h:329 */
typedef struct {
    uint8_t hmask[MAAVO_QK_K / 8];
    uint8_t qs[MAAVO_QK_K / 4];
    uint8_t scales[12];
    maavo_half d;
} maavo_block_q3_K;
MAAVO_STATIC_ASSERT(sizeof(maavo_block_q3_K) == 110, "block_q3_K");

/* ggml-common.h:341 */
typedef struct {
    maavo_half d;
    maavo_half dmin;
    uint8_t scales[MAAVO_K_SCALE_SIZE];
    uint8_t qs[MAAVO_QK_K / 2];
} maavo_block_q4_K;
MAAVO_STATIC_ASSERT(sizeof(maavo_block_q4_K) == 144, "block_q4_K");

/* ggml-common.h:358 */
typedef struct {
    maavo_half d;
    maavo_half dmin;
    uint8_t scales[MAAVO_K_SCALE_SIZE];
    uint8_t qh[MAAVO_QK_K / 8];
    uint8_t qs[MAAVO_QK_K / 2];
} maavo_block_q5_K;
MAAVO_STATIC_ASSERT(sizeof(maavo_block_q5_K) == 176, "block_q5_K");

/* ggml-common.h:376 */
typedef struct {
    uint8_t ql[MAAVO_QK_K / 2];
    uint8_t qh[MAAVO_QK_K / 4];
    int8_t scales[MAAVO_QK_K / 16];
    maavo_half d;
} maavo_block_q6_K;
MAAVO_STATIC_ASSERT(sizeof(maavo_block_q6_K) == 210, "block_q6_K");

/* ggml-common.h:395 */
typedef struct { maavo_half d; uint16_t qs[MAAVO_QK_K / 8]; } maavo_block_iq2_xxs;
MAAVO_STATIC_ASSERT(sizeof(maavo_block_iq2_xxs) == 66, "block_iq2_xxs");

/* ggml-common.h:402 */
typedef struct { maavo_half d; uint16_t qs[MAAVO_QK_K / 8]; uint8_t scales[MAAVO_QK_K / 32]; } maavo_block_iq2_xs;
MAAVO_STATIC_ASSERT(sizeof(maavo_block_iq2_xs) == 74, "block_iq2_xs");

/* ggml-common.h:410 */
typedef struct {
    maavo_half d;
    uint8_t qs[MAAVO_QK_K / 4];
    uint8_t qh[MAAVO_QK_K / 32];
    uint8_t scales[MAAVO_QK_K / 32];
} maavo_block_iq2_s;
MAAVO_STATIC_ASSERT(sizeof(maavo_block_iq2_s) == 82, "block_iq2_s");

/* ggml-common.h:422 */
typedef struct { maavo_half d; uint8_t qs[3 * (MAAVO_QK_K / 8)]; } maavo_block_iq3_xxs;
MAAVO_STATIC_ASSERT(sizeof(maavo_block_iq3_xxs) == 98, "block_iq3_xxs");

/* ggml-common.h:428 (IQ3S_N_SCALE = QK_K/64) */
typedef struct {
    maavo_half d;
    uint8_t qs[MAAVO_QK_K / 4];
    uint8_t qh[MAAVO_QK_K / 32];
    uint8_t signs[MAAVO_QK_K / 8];
    uint8_t scales[MAAVO_QK_K / 64];
} maavo_block_iq3_s;
MAAVO_STATIC_ASSERT(sizeof(maavo_block_iq3_s) == 110, "block_iq3_s");

/* ggml-common.h:439 */
typedef struct { maavo_half d; uint8_t qs[MAAVO_QK_K / 8]; uint16_t qh[MAAVO_QK_K / 32]; } maavo_block_iq1_s;
MAAVO_STATIC_ASSERT(sizeof(maavo_block_iq1_s) == 50, "block_iq1_s");

/* ggml-common.h:447 */
typedef struct {
    uint8_t qs[MAAVO_QK_K / 8];
    uint8_t qh[MAAVO_QK_K / 16];
    uint8_t scales[MAAVO_QK_K / 32];
} maavo_block_iq1_m;
MAAVO_STATIC_ASSERT(sizeof(maavo_block_iq1_m) == 56, "block_iq1_m");

/* ggml-common.h:498 */
typedef struct { maavo_half d; uint8_t qs[MAAVO_QK4_NL / 2]; } maavo_block_iq4_nl;
MAAVO_STATIC_ASSERT(sizeof(maavo_block_iq4_nl) == 18, "block_iq4_nl");

/* ggml-common.h:506 */
typedef struct {
    maavo_half d;
    uint16_t scales_h;
    uint8_t scales_l[MAAVO_QK_K / 64];
    uint8_t qs[MAAVO_QK_K / 2];
} maavo_block_iq4_xs;
MAAVO_STATIC_ASSERT(sizeof(maavo_block_iq4_xs) == 136, "block_iq4_xs");

#endif /* MAAVO_QUANT_BLOCKS_H */
