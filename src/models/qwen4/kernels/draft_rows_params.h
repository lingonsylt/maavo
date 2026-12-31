// Arguments of draft_rows.hip. Plain C layout.
#pragma once
#include <stdint.h>

namespace maavo_dr {

struct RowFill {
    const uint8_t* head_src;   // full output head in VRAM, row = token id
    uint8_t* head_dst;         // draft head rows
    const uint8_t* sketch_src; // sketches of the two (decode_params.h); null: there are none
    uint8_t* sketch_dst;
    const uint8_t* emb_src;    // pinned host [n][emb_row]
    uint8_t* emb_dst;          // draft embedding rows
    int* idmap;                // [rows] token id of every row
    int* inv;                  // [n_vocab] row of every token or -1; null: no sampler yet
    const int* ids;            // pinned host [n]: tokens that get a row
    const int* row;            // pinned host [n]: that row
    const int* gone;           // pinned host [n_gone]: tokens that lose their row
    int n, n_gone, head_row, emb_row;   // row sizes in bytes, multiples of 16
};

} // namespace maavo_dr
