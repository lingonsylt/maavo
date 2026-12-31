#pragma once
// DFlash2 drafter acceptance study on the CPU reference (maavo-ref --dflash-study).
//
// Same method and definitions as the MTP study (mtp_study.h), so the numbers are comparable:
//   Round at position p: x_p = s[p] is the last verified token (the anchor), the trunk has consumed tokens < p.
//   The drafter proposes K = B-1 tokens d_1..d_K for positions p+1..p+K from ONE forward over [x_p, MASK x K]
//   with the target's layer inputs of positions < p as context. d_j is accepted iff it equals the trunk's greedy
//   token a[p+j-1] and all earlier drafts were accepted. L = number of leading accepted drafts (0..K); a verify
//   window of N tokens (anchor + N-1 drafts) yields E[accepted+1] = 1 + mean(min(L, N-1)). Because the drafter's
//   block attention and convolutions are causal, the first N-1 drafts of a K-draft block are identical to a block
//   of N tokens, so one forward gives every N <= B.
//   Greedy mode ("gen") is exact (the text is the trunk's own greedy output); "tf" is a lower bound (see mtp_study.h).
//   Draft heads: the candidate set of the selector (top-16 of the target's output head) is taken over the first V
//   tokens of a frequency ranking (V = reduced draft head) or over all tokens (full head); there is no feedback
//   of draft tokens into later positions inside a block, so every head reuses the same forward.
#include <cstdint>
#include <string>
#include <vector>

#include "core/json.h"
#include "models/qwen4/ref/dflash.h"
#include "models/qwen4/ref/model.h"

namespace maavo::study {

struct DflashStudyOptions {
    std::string mode;                 // "gen" or "tf"
    int n_gen = 0;                    // gen: tokens to generate greedily when no cache exists
    std::string cache_prefix;         // this study's cache: PREFIX.ids/.amax/.meta/.dff (read if present, else written)
    std::string import_prefix;        // cache of the MTP study (PREFIX.ids/.amax/.meta) to copy the token sequence and trunk argmax from
    std::string lattice_out;          // per scored position: int32 p, then ids [K][16] and scores [K][16][16] of the first head of vsizes (DflashDrafter::lattice)
    std::string rank_file;            // int32 token ids, most frequent first (a permutation of the vocabulary)
    std::vector<int> vsizes;          // reduced head sizes; the full head is always added
    int block = 0;                    // block tokens B (anchor + B-1 masks); 0: the file's trained block size
    int skip_first = 0;               // tf: first scored position
    int max_positions = 0;            // 0: all scored positions
    int stride = 1;                   // score every stride-th position
    int batch = 128;                  // trunk batch
    std::string tsv_out;              // per position: accepted length per head, plain-argmax length, selector confidences
    std::vector<std::int32_t> eog;
    bool ablate_features = false;     // instead of the study: compare feature conventions on a few hundred positions
    int ablate_positions = 300;
};

int run_dflash_study(cpu::ref::RefModel& model, cpu::ref::DflashDrafter& drafter, const std::vector<std::int32_t>& tokens,
                     const DflashStudyOptions& opt, mj::Value& report);

} // namespace maavo::study
