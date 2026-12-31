#pragma once
// M5.1: MTP draft acceptance study on the CPU reference (maavo-ref --mtp-study).
//
// Two phases. Phase A runs the trunk (greedy generation from a prompt, or a teacher-forced pass over
// given tokens) and records, for every position q: the token s[q], the trunk's h_nextn (the 4-stream
// residual before the final mixer) and the trunk's greedy token a[q] = argmax logits(q). Phase B runs the
// MTP block over that sequence the way llama.cpp's draft-mtp does and scores the drafts. Phase A results
// can be cached on disk (--study-cache PREFIX) so phase B can be repeated with other draft heads.
//
// Definitions (spec 3.9, llama.cpp common/speculative.cpp):
//   Round at position p: x_p = s[p] is the last verified token and the trunk has consumed tokens < p.
//   Step 0: MTP(x_p, h_{p-1}) at position p writes MTP cache cell p and yields draft d1 and h'_0.
//   Step s (1..K-1): MTP(d_s, h'_{s-1}) at position p+s yields d_{s+1} and h'_s. Cells p+1.. are dropped
//   (truncate_mtp) before the next round, as llama.cpp's seq_rm does.
//   A draft head restricted to the V most frequent tokens takes its argmax over those V tokens only, and its
//   own tokens are fed back for the later steps, so every V runs its own chain (shared where the tokens agree).
#include <cstdint>
#include <string>
#include <vector>

#include "core/json.h"
#include "models/qwen4/ref/model.h"

namespace maavo::study {

struct StudyOptions {
    std::string mode;                 // "gen" or "tf"
    int n_gen = 0;                    // gen: tokens to generate greedily
    std::string cache_prefix;         // phase A cache (read if present, else written)
    std::string rank_file;            // int32 token ids, most frequent first (a permutation of the vocab)
    std::vector<int> vsizes;          // reduced head sizes; the full head is always added
    int k_max = 4;                    // drafts per round
    int skip_first = 0;               // tf: first position scored (cold-start skip); gen: ignored
    int max_positions = 0;            // 0: all scored positions
    std::string tsv_out;              // per-position accepted length per head
    int batch = 128;                  // trunk / catch-up batch
    bool selfcheck = false;           // truncate_mtp exactness check instead of the study
    int ablate_positions = 0;         // >0: convention ablation over this many positions instead of the study
    std::vector<std::int32_t> eog;    // end-of-generation token ids (gen stops after one)
};

// Returns 0 on success. `report` receives the results.
int run_mtp_study(cpu::ref::RefModel& model, const std::vector<std::int32_t>& tokens, const StudyOptions& opt,
                  mj::Value& report);

} // namespace maavo::study
