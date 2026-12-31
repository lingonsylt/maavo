#pragma once
// The recurrent state of a sequence in VRAM: the matrix S and the last inputs of the convolution of every GDN block, and the history of the PLE injection.
//
// A window pass does not write S back. It stores the factors of its tokens (decode_params.h, kFactors), and memory holds S as it was in front of an earlier position, the base. Taking tokens back
// costs nothing then. Whoever needs S itself - a prefill, a checkpoint, a parked image, another sequence - has it folded (round_ops.hip, gdn_fold), which gives the bits that writing it back after
// every token would have given.
#include <climits>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "models/qwen4/kernels/round_params.h"

namespace maavo::engine {

class Recurrent {
public:
    // ring: snapshots of the convolution and the history; the one after position p lies in slot p mod ring. factors: with the ring of factors, for window passes; the per-op kernels keep S up to date.
    static std::size_t bytes(int blocks, int ring, bool factors);
    void place(void* memory, int blocks, int ring, bool factors);   // bytes() bytes, zeroed: the state in front of position 0

    int blocks() const { return blocks_; }
    int slot(int pos) const { return (pos % ring_ + ring_) % ring_; }
    float* S(int block) const { return S_ + std::size_t(block) * maavo_pk::kSSlot; }
    float* conv(int block, int slot = 0) const { return conv_ + (std::size_t(block) * ring_ + slot) * maavo_pk::kCSlot; }
    float* history(int slot = 0) const { return history_ + std::size_t(slot) * maavo_pk::kHistSlot; }
    maavo_pk::PState of_block(int block) const;

    // Position in front of which S stands. From here up to the last token the sequence can be shortened.
    int base() const { return base_; }
    void rebase(int pos) { base_ = pos; }
    // S is being written: until the next rebase nobody can use it. That stays so when the writer fails.
    void lose() { base_ = kLost; }
    bool lost() const { return base_ == kLost; }
    // Tokens between S and position pos
    int behind(int pos) const {
        if (lost()) throw std::runtime_error("the recurrent state was lost in an evaluation that failed; the sequence must be reset");
        if (!factors_) return 0;
        if (pos < base_) throw std::logic_error("the recurrent state stands in front of position " + std::to_string(base_) + ", which is after " + std::to_string(pos));
        return pos - base_;
    }

    // What a window pass over positions pos .. pos + n - 1 does with S, and its bookkeeping around the pass
    maavo_pk::PFold pass(int pos, int n) const;
    void begin(const maavo_pk::PFold& f) { if (f.write) lose(); }
    void end(const maavo_pk::PFold& f, int pos) { if (f.write) rebase(pos); }

    // The fold up to position pos: in place, into another sequence, or into an image
    maavo_rnd::Fold fold(int pos) const;
    maavo_rnd::Fold fold(int pos, const Recurrent& to) const;
    maavo_rnd::Fold fold(int pos, float* image) const;

private:
    static constexpr int kLost = INT_MAX;
    float *S_ = nullptr, *factors_ = nullptr, *conv_ = nullptr, *history_ = nullptr;
    int blocks_ = 0, ring_ = 1, base_ = 0;
};

// The state behind a token on its own, as checkpoints, parked images and state files hold it, in floats: of every block S and the convolution, then the history
struct StateImage {
    static constexpr std::size_t kBlock = std::size_t(maavo_pk::kSSlot) + maavo_pk::kCSlot;
    static std::size_t conv(int block) { return block * kBlock + maavo_pk::kSSlot; }
    static std::size_t history(int blocks) { return blocks * kBlock; }
    static std::size_t size(int blocks) { return history(blocks) + maavo_pk::kHistSlot; }
};

} // namespace maavo::engine
