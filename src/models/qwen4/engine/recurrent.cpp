#include "models/qwen4/engine/recurrent.h"

namespace maavo::engine {

using namespace maavo_pk;

namespace {
struct Parts { std::size_t S, factors, conv, history; };   // floats
Parts parts(int blocks, int ring, bool factors) {
    const std::size_t b = static_cast<std::size_t>(blocks), r = static_cast<std::size_t>(ring);
    return {b * kSSlot, factors ? b * kFactors * kFSlot : 0, b * r * kCSlot, r * kHistSlot};
}
}

std::size_t Recurrent::bytes(int blocks, int ring, bool factors) {
    const Parts p = parts(blocks, ring, factors);
    return (p.S + p.factors + p.conv + p.history) * sizeof(float);
}

void Recurrent::place(void* memory, int blocks, int ring, bool factors) {
    const Parts p = parts(blocks, ring, factors);
    S_ = static_cast<float*>(memory);
    factors_ = factors ? S_ + p.S : nullptr;
    conv_ = S_ + p.S + p.factors;
    history_ = conv_ + p.conv;
    blocks_ = blocks;
    ring_ = ring;
    base_ = 0;
}

PState Recurrent::of_block(int block) const {
    PState s{};
    s.gdn_S = S(block);
    s.gdn_F = factors_ ? factors_ + std::size_t(block) * kFactors * kFSlot : nullptr;
    s.gdn_conv = conv(block);
    return s;
}

PFold Recurrent::pass(int pos, int n) const {
    const int past = behind(pos);
    return {pos - past, past + n > kReplay};   // the next pass finds at most kReplay tokens behind it
}

maavo_pk::PFoldJob Recurrent::fold(int pos) const {
    maavo_pk::PFoldJob f{};
    f.S = f.out_S = S_;
    f.out_S_step = kSSlot;
    f.F = factors_;
    f.from = pos - behind(pos);
    f.to = pos;
    return f;
}
maavo_pk::PFoldJob Recurrent::fold(int pos, const Recurrent& to) const {
    maavo_pk::PFoldJob f = fold(pos);
    f.out_S = to.S_;
    f.conv = conv(0, slot(pos - 1));
    f.conv_step = std::size_t(ring_) * kCSlot;
    f.out_conv = to.conv(0, to.slot(pos - 1));
    f.out_conv_step = std::size_t(to.ring_) * kCSlot;
    return f;
}
maavo_pk::PFoldJob Recurrent::fold(int pos, float* image) const {
    maavo_pk::PFoldJob f = fold(pos);
    f.out_S = image;
    f.conv = conv(0, slot(pos - 1));
    f.conv_step = std::size_t(ring_) * kCSlot;
    f.out_conv = image + StateImage::conv(0);
    f.out_S_step = f.out_conv_step = StateImage::kBlock;
    return f;
}

} // namespace maavo::engine
