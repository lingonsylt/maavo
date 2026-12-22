#pragma once
// Ids of image tokens in a prompt (task M11.3a), for the server and the engine. An image token has no vocabulary id. It gets a negative one made from the image's content, so
// that code that compares or hashes token histories (the prefix cache) recognises a repeated image and tells different images apart. -1 stays reserved ("no token").
#include <cstdint>
#include <cstring>

namespace maavo {

// What the model's engram hash sees at every image position, for the token itself and as a predecessor (docs/spec/qwen4exp_vision.md section 7): the id of <|image_pad|>.
constexpr std::int32_t kImagePadId = 248056;
inline std::int32_t engram_token(std::int32_t id) { return id < -1 ? kImagePadId : id; }

// 64-bit hash of a preprocessed image: its size and all values. Not cryptographic: it separates images, it does not withstand someone who builds a collision on purpose.
inline std::uint64_t image_content_hash(int w, int h, const float* pixels, std::size_t n) {
    // every step is a bijection of the state, so two images that differ in one 8-byte word never collide
    auto mix = [](std::uint64_t s, std::uint64_t v) { s = (s ^ v) * 0xD6E8FEB86659FD93ull; return s ^ (s >> 32); };
    std::uint64_t s = mix(mix(0x9E3779B97F4A7C15ull, static_cast<std::uint32_t>(w)), static_cast<std::uint32_t>(h));
    std::size_t i = 0;
    for (std::uint64_t v; i + 2 <= n; i += 2) { std::memcpy(&v, pixels + i, 8); s = mix(s, v); }
    if (i < n) { std::uint32_t v; std::memcpy(&v, pixels + i, 4); s = mix(s, v); }
    return mix(s, n);
}

// Id of token i (row by row, from 0) of an image: in [-2147483648, -2]. Two tokens of one image can share an id, so rows are looked up by position, never by id.
inline std::int32_t image_token_id(std::uint64_t hash, int i) {
    std::uint64_t z = hash + (static_cast<std::uint64_t>(i) + 1) * 0x9E3779B97F4A7C15ull;   // splitmix64
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return static_cast<std::int32_t>(-2 - static_cast<std::int64_t>(z % 2147483647ull));
}

} // namespace maavo
