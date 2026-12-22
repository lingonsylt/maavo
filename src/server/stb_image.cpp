// stb_image, compiled here and nowhere else.
#include "server/stb_image.h"

#include <climits>
#include <cstdlib>

namespace {
thread_local std::size_t t_max_alloc = 0;
thread_local bool t_refused = false;
bool allowed(std::size_t n) { return n <= t_max_alloc || (t_refused = true, false); }
// Zeroed: the JPEG decoder leaves pixels it has no data for as they are, and old heap content must not become part of an image.
void* limited_malloc(std::size_t n) { return allowed(n) ? std::calloc(1, n ? n : 1) : nullptr; }
void* limited_realloc(void* p, std::size_t n) { return allowed(n) ? std::realloc(p, n) : nullptr; }
} // namespace

#define STBI_MALLOC(n) limited_malloc(n)
#define STBI_REALLOC(p, n) limited_realloc(p, n)
#define STBI_FREE(p) std::free(p)
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#define STBI_MAX_DIMENSIONS maavo::server::stb::kMaxSide
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"   // fields that are only used when reading through callbacks, which does not happen here
#endif
#include <stb/stb_image.h>

namespace maavo::server::stb {

namespace {
std::string reason() {
    if (t_refused) return "more data than the header announces";
    const char* r = stbi_failure_reason();
    return r ? r : "damaged data";
}
void begin(std::size_t max_alloc) {
    t_max_alloc = max_alloc;
    t_refused = false;
    stbi__g_failure_reason = nullptr;   // some failures set none, and an older one would be reported
}
} // namespace

void Free::operator()(unsigned char* p) const { stbi_image_free(p); }

bool read_header(const unsigned char* file, std::size_t n, int& w, int& h, std::string& error) {
    begin(1u << 20);   // the decoder's own state
    int channels = 0;
    if (n <= INT_MAX && stbi_info_from_memory(file, static_cast<int>(n), &w, &h, &channels)) return true;
    error = reason();
    return false;
}

bool decode(const unsigned char* file, std::size_t n, std::size_t max_alloc, Pixels& out, std::string& error) {
    begin(max_alloc);
    if (n <= INT_MAX) out.data.reset(stbi_load_from_memory(file, static_cast<int>(n), &out.w, &out.h, &out.channels, 0));
    if (out.data) return true;
    error = reason();
    return false;
}

} // namespace maavo::server::stb
