#include "server/chat_format.h"

#include <stdexcept>

namespace maavo::server {

PreprocessedImage ChatFormat::preprocess_image(const std::uint8_t*, ImageSize) const { throw std::runtime_error("this model takes no images"); }

} // namespace maavo::server
