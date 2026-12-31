#pragma once
#include "models/qwen4/ref/vision.h"
#include "server/chat_format.h"

namespace maavo::qwen4 {

const server::ChatFormat& chat_format();

// The constants of the image preprocessing (patch 16, merge 2, mean and std 0.5: docs/spec/qwen4exp_vision.md section 2.1). The server has no vision file open. A backend that has
// one compares its own values with these before it says supports_images().
const cpu::ref::VisionConfig& image_preprocessing();

} // namespace maavo::qwen4
