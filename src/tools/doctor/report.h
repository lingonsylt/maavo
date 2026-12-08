#pragma once
// Readable (plain text) rendering of the doctor machine profile.
// Shared, platform-independent code operating on the built JSON document.
#include <string>

#include "core/json.h"

namespace maavo::doctor {

// Renders the human-readable summary for a built profile document.
// The first three lines always carry the measurement-quality verdict.
std::string render_summary(const mj::Value& profile);

} // namespace maavo::doctor