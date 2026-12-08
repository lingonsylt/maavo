#pragma once
// Machine-profile identity and output filename rules.
// Shared, platform-independent code.
#include <string>

namespace maavo {

// FNV-1a 64-bit hash rendered as 16 lowercase hex characters.
std::string fnv1a_64_hex(const std::string& text);

// Hostname-independent profile id: hash of "cpu|gpu|os" descriptions.
// Empty components hash as empty strings; the caller fills them with the
// best available description (or a marker like "unknown").
std::string build_profile_id(const std::string& cpu_model,
                             const std::string& gpu_description,
                             const std::string& os_description);

// UTC timestamp "YYYYMMDDTHHMMSSZ" from seconds since the Unix epoch.
// Pure arithmetic (civil-from-days), no OS time formatting involved.
std::string utc_timestamp_from_epoch(long long epoch_seconds);

// Output filename rules:
//   doctor_<id>_<timestamp>[_CONTAMINATED|_UNKNOWN][_NONTARGET].<ext>
// quality is one of "clean", "contaminated", "unknown" (anything else is
// treated as unknown and tagged). ext includes the leading dot.
std::string build_output_filename(const std::string& id,
                                  const std::string& utc_timestamp,
                                  const std::string& quality,
                                  bool non_target,
                                  const std::string& ext);

} // namespace maavo