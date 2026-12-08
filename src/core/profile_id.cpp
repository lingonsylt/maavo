#include "core/profile_id.h"

#include <cstdint>
#include <cstdio>

namespace maavo {

std::string fnv1a_64_hex(const std::string& text) {
    std::uint64_t hash = 0xcbf29ce484222325ull;
    const std::uint64_t prime = 0x100000001b3ull;
    for (unsigned char c : text) {
        hash ^= c;
        hash *= prime;
    }
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(hash));
    return std::string(buf);
}

std::string build_profile_id(const std::string& cpu_model,
                             const std::string& gpu_description,
                             const std::string& os_description) {
    return fnv1a_64_hex(cpu_model + "|" + gpu_description + "|" + os_description);
}

std::string utc_timestamp_from_epoch(long long epoch_seconds) {
    // days since 1970-01-01, then civil-from-days (Howard Hinnant algorithm).
    long long days = epoch_seconds / 86400;
    long long rem = epoch_seconds % 86400;
    if (rem < 0) { rem += 86400; days -= 1; }
    int hour = static_cast<int>(rem / 3600);
    int minute = static_cast<int>((rem % 3600) / 60);
    int second = static_cast<int>(rem % 60);

    days += 719468; // shift epoch to 0000-03-01 based year count
    long long era = (days >= 0 ? days : days - 146096) / 146097;
    unsigned long long doe = static_cast<unsigned long long>(days - era * 146097);
    unsigned long long yoe =
        (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    long long y = static_cast<long long>(yoe) + era * 400;
    unsigned long long doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    unsigned long long mp = (5 * doy + 2) / 153;
    unsigned long long d = doy - (153 * mp + 2) / 5 + 1;
    unsigned long long m = mp < 10 ? mp + 3 : mp - 9;
    if (m <= 2) y += 1;

    char buf[24];
    char* w = buf;
    // Manual zero-padded formatting: with snprintf, gcc's -Wformat-truncation
    // cannot prove the computed fields fit and warns even for valid epochs.
    auto emit = [&w](long long v, int width) {
        if (v < 0) { *w++ = '-'; v = -v; }
        char tmp[24];
        int n = 0;
        do { tmp[n++] = static_cast<char>('0' + v % 10); v /= 10; } while (v != 0);
        while (n < width) tmp[n++] = '0';
        while (n > 0) *w++ = tmp[--n];
    };
    emit(y, 4);
    emit(static_cast<long long>(m), 2);
    emit(static_cast<long long>(d), 2);
    *w++ = 'T';
    emit(hour, 2);
    emit(minute, 2);
    emit(second, 2);
    *w++ = 'Z';
    *w = '\0';
    return std::string(buf);
}

std::string build_output_filename(const std::string& id,
                                  const std::string& utc_timestamp,
                                  const std::string& quality,
                                  bool non_target,
                                  const std::string& ext) {
    std::string name = "doctor_" + id + "_" + utc_timestamp;
    if (quality == "contaminated") name += "_CONTAMINATED";
    else if (quality != "clean") name += "_UNKNOWN";
    if (non_target) name += "_NONTARGET";
    name += ext.empty() ? ".json" : ext;
    return name;
}

} // namespace maavo