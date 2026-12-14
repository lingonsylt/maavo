#include "core/sysfs.h"

#include "core/parsers.h"

namespace maavo {

bool sysfs_read_value(const SysFs& fs, const std::string& path, std::string& value) {
    std::string text, err;
    value.clear();
    if (!fs.read(path, text, err)) return false;
    value = parse_sysfs_value(text);
    return !value.empty();
}

bool sysfs_exists(const SysFs& fs, const std::string& path) {
    std::string text, err;
    if (fs.read(path, text, err)) return true;
    std::vector<std::string> names;
    return fs.list(path, names, err);
}

} // namespace maavo
