#pragma once
// Map-based SysFs for unit tests: files, symlinks (for real_path) and
// directories derived from the registered paths. Test data comes from the
// real captures in tests/fixtures/linux_real/ wherever one exists.
#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "core/sysfs.h"

namespace maavo_tests {

class FakeFs : public maavo::SysFs {
public:
    void file(const std::string& path, const std::string& text) { files_[path] = text; }
    void link(const std::string& path, const std::string& target) { links_[path] = target; }
    void remove_prefix(const std::string& prefix) {
        for (auto it = files_.begin(); it != files_.end();)
            it = it->first.compare(0, prefix.size(), prefix) == 0 ? files_.erase(it) : std::next(it);
    }

    bool read(const std::string& path, std::string& text, std::string& error) const override {
        auto it = files_.find(canon(path));
        if (it == files_.end()) { error = "no such file: " + path; return false; }
        text = it->second;
        return true;
    }
    bool list(const std::string& path, std::vector<std::string>& names,
              std::string& error) const override {
        names.clear();
        const std::string dir = canon(path);
        const std::string prefix = dir == "/" ? dir : dir + "/";
        std::set<std::string> out;
        for (const auto& kv : files_)
            add_child(kv.first, prefix, out);
        for (const auto& kv : links_)
            add_child(kv.first, prefix, out);
        if (out.empty()) { error = "no such directory: " + path; return false; }
        names.assign(out.begin(), out.end());
        return true;
    }
    bool real_path(const std::string& path, std::string& resolved, std::string& error) const override {
        resolved = canon(path);
        bool known = files_.count(resolved) > 0;
        if (!known) {
            const std::string prefix = resolved + "/";
            for (const auto& kv : files_)
                if (kv.first.compare(0, prefix.size(), prefix) == 0) { known = true; break; }
        }
        if (!known && links_.count(path) == 0) { error = "no such path: " + path; return false; }
        return true;
    }

private:
    static void add_child(const std::string& full, const std::string& prefix,
                          std::set<std::string>& out) {
        if (full.compare(0, prefix.size(), prefix) != 0) return;
        const std::string rest = full.substr(prefix.size());
        const std::size_t slash = rest.find('/');
        out.insert(slash == std::string::npos ? rest : rest.substr(0, slash));
    }
    std::string canon(std::string path) const {
        for (int guard = 0; guard < 16; ++guard) {
            bool changed = false;
            for (const auto& kv : links_) {
                const std::string& l = kv.first;
                if (path == l || (path.size() > l.size() && path.compare(0, l.size(), l) == 0
                                  && path[l.size()] == '/')) {
                    path = kv.second + path.substr(l.size());
                    changed = true;
                    break;
                }
            }
            if (!changed) break;
        }
        return path;
    }
    std::map<std::string, std::string> files_;
    std::map<std::string, std::string> links_;
};

} // namespace maavo_tests
