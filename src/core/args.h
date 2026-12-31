#pragma once
// Reads the arguments of a program: options, most of them with a value behind them. The first mistake stays in `error` and ends the reading; text that is not a number is never taken for 0.
//
//   ArgReader r(argc, argv);
//   while (r.next()) {
//       if (r.option == "--port") r.number(port, 0, 65535);
//       else r.unknown();
//   }
//   if (!r.error.empty()) ..
#include <charconv>
#include <initializer_list>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>

namespace maavo {

class ArgReader {
public:
    ArgReader(int argc, char** argv) : argc_(argc), argv_(argv) {}
    std::string option, error;

    // Moves to the next option. False: there is none, or the reading has failed
    bool next() {
        if (!error.empty() || ++i_ >= argc_) return false;
        option = argv_[i_];
        return true;
    }
    // The value of the option. v keeps its own when there is a mistake
    bool text(std::string& v) {
        if (i_ + 1 >= argc_) return fail(option + " needs a value");
        v = argv_[++i_];
        return true;
    }
    template <class T> bool number(T& v, std::type_identity_t<T> lo = std::numeric_limits<T>::lowest(), std::type_identity_t<T> hi = std::numeric_limits<T>::max()) {
        std::string s;
        if (!text(s)) return false;
        T x{};
        const auto [end, code] = std::from_chars(s.data(), s.data() + s.size(), x);
        const bool whole = end == s.data() + s.size() && code != std::errc::invalid_argument;
        if (!whole) return fail(option + " needs a" + (std::is_floating_point_v<T> ? " number" : " whole number") + ", not " + s);
        if (code != std::errc() || !(x >= lo && x <= hi)) return fail(option + ": " + s + " is out of range");
        v = x;
        return true;
    }
    template <class T> bool choice(T& v, std::initializer_list<std::pair<const char*, T>> names) {
        std::string s, all;
        if (!text(s)) return false;
        for (const auto& [name, value] : names) {
            if (s == name) { v = value; return true; }
            all += (all.empty() ? "" : ", ") + std::string(name);
        }
        return fail(option + " must be one of " + all + ", not " + s);
    }
    bool unknown() { return fail("unknown option " + option); }
    bool fail(const std::string& why) {
        if (error.empty()) error = why;
        return false;
    }

private:
    int argc_;
    char** argv_;
    int i_ = 0;
};

} // namespace maavo
