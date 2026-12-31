#include <string>
#include <vector>

#include "core/args.h"
#include "test_framework.h"

namespace {
// Reads --n (0..100), --x, --name, --mode a|b and --flag
struct Read {
    int n = 7;
    double x = 1.5;
    std::string name = "none", error;
    int mode = 0;
    bool flag = false;
    explicit Read(std::vector<std::string> words) {
        std::vector<char*> argv{const_cast<char*>("program")};
        for (std::string& w : words) argv.push_back(w.data());
        maavo::ArgReader r(static_cast<int>(argv.size()), argv.data());
        while (r.next()) {
            if (r.option == "--n") r.number(n, 0, 100);
            else if (r.option == "--x") r.number(x);
            else if (r.option == "--name") r.text(name);
            else if (r.option == "--mode") r.choice<int>(mode, {{"a", 1}, {"b", 2}});
            else if (r.option == "--flag") flag = true;
            else r.unknown();
        }
        error = r.error;
    }
};
} // namespace

MAAVO_TEST(args_values_are_read) {
    const Read r({"--n", "42", "--x", "-2.5e1", "--name", "--flag", "--mode", "b", "--flag"});
    CHECK(r.error.empty());
    CHECK(r.n == 42 && r.x == -25.0 && r.name == "--flag" && r.mode == 2 && r.flag);
    CHECK(Read({}).error.empty());
}

MAAVO_TEST(args_mistakes_are_named_and_change_nothing) {
    for (const char* v : {"abc", "", "4x", "4.5", " 4", "101", "-1", "99999999999999"}) {
        const Read r({"--n", v, "--flag"});
        CHECK(r.error.find("--n") != std::string::npos && r.n == 7);
        CHECK(!r.flag);   // the reading ends at the first mistake
    }
    CHECK(Read({"--x", "1,5"}).error.find("--x needs a number") != std::string::npos);
    CHECK(Read({"--n"}).error == "--n needs a value");
    CHECK(Read({"--mode", "c"}).error == "--mode must be one of a, b, not c");
    CHECK(Read({"--other", "1"}).error == "unknown option --other");
}
