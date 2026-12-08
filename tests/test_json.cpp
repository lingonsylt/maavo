#include <cmath>
#include <string>

#include "core/json.h"
#include "test_framework.h"

MAAVO_TEST(json_dump_preserves_key_order_and_values) {
    mj::Value root = mj::Value::object();
    root.set("zeta", mj::Value::integer(7));
    root.set("alpha", mj::Value::string("hello \"world\"\n"));
    mj::Value arr = mj::Value::array();
    arr.push_back(mj::Value::boolean(true));
    arr.push_back(mj::Value::null());
    root.set("mid", arr);
    const std::string text = root.dump(2);
    CHECK(text.find("\"zeta\"") < text.find("\"alpha\""));
    CHECK(text.find("\"alpha\"") < text.find("\"mid\""));

    mj::Value parsed;
    std::string error;
    CHECK(mj::parse(text, parsed, error));
    CHECK(parsed.is_object());
    CHECK_EQ(parsed.find("zeta")->as_integer(), 7LL);
    CHECK_EQ(parsed.find("alpha")->as_string(), std::string("hello \"world\"\n"));
    CHECK_EQ(parsed.find("mid")->items().size(), 2u);
    CHECK(parsed.find("mid")->items()[0].is_bool());
    CHECK(parsed.find("mid")->items()[0].as_bool());
    CHECK(parsed.find("mid")->items()[1].is_null());
    // Round-trip is stable.
    CHECK(mj::Value::equal_repr(text, parsed.dump(2)));
}

MAAVO_TEST(json_integers_dump_without_decimal_point) {
    const std::string text = mj::Value::integer(42).dump();
    CHECK(text.find("42") != std::string::npos);
    CHECK(text.find("42.0") == std::string::npos);
    mj::Value parsed;
    std::string error;
    CHECK(mj::parse(text, parsed, error));
    CHECK(parsed.is_integer());
    CHECK_EQ(parsed.as_integer(), 42LL);
    // Doubles keep their value through %.17g.
    const std::string d = mj::Value::number(1.5).dump();
    CHECK(mj::parse(d, parsed, error));
    CHECK(std::fabs(parsed.as_number() - 1.5) < 1e-15);
}

MAAVO_TEST(json_string_escaping_roundtrips) {
    const std::string tricky = std::string("quote:\", backslash:\\, newline:\n, tab:\t, nul-like:\x01") ;
    mj::Value v = mj::Value::string(tricky);
    const std::string text = v.dump();
    mj::Value parsed;
    std::string error;
    CHECK(mj::parse(text, parsed, error));
    CHECK_EQ(parsed.as_string(), tricky);
}

MAAVO_TEST(json_object_accessors) {
    mj::Value v = mj::Value::object();
    CHECK(!v.has_key("missing"));
    CHECK(v.find("missing") == nullptr);
    mj::Value& inserted = v["missing"];
    CHECK(inserted.is_null());
    CHECK(v.has_key("missing"));
    v.set("missing", mj::Value::integer(3));
    CHECK_EQ(v.find("missing")->as_integer(), 3LL);
    // operator[] on an existing key returns the same slot.
    v["missing"] = mj::Value::string("now a string");
    CHECK_EQ(v.find("missing")->as_string(), std::string("now a string"));
}

MAAVO_TEST(json_parse_rejects_malformed_input) {
    mj::Value v;
    std::string error;
    const char* bad[] = {
        "",
        "{",
        "[1,",
        "{\"a\": }",
        "\"unterminated",
        "{} trailing",
        "{a: 1}",
        "[1 2]",
    };
    for (const char* text : bad) {
        error.clear();
        CHECK(!mj::parse(text, v, error));
        CHECK(!error.empty());
    }
    // Valid documents parse.
    const char* good[] = { "null", "true", "0", "-1.5", "\"s\"", "[]", "{}",
                           "{\"a\":[1,{\"b\":null}]}" };
    for (const char* text : good) {
        error.clear();
        CHECK(mj::parse(text, v, error));
        CHECK(error.empty());
    }
}

MAAVO_TEST(json_equal_repr_ignores_formatting_only) {
    const std::string a = R"({"x": 1, "y": [1,2]})";
    const std::string b = "{\n  \"x\": 1,\n  \"y\": [\n    1,\n    2\n  ]\n}";
    CHECK(mj::Value::equal_repr(a, b));
    CHECK(!mj::Value::equal_repr(a, R"({"x": 2})"));
    CHECK(!mj::Value::equal_repr(a, "not json"));
}