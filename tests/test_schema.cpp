// JSON-schema subset validator used by the schema_validation ctest, plus
// unit tests for the validator itself. Supports: type (string or array),
// enum, required, properties, items, and "$ref": "#/$defs/<name>".
// Unknown keywords are ignored; additional properties are allowed.
#include <cmath>
#include <string>

#include "core/json.h"
#include "test_framework.h"

namespace maavo_tests {

namespace {

const mj::Value* resolve_ref(const mj::Value& schema_root, const mj::Value& node,
                             std::string& error) {
    const mj::Value* ref = node.find("$ref");
    if (!ref || !ref->is_string()) return nullptr;
    const std::string r = ref->as_string();
    const std::string prefix = "#/$defs/";
    if (r.compare(0, prefix.size(), prefix) != 0) {
        error = "unsupported $ref: " + r;
        return nullptr;
    }
    const mj::Value* defs = schema_root.find("$defs");
    if (!defs || !defs->is_object()) {
        error = "schema uses $ref but has no $defs";
        return nullptr;
    }
    const mj::Value* target = defs->find(r.substr(prefix.size()));
    if (!target) {
        error = "schema $ref target not found: " + r;
        return nullptr;
    }
    return target;
}

bool type_matches(const std::string& t, const mj::Value& v) {
    if (t == "object") return v.is_object();
    if (t == "array") return v.is_array();
    if (t == "string") return v.is_string();
    if (t == "boolean") return v.is_bool();
    if (t == "null") return v.is_null();
    if (t == "number") return v.is_number();
    if (t == "integer")
        return v.is_number() && std::floor(v.as_number()) == v.as_number();
    return false; // unknown type keyword: never matches
}

bool value_equals(const mj::Value& a, const mj::Value& b) {
    if (a.type() != b.type()) return false;
    switch (a.type()) {
        case mj::Value::Type::Null: return true;
        case mj::Value::Type::Bool: return a.as_bool() == b.as_bool();
        case mj::Value::Type::Number: return a.as_number() == b.as_number();
        case mj::Value::Type::String: return a.as_string() == b.as_string();
        default: return false;
    }
}

bool validate(const mj::Value& schema_root, const mj::Value& node,
              const mj::Value& value, const std::string& path, std::string& error);

bool validate_object(const mj::Value& schema_root, const mj::Value& node,
                     const mj::Value& value, const std::string& path,
                     std::string& error) {
    const mj::Value* required = node.find("required");
    if (required && required->is_array()) {
        for (const mj::Value& r : required->items()) {
            if (!r.is_string()) continue;
            if (!value.has_key(r.as_string())) {
                error = path + ": missing required property '" + r.as_string() + "'";
                return false;
            }
        }
    }
    const mj::Value* props = node.find("properties");
    if (props && props->is_object()) {
        for (const auto& kv : value.members()) {
            const mj::Value* sub = props->find(kv.first);
            if (!sub) continue; // additional properties are allowed
            if (!validate(schema_root, *sub, kv.second, path + "." + kv.first, error))
                return false;
        }
    }
    return true;
}

bool validate_array(const mj::Value& schema_root, const mj::Value& node,
                    const mj::Value& value, const std::string& path,
                    std::string& error) {
    const mj::Value* items = node.find("items");
    if (!items) return true;
    const std::vector<mj::Value>& vals = value.items();
    for (std::size_t i = 0; i < vals.size(); ++i) {
        if (!validate(schema_root, *items, vals[i],
                      path + "[" + std::to_string(i) + "]", error))
            return false;
    }
    return true;
}

bool validate(const mj::Value& schema_root, const mj::Value& node,
              const mj::Value& value, const std::string& path, std::string& error) {
    std::string ref_err;
    const mj::Value* resolved = resolve_ref(schema_root, node, ref_err);
    if (!ref_err.empty()) {
        error = path + ": " + ref_err;
        return false;
    }
    if (resolved) return validate(schema_root, *resolved, value, path, error);

    const mj::Value* type = node.find("type");
    if (type) {
        if (type->is_string()) {
            if (!type_matches(type->as_string(), value)) {
                error = path + ": expected type '" + type->as_string() + "'";
                return false;
            }
        } else if (type->is_array()) {
            bool ok = false;
            for (const mj::Value& t : type->items())
                if (t.is_string() && type_matches(t.as_string(), value)) { ok = true; break; }
            if (!ok) {
                error = path + ": value matches none of the expected types";
                return false;
            }
        }
    }
    const mj::Value* enum_node = node.find("enum");
    if (enum_node && enum_node->is_array()) {
        bool ok = false;
        for (const mj::Value& e : enum_node->items())
            if (value_equals(e, value)) { ok = true; break; }
        if (!ok) {
            error = path + ": value not in enum";
            return false;
        }
    }
    if (value.is_object()) return validate_object(schema_root, node, value, path, error);
    if (value.is_array()) return validate_array(schema_root, node, value, path, error);
    return true;
}

} // namespace

bool validate_document_against_schema(const std::string& json_text,
                                      const std::string& schema_text,
                                      std::string& error) {
    mj::Value doc, schema;
    std::string perr;
    if (!mj::parse(schema_text, schema, perr)) {
        error = "schema parse error: " + perr;
        return false;
    }
    if (!mj::parse(json_text, doc, perr)) {
        error = "document parse error: " + perr;
        return false;
    }
    return validate(schema, schema, doc, "$", error);
}

} // namespace maavo_tests

namespace {

bool validates(const std::string& doc, const std::string& schema) {
    std::string error;
    return maavo_tests::validate_document_against_schema(doc, schema, error);
}

const char* kMiniSchema = R"({
  "type": "object",
  "required": ["name", "count", "status"],
  "properties": {
    "name": {"type": "string"},
    "count": {"type": "integer"},
    "ratio": {"type": "number"},
    "status": {"enum": ["ok", "bad"]},
    "tags": {"type": "array", "items": {"type": "string"}},
    "child": {"$ref": "#/$defs/child"}
  },
  "$defs": {
    "child": {"type": "object", "required": ["x"], "properties": {"x": {"type": "string"}}}
  }
})";

} // namespace

MAAVO_TEST(validator_minimal_ok) {
    CHECK(validates(R"({"name":"a","count":3,"status":"ok"})", kMiniSchema));
    CHECK(validates(R"({"name":"a","count":3,"status":"bad","tags":["t"],"ratio":0.5,
                        "child":{"x":"y"}})", kMiniSchema));
}

MAAVO_TEST(validator_missing_required) {
    CHECK(!validates(R"({"name":"a","count":3})", kMiniSchema));
}

MAAVO_TEST(validator_type_checks) {
    CHECK(!validates(R"({"name":1,"count":1,"status":"ok"})", kMiniSchema));
    CHECK(!validates(R"({"name":"a","count":1.5,"status":"ok"})", kMiniSchema));
    CHECK(validates(R"({"name":"a","count":2,"ratio":1.5,"status":"ok"})", kMiniSchema));
}

MAAVO_TEST(validator_enum_and_items) {
    CHECK(!validates(R"({"name":"a","count":1,"status":"weird"})", kMiniSchema));
    CHECK(!validates(R"({"name":"a","count":1,"status":"ok","tags":[1]})", kMiniSchema));
}

MAAVO_TEST(validator_ref_and_nested_path) {
    CHECK(!validates(R"({"name":"a","count":1,"status":"ok","child":{}})", kMiniSchema));
    CHECK(!validates(R"({"name":"a","count":1,"status":"ok","child":{"x":2}})", kMiniSchema));
    CHECK(validates(R"({"name":"a","count":1,"status":"ok","child":{"x":"y"}})", kMiniSchema));
}

MAAVO_TEST(validator_broken_json) {
    std::string error;
    CHECK(!maavo_tests::validate_document_against_schema("{oops", kMiniSchema, error));
    CHECK(error.find("document parse error") != std::string::npos);
    CHECK(!maavo_tests::validate_document_against_schema("{}", "{oops", error));
    CHECK(error.find("schema parse error") != std::string::npos);
}