#pragma once
// Minimal ordered JSON value type: writer, parser and accessors.
// Shared, platform-independent code (no OS headers here).
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mj {

class Value {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Value() = default;
    static Value null() { return Value(); }
    static Value boolean(bool b)
    {
        Value v;
        v.type_ = Type::Bool;
        v.bool_ = b;
        return v;
    }
    static Value number(double d)
    {
        Value v;
        v.type_ = Type::Number;
        v.number_ = d;
        return v;
    }
    static Value integer(long long i)
    {
        Value v;
        v.type_ = Type::Number;
        v.number_ = static_cast<double>(i);
        v.is_integer_ = true;
        return v;
    }
    static Value string(std::string s)
    {
        Value v;
        v.type_ = Type::String;
        v.string_ = std::move(s);
        return v;
    }
    static Value array()
    {
        Value v;
        v.type_ = Type::Array;
        return v;
    }
    static Value object()
    {
        Value v;
        v.type_ = Type::Object;
        return v;
    }

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_bool() const { return type_ == Type::Bool; }
    bool is_number() const { return type_ == Type::Number; }
    bool is_string() const { return type_ == Type::String; }
    bool is_array() const { return type_ == Type::Array; }
    bool is_object() const { return type_ == Type::Object; }
    bool is_integer() const { return type_ == Type::Number && is_integer_; }

    bool as_bool() const { return bool_; }
    double as_number() const { return number_; }
    long long as_integer() const { return static_cast<long long>(number_); }
    const std::string& as_string() const { return string_; }
    const std::vector<Value>& items() const { return array_; }
    const std::vector<std::pair<std::string, Value>>& members() const { return object_; }

    // Object access. operator[] inserts a null if the key is missing.
    Value& operator[](const std::string& key);
    const Value* find(const std::string& key) const;
    void set(const std::string& key, Value value);
    bool has_key(const std::string& key) const;

    void push_back(Value value) { array_.push_back(std::move(value)); }

    std::string dump(int indent = 2) const;

    static bool equal_repr(const std::string& a, const std::string& b);

private:
    void dump_to(std::string& out, int indent, int depth) const;
    void escape_string(const std::string& s, std::string& out) const;

    Type type_ = Type::Null;
    bool bool_ = false;
    double number_ = 0.0;
    bool is_integer_ = false;
    std::string string_;
    std::vector<Value> array_;
    std::vector<std::pair<std::string, Value>> object_;
};

// Parses text into out. Returns false and fills error on malformed input.
bool parse(const std::string& text, Value& out, std::string& error);

} // namespace mj

