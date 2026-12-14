#pragma once
// Every captured value in the machine profile is a Field: a value, the source
// it came from (file, API or command), and a status. Shared, platform-
// independent code (no OS headers here).
#include <string>
#include "core/json.h"

namespace maavo {

enum class FieldStatus {
    Ok,          // measured or read successfully
    Estimated,   // derived or approximate; detail says how
    Unavailable, // probe failed or data not exposed; detail carries the reason
    NotMeasured, // deliberately skipped (dry run, --skip-io, ...)
};

inline const char* field_status_name(FieldStatus s) {
    switch (s) {
        case FieldStatus::Ok: return "ok";
        case FieldStatus::Estimated: return "estimated";
        case FieldStatus::Unavailable: return "unavailable";
        case FieldStatus::NotMeasured: return "not measured";
    }
    return "unknown";
}

struct Field {
    std::string value;            // human/JSON representation; "" if nothing
    std::string source;           // e.g. "file:/proc/meminfo", "command:lscpu", "API:GetSysInfo"
    FieldStatus status = FieldStatus::Unavailable;
    std::string detail;           // reason when unavailable; method when estimated

    static Field ok(std::string value, std::string source, std::string detail = std::string()) {
        Field f;
        f.value = std::move(value);
        f.source = std::move(source);
        f.status = FieldStatus::Ok;
        f.detail = std::move(detail);
        return f;
    }
    static Field estimated(std::string value, std::string source, std::string detail) {
        Field f;
        f.value = std::move(value);
        f.source = std::move(source);
        f.status = FieldStatus::Estimated;
        f.detail = std::move(detail);
        return f;
    }
    static Field unavailable(std::string source, std::string reason) {
        Field f;
        f.source = std::move(source);
        f.status = FieldStatus::Unavailable;
        f.detail = std::move(reason);
        return f;
    }
    // JSON representation: {value, source, status, detail}.
    mj::Value to_json() const {
        mj::Value o = mj::Value::object();
        o.set("value", mj::Value::string(value));
        o.set("source", mj::Value::string(source));
        o.set("status", mj::Value::string(field_status_name(status)));
        o.set("detail", mj::Value::string(detail));
        return o;
    }

    // Implicit adapter so obj.set("key", someField) works directly.
    operator mj::Value() const { return to_json(); }
    static Field not_measured(std::string source, std::string reason) {
        Field f;
        f.source = std::move(source);
        f.status = FieldStatus::NotMeasured;
        f.detail = std::move(reason);
        return f;
    }
};

} // namespace maavo