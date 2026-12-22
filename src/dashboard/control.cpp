#include "dashboard/control.h"

#include "platform/platform.h"

namespace maavo::dashboard {

using mj::Value;

bool Control::call(const std::vector<std::string>& args, std::string& text) {
    const platform::CommandResult r = platform::run_command(script_, args);
    text = r.output;
    while (!text.empty() && (text.back() == '\n' || text.back() == ' ')) text.pop_back();
    if (!r.ok && text.empty()) text = r.error;
    return r.ok;
}

void Control::finish(bool ok, std::string text) {
    std::lock_guard<std::mutex> lk(mu_);
    running_ = false;
    ok_ = ok || stopping_;
    message_ = stopping_ ? "Stopped before it was ready" : std::move(text);
}

bool Control::run(const std::string& action, const std::string& mode, const std::string& model, std::string& message) {
    if (action != "start" && action != "restart" && action != "stop") { message = "unknown action"; return false; }
    if (!mode.empty() && mode != "auto" && mode != "monitors" && mode != "headless") { message = "unknown mode"; return false; }
    if (!model.empty()) {
        std::lock_guard<std::mutex> lk(mu_);
        bool known = false;
        for (const Value& m : models_.items()) known = known || (m.is_object() && m.find("name") && m.find("name")->is_string() && m.find("name")->as_string() == model);
        if (!known) { message = "unknown model"; return false; }
    }
    if (action == "stop") {
        // The script of a running start may still be on its way to launching the server: stop until that script has given up, then once more.
        auto starting = [&] { std::lock_guard<std::mutex> lk(mu_); stopping_ = running_; return running_; };
        bool ok = call({"stop"}, message);
        if (starting()) {
            do { platform::sleep_ms(300); ok = call({"stop"}, message); } while (starting());
            ok = call({"stop"}, message);
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (!running_) { action_ = action; ok_ = ok; message_ = message; }
        return ok;
    }
    std::lock_guard<std::mutex> one(start_mu_);
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (running_) { message = "the engine is already being started"; return false; }
        running_ = true;
        stopping_ = false;
        action_ = action;
        message_.clear();
    }
    if (th_.joinable()) th_.join();
    th_ = std::thread([this, action, mode, model] {
        std::vector<std::string> args{action};
        if (!mode.empty()) args.push_back(mode);
        if (!model.empty()) args.insert(args.end(), {"--model", model});
        std::string text;
        const bool ok = call(args, text);
        refresh();
        finish(ok, std::move(text));
    });
    message = action == "start" ? "Starting" : "Restarting";
    return true;
}

void Control::refresh() {
    std::string text, err;
    Value v;
    const bool ok = call({"state"}, text) && mj::parse(text, v, err) && v.is_object();
    auto get = [&](const char* k) { const Value* f = ok ? v.find(k) : nullptr; return f && f->is_string() ? f->as_string() : std::string(); };
    std::lock_guard<std::mutex> lk(mu_);
    unit_ = get("unit");
    mode_ = get("mode");
    monitors_ = get("monitors");
    model_ = get("model");
    const Value* list = ok ? v.find("models") : nullptr;
    models_ = list && list->is_array() ? *list : Value::array();
    note_ = ok ? "" : "unavailable: " + text;
}

Value Control::json() {
    std::lock_guard<std::mutex> lk(mu_);
    Value v = Value::object();
    v.set("unit", Value::string(unit_));
    v.set("mode", Value::string(mode_));
    v.set("monitors", Value::string(monitors_));
    v.set("model", Value::string(model_));
    v.set("models", models_);
    v.set("note", Value::string(note_));
    Value j;
    if (!action_.empty()) {
        j = Value::object();
        j.set("action", Value::string(action_));
        j.set("running", Value::boolean(running_));
        j.set("ok", Value::boolean(ok_));
        j.set("message", Value::string(message_));
    }
    v.set("job", action_.empty() ? Value::null() : j);
    return v;
}

} // namespace maavo::dashboard
