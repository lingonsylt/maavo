// The engine: what is common to its parts, and the small functions of its interface.
#include "models/qwen4/engine/engine_impl.h"

namespace maavo::engine {

Engine::Impl::~Impl() {
    if (blob_spare.valid()) delete[] blob_spare.get();
    if (stream) (void)hipStreamSynchronize(stream);
    pf.reset();      // these two wait for streams, the prefill for this one as well
    cache.reset();
    if (stream) (void)hipStreamDestroy(stream);
}

Engine::Engine() = default;
Engine::~Engine() = default;

ExecMode Engine::exec_mode() const { return impl_->opt.exec; }
const ModelConfig& Engine::config() const { return impl_->cfg; }
ExpertMode Engine::expert_mode() const { return impl_->mode; }
const EngineStats& Engine::stats() const { return impl_->st; }
void Engine::set_debug_hook(DebugHook hook) { impl_->hook = std::move(hook); }
int Engine::n_past() const { return impl_->n_past; }
void Engine::reset() { impl_->reset_state(); }
bool Engine::kv_guard_device() const { return impl_->kvg_device; }
void Engine::debug_skip_kv_ensure(bool on) { impl_->dbg_skip_kv_ensure = on; }
bool Engine::debug_kv_guard_limit(int positions) {
    if (!impl_->kvg_device) return false;
    impl_->dbg_kvg_limit = positions;
    impl_->kvg_push();
    return true;
}
void Engine::debug_kv_check(int first, int n) const { impl_->kv_check(first, n, "debug_kv_check"); }

int Engine::n_vocab() const { return impl_->cfg.n_vocab; }

} // namespace maavo::engine
